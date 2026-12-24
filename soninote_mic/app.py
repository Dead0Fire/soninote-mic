"""SoniNote (CB08 / W20 / QS668) Windows Virtual Microphone Bridge."""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import logging
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import av
import numpy as np
from bleak import BleakClient, BleakScanner

from . import protocol as P
from .audio_out import VirtualMicOutput, find_output_device, list_output_devices
from .dsp import DspConfig, SpeechDsp

logger = logging.getLogger("soninote_mic")


class OpusDecoder48k:
    """Decodes raw 40-byte SoniNote Opus frames to 48 kHz mono float32."""

    def __init__(self) -> None:
        self._ctx = av.CodecContext.create("opus", "r")
        self._ctx.sample_rate = 48000
        self._ctx.layout = "mono"
        self._ctx.open()
        self._residual = bytearray()
        self.frames_decoded = 0
        self.decode_errors = 0

    def feed(self, raw_opus: bytes) -> list[np.ndarray]:
        self._residual.extend(raw_opus)
        chunks: list[np.ndarray] = []
        while len(self._residual) >= P.OPUS_FRAME_BYTES:
            pkt_bytes = bytes(self._residual[: P.OPUS_FRAME_BYTES])
            del self._residual[: P.OPUS_FRAME_BYTES]
            try:
                for frame in self._ctx.decode(av.Packet(pkt_bytes)):
                    arr = frame.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32))
                    self.frames_decoded += 1
            except Exception:
                self.decode_errors += 1
        return chunks

    def reset(self) -> None:
        self._residual.clear()


class SoniNoteMicBridge:
    def __init__(
        self,
        output: VirtualMicOutput,
        dsp: SpeechDsp,
        address: Optional[str] = None,
        hw_gain: Optional[int] = 3,
        auto_delete: bool = False,
    ) -> None:
        self.output = output
        self.dsp = dsp
        self.target_address = address.upper() if address else None
        self.hw_gain = hw_gain
        self.auto_delete = auto_delete

        self._seq = P.SeqGenerator()
        self._parser_main = P.FrameParser()
        self._decoder = OpusDecoder48k()
        self._waiters: dict[tuple[int, int], asyncio.Future[P.Frame]] = {}
        self._disconnected = asyncio.Event()
        self._need_restart_rt = False
        self._stop_requested = False

        self.battery: Optional[int] = None
        self.version: str = "?"
        self.current_gain: Optional[int] = None
        self.rt_filename: str = ""
        self._session_files: set[str] = set()
        self._file_list_buf: list[tuple[str, bytes]] = []
        self._file_list_done = asyncio.Event()
        self._last_audio_ts = 0.0
        self.restarts = 0

    def request_stop(self) -> None:
        self._stop_requested = True

    async def find_device(self, timeout: float = 8.0):
        def _match(dev, adv) -> bool:
            if self.target_address and dev.address.upper() == self.target_address:
                return True
            name = (dev.name or adv.local_name or "").lower()
            uuids = [u.lower() for u in (adv.service_uuids or [])]
            w20_mac = P.decode_w20_mac(adv.manufacturer_data or {})
            return (
                P.SERVICE_UUID in uuids
                or any(k in name for k in P.DEVICE_NAME_KEYWORDS)
                or (w20_mac is not None)
            )

        return await BleakScanner.find_device_by_filter(_match, timeout=timeout)

    def _on_disconnect(self, _client: BleakClient) -> None:
        self._disconnected.set()

    def _on_notify_main(self, _sender, data: bytearray) -> None:
        chunk = bytes(data)
        while True:
            try:
                for frame in self._parser_main.feed(chunk):
                    self._handle_frame(frame)
                return
            except P.CrcError:
                chunk = b""

    def _handle_frame(self, frame: P.Frame) -> None:
        if frame.is_ack:
            return
        if frame.type == P.TYPE_REALTIME:
            if frame.cmd == P.RT_START:
                self.rt_filename = frame.body.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                if self.rt_filename:
                    self._session_files.add(self.rt_filename)
                    stamp = re.search(r"\d{8}-\d{6}", self.rt_filename)
                    if stamp and os.environ.get("LOCALAPPDATA"):
                        inbox = Path(os.environ["LOCALAPPDATA"]) / "SoniNote" / "inbox"
                        try:
                            inbox.mkdir(parents=True, exist_ok=True)
                            (inbox / (stamp[0] + ".live")).touch()
                        except OSError:
                            logger.warning("无法标记麦克风录音")
            elif frame.cmd == P.RT_AUDIO_DATA:
                self._last_audio_ts = time.monotonic()
                for pcm in self._decoder.feed(frame.body):
                    self._push_pcm(pcm)
            elif frame.cmd == P.RT_DEV_STATE:
                state = frame.body[0] if frame.body else -1
                if state == 2:
                    logger.info("设备端停止了实时录音，准备自动续流")
                    self._need_restart_rt = True
            return

        if frame.type == P.TYPE_FILE:
            if frame.cmd == P.FILE_LIST_DATA:
                self._file_list_buf.extend(P.decode_file_list_raw(frame.body))
                return
            if frame.cmd == P.FILE_LIST_DONE:
                self._file_list_done.set()
                return

        fut = self._waiters.pop((frame.type, frame.cmd), None)
        if fut is not None and not fut.done():
            fut.set_result(frame)

    def _push_pcm(self, pcm):
        self.output.push(self.dsp.process(pcm))

    async def _send(self, client: BleakClient, type_: int, cmd: int, params: bytes = b"") -> None:
        frame = P.build_command(self._seq.next(), type_, cmd, params)
        await client.write_gatt_char(P.CHAR_WRITE, frame, response=False)

    async def _request(
        self, client: BleakClient, type_: int, cmd: int, resp_cmd: int, params: bytes = b"", timeout: float = 1.5
    ) -> Optional[P.Frame]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[P.Frame] = loop.create_future()
        key = (type_, resp_cmd)
        self._waiters[key] = fut
        try:
            await self._send(client, type_, cmd, params)
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self._waiters.pop(key, None)

    async def run_forever(self) -> None:
        retry_delay = 2.0
        while not self._stop_requested:
            print(f"[扫描] 正在搜索 SoniNote 录音卡 ({self.target_address or 'CB08/QS668/0xAE20'})...", flush=True)
            dev = await self.find_device(timeout=6.0)
            if dev is None:
                if self._stop_requested:
                    break
                print(
                    "[提示] 未发现录音卡。请确认：1) 录音卡已开机亮屏  2) 手机 SoniNote App 和 Jetson 均已断开它。3秒后重试...",
                    flush=True,
                )
                await asyncio.sleep(3.0)
                continue

            print(f"[连接] 发现 {dev.name or 'SoniNote'} ({dev.address})，正在连接...", flush=True)
            self._disconnected.clear()
            self._parser_main.reset()
            self._decoder.reset()

            try:
                async with BleakClient(dev, disconnected_callback=self._on_disconnect, timeout=15.0) as client:
                    await client.start_notify(P.CHAR_NOTIFY_MAIN, self._on_notify_main)
                    retry_delay = 2.0

                    # Query device info
                    f_ver = await self._request(client, P.TYPE_CONTROL, P.CTRL_GET_VERSION, P.CTRL_VERSION_RESP)
                    if f_ver:
                        self.version = f_ver.body.split(b"\x00", 1)[0].decode("ascii", errors="replace")

                    f_bat = await self._request(client, P.TYPE_CONTROL, P.CTRL_GET_BATTERY, P.CTRL_BATTERY_RESP)
                    if f_bat and f_bat.body:
                        self.battery = f_bat.body[0]

                    if self.hw_gain in (1, 2, 3):
                        await self._request(
                            client, P.TYPE_KEY, P.KEY_SET_GAIN, P.KEY_SET_GAIN_RESP, bytes([self.hw_gain])
                        )
                    f_gain = await self._request(client, P.TYPE_KEY, P.KEY_GET_GAIN, P.KEY_GAIN_RESP)
                    if f_gain and f_gain.body:
                        self.current_gain = f_gain.body[0]

                    bat_str = (
                        "充电中"
                        if self.battery == P.BATTERY_CHARGING
                        else (f"{self.battery}%" if self.battery is not None else "未知")
                    )
                    print(
                        f"[已连接] 固件={self.version} | 电量={bat_str} | 硬件增益={self.current_gain} | 输出={self.output.device_name}",
                        flush=True,
                    )

                    # If recorder was left stuck in recording/paused state, cleanly stop & save first
                    f_state = await self._request(client, P.TYPE_KEY, P.KEY_GET_STATE, P.KEY_STATE_RESP)
                    if f_state and f_state.body and f_state.body[0] in (1, 3):
                        await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                        await asyncio.sleep(0.25)
                        await self._request(client, P.TYPE_KEY, P.KEY_REC_SAVE, P.KEY_REC_SAVE_RESP)
                        await asyncio.sleep(0.4)

                    # Start realtime Opus streaming
                    self._need_restart_rt = False
                    await self._send(client, P.TYPE_REALTIME, P.RT_START)
                    self._last_audio_ts = time.monotonic()
                    stall_restarts = 0
                    if sys.stdout is not None:
                        print("[实时麦克风] 已启动（已开启自动续流保活）！按 Ctrl+C 停止。", flush=True)

                    while not self._stop_requested and not self._disconnected.is_set():
                        await asyncio.sleep(0.25)
                        self._render_status()

                        now = time.monotonic()
                        stalled = (now - self._last_audio_ts) > 5.0
                        if self._need_restart_rt or stalled:
                            reason = "设备端停录" if self._need_restart_rt else "超过5秒无音频"
                            self._need_restart_rt = False
                            stall_restarts += 1
                            if stall_restarts > 3:
                                print(f"\n[保活] 连续续流失败（{reason}），重新建立蓝牙连接...", flush=True)
                                break
                            self.restarts += 1
                            print(f"\n[保活] 检测到{reason}，正在自动续流 (#{self.restarts})...", flush=True)
                            try:
                                await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                                await asyncio.sleep(0.25)
                                await self._request(client, P.TYPE_KEY, P.KEY_REC_SAVE, P.KEY_REC_SAVE_RESP)
                                await asyncio.sleep(0.35)
                                self._decoder.reset()
                                await self._send(client, P.TYPE_REALTIME, P.RT_START)
                                self._last_audio_ts = time.monotonic()
                            except Exception:
                                break
                        elif (now - self._last_audio_ts) < 1.0:
                            stall_restarts = 0

                    print("", flush=True)
                    if client.is_connected:
                        try:
                            await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                            await asyncio.sleep(0.25)
                            if self.auto_delete and self._session_files:
                                await self._cleanup_session_files(client)
                        except Exception:
                            pass
            except Exception as exc:
                print(f"\n[连接异常] {exc}", flush=True)

            if not self._stop_requested:
                print(f"[重连] {retry_delay:.0f} 秒后自动重连...", flush=True)
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 1.5, 10.0)

    async def _cleanup_session_files(self, client: BleakClient) -> None:
        """Delete only temp recording files created during this mic session."""
        self._file_list_buf.clear()
        self._file_list_done.clear()
        await self._send(client, P.TYPE_FILE, P.FILE_LIST_REQ)
        try:
            await asyncio.wait_for(self._file_list_done.wait(), timeout=2.5)
        except asyncio.TimeoutError:
            pass
        if not self._file_list_buf:
            return
        targets = {f.split(".")[0] for f in self._session_files if f}
        deleted = 0
        for name, _raw_entry in self._file_list_buf:
            base = name.rstrip(".").split(".")[0]
            if base and base in targets:
                payload = bytes(4) + (base + ".wav").encode("utf-8").ljust(24, b"\x00")
                await self._request(
                    client, P.TYPE_FILE, P.FILE_DELETE_ONE, P.FILE_DELETE_ONE_RESP, payload, timeout=2.0
                )
                await asyncio.sleep(0.12)
                deleted += 1
        if deleted:
            print(f"[清理] 已自动删除本次麦克风产生的 {deleted} 个机身临时文件。", flush=True)
        self._session_files.clear()

    def _render_status(self) -> None:
        if sys.stdout is None:
            return
        db = self.dsp.last_rms_db
        # Map -60..0 dB to 0..16 bar blocks
        filled = int(max(0, min(16, (db + 60.0) / 60.0 * 16.0)))
        bar = "█" * filled + "░" * (16 - filled)
        streaming = (time.monotonic() - self._last_audio_ts) < 1.0
        dot = "●" if streaming else "○"
        bat = "CHG" if self.battery == P.BATTERY_CHARGING else (f"{self.battery}%" if self.battery is not None else "?")
        line = (
            f"\r{dot} [{bar}] {db:5.1f} dB | "
            f"帧:{self._decoder.frames_decoded:6d} | 缓冲:{self.output.buffer_ms:5.0f}ms | "
            f"欠载:{self.output.underruns} | 电量:{bat}   "
        )
        sys.stdout.write(line)
        sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SoniNote 录音卡 Windows 虚拟麦克风桥接器")
    p.add_argument("--address", "-a", help="指定录音卡蓝牙 MAC 地址（默认自动扫描 CB08/QS668）")
    p.add_argument("--device", "-d", help="音频输出设备名或编号（默认自动选择 VB-Cable 的 'CABLE Input'，填 'default' 可从扬声器监听）")
    p.add_argument("--list-devices", action="store_true", help="列出本机所有音频输出设备并退出")
    p.add_argument("--gain", type=int, choices=[1, 2, 3], default=3, help="录音卡硬件增益：1=低 2=中 3=高(默认)")
    p.add_argument("--output-db", type=float, default=0.0, help="额外输出音量微调 (dB)，默认 0")
    p.add_argument("--no-denoise", action="store_true", help="关闭实时降噪")
    p.add_argument("--no-agc", action="store_true", help="关闭自动增益 (AGC)")
    p.add_argument("--no-eq", action="store_true", help="关闭人声清晰度 EQ")
    p.add_argument("--raw", action="store_true", help="关闭所有 DSP 处理（纯原始解码输出）")
    p.add_argument("--save-wav", type=Path, help="同时保存一份处理后的 48kHz WAV 录音文件")
    p.add_argument("--auto-delete", action="store_true", help="退出时自动删除本次当麦克风在机身存储产生的临时录音文件")
    return p


def main() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED for Bleak WinRT
        except Exception:
            pass
    args = build_parser().parse_args()
    if args.list_devices:
        print("可用音频输出设备：")
        print(list_output_devices())
        return

    dev_idx = find_output_device(args.device)
    if dev_idx is None and args.device is None:
        print("⚠ 未检测到 VB-Cable ('CABLE Input')，将临时回退到系统默认扬声器输出（仅用于试听测试）。")
        print("  要让微信/腾讯会议/OBS 等软件把它当作麦克风使用，请安装 VB-Cable 后重新运行。")

    dsp_cfg = DspConfig(
        enable_hpf=not args.raw,
        enable_eq=(not args.raw) and (not args.no_eq),
        enable_denoise=(not args.raw) and (not args.no_denoise),
        enable_agc=(not args.raw) and (not args.no_agc),
        output_gain_db=args.output_db,
    )
    dsp = SpeechDsp(dsp_cfg)
    output = VirtualMicOutput(device=dev_idx, sample_rate=48000, wav_path=args.save_wav)
    bridge = SoniNoteMicBridge(
        output=output, dsp=dsp, address=args.address, hw_gain=args.gain, auto_delete=args.auto_delete
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _handle_sig(_sig, _frame):
        bridge.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)

    output.start()
    try:
        loop.run_until_complete(bridge.run_forever())
    finally:
        output.close()
        loop.close()
        print("[已退出]")


if __name__ == "__main__":
    main()
