"""One BLE stream for continuous VB-Cable playback and click-to-dictate."""
import asyncio
import ctypes
import hashlib
import logging
import os
import queue
import re
import threading
import time
import wave

import numpy as np
import pyperclip
import pystray
import requests
import sounddevice as sd
from bleak import BleakClient
from PIL import Image, ImageDraw
from pynput import keyboard, mouse
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

from . import protocol as P
from .app import SoniNoteMicBridge, OpusDecoder48k
from .audio_out import VirtualMicOutput, find_virtual_cable_output
from .dsp import DspConfig, SpeechDsp
from .notes import INBOX, atomic, clean, client, correct_transcript, transcribe, worker, share_markers
from .voice_input import CONFIG_DIR, paste_text, to_wav_bytes
from .local_ai import asr, llm, type_text, wait_modifiers_released
from .overlay import DictationBar
from . import swapfix
from .live_swap import LiveSwapCorrector
from .features import SystemAudioCapture, split_stable_preview

user = ctypes.windll.user32
log = logging.getLogger("card")
IDLE_ROTATE_SECONDS = 30 * 60
STOP_EVENT_NAME = "Local\\SoniNoteStop"
MUTEX_NAME = "Local\\SoniNoteSingleClick"


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
    k.CreateMutexW.restype = ctypes.c_void_p
    k.CreateEventW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p)
    k.CreateEventW.restype = ctypes.c_void_p
    k.OpenEventW.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p)
    k.OpenEventW.restype = ctypes.c_void_p
    k.SetEvent.argtypes = (ctypes.c_void_p,)
    k.SetEvent.restype = ctypes.c_int
    k.ResetEvent.argtypes = (ctypes.c_void_p,)
    k.ResetEvent.restype = ctypes.c_int
    k.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    k.WaitForSingleObject.restype = ctypes.c_uint32
    k.CloseHandle.argtypes = (ctypes.c_void_p,)
    k.CloseHandle.restype = ctypes.c_int
    return k


def signal_stop(timeout: float = 8.0) -> bool:
    """Ask a running SoniNote instance to exit cleanly (send RT_STOP, clean temp files, disconnect)."""
    k = _kernel32()
    ev = k.OpenEventW(0x0002, False, STOP_EVENT_NAME)  # EVENT_MODIFY_STATE
    if not ev:
        return False
    k.SetEvent(ev)
    k.CloseHandle(ev)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        m = k.CreateMutexW(None, False, MUTEX_NAME)
        exists = ctypes.get_last_error() == 183  # ERROR_ALREADY_EXISTS
        if m:
            k.CloseHandle(m)
        if not exists:
            return True
        time.sleep(0.15)
    return False


_DECIM_SOS = butter(4, 7200.0 / 24000.0, btype="low", output="sos")


class Utterance:
    """Incremental 16kHz utterance buffer with streaming prefix-commit support for long dictation."""

    def __init__(self, sr: int = 48000, quiet_limit: float = 1.0, max_seconds: float = 180.0):
        self.sr = sr
        self.quiet_limit = quiet_limit
        self.max_seconds = max_seconds
        self._pcm16k_chunks: list[np.ndarray] = []
        self._total_16k = 0
        self._decim_zi = sosfilt_zi(_DECIM_SOS) * 0.0 if sr == 48000 else None
        self._decim_phase = 0
        self.lock = threading.Lock()
        self.seconds = self.quiet = self.speech = 0.0
        self.noise: float | None = None
        self.peak_speech_rms = 0.0
        self._speech_streak = 0
        self.has_started_speaking = False
        # Streaming prefix freeze state (prevents O(T^2) preview lag on long utterances)
        self.committed_samples = 0
        self.committed_text = ""
        # Latest live preview cache for zero-wait final delivery when no new speech occurred
        self.last_preview_sample = 0
        self.last_preview_speech = 0.0
        self.last_preview_text = ""

    def _to_16k_incremental(self, pcm: np.ndarray) -> np.ndarray:
        if self.sr == 16000:
            return pcm.astype(np.float32, copy=True)
        if self.sr == 48000:
            filtered, self._decim_zi = sosfilt(_DECIM_SOS, pcm.astype(np.float32, copy=False), zi=self._decim_zi)
            out = filtered[self._decim_phase :: 3].astype(np.float32, copy=True)
            self._decim_phase = (3 - ((filtered.size - self._decim_phase) % 3)) % 3
            return out
        return resample_poly(pcm, 16000, self.sr).astype(np.float32)

    def push(self, pcm):
        pcm16 = self._to_16k_incremental(pcm)
        with self.lock:
            if pcm16.size:
                self._pcm16k_chunks.append(pcm16)
                self._total_16k += pcm16.size
            length = len(pcm) / self.sr
            self.seconds += length
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            if self.noise is None:
                self.noise = min(rms, 0.015)
            else:
                # Continuously track ambient noise floor (never deadlocks if room noise > initial floor)
                if rms < self.noise:
                    self.noise = 0.85 * self.noise + 0.15 * rms
                elif rms < max(0.018, self.noise * 2.0):
                    self.noise = min(0.015, 0.975 * self.noise + 0.025 * rms)
            thresh = max(0.0055, min(0.022, self.noise * 2.2))
            if rms > thresh:
                # Ignore first 0.30s after click so the mouse-click sound never arms auto-stop
                if self.seconds > 0.30:
                    self._speech_streak += 1
                    self.speech += length
                    if self._speech_streak >= 6 or self.speech >= 0.32:
                        self.has_started_speaking = True
                    # Ignore isolated 1-frame (20ms) click/tap glitches during a pause
                    if self._speech_streak >= 2 or self.quiet < 0.25:
                        self.quiet = 0.0
                    else:
                        self.quiet += length
                else:
                    self.quiet = 0.0
            else:
                self._speech_streak = 0
                self.quiet += length
            return (
                (self.has_started_speaking and self.quiet >= self.quiet_limit)
                or self.seconds >= self.max_seconds
                or (not self.has_started_speaking and self.seconds > 10.0)
            )

    def snapshot_pcm16k(self, from_sample: int = 0) -> tuple[np.ndarray | None, int]:
        with self.lock:
            if not self._pcm16k_chunks or self._total_16k <= from_sample:
                return None, self._total_16k
            full = np.concatenate(self._pcm16k_chunks)
            # Compact chunk list periodically so memory & concat stay O(1)
            if len(self._pcm16k_chunks) > 32:
                self._pcm16k_chunks = [full]
            total = full.size
            return (full[from_sample:].copy() if from_sample > 0 else full.copy()), total

    def uncommitted_snapshot(self) -> tuple[np.ndarray | None, int, float, str]:
        with self.lock:
            start = self.committed_samples
            quiet = self.quiet
            prefix = self.committed_text
            if not self._pcm16k_chunks or self._total_16k <= start:
                return None, self._total_16k, quiet, prefix
            full = np.concatenate(self._pcm16k_chunks)
            if len(self._pcm16k_chunks) > 32:
                self._pcm16k_chunks = [full]
            return full[start:].copy(), full.size, quiet, prefix

    def commit_prefix(self, new_sample_end: int, text_piece: str) -> None:
        piece = (text_piece or "").strip()
        if not piece:
            return
        with self.lock:
            if new_sample_end <= self.committed_samples:
                return
            self.committed_samples = new_sample_end
            self.committed_text = (self.committed_text + piece) if self.committed_text else piece

    def record_preview(self, end_sample: int, speech_sec: float, full_text: str) -> None:
        text = (full_text or "").strip()
        if not text:
            return
        with self.lock:
            if end_sample >= self.last_preview_sample:
                self.last_preview_sample = end_sample
                self.last_preview_speech = speech_sec
                self.last_preview_text = text

    def reusable_preview(self) -> str | None:
        """Return cached preview text if no new speech occurred after it."""
        with self.lock:
            if not self.last_preview_text or self.last_preview_sample <= 0:
                return None
            if (self.speech - self.last_preview_speech) < 0.04:
                return self.last_preview_text
            if not self._pcm16k_chunks:
                return None
            full = np.concatenate(self._pcm16k_chunks)
            if len(self._pcm16k_chunks) > 32:
                self._pcm16k_chunks = [full]
            trailing = full[self.last_preview_sample :]
            cached = self.last_preview_text
        if trailing.size < 1600 or float(np.sqrt(np.mean(trailing ** 2))) < 0.0025:
            return cached
        return None


def normalize_for_asr(pcm16k: np.ndarray) -> np.ndarray:
    """Boost quiet/whispered speech cleanly before sending to ASR without clipping."""
    x = np.asarray(pcm16k, dtype=np.float32)
    if x.size < 320:
        return x
    x = x - float(np.mean(x))
    # Estimate speech loudness using top 25% of 20ms frame RMS values (ignores silence)
    n_frames = x.size // 320
    if n_frames >= 2:
        frames = x[: n_frames * 320].reshape(n_frames, 320)
        frms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        active_rms = float(np.percentile(frms, 80))
    else:
        active_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if active_rms < 0.0012:
        return x
    # Target -16 dBFS (~0.158 RMS), allow up to +26 dB boost for very quiet speech
    gain = min(20.0, 0.158 / active_rms)
    if gain > 1.05:
        x = x * gain
    peak = float(np.max(np.abs(x)))
    if peak > 0.90:
        x = 0.90 * np.tanh(x / 0.90)
    return x.astype(np.float32)


def run_live_preview(utterance: Utterance, stop_evt: threading.Event, bar: DictationBar, is_system: bool):
    """Low-latency streaming preview (~120ms on nn) with automatic prefix freeze on long utterances."""
    color = "#4338CA" if is_system else "#B45309"
    prefix_icon = "🔊 " if is_system else "🎙 "
    prev_text = ""
    local_committed = ""
    last_end_sample = 0
    last_preview_speech = 0.0
    while not stop_evt.wait(0.45):
        if time.monotonic() < NN_DOWN_UNTIL:
            continue
        cur_speech = utterance.speech
        if cur_speech < 0.25:
            continue
        # Never re-query during silence once the latest speech has already been previewed
        if cur_speech <= last_preview_speech + 0.02:
            continue
        pcm16k, end_sample, quiet_sec, frozen_prefix = utterance.uncommitted_snapshot()
        new_samples = end_sample - last_end_sample
        ready_after_pause = quiet_sec >= 0.20
        if pcm16k is None or pcm16k.size < 4800 or (new_samples < 6400 and not ready_after_pause):
            continue
        last_end_sample = end_sample
        try:
            curr = transcribe(to_wav_bytes(normalize_for_asr(pcm16k), 16000), preview=True)
        except Exception:
            continue
        if stop_evt.is_set() or not curr:
            continue
        last_preview_speech = cur_speech
        utterance.record_preview(end_sample, cur_speech, frozen_prefix + curr)
        # Freeze long uncommitted window at natural quiet pause (>=14s + 0.45s quiet) so preview never slows down
        uncommitted_sec = pcm16k.size / 16000.0
        if uncommitted_sec >= 14.0 and quiet_sec >= 0.45:
            utterance.commit_prefix(end_sample, curr)
            frozen_prefix = utterance.committed_text
            prev_text = ""
            local_committed = ""
            shown_c = (prefix_icon + frozen_prefix)[-70:]
            bar.show_live(shown_c, "", color)
            continue

        local_committed, tail = split_stable_preview(prev_text, curr, local_committed)
        prev_text = curr
        full_committed = frozen_prefix + local_committed
        shown_c = (prefix_icon + full_committed)[-70:] if full_committed else prefix_icon
        shown_t = tail[-45:]
        bar.show_live(shown_c, shown_t, color)


NN_DOWN_UNTIL = 0.0


def recognize(audio, pcm16k):
    """nn ASR first; local SenseVoice-Small when nn is unreachable."""
    global NN_DOWN_UNTIL
    if time.monotonic() >= NN_DOWN_UNTIL:
        try:
            return transcribe(audio, preview=False), True
        except (requests.ConnectionError, requests.Timeout) as error:
            log.warning("nn ASR unreachable, using local ASR: %s", error)
            NN_DOWN_UNTIL = time.monotonic() + 60
    if asr.available:
        return asr.transcribe(pcm16k), False
    raise RuntimeError("nn unreachable and local ASR missing")


def deliver(utterance, target, ui):
    status, bar = ui.status, ui.bar
    if utterance.speech < 0.16:
        status("没听清", "#52525B")
        bar.show("没听清", "#52525B", 1200)
        return
    tail_pcm, _end_sample, _quiet, frozen_prefix = utterance.uncommitted_snapshot()
    full_pcm, _ = utterance.snapshot_pcm16k(0)
    if full_pcm is None:
        return
    status("转写中…", "#B45309")
    bar.show("转写中…", "#B45309")
    try:
        # Fast path: reuse latest live preview if no speech occurred after it (0 ms extra inference wait!)
        cached_preview = utterance.reusable_preview()
        tail_has_speech = (
            tail_pcm is not None
            and tail_pcm.size >= 3200
            and float(np.sqrt(np.mean(tail_pcm ** 2))) >= 0.0025
        )
        if cached_preview:
            raw, via_nn = cached_preview, True
        elif frozen_prefix and not tail_has_speech:
            raw, via_nn = frozen_prefix, True
        elif frozen_prefix and tail_pcm is not None:
            norm_tail = normalize_for_asr(tail_pcm)
            tail_raw, via_nn = recognize(to_wav_bytes(norm_tail, 16000), norm_tail)
            raw = frozen_prefix + tail_raw
        else:
            norm_full = normalize_for_asr(full_pcm)
            raw, via_nn = recognize(to_wav_bytes(norm_full, 16000), norm_full)
        text = clean(raw)
        log.info("dictation via %s: %r -> %r", "nn" if via_nn else "local", raw, text)
        source = "" if via_nn else "（本机识别）"
        if not text:
            status("没听清", "#52525B")
            bar.show("没听清", "#52525B", 1200)
        elif target and target == user.GetForegroundWindow():
            ui.last_dictated_text = text
            if not type_text(text):
                paste_text(text)
            status("已输入\n中键/Ctrl+Alt+Space 听写", "#166534")
            bar.show("✓ " + text[:80] + source, "#166534", 1800)
        else:
            ui.last_dictated_text = text
            pyperclip.copy(text)
            status("已复制 · 窗口已切换\n中键/Ctrl+Alt+Space 听写", "#B45309")
            bar.show("窗口已切换，已复制：" + text[:60], "#B45309", 2500)
    except Exception:
        log.exception("dictation failed")
        atomic(INBOX / "last-dictation.retry", to_wav_bytes(full_pcm, 16000))
        status("转写失败 · 已暂存", "#B91C1C")
        bar.show("转写失败 · 已暂存", "#B91C1C", 2500)


class Card(SoniNoteMicBridge):
    def __init__(self, ui, output):
        super().__init__(output, SpeechDsp(DspConfig(enable_denoise=False)), auto_delete=True)
        self.ui = ui
        self.trigger = asyncio.Event()
        self.skip_sync = asyncio.Event()
        self.transfer = None
        self.active = None
        self.finishing = False
        self.target = None
        self.last_press = 0
        self.key_parser = P.FrameParser()
        self.busy = False
        self.live = False
        self.ready = False
        self.card_recording = False

    def press(self):
        if self.busy or self.trigger.is_set() or self.active or time.monotonic() - self.last_press < 1:
            return
        self.last_press = time.monotonic()
        self.target = self.ui.target()
        self.trigger.set()

    def key_data(self, sender, data):
        try:
            for frame in self.key_parser.feed(bytes(data)):
                self._handle_frame(frame)
        except P.CrcError:
            log.warning("key CRC")

    def _handle_frame(self, frame):
        if frame.is_ack:
            return
        if frame.type == P.TYPE_KEY and frame.cmd == 1 and self.live:
            self.card_recording = True
            self._need_restart_rt = False
            self.ready = False
            self.ui.status("🔴 离线录音中（会保留，不是听写）\n再按右键保存", "#DC2626")
            self.ui.bar.show("🔴 离线录音中（会保留文件，不是听写）· 再按录音卡右键保存", "#DC2626")
        if frame.type == P.TYPE_KEY and frame.cmd == 3 and self.live:
            self.card_recording = False
            self._need_restart_rt = True
            self.ui.mic_on.clear()
            self.ui.status("离线录音已保存 · 麦克风暂停\n托盘菜单可重新开启", "#52525B")
            self.ui.bar.show("✓ 离线录音已保存（已保留在卡上）· 麦克风已暂停", "#166534", 3000)
        if frame.type == P.TYPE_FILE and frame.cmd in (3, 4, 5):
            if self.transfer is not None:
                self.transfer.put_nowait(frame)
            return
        super()._handle_frame(frame)
        if frame.type == P.TYPE_REALTIME and frame.cmd == P.RT_START:
            asyncio.create_task(asyncio.to_thread(share_markers))

    def _push_pcm(self, pcm):
        super()._push_pcm(pcm)
        if self.active and not self.finishing:
            self.finishing = self.active.push(pcm)

    async def capture(self):
        self.trigger.clear()
        self.active = Utterance(sr=48000, quiet_limit=0.90)
        self.finishing = False
        self.ui.cancel_dictation.clear()
        self.ui.stop_dictation_now.clear()
        self.ui.status("听写中（不保留录音）", "#B45309")
        self.ui.bar.show("🟡 听写中（不保留录音）… 停顿上屏 · 再按立刻结束 · Esc 取消", "#B45309")
        preview_stop = threading.Event()
        threading.Thread(
            target=run_live_preview, args=(self.active, preview_stop, self.ui.bar, False), daemon=True
        ).start()
        cancelled = False
        try:
            while not self.finishing and not self.ui.stop.is_set():
                if self.ui.cancel_dictation.is_set():
                    cancelled = True
                    break
                if self.ui.stop_dictation_now.is_set():
                    break
                await asyncio.sleep(0.05)
                if self._disconnected.is_set() or time.monotonic() - self._last_audio_ts > 4:
                    break
        finally:
            preview_stop.set()
            utterance, self.active = self.active, None
        if self.ui.stop.is_set():
            return
        if cancelled:
            self.ui.status("已取消", "#52525B")
            self.ui.bar.show("已取消听写", "#52525B", 1000)
            return
        self.busy = True
        try:
            await asyncio.to_thread(deliver, utterance, self.target, self.ui)
        finally:
            self.busy = False

    async def stream(self, client):
        self.live = True
        failures = 0
        need_final_stop = False
        try:
            while client.is_connected and not self.ui.stop.is_set():
                if not self.ui.mic_on.is_set():
                    break
                self.ui.status("正在启动推流…", "#52525B")
                self.ready = False
                self._decoder = OpusDecoder48k()
                self._need_restart_rt = False
                segment_started = time.monotonic()
                self._last_audio_ts = segment_started
                planned_rotate = False
                need_final_stop = True
                await self._send(client, P.TYPE_REALTIME, P.RT_START)
                while client.is_connected and not self.ui.stop.is_set():
                    if not self.ui.mic_on.is_set():
                        break
                    if self.card_recording:
                        self.ready = False
                        await asyncio.sleep(0.08)
                        continue
                    if self.ui.sync_requested.is_set():
                        break
                    if self._need_restart_rt or time.monotonic() - self._last_audio_ts > 5:
                        break
                    if (
                        (time.monotonic() - segment_started) >= IDLE_ROTATE_SECONDS
                        and not self.active
                        and not self.busy
                        and not self.trigger.is_set()
                    ):
                        planned_rotate = True
                        log.info("30-minute idle rotation: stopping stream to clean temp files")
                        self.ui.status("例行清理临时文件并续流…", "#52525B")
                        break
                    if self._decoder.frames_decoded:
                        if not self.ready:
                            self.ui.status("麦克风待命（卡上计时仅为推流，不保留）", "#166534")
                            self.ui.bar.show("🟢 麦克风待命（卡上计时仅为推流，不保留录音）· 中键/Ctrl+Alt+Space 听写", "#166534", 2600)
                            self.ready = True
                            failures = 0
                            log.info("VB-Cable streaming: %s", self.output.device_name)
                        if self.trigger.is_set():
                            await self.capture()
                            await asyncio.sleep(1)
                            self.ui.status("麦克风待命（卡上计时仅为推流，不保留）", "#166534")
                    await asyncio.sleep(0.04)
                if not client.is_connected or self.ui.stop.is_set():
                    break
                is_sync = self.ui.sync_requested.is_set()
                is_pause = not self.ui.mic_on.is_set()
                if not planned_rotate and not is_sync and not is_pause:
                    failures += 1
                    if failures > 3:
                        raise IOError("BLE stream stalled")
                self.ready = False
                await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                need_final_stop = False
                await asyncio.sleep(0.25)
                if self.auto_delete and self._session_files:
                    try:
                        await self._cleanup_session_files(client)
                    except Exception:
                        log.exception("cleanup failed")
                if is_pause:
                    break
                if is_sync:
                    self.ui.sync_requested.clear()
                    try:
                        await self.sync(client)
                        self.ui.status("同步完成 · 麦克风待命", "#166534")
                    except Exception:
                        log.exception("sync failed")
                        self.ui.status("同步失败", "#B91C1C")
                await asyncio.sleep(0.2)
        finally:
            self.ready = False
            self.live = False
            if need_final_stop and client.is_connected:
                log.info("stopping stream cleanly and cleaning session files")
                try:
                    await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                    await asyncio.sleep(0.25)
                except Exception:
                    log.exception("RT_STOP failed on exit")
                if self.auto_delete and self._session_files:
                    try:
                        await self._cleanup_session_files(client)
                    except Exception:
                        log.exception("cleanup failed on exit")

    async def import_file(self, client, name, path):
        self.ui.status("同步中\n请稍候", "#52525B")
        self.transfer = asyncio.Queue()
        temp = path.with_suffix(".part")
        errors = self._parser_main.crc_errors
        complete = False
        try:
            base = re.sub(r"\.(wav|opus|mp3)$", "", name.rstrip("."), flags=re.I)
            for filename in dict.fromkeys((base + ".wav", name)):
                params = bytes(4) + filename.encode().ljust(24, b"\0")
                await self._send(client, P.TYPE_FILE, 2, params)
                with temp.open("wb") as out:
                    while True:
                        if self.trigger.is_set() or self.skip_sync.is_set() or self.ui.stop.is_set():
                            return
                        frame = await asyncio.wait_for(self.transfer.get(), 6)
                        if frame.cmd == 4:
                            out.write(frame.body)
                        elif frame.cmd == 5:
                            if frame.body[:1] == b"\x01":
                                break
                            if frame.body[:1] != b"\0" or errors != self._parser_main.crc_errors:
                                raise IOError("incomplete download")
                            complete = True
                            break
                if complete:
                    with wave.open(str(temp), "rb") as recording:
                        count = recording.getnframes()
                        if count < 1:
                            raise ValueError("empty WAV")
                        recording.setpos(count - 1)
                        if not recording.readframes(1):
                            raise ValueError("short WAV")
                    temp.replace(path)
                    return
        finally:
            self.transfer = None
            temp.unlink(missing_ok=True)
            if not complete and client.is_connected:
                await self._send(client, P.TYPE_FILE, 7)

    async def sync(self, client):
        self.ui.status("正在同步离线录音", "#B45309")
        if not await asyncio.to_thread(share_markers):
            return
        self._file_list_buf.clear()
        self._file_list_done.clear()
        await self._send(client, P.TYPE_FILE, P.FILE_LIST_REQ)
        for _ in range(80):
            if self.trigger.is_set() or self.skip_sync.is_set():
                return
            if self._file_list_done.is_set():
                break
            await asyncio.sleep(0.05)
        now_ts = time.time()
        cutoff = time.strftime("%Y%m%d-%H%M%S", time.localtime(now_ts - 7 * 86400))
        drift_cutoff = time.strftime("%Y%m%d-%H%M%S", time.localtime(now_ts - 45 * 86400))
        pending = []
        for entry in self._file_list_buf:
            name, raw = entry
            match = re.search(r"\d{8}-\d{6}", name)
            if not match:
                continue
            stamp = match[0]
            if (INBOX / (stamp + ".live")).exists():
                continue
            # Include recent recordings (<=7d) AND drifted-clock recordings (>45d old, e.g. RTC reset).
            is_recent = stamp >= cutoff
            is_drifted = stamp < drift_cutoff
            if not (is_recent or is_drifted):
                continue
            key = hashlib.sha256(raw).hexdigest()[:10]
            path = INBOX / f"{stamp}-{key}.wav"
            if path.exists() or path.with_suffix(".done").exists():
                continue
            pending.append((is_recent, stamp, name, path))
        pending.sort(key=lambda item: (item[0], item[1]), reverse=True)
        drifted_count = sum(1 for item in pending if not item[0])
        if drifted_count:
            log.info("sync: %d pending (%d with drifted card clock)", len(pending), drifted_count)
        for _is_recent, _stamp, name, path in pending[:10]:
            if self.trigger.is_set() or self.skip_sync.is_set() or self.ui.stop.is_set():
                return
            await self.import_file(client, name, path)

    async def connect(self):
        while not self.ui.stop.is_set():
            if not self.ui.mic_on.is_set():
                self.ui.status("麦克风已暂停", "#52525B")
                await asyncio.sleep(0.4)
                continue
            self.ui.status("扫描录音卡中…", "#52525B")
            try:
                device = await self.find_device(5)
                if not device or self.ui.stop.is_set():
                    continue
                self.ui.status("正在连接录音卡…", "#52525B")
                log.info("connecting to %s (%s)", device.name or "SoniNote", device.address)
                async with BleakClient(device, disconnected_callback=self._on_disconnect) as client:
                    self._disconnected.clear()
                    self.trigger.clear()
                    self.skip_sync.clear()
                    self._parser_main.reset()
                    self.key_parser.reset()
                    await client.start_notify(P.CHAR_NOTIFY_MAIN, self._on_notify_main)
                    try:
                        await client.start_notify(P.CHAR_NOTIFY_KEY, self.key_data)
                    except Exception:
                        log.exception("AE23 unavailable")
                    # Ensure recorder hardware gain is set to max (3) for quiet speech pickup
                    try:
                        await self._request(client, P.TYPE_KEY, P.KEY_SET_GAIN, P.KEY_SET_GAIN_RESP, bytes([3]))
                    except Exception:
                        pass
                    state = await self._request(client, P.TYPE_KEY, P.KEY_GET_STATE, P.KEY_STATE_RESP)
                    while state and state.body[:1] in (b"\x01", b"\x03") and not self.ui.stop.is_set() and not self.trigger.is_set():
                        self.ui.status("录音卡正在离线录音\n等待结束后再连接", "#991B1B")
                        await asyncio.sleep(2)
                        state = await self._request(client, P.TYPE_KEY, P.KEY_GET_STATE, P.KEY_STATE_RESP)
                    self.ui.card = self
                    await self.stream(client)
            except Exception:
                log.exception("BLE reconnect")
                await asyncio.sleep(3)
            finally:
                self.ui.card = None


class TrayPanel:
    def __init__(self):
        self.stop = threading.Event()
        self.mic_on = threading.Event()
        # Default to wired/system headset mic: do not scan BLE or open VB-Cable unless switched to card mode
        self.sync_requested = threading.Event()
        since = INBOX.parent / "sync-since.txt"
        if not since.exists():
            since.write_text(time.strftime("%Y%m%d-%H%M%S"), encoding="ascii")
        self.since = since.read_text().strip()
        self.messages = queue.SimpleQueue()
        self.card = None
        self.previous = user.GetForegroundWindow()
        self.status_text = "耳机麦克风待命 · 中键听写"
        self.status_color = "#166534"
        self.middle_down = False
        self.middle_down_ts = 0.0
        self._started_on_middle_down = False
        self.loop = None
        self.audio_source = "local_mic"  # "local_mic" (wired/default mic), "system" (loopback), or "card" (BLE)
        self.sys_busy = False
        self.last_dictated_text = ""
        self.cancel_dictation = threading.Event()
        self.stop_dictation_now = threading.Event()
        self.listener = mouse.Listener(win32_event_filter=self.mouse_event)
        self.listener.start()
        self.bar = DictationBar()
        self.live_swap = LiveSwapCorrector(on_fix=None)
        self.hotkeys = keyboard.GlobalHotKeys({
            "<ctrl>+<alt>+<space>": lambda: threading.Thread(target=self._toggle_dictation, daemon=True).start(),
            "<ctrl>+<alt>+m": lambda: threading.Thread(target=self._toggle_mic, daemon=True).start(),
            "<ctrl>+<alt>+s": lambda: threading.Thread(target=self._toggle_source, daemon=True).start(),
            "<ctrl>+<alt>+k": lambda: threading.Thread(target=self._swapfix_selection, daemon=True).start(),
            "<esc>": self._on_esc,
        })
        self.hotkeys.start()
        self.icon = pystray.Icon(
            "soninote",
            self._image("#166534"),
            "SoniNote · 耳机麦克风待命",
            menu=pystray.Menu(
                pystray.MenuItem(lambda _: "状态：" + self.status_text, None, enabled=False),
                pystray.MenuItem("开始/结束听写（中键 / Ctrl+Alt+Space）", self._toggle_dictation, default=True),
                pystray.MenuItem(
                    lambda _: {
                        "local_mic": "音频源：本机/耳机麦克风（Ctrl+Alt+S 切换）",
                        "system": "音频源：电脑系统声音（Ctrl+Alt+S 切换）",
                        "card": "音频源：SoniNote 蓝牙录音卡（Ctrl+Alt+S 切换）",
                    }.get(self.audio_source, "音频源切换"),
                    self._toggle_source,
                ),
                pystray.MenuItem(
                    lambda _: "暂停蓝牙录音卡（Ctrl+Alt+M）" if self.mic_on.is_set() else "启用蓝牙录音卡（Ctrl+Alt+M）",
                    self._toggle_mic,
                ),
                pystray.MenuItem("同步离线录音", self._sync_now),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem(
                    lambda _: "实时打字换位纠错：已开（点击关闭）"
                    if self.live_swap.enabled
                    else "实时打字换位纠错：已关（点击开启）",
                    self._toggle_live_swap,
                ),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("打开配置文件夹", self._open_config),
                pystray.MenuItem("打开日志", self._open_log),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("退出", self._quit),
            ),
        )
        threading.Thread(target=self._poll, daemon=True).start()

    @staticmethod
    def _image(color: str = "#52525B"):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.ellipse((4, 4, 60, 60), fill=color)
        draw.rounded_rectangle((24, 12, 40, 40), radius=8, fill="white")
        draw.arc((16, 28, 48, 56), 0, 180, fill="white", width=6)
        draw.line((32, 52, 32, 58), fill="white", width=6)
        return image

    def run(self):
        self.icon.run()

    def _on_esc(self):
        if (self.card and self.card.active) or self.sys_busy:
            self.cancel_dictation.set()

    def _toggle_source(self, icon=None, item=None):
        order = ("local_mic", "system", "card")
        nxt = order[(order.index(self.audio_source) + 1) % len(order)] if self.audio_source in order else "local_mic"
        self.audio_source = nxt
        if nxt == "local_mic":
            self.mic_on.clear()
            self.status("耳机麦克风待命 · 中键听写", "#166534")
            self.bar.show("🎧 已切到本机/耳机麦克风（中键 / Ctrl+Alt+Space 听写）", "#166534", 2000)
        elif nxt == "system":
            self.mic_on.clear()
            self.status("音频源：电脑系统声音", "#4338CA")
            self.bar.show("🔊 已切到电脑系统声音（中键 / Ctrl+Alt+Space 开始转写）", "#4338CA", 2200)
        else:
            self.mic_on.set()
            self.status("音频源：SoniNote 蓝牙录音卡", "#B45309")
            self.bar.show("🎙 已切到 SoniNote 蓝牙录音卡，正在连接…", "#B45309", 2000)

    def _toggle_dictation(self, icon=None, item=None):
        if (self.card and self.card.active) or self.sys_busy:
            self.stop_dictation_now.set()
            return
        if self.audio_source == "local_mic":
            threading.Thread(target=self._capture_local_mic, args=(self.target(),), daemon=True).start()
            return
        if self.audio_source == "system":
            threading.Thread(target=self._capture_system_audio, args=(self.target(),), daemon=True).start()
            return
        self._start()

    @staticmethod
    def _pick_local_mic() -> tuple[int | None, str, int]:
        """Pick Windows default physical mic (prefer WASAPI 48kHz, avoid virtual cables)."""
        devices = sd.query_devices()
        apis = sd.query_hostapis()
        default_in = sd.default.device[0]
        def_name = devices[default_in]["name"] if (default_in is not None and default_in >= 0) else ""
        # Prefer WASAPI matching the current Windows default mic name
        if def_name and "cable" not in def_name.lower() and "todesk" not in def_name.lower():
            for i, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["name"] == def_name and "wasapi" in apis[d["hostapi"]]["name"].lower():
                    return i, d["name"], int(d["default_samplerate"])
            return default_in, def_name, int(devices[default_in]["default_samplerate"])
        # Fallback: first real WASAPI microphone
        for i, d in enumerate(devices):
            low = d["name"].lower()
            if d["max_input_channels"] > 0 and "wasapi" in apis[d["hostapi"]]["name"].lower():
                if "cable" not in low and "todesk" not in low:
                    return i, d["name"], int(d["default_samplerate"])
        return None, def_name or "默认麦克风", 48000

    def _capture_local_mic(self, target):
        if self.sys_busy:
            return
        self.sys_busy = True
        self.cancel_dictation.clear()
        self.stop_dictation_now.clear()
        dev_idx, dev_name, sr = self._pick_local_mic()
        sr = sr if sr in (16000, 44100, 48000) else 48000
        utt = Utterance(sr=sr, quiet_limit=0.90)
        done = threading.Event()

        def on_audio(indata, _frames, _time_info, _status):
            mono = indata[:, 0].copy() if indata.ndim > 1 else indata.reshape(-1).copy()
            # While holding middle mouse (push-to-talk), never auto-stop on silence
            if utt.push(mono) and not self.middle_down:
                done.set()

        preview_stop = threading.Event()
        stream = None
        try:
            blocksize = int(sr * 0.02)  # 20 ms frames matching VAD assumptions
            stream = sd.InputStream(
                device=dev_idx, samplerate=sr, channels=1, dtype="float32", blocksize=blocksize, callback=on_audio
            )
            stream.start()
            log.info("local mic dictation started: %s (%d Hz)", dev_name, sr)
            self.status(f"听写中 ({dev_name[:16]})", "#B45309")
            self.bar.show("🎧 听写中… 长按松手即上屏 · 短按停顿上屏 · Esc 取消", "#B45309")
            threading.Thread(
                target=run_live_preview, args=(utt, preview_stop, self.bar, False), daemon=True
            ).start()
            while not done.is_set() and not self.stop.is_set():
                if self.cancel_dictation.is_set() or self.stop_dictation_now.is_set():
                    break
                time.sleep(0.04)
        except Exception as exc:
            log.exception("local mic capture failed")
            self.bar.show(f"麦克风启动失败：{exc}", "#B91C1C", 2500)
            self.status("耳机麦克风待命 · 中键听写", "#166534")
            return
        finally:
            preview_stop.set()
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            self.sys_busy = False

        if self.stop.is_set():
            return
        if self.cancel_dictation.is_set():
            self.status("耳机麦克风待命 · 中键听写", "#166534")
            self.bar.show("已取消听写", "#52525B", 1000)
            return
        deliver(utt, target, self)
        self.status("耳机麦克风待命 · 中键听写", "#166534")

    def _capture_system_audio(self, target):
        if self.sys_busy:
            return
        self.sys_busy = True
        self.cancel_dictation.clear()
        self.stop_dictation_now.clear()
        utt = Utterance(sr=16000, quiet_limit=2.0)
        done = threading.Event()

        def on_pcm(pcm):
            if utt.push(pcm):
                done.set()

        cap = SystemAudioCapture(on_pcm)
        preview_stop = threading.Event()
        try:
            dev = cap.start()
            self.status(f"转写电脑声音 ({dev})", "#4338CA")
            self.bar.show("🔊 正在听电脑声音… 再按结束 · Esc 取消", "#4338CA")
            threading.Thread(
                target=run_live_preview, args=(utt, preview_stop, self.bar, True), daemon=True
            ).start()
            while not done.is_set() and not self.stop.is_set():
                if self.cancel_dictation.is_set() or self.stop_dictation_now.is_set():
                    break
                time.sleep(0.05)
        except Exception as exc:
            log.exception("system audio capture failed")
            self.bar.show(f"系统音频捕获失败：{exc}", "#B91C1C", 2500)
            return
        finally:
            preview_stop.set()
            cap.stop()
            self.sys_busy = False

        if self.stop.is_set():
            return
        if self.cancel_dictation.is_set():
            self.bar.show("已取消系统声音转写", "#52525B", 1000)
            return
        deliver(utt, target, self)

    def _toggle_live_swap(self, icon=None, item=None):
        self.live_swap.enabled = not self.live_swap.enabled
        if self.live_swap.enabled:
            self.bar.show("实时打字换位纠错已开启（lain → lian）", "#166534", 1500)
        else:
            self.bar.show("实时打字换位纠错已关闭", "#52525B", 1500)

    def _start(self, icon=None, item=None):
        card = self.card
        if not self.mic_on.is_set():
            self._toggle_mic()
            return
        if card and card.live and card.ready and self.loop is not None:
            self.loop.call_soon_threadsafe(card.press)
        elif self.loop is None:
            self.status("正在启动", "#B45309")
        else:
            self.status("录音卡未就绪", "#991B1B")

    def _toggle_mic(self, icon=None, item=None):
        if self.mic_on.is_set():
            self.mic_on.clear()
            self.status("麦克风已暂停", "#52525B")
            self.bar.show("麦克风已暂停 · 中键或 Ctrl+Alt+M 开启", "#52525B", 1800)
        else:
            self.mic_on.set()
            self.status("正在开启麦克风", "#B45309")
            self.bar.show("🎙 正在开启麦克风… 连好后再按一次开始听写", "#B45309", 2000)

    def _sync_now(self, icon=None, item=None):
        if not self.mic_on.is_set():
            self.mic_on.set()
        self.sync_requested.set()
        self.status("准备同步离线录音", "#B45309")

    def _open_config(self, icon=None, item=None):
        os.startfile(CONFIG_DIR)

    def _copy_selection(self):
        """Return selected text (or None) and the previous clipboard content."""
        wait_modifiers_released()
        try:
            old = pyperclip.paste()
        except Exception:
            old = None
        marker = f"soninote-sel-{time.monotonic_ns()}"
        pyperclip.copy(marker)
        kb = keyboard.Controller()
        with kb.pressed(keyboard.Key.ctrl):
            kb.press("c")
            kb.release("c")
        selected = marker
        for _ in range(10):
            time.sleep(0.05)
            selected = pyperclip.paste()
            if selected != marker:
                break
        return (None if selected == marker else selected), old

    def _swapfix_selection(self):
        """Ctrl+Alt+K: fix swapped letters in the selection, or in the word before the cursor."""
        try:
            selected, old = self._copy_selection()
            kb = keyboard.Controller()
            auto_selected = False
            if not selected:
                with kb.pressed(keyboard.Key.ctrl, keyboard.Key.shift):
                    kb.press(keyboard.Key.left)
                    kb.release(keyboard.Key.left)
                time.sleep(0.05)
                selected, _ = self._copy_selection()
                auto_selected = True
            if old is not None:
                pyperclip.copy(old)
            if not selected:
                self.bar.show("没有可纠正的文字", "#52525B", 1200)
                return
            fixed, changes = swapfix.fix_text(selected)
            if changes:
                type_text(fixed)
            else:
                if auto_selected:
                    kb.press(keyboard.Key.right)
                    kb.release(keyboard.Key.right)
                self.bar.show("没发现字母换位", "#52525B", 1200)
        except Exception:
            log.exception("swapfix")

    def _open_log(self, icon=None, item=None):
        os.startfile(INBOX.parent)

    def _quit(self, icon=None, item=None):
        self.stop.set()
        self.live_swap.stop()
        llm.stop()

    def _poll(self):
        while not self.stop.is_set():
            try:
                text, color = self.messages.get(timeout=0.2)
            except queue.Empty:
                continue
            self.status_text = text.splitlines()[0] if text else ""
            color_changed = bool(color and color != self.status_color)
            if color:
                self.status_color = color
            try:
                self.icon.title = "SoniNote · " + self.status_text
                if color_changed:
                    self.icon.icon = self._image(self.status_color)
                self.icon.update_menu()
            except Exception:
                pass
        try:
            self.icon.stop()
        except Exception:
            pass

    def mouse_event(self, message, data):
        # Keep scrolling, navigation buttons and modified clicks native.
        if message == 0x0208 and self.middle_down:
            held = time.monotonic() - self.middle_down_ts
            started = self._started_on_middle_down
            self.middle_down = False
            self._started_on_middle_down = False
            if started and held >= 0.40 and ((self.card and self.card.active) or self.sys_busy):
                self.stop_dictation_now.set()
            self.listener.suppress_event()
            return
        if message != 0x0207 or self.stop.is_set():
            return False
        if any(user.GetAsyncKeyState(key) & 0x8000 for key in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return False
        if self.audio_source in ("local_mic", "system"):
            self.middle_down = True
            self.middle_down_ts = time.monotonic()
            self._started_on_middle_down = not self.sys_busy
            threading.Thread(target=self._toggle_dictation, daemon=True).start()
            self.listener.suppress_event()
            return
        if not self.mic_on.is_set():
            self.middle_down = True
            self._toggle_mic()
            self.listener.suppress_event()
            return
        card = self.card
        if card is None or not card.ready or self.loop is None:
            return False
        self.middle_down = True
        if card.active:
            self.stop_dictation_now.set()
        else:
            self.loop.call_soon_threadsafe(card.press)
        self.listener.suppress_event()

    def target(self):
        return user.GetForegroundWindow()

    def status(self, text, color=None):
        self.messages.put((text, color))

    def bluetooth(self):
        ctypes.windll.ole32.CoInitializeEx(None, 0)
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        while not self.stop.is_set():
            if not self.mic_on.is_set():
                self.stop.wait(0.5)
                continue
            output = None
            try:
                device = find_virtual_cable_output()
                if device is None:
                    raise RuntimeError("VB-Cable missing")
                output = VirtualMicOutput(device)
                output.start()
                self.loop.run_until_complete(Card(self, output).connect())
            except Exception:
                log.exception("VB-Cable error")
                self.status("请检查 VB-Cable", "#B91C1C")
                self.stop.wait(5)
            finally:
                if output:
                    output.close()
        self.loop.close()


if __name__ == "__main__":
    import sys

    if "--stop" in sys.argv[1:]:
        raise SystemExit(0 if signal_stop() else 1)

    kernel = _kernel32()
    mutex = kernel.CreateMutexW(None, False, MUTEX_NAME)
    if not mutex or ctypes.get_last_error() == 183:
        raise SystemExit
    stop_event = kernel.CreateEventW(None, True, False, STOP_EVENT_NAME)
    if stop_event:
        kernel.ResetEvent(stop_event)
    INBOX.mkdir(parents=True, exist_ok=True)
    log_handler = logging.FileHandler(INBOX.parent / "card.log", encoding="utf-8")
    logging.basicConfig(
        handlers=[log_handler],
        level=logging.INFO,
        format="%(asctime)s %(levelname)s:%(name)s:%(message)s",
    )
    panel = TrayPanel()

    def _watch_stop_event():
        while not panel.stop.is_set():
            if stop_event and kernel.WaitForSingleObject(stop_event, 300) == 0:
                log.info("received graceful stop event")
                panel.stop.set()
                llm.stop()
                return

    threading.Thread(target=_watch_stop_event, daemon=True, name="stop-watcher").start()
    worker_thread = threading.Thread(target=worker, args=(panel.stop, panel.status), daemon=True)
    worker_thread.start()
    bt_thread = threading.Thread(target=panel.bluetooth, daemon=True, name="bluetooth")
    bt_thread.start()
    panel.run()
    panel.stop.set()
    panel.live_swap.stop()
    llm.stop()
    bt_thread.join(timeout=6.0)
    if stop_event:
        kernel.CloseHandle(stop_event)
    kernel.CloseHandle(mutex)


