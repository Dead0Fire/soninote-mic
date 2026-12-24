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
from bleak import BleakClient
from PIL import Image, ImageDraw
from pynput import keyboard, mouse
from scipy.signal import resample_poly

from . import protocol as P
from .app import SoniNoteMicBridge, OpusDecoder48k
from .audio_out import VirtualMicOutput, find_virtual_cable_output
from .dsp import DspConfig, SpeechDsp
from .notes import INBOX, atomic, clean, client, correct_transcript, transcribe, worker, share_markers
from .voice_input import CONFIG_DIR, paste_text, to_wav_bytes
from .local_ai import add_hotword, asr, llm, load_profile, nn_clean, type_text, wait_modifiers_released, PROFILE
from .overlay import DictationBar
from . import swapfix

user = ctypes.windll.user32
log = logging.getLogger("card")


class Utterance:
    def __init__(self):
        self.audio = []
        self.seconds = self.quiet = self.speech = 0.0
        self.noise = 0.0015

    def push(self, pcm):
        self.audio.append(pcm)
        length = len(pcm) / 48000
        self.seconds += length
        rms = float(np.sqrt(np.mean(pcm ** 2)))
        if rms > max(0.004, self.noise * 3):
            self.speech += length
            self.quiet = 0
        else:
            self.noise = 0.98 * self.noise + 0.02 * rms
            self.quiet += length
        return (self.speech >= 0.16 and self.quiet >= 0.7) or self.seconds >= 55 or (
            self.speech < 0.16 and self.seconds > 8)


NN_DOWN_UNTIL = 0.0


def recognize(audio, pcm16k):
    """nn Qwen3-ASR first; local SenseVoice-Small when nn is unreachable."""
    global NN_DOWN_UNTIL
    if time.monotonic() >= NN_DOWN_UNTIL:
        try:
            return transcribe(audio), True
        except (requests.ConnectionError, requests.Timeout) as error:
            log.warning("nn ASR unreachable, using local ASR: %s", error)
            NN_DOWN_UNTIL = time.monotonic() + 60
    if asr.available:
        return asr.transcribe(pcm16k, load_profile().get("hotwords", [])), False
    raise RuntimeError("nn unreachable and local ASR missing")


def deliver(utterance, target, ui):
    status, bar = ui.status, ui.bar
    if utterance.speech < 0.16:
        status("没听清", "#52525B")
        bar.show("没听清", "#52525B", 1200)
        return
    pcm16k = resample_poly(np.concatenate(utterance.audio), 1, 3).astype(np.float32)
    audio = to_wav_bytes(pcm16k, 16000)
    status("转写中…", "#B45309")
    bar.show("转写中…", "#B45309")
    try:
        raw, via_nn = recognize(audio, pcm16k)
        hot = load_profile().get("hotwords", [])
        text = clean(raw)
        if via_nn:
            text = correct_transcript(text)
            session, base = client()
            with session:
                text = nn_clean(text, hot, session, base)
        else:
            text = llm.clean(text, hot, punctuate=True)  # local llama-server, started on demand
        log.info("dictation via %s: %r -> %r", "nn" if via_nn else "local", raw, text)
        source = "" if via_nn else "（本机识别）"
        if not text:
            status("没听清", "#52525B")
            bar.show("没听清", "#52525B", 1200)
        elif target and target == user.GetForegroundWindow():
            if not type_text(text):
                paste_text(text)
            status("已输入\n中键听写 · 右键离线录音", "#166534")
            bar.show("✓ " + text[:80] + source, "#166534", 1800)
        else:
            pyperclip.copy(text)
            status("已复制 · 窗口已切换\n中键听写 · 右键离线录音", "#B45309")
            bar.show("窗口已切换，已复制：" + text[:60], "#B45309", 2500)
    except Exception:
        log.exception("dictation failed")
        atomic(INBOX / "last-dictation.retry", audio)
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
            self.ui.status("离线录音中（不是听写）\n再按右键保存", "#991B1B")
        if frame.type == P.TYPE_KEY and frame.cmd == 3 and self.live:
            self.card_recording = False
            self._need_restart_rt = True
            self.ui.mic_on.clear()
            self.ui.status("录音已保存 · 麦克风暂停\n托盘菜单可重新开启", "#B45309")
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
        self.active = Utterance()
        self.finishing = False
        self.ui.status("听写中…\n停顿后自动输入", "#B45309")
        self.ui.bar.show("🎙 听写中… 停顿后自动输入", "#B45309")
        try:
            while not self.finishing and not self.ui.stop.is_set():
                await asyncio.sleep(0.05)
                if self._disconnected.is_set() or time.monotonic() - self._last_audio_ts > 4:
                    break
        finally:
            utterance, self.active = self.active, None
        if self.ui.stop.is_set():
            return
        self.busy = True
        try:
            await asyncio.to_thread(deliver, utterance, self.target, self.ui)
        finally:
            self.busy = False

    async def stream(self, client):
        self.live = True
        failures = 0
        try:
            while client.is_connected and not self.ui.stop.is_set():
                if not self.ui.mic_on.is_set():
                    break
                self.ui.status("麦克风连接中", "#52525B")
                self.ready = False
                self._decoder = OpusDecoder48k()
                self._need_restart_rt = False
                self._last_audio_ts = time.monotonic()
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
                    if self._decoder.frames_decoded:
                        if not self.ready:
                            self.ui.status("麦克风已开 · 中键听写", "#166534")
                            self.ready = True
                            failures = 0
                            log.info("VB-Cable streaming: %s", self.output.device_name)
                        if self.trigger.is_set():
                            await self.capture()
                            await asyncio.sleep(1)
                            self.ui.status("麦克风已开 · 中键听写", "#166534")
                    await asyncio.sleep(0.04)
                if not client.is_connected or self.ui.stop.is_set():
                    break
                failures += 1
                if failures > 3:
                    raise IOError("BLE stream stalled")
                await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                await asyncio.sleep(0.25)
                if self.auto_delete and self._session_files:
                    try:
                        await self._cleanup_session_files(client)
                    except Exception:
                        log.exception("cleanup failed")
                if self.ui.sync_requested.is_set():
                    self.ui.sync_requested.clear()
                    try:
                        await self.sync(client)
                        self.ui.status("同步完成 · 麦克风已开", "#166534")
                    except Exception:
                        log.exception("sync failed")
                        self.ui.status("同步失败", "#B91C1C")
                await asyncio.sleep(0.2)
        finally:
            self.ready = False
            self.live = False
            if client.is_connected:
                await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                await asyncio.sleep(0.25)
                if self.auto_delete and self._session_files:
                    try:
                        await self._cleanup_session_files(client)
                    except Exception:
                        log.exception("cleanup failed")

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
        cutoff = time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() - 7 * 86400))
        newest = sorted(
            (entry for entry in self._file_list_buf
             if (match := re.search(r"\d{8}-\d{6}", entry[0])) and match[0] >= cutoff
             and not (INBOX / (match[0] + ".live")).exists()),
            key=lambda entry: re.search(r"\d{8}-\d{6}", entry[0])[0],
            reverse=True,
        )[:10]
        for name, raw in newest:
            if self.trigger.is_set() or self.skip_sync.is_set() or self.ui.stop.is_set():
                return
            match = re.search(r"\d{8}-\d{6}", name)
            key = hashlib.sha256(raw).hexdigest()[:10]
            path = INBOX / f"{match[0]}-{key}.wav"
            if not path.exists() and not path.with_suffix(".done").exists():
                await self.import_file(client, name, path)

    async def connect(self):
        while not self.ui.stop.is_set():
            if not self.ui.mic_on.is_set():
                self.ui.status("麦克风已暂停", "#52525B")
                await asyncio.sleep(0.4)
                continue
            self.ui.status("寻找录音卡", "#52525B")
            try:
                device = await self.find_device(5)
                if not device:
                    continue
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
        self.mic_on.set()
        self.sync_requested = threading.Event()
        since = INBOX.parent / "sync-since.txt"
        if not since.exists():
            since.write_text(time.strftime("%Y%m%d-%H%M%S"), encoding="ascii")
        self.since = since.read_text().strip()
        self.messages = queue.SimpleQueue()
        self.card = None
        self.previous = user.GetForegroundWindow()
        self.status_text = "连接中"
        self.status_color = "#52525B"
        self.middle_down = False
        self.loop = None
        self.listener = mouse.Listener(win32_event_filter=self.mouse_event)
        self.listener.start()
        self.bar = DictationBar()
        self.hotkeys = keyboard.GlobalHotKeys({
            "<ctrl>+<alt>+h": lambda: threading.Thread(target=self._hotword_from_selection, daemon=True).start(),
            "<ctrl>+<alt>+k": lambda: threading.Thread(target=self._swapfix_selection, daemon=True).start(),
        })
        self.hotkeys.start()
        self.icon = pystray.Icon(
            "soninote",
            self._image(),
            "SoniNote · 连接中",
            menu=pystray.Menu(
                pystray.MenuItem(lambda _: "状态：" + self.status_text, None, enabled=False),
                pystray.MenuItem("开始听写", self._start, default=True),
                pystray.MenuItem(lambda _: "暂停麦克风" if self.mic_on.is_set() else "开启麦克风", self._toggle_mic),
                pystray.MenuItem("同步离线录音", self._sync_now),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("把剪贴板文字加入热词（选中后 Ctrl+Alt+H 更快）", self._hotword_from_clipboard),
                pystray.MenuItem("编辑热词表", self._edit_hotwords),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("打开配置文件夹", self._open_config),
                pystray.MenuItem("打开日志", self._open_log),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("退出", self._quit),
            ),
        )
        threading.Thread(target=self._poll, daemon=True).start()

    @staticmethod
    def _image():
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.ellipse((4, 4, 60, 60), fill="#166534")
        draw.rounded_rectangle((24, 12, 40, 40), radius=8, fill="white")
        draw.arc((16, 28, 48, 56), 0, 180, fill="white", width=6)
        draw.line((32, 52, 32, 58), fill="white", width=6)
        return image

    def run(self):
        self.icon.run()

    def _start(self, icon=None, item=None):
        card = self.card
        if card and card.live and card.ready and self.mic_on.is_set() and self.loop is not None:
            self.loop.call_soon_threadsafe(card.press)
        elif self.loop is None:
            self.status("正在启动", "#B45309")
        else:
            self.status("录音卡未就绪", "#991B1B")

    def _toggle_mic(self, icon=None, item=None):
        if self.mic_on.is_set():
            self.mic_on.clear()
            self.status("麦克风已暂停", "#52525B")
        else:
            self.mic_on.set()
            self.status("正在开启麦克风", "#B45309")

    def _sync_now(self, icon=None, item=None):
        if not self.mic_on.is_set():
            self.mic_on.set()
        self.sync_requested.set()
        self.status("准备同步离线录音", "#B45309")

    def _open_config(self, icon=None, item=None):
        os.startfile(CONFIG_DIR)

    def _report_hotword(self, term):
        if term:
            self.bar.show(f"已加入热词：{term}", "#166534", 1800)
        else:
            self.bar.show("没有可加入的文字（1–30 字，单行）", "#52525B", 1800)

    def _hotword_from_clipboard(self, icon=None, item=None):
        try:
            self._report_hotword(add_hotword(pyperclip.paste()))
        except Exception:
            log.exception("hotword from clipboard")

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
                self.bar.show("换位纠错：" + "、".join(f"{a}→{b}" for a, b in changes[:6]), "#166534", 1800)
            else:
                if auto_selected:
                    kb.press(keyboard.Key.right)
                    kb.release(keyboard.Key.right)
                self.bar.show("没发现字母换位", "#52525B", 1200)
        except Exception:
            log.exception("swapfix")

    def _hotword_from_selection(self):
        try:
            selected, old = self._copy_selection()
            if old is not None:
                pyperclip.copy(old)
            self._report_hotword(add_hotword(selected) if selected else None)
        except Exception:
            log.exception("hotword from selection")

    def _edit_hotwords(self, icon=None, item=None):
        if not PROFILE.exists():
            add_hotword("SoniNote")
        os.startfile(PROFILE)

    def _open_log(self, icon=None, item=None):
        os.startfile(INBOX.parent)

    def _quit(self, icon=None, item=None):
        self.stop.set()
        llm.stop()

    def _poll(self):
        while not self.stop.is_set():
            try:
                text, color = self.messages.get(timeout=0.2)
            except queue.Empty:
                continue
            self.status_text = text.splitlines()[0] if text else ""
            if color:
                self.status_color = color
            try:
                self.icon.title = "SoniNote · " + self.status_text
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
            self.middle_down = False
            self.listener.suppress_event()
        if message != 0x0207 or self.stop.is_set():
            return False
        card = self.card
        if card is None or not card.ready or not self.mic_on.is_set() or self.loop is None:
            return False
        if any(user.GetAsyncKeyState(key) & 0x8000 for key in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return False
        self.middle_down = True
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
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    mutex = kernel.CreateMutexW(None, False, "Local\\SoniNoteSingleClick")
    if not mutex or ctypes.get_last_error() == 183:
        raise SystemExit
    INBOX.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=INBOX.parent / "card.log", level=logging.INFO)
    panel = TrayPanel()
    threading.Thread(target=worker, args=(panel.stop, panel.status), daemon=True).start()
    threading.Thread(target=panel.bluetooth, daemon=True).start()
    panel.run()
    panel.stop.set()
    llm.stop()


