"""One BLE stream for continuous VB-Cable playback and click-to-dictate."""
import asyncio
import ctypes
import hashlib
import logging
import queue
import re
import threading
import time
import tkinter as tk
import wave

import numpy as np
import pyperclip
from bleak import BleakClient
from pynput import mouse
from scipy.signal import resample_poly

from . import protocol as P
from .app import SoniNoteMicBridge, OpusDecoder48k
from .audio_out import VirtualMicOutput, find_virtual_cable_output
from .dsp import DspConfig, SpeechDsp
from .notes import INBOX, atomic, clean, correct_transcript, transcribe, worker, share_markers
from .voice_input import paste_text, to_wav_bytes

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


def deliver(utterance, target, status):
    if utterance.speech < 0.16:
        status("没听清", "#52525B")
        return
    audio = to_wav_bytes(resample_poly(np.concatenate(utterance.audio), 1, 3), 16000)
    status("转写中…", "#B45309")
    try:
        text = correct_transcript(clean(transcribe(audio)))
        if not text:
            status("没听清", "#52525B")
        elif target and target == user.GetForegroundWindow():
            paste_text(text)
            status("已输入\n中键听写 · 右键离线录音", "#166534")
        else:
            pyperclip.copy(text)
            status("已复制 · 窗口已切换\n中键听写 · 右键离线录音", "#B45309")
    except Exception:
        log.exception("dictation failed")
        atomic(INBOX / "last-dictation.retry", audio)
        status("转写失败 · 已暂存", "#B91C1C")


class Card(SoniNoteMicBridge):
    def __init__(self, ui, output):
        super().__init__(output, SpeechDsp(DspConfig(enable_denoise=False)))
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
            self.ui.status("正在恢复麦克风\n请稍候", "#B45309")
        if frame.type == P.TYPE_FILE and frame.cmd in (3, 4, 5):
            if self.transfer is not None:
                self.transfer.put_nowait(frame)
            return
        super()._handle_frame(frame)
        if frame.type == P.TYPE_REALTIME and frame.cmd == P.RT_START:
            self._session_files.clear()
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
            await asyncio.to_thread(deliver, utterance, self.target, self.ui.status)
        finally:
            self.busy = False

    async def stream(self, client):
        self.live = True
        failures = 0
        try:
            while client.is_connected and not self.ui.stop.is_set():
                self.ui.status("麦克风连接中\n请稍候", "#52525B")
                self.ready = False
                self._decoder = OpusDecoder48k()
                self._need_restart_rt = False
                self._last_audio_ts = time.monotonic()
                await self._send(client, P.TYPE_REALTIME, P.RT_START)
                while client.is_connected and not self.ui.stop.is_set():
                    if self.card_recording:
                        self.ready = False
                        await asyncio.sleep(0.08)
                        continue
                    if self._need_restart_rt or time.monotonic() - self._last_audio_ts > 5:
                        break
                    if self._decoder.frames_decoded:
                        if not self.ready:
                            self.ui.status("麦克风已开\n中键听写 · 右键离线录音", "#166534")
                            self.ready = True
                            failures = 0
                            log.info("VB-Cable streaming: %s", self.output.device_name)
                        if self.trigger.is_set():
                            await self.capture()
                            await asyncio.sleep(1)
                            self.ui.status("麦克风已开\n中键听写 · 右键离线录音", "#166534")
                    await asyncio.sleep(0.04)
                if not client.is_connected or self.ui.stop.is_set():
                    break
                failures += 1
                if failures > 3:
                    raise IOError("BLE stream stalled")
                await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                await asyncio.sleep(0.45)
        finally:
            self.ready = False
            self.live = False
            if client.is_connected:
                await self._send(client, P.TYPE_REALTIME, P.RT_STOP)
                await asyncio.sleep(0.25)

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
        self.ui.status("检查录音\n点击跳过", "#52525B")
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
        for name, raw in sorted(self._file_list_buf, reverse=True):
            if self.trigger.is_set() or self.skip_sync.is_set() or self.ui.stop.is_set():
                return
            match = re.search(r"\d{8}-\d{6}", name)
            if not match or match[0] < self.ui.since or (INBOX / (match[0] + ".live")).exists():
                continue
            key = hashlib.sha256(raw).hexdigest()[:10]
            path = INBOX / f"{match[0]}-{key}.wav"
            if not path.exists() and not path.with_suffix(".done").exists():
                await self.import_file(client, name, path)

    async def connect(self):
        while not self.ui.stop.is_set():
            self.ui.status("寻找录音卡\n中键听写 · 右键离线录音", "#52525B")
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
                    try:
                        await self.sync(client)
                    except Exception:
                        log.exception("sync deferred until reconnect")
                    await self.stream(client)
            except Exception:
                log.exception("BLE reconnect")
                await asyncio.sleep(3)
            finally:
                self.ui.card = None


class Panel:
    def __init__(self):
        self.stop = threading.Event()
        since = INBOX.parent / "sync-since.txt"
        if not since.exists():
            since.write_text(time.strftime("%Y%m%d-%H%M%S"), encoding="ascii")
        self.since = since.read_text().strip()
        self.messages = queue.SimpleQueue()
        self.card = None
        self.root = tk.Tk()
        self.root.title("SoniNote · 麦克风与听写")
        self.root.protocol("WM_DELETE_WINDOW", self.stop.set)
        self.previous = user.GetForegroundWindow()
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.label = tk.Label(self.root, bg="#3F3F46", fg="white", font=("Microsoft YaHei UI", 10),
                              text="连接中\n中键听写 · 右键离线录音", width=26, height=3, cursor="hand2")
        self.label.pack()
        self.label.bind("<Button-1>", self.start)
        self.label.bind("<Button-3>", lambda _: self.stop.set())
        self.root.geometry(f"+{self.root.winfo_screenwidth()-290}+{self.root.winfo_screenheight()-155}")
        self.root.update_idletasks()
        hwnd = self.hwnd = user.GetParent(self.root.winfo_id())
        user.SetWindowLongW(hwnd, -20, user.GetWindowLongW(hwnd, -20) | 0x08000000)
        self.root.deiconify()
        self.middle_down = False
        self.listener = mouse.Listener(win32_event_filter=self.mouse_event)
        self.listener.start()
        self.poll()

    def mouse_event(self, message, data):
        # Keep scrolling, navigation buttons and modified clicks native.
        if message == 0x0208 and self.middle_down:
            self.middle_down = False
            self.listener.suppress_event()
        if message != 0x0207 or self.stop.is_set():
            return False
        card = self.card
        if card is None or not card.ready:
            return False
        if any(user.GetAsyncKeyState(key) & 0x8000 for key in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return False
        self.middle_down = True
        self.loop.call_soon_threadsafe(card.press)
        self.listener.suppress_event()

    def target(self):
        current = user.GetForegroundWindow()
        return self.previous if current == self.hwnd else current

    def status(self, text, color=None):
        self.messages.put((text, color))

    def start(self, event):
        card = self.card
        if card:
            if user.GetForegroundWindow() == self.hwnd and self.previous:
                user.SetForegroundWindow(self.previous)
            if card.live and card.ready:
                self.loop.call_soon_threadsafe(card.press)
            elif not card.live:
                self.loop.call_soon_threadsafe(card.skip_sync.set)
            else:
                self.status("当前不能听写\n先保存录音卡离线录音", "#991B1B")

    def poll(self):
        if self.stop.is_set():
            self.listener.stop()
            self.root.destroy()
            return
        current = user.GetForegroundWindow()
        if current and current != self.hwnd:
            self.previous = current
        while not self.messages.empty():
            text, color = self.messages.get()
            self.label.configure(text=text)
            if color:
                self.label.configure(bg=color)
        self.root.after(70, self.poll)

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
    panel = Panel()
    threading.Thread(target=worker, args=(panel.stop, panel.status), daemon=True).start()
    thread = threading.Thread(target=panel.bluetooth)
    thread.start()
    panel.root.mainloop()
    panel.stop.set()

