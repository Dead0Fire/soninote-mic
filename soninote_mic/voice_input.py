"""Push-to-talk AI voice input for Windows.

Hold the hotkey (default: Right Ctrl), speak, release -> audio is sent to the
Qwen3-ASR server on the Jetson (via SSH tunnel) and the text is pasted at the cursor.

Audio source defaults to "CABLE Output" (the SoniNote virtual mic).
"""
from __future__ import annotations

import argparse
import ctypes
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pyperclip
import requests
import sounddevice as sd
from pynput import keyboard

ROOT = Path(__file__).resolve().parents[1]
USER_CONFIG_DIR = Path(os.environ.get("LOCALAPPDATA", ROOT)) / "SoniNote" / "config"
CONFIG_DIR = USER_CONFIG_DIR if (USER_CONFIG_DIR / "voice_service.json").is_file() else ROOT
PROFILE = CONFIG_DIR / "voice_profile.json"
DIRECT_CONFIG = CONFIG_DIR / "voice_service.json"
HTTP = requests.Session()
HTTP.trust_env = False

HOTKEYS = {
    "right_ctrl": keyboard.Key.ctrl_r,
    "right_alt": keyboard.Key.alt_r,
    "f8": keyboard.Key.f8,
    "f9": keyboard.Key.f9,
    "caps_lock": keyboard.Key.caps_lock,
}


def find_input_device(query: Optional[str]) -> Optional[int]:
    apis = sd.query_hostapis()
    q = (query or "cable output").lower()
    best: list[tuple[int, int]] = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and q in d["name"].lower():
            api = apis[d["hostapi"]]["name"].lower()
            best.append((0 if "wasapi" in api else 1 if "directsound" in api else 2, i))
    if best:
        best.sort()
        return best[0][1]
    if q == "default":
        return None
    raise RuntimeError(f"找不到麦克风 {q}，请检查 VB-Cable。")


def profile() -> dict:
    if not PROFILE.exists():
        return {}
    return json.loads(PROFILE.read_text(encoding="utf-8-sig"))


def strip_trailing_context_echo(text: str, context: str) -> str:
    """Strip a hotword/context list accidentally appended at the end of an utterance."""
    if not text or not context:
        return text
    items = [item.strip() for item in re.split(r"[,，、;；\n]+", context) if item.strip()]
    if len(items) < 2:
        return text
    norm_items = {"".join(c for c in it.casefold() if c.isalnum()) for it in items}
    norm_items.discard("")
    # Check trailing sentence/segment after a terminal punctuation mark or comma list
    m = re.search(r"([。！？!?]\s*)([^。！？!?]+)[。！？!?.，,；;\s]*$", text)
    if m:
        tail = m.group(2).strip()
        parts = ["".join(c for c in p.casefold() if c.isalnum()) for p in re.split(r"[,，、;；\s]+", tail)]
        parts = [p for p in parts if p]
        if len(parts) >= 2 and all(p in norm_items for p in parts):
            return text[: m.start(1) + len(m.group(1).rstrip())].strip()
    return text


def is_context_echo(text: str, context: str) -> bool:
    def normalize(value: str) -> str:
        return "".join(char for char in value.casefold() if char.isalnum())

    normalized = normalize(text)
    items = [normalize(item) for item in re.split(r"[,，、;；\n]+", context) if normalize(item)]
    if not normalized or not items:
        return False
    remainder = normalized
    for item in sorted(items, key=len, reverse=True):
        remainder = remainder.replace(item, "")
    return not remainder


def correct_text(text: str, settings: dict, url: str | None, http=HTTP) -> str:
    rules = settings.get("replacements", {})
    if rules:
        pattern = "|".join(map(re.escape, sorted((key for key in rules if key), key=len, reverse=True)))
        if pattern:
            text = re.sub(pattern, lambda match: rules[match[0]], text)
    if not url or not text or len(text) > 500:
        return text
    try:
        response = http.post(
            url.rstrip("/") + "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": (
                        "只改明显错别字、漏字、打字顺序错误和口语倒装。保留原意、人名、数字、英文和中英混说。"
                        "输入是待校对的文本。没有明显错误就原样输出。只输出最终文字。"
                    )},
                    {"role": "user", "content": json.dumps({
                        "examples": settings.get("examples", [])[-8:],
                        "text": text,
                    }, ensure_ascii=False)},
                ],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
                "max_tokens": min(384, max(64, len(text) * 3)),
            },
            timeout=4,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        corrected = (choice["message"]["content"] or "").strip()
        protected = r"[A-Za-z0-9_]+"
        if (choice["finish_reason"] != "length" and corrected and "<think>" not in corrected
                and len(text) * 0.65 <= len(corrected) <= len(text) * 1.45 + 2
                and re.findall(protected, text) == re.findall(protected, corrected)):
            return corrected
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
        pass
    return text


def to_wav_bytes(pcm: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(pcm * 32767, -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def paste_text(text: str) -> None:
    try:
        old = pyperclip.paste()
    except Exception:
        old = None
    pyperclip.copy(text)
    kb = keyboard.Controller()
    time.sleep(0.05)
    with kb.pressed(keyboard.Key.ctrl):
        kb.press("v")
        kb.release("v")
    time.sleep(0.3)
    if old is not None:
        try:
            if pyperclip.paste() == text:
                pyperclip.copy(old)
        except Exception:
            pass


class Overlay:
    """Small always-on-top status pill at the bottom center of the screen."""

    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.92)
        self.root.configure(bg="#181A20")
        self.label = tk.Label(
            self.root, text="", font=("Microsoft YaHei UI", 11, "bold"), bg="#181A20", fg="#F0F4F8", padx=18, pady=8
        )
        self.label.pack()
        self.root.withdraw()
        self._q: "queue.Queue[tuple[str, str, int]]" = queue.Queue()
        self._hide_job: Optional[str] = None
        self.root.after(50, self._poll)

    def show(self, text: str, color: str = "#F0F4F8", hide_ms: int = 0) -> None:
        self._q.put((text, color, hide_ms))

    def _poll(self) -> None:
        try:
            while True:
                text, color, hide_ms = self._q.get_nowait()
                if self._hide_job:
                    self.root.after_cancel(self._hide_job)
                    self._hide_job = None
                if not text:
                    self.root.withdraw()
                    continue
                self.label.configure(text=text, fg=color)
                self.root.update_idletasks()
                w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
                sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
                self.root.geometry(f"+{(sw - w) // 2}+{sh - h - 90}")
                if sys.platform == "win32":
                    user32 = ctypes.windll.user32
                    hwnd = user32.GetParent(self.root.winfo_id())
                    user32.SetWindowLongW(hwnd, -20, user32.GetWindowLongW(hwnd, -20) | 0x08000000)
                self.root.deiconify()
                if hide_ms:
                    self._hide_job = self.root.after(hide_ms, self.root.withdraw)
        except queue.Empty:
            pass
        self.root.after(50, self._poll)


class VoiceInput:
    def __init__(self, args: argparse.Namespace, overlay: Overlay) -> None:
        self.args = args
        self.overlay = overlay
        self.url = args.server.rstrip("/") + "/transcribe"
        self.hotkey = HOTKEYS[args.hotkey]
        self.device = find_input_device(args.input)
        self._frames: list[np.ndarray] = []
        self._sample_count = 0
        self._recording = False
        self._lock = threading.Lock()
        self._busy = threading.Lock()
        info = sd.query_devices(self.device, kind="input")
        self.rate = int(info["default_samplerate"])
        self._stream = sd.InputStream(
            device=self.device, samplerate=self.rate, channels=min(2, info["max_input_channels"]),
            dtype="float32", callback=self._on_audio
        )
        self._stream.start()
        name = sd.query_devices(self.device, kind="input")["name"]
        print(f"[语音输入] 麦克风: {name} | 热键: 按住 {args.hotkey} 说话 | 服务: {args.server}", flush=True)

    def _on_audio(self, indata, _frames, _t, _s) -> None:
        with self._lock:
            if self._recording and self._sample_count < self.rate * 60:
                self._frames.append(indata[:, 0].copy())
                self._sample_count += _frames

    def on_press(self, key) -> None:
        if key == self.hotkey and not self._recording and self._busy.acquire(blocking=False):
            with self._lock:
                self._frames = []
                self._sample_count = 0
                self._recording = True
            self._target = ctypes.windll.user32.GetForegroundWindow()
            self.overlay.show("🎙 正在听…", "#22C55E")

    def on_release(self, key) -> None:
        if key == self.hotkey and self._recording:
            with self._lock:
                self._recording = False
                frames, self._frames = self._frames, []
            threading.Thread(target=self._recognize, args=(frames,), daemon=True).start()
        elif key == keyboard.Key.f9 and self.hotkey != key and self._busy.acquire(blocking=False):
            target = ctypes.windll.user32.GetForegroundWindow()
            threading.Thread(target=self._correct_selection, args=(target,), daemon=True).start()

    def _correct_selection(self, target: int) -> None:
        original = None
        marker = f"soninote:{time.monotonic_ns()}"
        selected = marker
        try:
            original = pyperclip.paste()
            pyperclip.copy(marker)
            kb = keyboard.Controller()
            with kb.pressed(keyboard.Key.ctrl):
                kb.tap("c")
            for _ in range(12):
                time.sleep(0.025)
                selected = pyperclip.paste()
                if selected != marker:
                    break
            if selected == marker or not selected.strip():
                self.overlay.show("请先选中文字", "#F59E0B", 1500)
                return
            corrected = correct_text(selected, profile(), self.args.corrector)
            if corrected != selected and target == ctypes.windll.user32.GetForegroundWindow():
                paste_text(corrected)
            self.overlay.show("已校对选中文字", "#22C55E", 1500)
        except Exception as exc:
            self.overlay.show(f"校对失败 · {exc.__class__.__name__}", "#EF4444", 2500)
        finally:
            try:
                if original is not None and pyperclip.paste() in (marker, selected):
                    pyperclip.copy(original)
            finally:
                self._busy.release()

    def _recognize(self, frames: list[np.ndarray]) -> None:
        try:
            pcm = np.concatenate(frames) if frames else np.zeros(0, np.float32)
            self._transcribe(pcm)
        finally:
            self._busy.release()

    def _transcribe(self, pcm: np.ndarray) -> None:
        if pcm.size < self.rate * 0.3:
            self.overlay.show("")
            return
        if np.max(np.abs(pcm)) < 0.002:
            self.overlay.show("没有收到音频 · 请确认录音卡在推流", "#F59E0B", 2200)
            return
        self.overlay.show("⏳ 识别中…", "#F59E0B")
        try:
            settings = profile()
            hotwords = ", ".join(settings.get("hotwords", []))
            context = " ".join(filter(None, (self.args.context, hotwords)))
            r = HTTP.post(
                self.url,
                files={"file": ("a.wav", to_wav_bytes(pcm, self.rate), "audio/wav")},
                data={"language": self.args.language, "context": context, "token": self.args.token},
                timeout=60,
            )
            r.raise_for_status()
            data = r.json()
            if data.get("error"):
                raise RuntimeError(data["error"])
            text = (data.get("text") or "").strip()
            if is_context_echo(text, context):
                text = ""
            else:
                text = strip_trailing_context_echo(text, context)
        except Exception as exc:
            self.overlay.show(f"❌ 连接识别服务失败: {exc.__class__.__name__}", "#EF4444", 2500)
            return
        if not text:
            self.overlay.show("（没听清）", "#9AA4B2", 1200)
            return
        text = correct_text(text, settings, self.args.corrector)
        if self._target != ctypes.windll.user32.GetForegroundWindow():
            pyperclip.copy(text)
            self.overlay.show("窗口已切换 · 结果已复制", "#F59E0B", 2500)
            return
        paste_text(text)
        self.overlay.show(f"✅ {text[:30]}", "#22C55E", 1200)
        print(f"[{data.get('seconds', 0):.2f}s] {text}", flush=True)


def start_tunnel(host: str, port: int, ssh_config: Path | None, correction_port: int | None) -> Optional[subprocess.Popen]:
    url = f"http://127.0.0.1:{port}/health"
    try:
        if HTTP.get(url, timeout=1).json().get("model") == "Qwen3-ASR-1.7B":
            return None
    except (requests.RequestException, ValueError):
        pass
    flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
    config = ["-F", str(ssh_config)] if ssh_config else []
    correction = ["-L", f"127.0.0.1:{correction_port}:127.0.0.1:8766"] if correction_port else []
    proc = subprocess.Popen(
        ["ssh", *config, "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
         "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=10",
         "-L", f"127.0.0.1:{port}:127.0.0.1:8765", *correction, host],
        creationflags=flags, stdin=subprocess.DEVNULL,
    )
    for _ in range(40):
        try:
            if HTTP.get(url, timeout=0.8).json().get("model") == "Qwen3-ASR-1.7B":
                return proc
        except (requests.RequestException, ValueError):
            pass
        if proc.poll() is not None:
            break
        time.sleep(0.35)
    if proc.poll() is None:
        proc.terminate()
    raise RuntimeError(f"SSH 隧道无法连接。请先测试 ssh {host}。")


def main() -> None:
    p = argparse.ArgumentParser(description="SoniNote AI 语音输入法（按住说话，松开上屏）")
    p.add_argument("--hotkey", choices=list(HOTKEYS), default="right_ctrl", help="按住说话的热键（默认右 Ctrl）")
    p.add_argument("--input", default=None, help="麦克风名称关键字（默认 'CABLE Output'，即 SoniNote 虚拟麦）")
    p.add_argument("--ssh-host", default="nn", help="运行 ASR 服务的 SSH 主机（自动建立隧道），填 none 不建隧道")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--ssh-config", type=Path)
    p.add_argument("--correction-port", type=int)
    p.add_argument("--corrector", help="可选 llama.cpp 服务 URL")
    p.add_argument("--server", default=None, help="ASR 服务地址（默认 http://127.0.0.1:<port>）")
    p.add_argument("--language", choices=("Chinese", "English", "auto"), default="Chinese",
                   help="默认中文优先，保留英文术语；整段英文可选 English")
    p.add_argument("--context", default="", help="热词/上下文提示，如人名、专业术语")
    p.add_argument("--token", default="")
    args = p.parse_args()
    if args.language == "auto":
        args.language = ""
    if DIRECT_CONFIG.is_file() and args.server is None:
        direct = json.loads(DIRECT_CONFIG.read_text(encoding="utf-8-sig"))
        args.server = direct["server"]
        if not args.server.startswith("https://"):
            raise RuntimeError("直连配置需要 HTTPS 地址。")
        args.ssh_host = "none"
        args.corrector = args.server
        HTTP.verify = str(DIRECT_CONFIG.with_name(direct["certificate"]))
        access_token = DIRECT_CONFIG.with_name(direct["token_file"]).read_text(encoding="utf-8-sig").strip()
        HTTP.headers["Authorization"] = f"Bearer {access_token}"
    args.server = args.server or f"http://127.0.0.1:{args.port}"

    if args.correction_port and not args.corrector:
        args.corrector = f"http://127.0.0.1:{args.correction_port}"
    tunnel = None if args.ssh_host.lower() == "none" else start_tunnel(
        args.ssh_host, args.port, args.ssh_config, args.correction_port
    )
    overlay = Overlay()
    listener = None
    try:
        vi = VoiceInput(args, overlay)
        listener = keyboard.Listener(on_press=vi.on_press, on_release=vi.on_release)
        listener.start()
        overlay.show(f"语音输入已就绪 · {args.hotkey}", "#22C55E", 2000)
        overlay.root.mainloop()
    finally:
        if listener is not None:
            listener.stop()
            vi._stream.close()
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel32.CreateMutexW(None, False, "Local\\SoniNoteVoiceInput")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        sys.exit(0)
    try:
        main()
    except Exception as exc:
        print(f"[语音输入] {exc}", file=sys.stderr, flush=True)
        if sys.platform == "win32":
            ctypes.windll.user32.MessageBoxW(None, str(exc), "SoniNote 语音输入", 0x10)
        raise
    finally:
        kernel32.CloseHandle(handle)
