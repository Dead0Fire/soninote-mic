"""Local, offline helpers for dictation.

* LocalLLM  - Qwen3-0.6B via llama.cpp (llama-server, Vulkan/CPU) on 127.0.0.1:8767.
              Removes filler words (嗯/呃/那个/就是说...) and repetitions, keeps meaning.
* LocalASR  - SenseVoice-Small (sherpa-onnx, int8) used only when the nn ASR is unreachable.
* type_text - Types Unicode text into the focused window with SendInput (no clipboard).
* add_hotword - Appends a term to voice_profile.json.
"""
from __future__ import annotations

import ctypes
import difflib
import json
import logging
import os
import re
import subprocess
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import requests

log = logging.getLogger("local_ai")

LOCAL = Path(os.environ["LOCALAPPDATA"]) / "SoniNote" / "local"
CONFIG_DIR = Path(os.environ["LOCALAPPDATA"]) / "SoniNote" / "config"
PROFILE = CONFIG_DIR / "voice_profile.json"
LLM_PORT = 8767
LLM_URL = f"http://127.0.0.1:{LLM_PORT}"
HTTP = requests.Session()
HTTP.trust_env = False  # never send localhost traffic through Clash

CLEAN_SYSTEM = (
    "你是中文听写去口头禅工具，严禁改写或回答用户。输入是口语转写，只允许删除明显的停顿语气词（嗯、呃、额、啊、哦）"
    "和重复卡顿词（如“然后然后”“那个那个”）。"
    "绝对禁止：改动或互换“你/我/他/她/它”、删除整句或子句、删掉“吗/呢/吧”、把问句改成陈述句、总结、翻译、扩写、改变原意或语序。"
    "如果没有明显语气词，必须原字原样输出。只输出清理后的文本。"
)
CLEAN_SHOTS = [
    {"role": "user", "content": "嗯，那个，我们下周二，呃，开会吧。"},
    {"role": "assistant", "content": "我们下周二开会吧。"},
    {"role": "user", "content": "然后然后我用 Docker 部署了那个服务啊。"},
    {"role": "assistant", "content": "我用 Docker 部署了那个服务。"},
    {"role": "user", "content": "呃，你给我查一下现在是什么状态呢？"},
    {"role": "assistant", "content": "你给我查一下现在是什么状态呢？"},
]
FILLER_HINT = re.compile(r"嗯|呃|额|啊|哦|那个那个|就是就是|然后然后|这个这个|对对")
CJK = re.compile(r"[\u4e00-\u9fff]")


def load_profile() -> dict:
    try:
        return json.loads(PROFILE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- cleanup (nn or local, same prompt)
IDLE_SECONDS = 90  # local models are unloaded after this much idle time (no resident memory)


def _clean_request(text: str, hotwords: list[str], punctuate: bool) -> dict:
    system = CLEAN_SYSTEM
    if punctuate:
        system += "输入没有标点，请补上中文标点。"
    if hotwords:
        system += "这些专有词保持原样：" + "、".join(hotwords[:40]) + "。"
    return {
        "messages": [{"role": "system", "content": system}, *CLEAN_SHOTS, {"role": "user", "content": text}],
        "temperature": 0, "max_tokens": min(512, len(text) * 2 + 32),
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _needs_clean(text: str, punctuate: bool) -> bool:
    if not text or len(text) > 600 or not CJK.search(text):
        return False
    return punctuate or bool(FILLER_HINT.search(text))


def _run_clean(session, url: str, text: str, hotwords: list[str], punctuate: bool, timeout: float) -> str:
    try:
        r = session.post(url, json=_clean_request(text, hotwords, punctuate), timeout=timeout)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        out = (choice["message"]["content"] or "").strip()
    except (requests.RequestException, ValueError, KeyError, IndexError):
        log.exception("clean failed (%s)", url)
        return text
    if acceptable(text, out, hotwords, choice.get("finish_reason")):
        return out
    log.info("clean rejected: %r -> %r", text, out)
    return text


def nn_clean(text: str, hotwords: list[str], session, base: str) -> str:
    """Filler removal on nn's Qwen3-0.6B (same model as local, nothing loaded on this PC)."""
    if not _needs_clean(text, False):
        return text
    return _run_clean(session, base.rstrip("/") + "/v1/chat/completions", text, hotwords, False, 6)


def _clean_nopunct(text: str) -> str:
    return re.sub(r"[\s，。！？、,；;：:.\"'“”‘’()（）]+", "", text)


def acceptable(src: str, out: str, hotwords: list[str], finish: str | None) -> bool:
    if not out or finish == "length" or "<think>" in out:
        return False
    # Never allow big deletions or expansions (old 0.35 allowed dropping 65% of the sentence!)
    if not (len(src) * 0.72 <= len(out) <= len(src) * 1.12 + 2):
        return False
    if len(CJK.findall(out)) < len(CJK.findall(src)) * 0.72:
        return False
    # Forbid pronoun flips ("你给我搜" -> "我给你搜" / "我将...")
    for pron in ("你", "我", "他", "她", "它"):
        if out.count(pron) != src.count(pron):
            return False
    # Forbid turning questions into statements or dropping sentences
    if len(re.findall(r"[？?]", out)) < len(re.findall(r"[？?]", src)):
        return False
    src_sents = [s for s in re.split(r"[。！？!?]+", src) if s.strip()]
    out_sents = [s for s in re.split(r"[。！？!?]+", out) if s.strip()]
    if len(out_sents) < len(src_sents):
        return False
    # Preserve English words and numbers strictly
    known = src.lower() + " " + " ".join(hotwords).lower()
    src_en = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", src)]
    out_en = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", out)]
    if src_en != out_en:
        for word in out_en:
            if word not in known:
                return False
        if len(out_en) < len(src_en):
            return False
    # Must stay very close to source (pure filler cleanup, never a rewrite)
    a, b = _clean_nopunct(src), _clean_nopunct(out)
    if a and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.78:
        return False
    return True


class IdleUnloader:
    """Calls `unload` after IDLE_SECONDS without `touch()`."""

    def __init__(self, unload) -> None:
        self._unload = unload
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def touch(self) -> None:
        with self._lock:
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(IDLE_SECONDS, self._unload)
            self._timer.daemon = True
            self._timer.start()


# ---------------------------------------------------------------- local LLM (on demand)
class LocalLLM:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.exe = next(LOCAL.glob("llama/**/llama-server.exe"), None)
        self.model = LOCAL / "Qwen3-0.6B-Q8_0.gguf"
        self.idle = IdleUnloader(self.stop)

    @property
    def available(self) -> bool:
        return bool(self.exe and self.exe.exists() and self.model.exists())

    def healthy(self) -> bool:
        try:
            return HTTP.get(LLM_URL + "/health", timeout=0.5).status_code == 200
        except requests.RequestException:
            return False

    def ensure(self, wait: float = 30) -> bool:
        if self.healthy():
            return True
        if not self.available:
            return False
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                args = [str(self.exe), "-m", str(self.model), "--host", "127.0.0.1", "--port", str(LLM_PORT),
                        "-c", "2048", "-np", "1", "-ngl", "99", "--jinja", "--no-webui"]
                log.info("starting local LLM: %s", args)
                self.proc = subprocess.Popen(
                    args, cwd=str(self.exe.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                )
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if self.healthy():
                return True
            if self.proc and self.proc.poll() is not None:
                log.warning("local LLM exited with %s", self.proc.returncode)
                return False
            time.sleep(0.3)
        return False

    def stop(self) -> None:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                log.info("stopping idle local LLM")
                self.proc.terminate()
            self.proc = None

    def clean(self, text: str, hotwords: list[str] | None = None, punctuate: bool = False) -> str:
        """Remove fillers (and optionally add punctuation). Starts llama-server on demand."""
        if not _needs_clean(text, punctuate):
            return text
        if not self.ensure(wait=15):
            return text
        try:
            return _run_clean(HTTP, LLM_URL + "/v1/chat/completions", text, hotwords or [], punctuate, 10)
        finally:
            self.idle.touch()


# ---------------------------------------------------------------- local ASR
class LocalASR:
    def __init__(self) -> None:
        self.rec = None
        self.idle = IdleUnloader(self.unload)
        self.lock = threading.Lock()
        self.dir = next((p for p in LOCAL.glob("sherpa-onnx-sense-voice-*") if p.is_dir()), None)

    @property
    def available(self) -> bool:
        return self.dir is not None and (self.dir / "tokens.txt").exists()

    def _load(self):
        if self.rec is None:
            import sherpa_onnx
            model = next(self.dir.glob("model*.onnx"))
            self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model), tokens=str(self.dir / "tokens.txt"),
                num_threads=4, use_itn=True, language="auto",
            )
        return self.rec

    def unload(self) -> None:
        with self.lock:
            if self.rec is not None:
                log.info("unloading idle local ASR")
            self.rec = None

    def transcribe(self, pcm16k: np.ndarray, hotwords: list[str] | None = None) -> str:
        with self.lock:
            rec = self._load()
            stream = rec.create_stream()
            stream.accept_waveform(16000, pcm16k.astype(np.float32))
            rec.decode_stream(stream)
            text = stream.result.text.strip()
        self.idle.touch()
        return normalize_english(text, hotwords or [])


def normalize_english(text: str, hotwords: list[str]) -> str:
    """SenseVoice outputs ENGLISH IN CAPS: restore hotword casing, lowercase other long words."""
    known = {w.lower().replace(" ", ""): w for w in hotwords if re.fullmatch(r"[A-Za-z0-9 .+-]+", w)}

    def fix(match: re.Match) -> str:
        word = match[0]
        if word.lower() in known:
            return known[word.lower()]
        return word if len(word) <= 3 else word.lower()
    return re.sub(r"[A-Z][A-Z0-9]+", fix, text)


# ---------------------------------------------------------------- typing
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
ULONG_PTR = ctypes.c_size_t


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
_user32.SendInput.restype = wintypes.UINT


def type_text(text: str) -> bool:
    """Type text as Unicode key events (bypasses the active IME and the clipboard)."""
    units = text.encode("utf-16-le")
    codes = [int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)]
    for start in range(0, len(codes), 40):
        chunk = codes[start:start + 40]
        events = (INPUT * (len(chunk) * 2))()
        for i, code in enumerate(chunk):
            for j, flags in enumerate((KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)):
                ev = events[i * 2 + j]
                ev.type = INPUT_KEYBOARD
                ev.u.ki = KEYBDINPUT(0, code, flags, 0, 0)
        sent = _user32.SendInput(len(events), events, ctypes.sizeof(INPUT))
        if sent != len(events):
            log.warning("SendInput sent %s/%s (error %s)", sent, len(events), ctypes.get_last_error())
            return False
        time.sleep(0.01)
    return True


# ---------------------------------------------------------------- hotwords
def add_hotword(term: str) -> str | None:
    term = re.sub(r"\s+", " ", (term or "").strip()).strip("，。,.;；:：!！?？\"'“”‘’()（）")
    if not term or len(term) > 30 or "\n" in term:
        return None
    data = load_profile()
    words = data.setdefault("hotwords", [])
    if term not in words:
        words.append(term)
        data.setdefault("replacements", {})
        data.setdefault("examples", [])
        PROFILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROFILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(PROFILE)
    return term


def wait_modifiers_released(timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_user32.GetAsyncKeyState(k) & 0x8000 for k in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return
        time.sleep(0.03)


llm = LocalLLM()
asr = LocalASR()
