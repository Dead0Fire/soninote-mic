"""Product-level dictation features:
  - Voice Shortcuts (voice_shortcuts.json): spoken trigger -> literal expansion, triggers auto-added to hotwords
  - Learn from Edits: diff last dictated text vs user-corrected text -> update replacements & hotwords
  - Live Preview stabilizer: longest-common-prefix split into (committed, tail)
  - System Audio Loopback capture via WASAPI (pyaudiowpatch)
"""
from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .local_ai import CONFIG_DIR, PROFILE, add_hotword, load_profile

log = logging.getLogger("features")

SHORTCUTS_FILE = CONFIG_DIR / "voice_shortcuts.json"
DEFAULT_SHORTCUTS = {
    "我的邮箱": "deadfire@linux.do",
    "我的仓库": "https://github.com/Dead0Fire/soninote-mic",
}


# ---------------------------------------------------------------- Voice Shortcuts
def load_shortcuts() -> dict[str, str]:
    if not SHORTCUTS_FILE.exists():
        return {}
    try:
        data = json.loads(SHORTCUTS_FILE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if isinstance(data, dict):
        return {str(k).strip(): str(v) for k, v in data.items() if str(k).strip()}
    if isinstance(data, list):
        out = {}
        for item in data:
            if isinstance(item, dict) and item.get("enabled", True):
                trig = str(item.get("trigger", "")).strip()
                if trig:
                    out[trig] = str(item.get("replacement", ""))
        return out
    return {}


def ensure_shortcuts_file() -> Path:
    if not SHORTCUTS_FILE.exists():
        SHORTCUTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SHORTCUTS_FILE.write_text(
            json.dumps(DEFAULT_SHORTCUTS, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return SHORTCUTS_FILE


def shortcut_triggers() -> list[str]:
    return list(load_shortcuts().keys())


def expand_shortcuts(text: str) -> str:
    shortcuts = load_shortcuts()
    if not text or not shortcuts:
        return text
    # Longest triggers first so multi-word triggers win over prefixes
    for trig in sorted(shortcuts, key=len, reverse=True):
        repl = shortcuts[trig]
        if re.fullmatch(r"[A-Za-z0-9 _-]+", trig):
            pat = r"(?<![A-Za-z0-9_])" + re.escape(trig) + r"(?![A-Za-z0-9_])"
            text = re.sub(pat, lambda _: repl, text, flags=re.IGNORECASE)
        else:
            text = text.replace(trig, repl)
    return text


# ---------------------------------------------------------------- Learn from Edits
_TOK_RE = re.compile(r"[A-Za-z0-9_.-]+|[\u4e00-\u9fff]|[^\s]")


def _tokenize(text: str) -> list[str]:
    return _TOK_RE.findall(text)


def learn_from_edit(original: str, corrected: str) -> list[tuple[str, str]]:
    """Diff `original` (last dictated text) vs `corrected` (user-edited text).
    Saves clean local substitutions into voice_profile.json[replacements] + hotwords.
    """
    orig = (original or "").strip()
    corr = (corrected or "").strip()
    if not orig or not corr or orig == corr:
        return []
    a, b = _tokenize(orig), _tokenize(corr)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if sm.ratio() < 0.4:  # totally different sentence, don't learn garbage
        return []
    learned: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        old_span = "".join(a[i1:i2]).strip("，。,.;；!！?？ ")
        new_span = "".join(b[j1:j2]).strip("，。,.;；!！?？ ")
        if not old_span or not new_span or old_span == new_span:
            continue
        if len(old_span) <= 12 and len(new_span) <= 16:
            learned.append((old_span, new_span))
    if not learned:
        return []
    data = load_profile()
    repls = data.setdefault("replacements", {})
    hot = data.setdefault("hotwords", [])
    data.setdefault("examples", [])
    for old_s, new_s in learned:
        repls[old_s] = new_s
        if new_s not in hot and len(new_s) >= 2:
            hot.append(new_s)
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROFILE)
    return learned


# ---------------------------------------------------------------- Live Preview Stabilizer
def split_stable_preview(prev_text: str, curr_text: str, committed: str) -> tuple[str, str]:
    """Advance committed prefix whenever consecutive previews agree, keeping tail live."""
    curr = (curr_text or "").strip()
    if not curr:
        return committed, ""
    if committed and not curr.startswith(committed):
        # Model revised earlier text; fall back to common prefix with prev_text
        committed = ""
    common = 0
    limit = min(len(prev_text), len(curr))
    while common < limit and prev_text[common] == curr[common]:
        common += 1
    # Keep at least 2 trailing chars un-committed while still speaking
    stable_end = max(len(committed), max(0, common - 2))
    new_committed = curr[:stable_end]
    tail = curr[stable_end:]
    return new_committed, tail


# ---------------------------------------------------------------- WASAPI System Audio Loopback
class SystemAudioCapture:
    """Records Windows speaker output (WASAPI Loopback) into 16kHz mono float32 chunks."""

    def __init__(self, on_pcm16k) -> None:
        self.on_pcm16k = on_pcm16k
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.device_name = ""

    def start(self) -> str:
        import pyaudiowpatch as pa
        p = pa.PyAudio()
        try:
            dev = p.get_default_wasapi_loopback()
            self.device_name = dev["name"]
            sr = int(dev["defaultSampleRate"])
            ch = max(1, int(dev["maxInputChannels"]))
            idx = int(dev["index"])
        finally:
            p.terminate()

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(idx, sr, ch), daemon=True, name="sys-audio-loopback"
        )
        self._thread.start()
        return self.device_name

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self, idx: int, sr: int, ch: int) -> None:
        import pyaudiowpatch as pa
        p = pa.PyAudio()
        frames_per_buf = max(256, int(sr * 0.04))  # 40ms chunks
        g = math.gcd(sr, 16000)
        up, down = 16000 // g, sr // g
        stream = None
        try:
            stream = p.open(
                format=pa.paFloat32, channels=ch, rate=sr, input=True,
                input_device_index=idx, frames_per_buffer=frames_per_buf,
            )
            while not self._stop.is_set():
                raw = stream.read(frames_per_buf, exception_on_overflow=False)
                pcm = np.frombuffer(raw, dtype=np.float32)
                if ch > 1:
                    pcm = pcm.reshape(-1, ch).mean(axis=1)
                if sr != 16000:
                    pcm = resample_poly(pcm, up, down).astype(np.float32)
                self.on_pcm16k(pcm)
        except Exception:
            log.exception("system audio loopback error")
        finally:
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            p.terminate()
