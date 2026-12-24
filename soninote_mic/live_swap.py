"""Real-time typing transposition corrector (works with Microsoft Pinyin preedit AND English).

Watches letter keystrokes in a tiny per-word buffer.
When you type a high-confidence adjacent-letter swap (e.g. `lain` -> `lian`, `nihoa` -> `nihao`,
`teh` -> `the`) and either:
  - pause briefly (~220 ms) while looking at wrong IME candidates (won't fire mid-word like `bainian`), OR
  - press Space / Enter / punctuation (in English mode),
it sends real virtual-key Backspaces + corrected letters via SendInput so Microsoft Pinyin updates
its candidate bar live (`lain` -> `lian` -> 连/脸/练).

Synthetic keystrokes are tagged with `MAGIC_EXTRA` so the hook ignores its own output.
"""
from __future__ import annotations

import ctypes
import logging
import threading
import time
from ctypes import wintypes

from pynput import keyboard

from . import swapfix

log = logging.getLogger("live_swap")

MAGIC_EXTRA = 0x534E4F54  # "SNOT"
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_BACK = 0x08
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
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


def send_vk_replace(n_back: int, text: str) -> None:
    """Send real VK_BACK + ASCII letter VK events so Windows IME preedit updates live."""
    vks = [VK_BACK] * n_back + [ord(ch.upper()) for ch in text if "a" <= ch.lower() <= "z"]
    events = (INPUT * (len(vks) * 2))()
    for i, vk in enumerate(vks):
        for j, flags in enumerate((0, KEYEVENTF_KEYUP)):
            ev = events[i * 2 + j]
            ev.type = INPUT_KEYBOARD
            ev.u.ki = KEYBDINPUT(vk, 0, flags, 0, MAGIC_EXTRA)
    _user32.SendInput(len(events), events, ctypes.sizeof(INPUT))


class LiveSwapCorrector:
    def __init__(self, on_fix=None, pause_sec: float = 0.24) -> None:
        self.enabled = True
        self.on_fix = on_fix
        self.pause_sec = pause_sec
        self._lock = threading.Lock()
        self._buf: list[str] = []
        self._timer: threading.Timer | None = None
        self._last_fix_ts = 0.0
        self._listener = keyboard.Listener(win32_event_filter=self._filter)
        self._listener.start()

    def stop(self) -> None:
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
        try:
            self._listener.stop()
        except Exception:
            pass

    def _clear_locked(self) -> None:
        self._buf.clear()
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _schedule_locked(self) -> None:
        if self._timer:
            self._timer.cancel()
        word = "".join(self._buf)
        if not (3 <= len(word) <= 18):
            return
        self._timer = threading.Timer(self.pause_sec, self._try_fix, args=(word,))
        self._timer.daemon = True
        self._timer.start()

    def _try_fix(self, expected: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            current = "".join(self._buf)
            if current != expected:
                return
        # Skip if any modifier key is currently held
        if any(_user32.GetAsyncKeyState(k) & 0x8000 for k in (0x11, 0x12, 0x5B, 0x5C)):
            return
        fixed = swapfix.best(expected, {})
        if not fixed or fixed.lower() == expected.lower():
            return
        # Only auto-fix lowercase typing (avoid clobbering ALLCAPS acronyms or CamelCase identifiers)
        if not expected.islower():
            return
        with self._lock:
            if "".join(self._buf) != expected:
                return
            self._buf = list(fixed.lower())
            self._last_fix_ts = time.monotonic()
        send_vk_replace(len(expected), fixed.lower())
        log.info("live swap: %s -> %s", expected, fixed.lower())
        if self.on_fix:
            self.on_fix(expected, fixed.lower())

    def _filter(self, msg, data):
        if msg not in (WM_KEYDOWN, WM_SYSKEYDOWN):
            return True
        if getattr(data, "dwExtraInfo", 0) == MAGIC_EXTRA:
            return True
        if not self.enabled:
            return True

        vk = data.vkCode
        # Ctrl / Alt / Win held -> shortcut, clear buffer
        if any(_user32.GetAsyncKeyState(k) & 0x8000 for k in (0x11, 0x12, 0x5B, 0x5C)):
            with self._lock:
                self._clear_locked()
            return True

        with self._lock:
            if 0x41 <= vk <= 0x5A:  # A-Z
                shift = bool(_user32.GetAsyncKeyState(0x10) & 0x8000)
                ch = chr(vk) if shift else chr(vk + 32)
                self._buf.append(ch)
                if len(self._buf) > 24:
                    self._clear_locked()
                else:
                    self._schedule_locked()
            elif vk == VK_BACK:
                if self._buf:
                    self._buf.pop()
                if self._timer:
                    self._timer.cancel()
                    self._timer = None
                # Don't immediately re-fix if user pressed Backspace right after a fix
            elif vk in (0x10, 0xA0, 0xA1):  # Shift alone
                pass
            else:
                # Space, Enter, digits (candidate selection), punctuation, arrows -> new word
                self._clear_locked()
        return True
