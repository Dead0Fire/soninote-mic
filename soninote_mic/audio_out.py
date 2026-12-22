"""Low-latency jitter buffer + Windows audio output (VB-Cable / speaker)."""
from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd


def find_virtual_cable_output() -> Optional[int]:
    """Auto-detect VB-Cable ('CABLE Input') output device index, preferring WASAPI."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    candidates: list[tuple[int, int, str]] = []
    for idx, dev in enumerate(devices):
        if dev["max_output_channels"] <= 0:
            continue
        name = dev["name"]
        low = name.lower()
        if "cable input" in low or "vb-audio virtual cable" in low:
            name_prio = 0 if "cable input" in low else 1
            if "16ch" in low.replace(" ", ""):
                name_prio += 2
            api_name = hostapis[dev["hostapi"]]["name"].lower()
            api_prio = 0 if "wasapi" in api_name else (1 if "directsound" in api_name else 2)
            candidates.append((name_prio * 10 + api_prio, idx, name))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def find_output_device(query: Optional[str]) -> Optional[int]:
    """Find output device by index, substring, or auto-detect VB-Cable."""
    if query is None:
        return find_virtual_cable_output()
    if query.lower() == "default":
        return None
    if query.isdigit():
        return int(query)
    q = query.lower()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    matches: list[tuple[int, int]] = []
    for idx, dev in enumerate(devices):
        if dev["max_output_channels"] > 0 and q in dev["name"].lower():
            api_name = hostapis[dev["hostapi"]]["name"].lower()
            prio = 0 if "wasapi" in api_name else (1 if "directsound" in api_name else 2)
            matches.append((prio, idx))
    if not matches:
        raise RuntimeError(f"未找到名称包含 '{query}' 的音频输出设备")
    matches.sort()
    return matches[0][1]


def list_output_devices() -> str:
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    lines = []
    for idx, dev in enumerate(devices):
        if dev["max_output_channels"] > 0:
            api = hostapis[dev["hostapi"]]["name"]
            lines.append(f"  [{idx:2d}] {dev['name']} ({api}, {dev['max_output_channels']}ch)")
    return "\n".join(lines)


class VirtualMicOutput:
    """Thread-safe ring-buffered audio output for streaming BLE audio to VB-Cable."""

    def __init__(
        self,
        device: Optional[int],
        sample_rate: int = 48000,
        target_buffer_ms: int = 120,
        max_buffer_ms: int = 320,
        wav_path: Optional[Path] = None,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self._target_samples = int(sample_rate * target_buffer_ms / 1000)
        self._max_samples = int(sample_rate * max_buffer_ms / 1000)
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._primed = False
        self._stream: Optional[sd.OutputStream] = None
        self.underruns = 0
        self.overruns = 0
        self._wav: Optional[wave.Wave_write] = None
        if wav_path is not None:
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            w = wave.open(str(wav_path), "wb")
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            self._wav = w

        # Determine channel count (VB-Cable is typically 2ch; duplicate mono to both)
        info = sd.query_devices(device, kind="output")
        self.device_name = info["name"]
        self.channels = 2 if info["max_output_channels"] >= 2 else 1

    def start(self) -> None:
        self._stream = sd.OutputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=480,  # 10 ms callback
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def push(self, mono_samples: np.ndarray) -> None:
        samples = np.asarray(mono_samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        if self._wav is not None:
            pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
            self._wav.writeframes(pcm16.tobytes())
        with self._lock:
            self._buf = np.concatenate((self._buf, samples))
            if self._buf.size > self._max_samples:
                # Trim oldest excess samples down to target latency to prevent drift buildup
                excess = self._buf.size - self._target_samples
                self._buf = self._buf[excess:]
                self.overruns += 1
            if not self._primed and self._buf.size >= self._target_samples:
                self._primed = True

    @property
    def buffer_ms(self) -> float:
        with self._lock:
            return self._buf.size * 1000.0 / self.sample_rate

    def _callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        with self._lock:
            if not self._primed or self._buf.size == 0:
                outdata.fill(0.0)
                if self._primed:
                    self.underruns += 1
                    self._primed = False
                return
            if self._buf.size >= frames:
                chunk = self._buf[:frames]
                self._buf = self._buf[frames:]
            else:
                # Smooth fade-out on partial underrun to avoid clicks
                avail = self._buf.size
                chunk = np.zeros(frames, dtype=np.float32)
                chunk[:avail] = self._buf
                fade = np.linspace(1.0, 0.0, min(avail, 64), dtype=np.float32)
                chunk[avail - fade.size : avail] *= fade
                self._buf = np.zeros(0, dtype=np.float32)
                self.underruns += 1
                self._primed = False

        if self.channels == 2:
            outdata[:, 0] = chunk
            outdata[:, 1] = chunk
        else:
            outdata[:, 0] = chunk

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self._wav is not None:
            try:
                self._wav.close()
            finally:
                self._wav = None
