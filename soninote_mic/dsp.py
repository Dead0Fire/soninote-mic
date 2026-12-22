"""Real-time 48 kHz speech DSP pipeline for SoniNote BLE Opus audio.

Pipeline (all low-latency, 20 ms / 960-sample frame friendly):
1. 80 Hz 2nd-order Butterworth high-pass filter (removes rumble & handling noise)
2. Presence peaking EQ (+2.5 dB @ 3.0 kHz) to restore clarity on 16 kbps Opus
3. Overlap-add spectral Wiener denoiser with adaptive noise floor tracking
4. Speech-gated smooth AGC (targets -18 dBFS RMS without pumping background noise)
5. Soft-knee peak limiter (ceiling -1 dBFS)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


def _peaking_eq_sos(fs: float, f0: float, gain_db: float, q: float) -> np.ndarray:
    """Design a single biquad peaking EQ filter in scipy SOS format."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


@dataclass
class DspConfig:
    sample_rate: int = 48000
    enable_hpf: bool = True
    hpf_hz: float = 80.0
    enable_eq: bool = True
    eq_gain_db: float = 2.5
    enable_denoise: bool = True
    denoise_strength: float = 0.75   # 0.0..1.0
    denoise_floor_db: float = -16.0  # minimum gain in noise bins
    enable_agc: bool = True
    agc_target_db: float = -18.0
    agc_max_gain_db: float = 18.0
    agc_min_gain_db: float = -6.0
    agc_gate_db: float = -45.0       # only adapt gain above this RMS
    output_gain_db: float = 0.0      # extra user trim


class SpeechDsp:
    """Stateful real-time mono float32 audio processor."""

    def __init__(self, cfg: DspConfig | None = None) -> None:
        self.cfg = cfg or DspConfig()
        fs = float(self.cfg.sample_rate)

        # 1. High-pass filter
        self._hpf_sos = butter(2, self.cfg.hpf_hz / (fs * 0.5), btype="highpass", output="sos")
        self._hpf_zi = sosfilt_zi(self._hpf_sos) * 0.0

        # 2. Presence EQ (3 kHz)
        self._eq_sos = _peaking_eq_sos(fs, f0=3000.0, gain_db=self.cfg.eq_gain_db, q=1.0)
        self._eq_zi = sosfilt_zi(self._eq_sos) * 0.0

        # 3. Overlap-add spectral denoiser (50% overlap Hann window, hop=480 -> 10 ms)
        self._hop = 480
        self._win_len = self._hop * 2  # 960 samples = 20 ms
        self._nfft = 1024
        self._window = np.hanning(self._win_len).astype(np.float32)
        self._in_buf = np.zeros(self._win_len, dtype=np.float32)
        self._ola_buf = np.zeros(self._win_len, dtype=np.float32)
        self._noise_psd: np.ndarray | None = None
        self._prev_gain = np.ones(self._nfft // 2 + 1, dtype=np.float32)
        self._min_gain = float(10.0 ** (self.cfg.denoise_floor_db / 20.0))

        # 4. Smooth speech-gated AGC
        self._agc_gain_db = 0.0
        self._target_rms = float(10.0 ** (self.cfg.agc_target_db / 20.0))
        self._gate_rms = float(10.0 ** (self.cfg.agc_gate_db / 20.0))

        self.last_rms_db = -90.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Process a 1D float32 mono chunk (typically 960 samples = 20 ms)."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x

        # 1. High-pass
        if self.cfg.enable_hpf:
            y, self._hpf_zi = sosfilt(self._hpf_sos, x.astype(np.float64), zi=self._hpf_zi)
            x = y.astype(np.float32)

        # 2. Spectral denoiser (processes in 480-sample hops)
        if self.cfg.enable_denoise:
            x = self._denoise(x)

        # 3. Speech presence EQ
        if self.cfg.enable_eq and abs(self.cfg.eq_gain_db) > 0.05:
            y, self._eq_zi = sosfilt(self._eq_sos, x.astype(np.float64), zi=self._eq_zi)
            x = y.astype(np.float32)

        # 4. Speech-gated AGC
        if self.cfg.enable_agc:
            rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            if rms > self._gate_rms:
                desired_db = 20.0 * math.log10(self._target_rms / rms)
                desired_db = max(self.cfg.agc_min_gain_db, min(self.cfg.agc_max_gain_db, desired_db))
                # Faster attack (turning down loud peaks), gentler release (bringing up quiet speech)
                alpha = 0.25 if desired_db < self._agc_gain_db else 0.06
                self._agc_gain_db += alpha * (desired_db - self._agc_gain_db)
            gain_lin = 10.0 ** ((self._agc_gain_db + self.cfg.output_gain_db) / 20.0)
            x = x * float(gain_lin)
        elif abs(self.cfg.output_gain_db) > 0.05:
            x = x * float(10.0 ** (self.cfg.output_gain_db / 20.0))

        # 5. Soft-knee peak limiter (ceiling ~ -1 dBFS = 0.891)
        ceiling = 0.891
        peak = float(np.max(np.abs(x)))
        if peak > ceiling:
            x = ceiling * np.tanh(x / ceiling)

        rms_out = float(np.sqrt(np.mean(x * x) + 1e-12))
        self.last_rms_db = max(-90.0, 20.0 * math.log10(rms_out))
        return x.astype(np.float32)

    def _denoise(self, x: np.ndarray) -> np.ndarray:
        hop = self._hop
        out = np.empty_like(x)
        pos = 0
        n = x.size
        while pos + hop <= n:
            chunk = x[pos : pos + hop]
            # Shift input buffer
            self._in_buf[:-hop] = self._in_buf[hop:]
            self._in_buf[-hop:] = chunk

            windowed = self._in_buf * self._window
            spec = np.fft.rfft(windowed, n=self._nfft)
            mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

            if self._noise_psd is None:
                self._noise_psd = mag2.copy()
            else:
                # Asymmetric noise floor tracking: tracks down quickly, rises slowly only when close to floor
                is_noise = mag2 < (self._noise_psd * 2.5)
                alpha_up = 0.02
                alpha_down = 0.15
                updated = np.where(
                    mag2 < self._noise_psd,
                    self._noise_psd * (1.0 - alpha_down) + mag2 * alpha_down,
                    np.where(
                        is_noise,
                        self._noise_psd * (1.0 - alpha_up) + mag2 * alpha_up,
                        self._noise_psd,
                    ),
                )
                self._noise_psd = updated.astype(np.float32)

            # Wiener-like gain with over-subtraction controlled by denoise_strength
            over_sub = 1.0 + 1.5 * self.cfg.denoise_strength
            snr_post = mag2 / (self._noise_psd * over_sub + 1e-10)
            gain = np.clip((snr_post - 0.5) / (snr_post + 0.5), self._min_gain, 1.0)
            # Temporal smoothing to avoid musical noise
            gain = 0.65 * self._prev_gain + 0.35 * gain
            self._prev_gain = gain

            clean = np.fft.irfft(spec * gain, n=self._nfft)[: self._win_len].astype(np.float32)
            # Overlap-add (Hann 50% overlap sums to 1.0)
            self._ola_buf += clean
            out[pos : pos + hop] = self._ola_buf[:hop]
            self._ola_buf[:-hop] = self._ola_buf[hop:]
            self._ola_buf[-hop:] = 0.0
            pos += hop

        if pos < n:
            out[pos:] = x[pos:]
        return out
