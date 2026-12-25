"""Fast ASR HTTP service for soninote-mic voice input (Chinese / English).

Default backend (`ASR_BACKEND=cohere_fast`):
  Cohere-Transcribe-2.0 (2B) with GPU Mel + Bucketed FP16 CUDA-Graph Encoder
  + Custom C++/CUDA W8A8 (__dp4a) + CUDA-Graph Decoder (~116ms avg on Jetson Orin,
  36% lower CER than Qwen3-ASR-1.7B without hotwords).

Fallback backends:
  ASR_BACKEND=qwen_fast  -> Custom CUDA W8A8 + DFlash-32k Qwen3-ASR-1.7B
  ASR_BACKEND=pytorch    -> Original HuggingFace/PyTorch Qwen3-ASR-1.7B

POST /transcribe  (multipart: file=<wav/any audio>, optional: language, context, preview)
  -> {"text": "...", "language": "Chinese", "seconds": 0.12}
GET  /health
"""
from __future__ import annotations

import ctypes
import io
import math
import os
import re
import sys
import threading
import time

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from scipy.signal import resample_poly

BACKEND = os.environ.get("ASR_BACKEND", "cohere_fast").lower()
COHERE_PKGS = os.environ.get("COHERE_PKGS", os.path.expanduser("~/.venvs/cohere-pkgs"))
if BACKEND == "cohere_fast" and os.path.isdir(COHERE_PKGS) and COHERE_PKGS not in sys.path:
    sys.path.insert(0, COHERE_PKGS)

COHERE_MODEL_DIR = os.environ.get("COHERE_MODEL_DIR", os.path.expanduser("~/models/cohere-transcribe-2.0"))
COHERE_PREC = os.environ.get("ASR_COHERE_PREC", "w8").lower()
COHERE_LIB = os.environ.get(
    "COHERE_FAST_LIB",
    os.path.expanduser(f"~/fast-cohere-asr/libcohere2_{COHERE_PREC}.so"),
)
COHERE_BIN = os.environ.get(
    "COHERE_FAST_BIN",
    os.path.expanduser(f"~/fast-cohere-asr/cohere2_dec_{COHERE_PREC}.bin"),
)
COHERE_MODE = os.environ.get("ASR_COHERE_MODE", "clean").lower()

MODEL_DIR = os.environ.get("ASR_MODEL_DIR", os.path.expanduser("~/asr-server/Qwen3-ASR-1.7B"))
FAST_LIB = os.environ.get("ASR_FAST_LIB", os.path.expanduser("~/fast-qwen3-asr/libqwen3_df32k.so"))
FAST_BIN = os.environ.get("ASR_FAST_BIN", os.path.expanduser("~/fast-qwen3-asr/qwen3_asr_1.7b_dflash32k_w8.bin"))

HOST = os.environ.get("ASR_HOST", "127.0.0.1")
PORT = int(os.environ.get("ASR_PORT", "8765"))
TOKEN = os.environ.get("ASR_TOKEN", "")

app = FastAPI(title="soninote-asr")
_lock = threading.Lock()
_wait_lock = threading.Lock()
_final_waiting = 0
_engine = None


# ---------------------------------------------------------------------------
# Smart energy-valley chunker (never splits mid-word on long recordings)
# ---------------------------------------------------------------------------
def _split_audio_smart(
    audio: np.ndarray,
    sr: int = 16000,
    target_s: float = 30.0,
    max_s: float = 34.0,
    search_s: float = 6.0,
) -> list[np.ndarray]:
    """Split long 16kHz audio at the quietest sustained silence valley near target_s."""
    total = audio.size
    max_samples = int(max_s * sr)
    if total <= max_samples:
        return [audio]

    target_samples = int(target_s * sr)
    search_samples = int(search_s * sr)
    frame = int(0.025 * sr)  # 25 ms frame
    smooth = 5               # 125 ms sustained silence window
    chunks: list[np.ndarray] = []
    idx = 0

    while idx < total:
        if total - idx <= max_samples:
            seg = audio[idx:total]
            if seg.size >= int(0.2 * sr):
                chunks.append(seg)
            break

        s_start = max(idx + int(8.0 * sr), idx + target_samples - search_samples)
        s_end = min(total, idx + max_samples)
        window = audio[s_start:s_end]
        n_frames = window.size // frame
        if n_frames <= smooth:
            split = min(total, idx + target_samples)
        else:
            frames = window[: n_frames * frame].reshape(n_frames, frame)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            kernel = np.ones(smooth, dtype=np.float32) / smooth
            smoothed = np.convolve(rms, kernel, mode="valid")
            # Slightly prefer split points closer to target_s when silence ties
            center_frame = max(0, min(smoothed.size - 1, (idx + target_samples - s_start) // frame - smooth // 2))
            dist_penalty = 1.0 + 0.08 * np.abs(np.arange(smoothed.size) - center_frame) / max(1, smoothed.size)
            best_f = int(np.argmin(smoothed * dist_penalty)) + smooth // 2
            split = s_start + best_f * frame + frame // 2

        split = max(idx + int(1.0 * sr), min(split, total))
        chunks.append(audio[idx:split])
        idx = split

    return chunks


# ---------------------------------------------------------------------------
# FastCohere2ASR (GPU Mel + Bucketed FP16 CUDA-Graph Encoder + CUDA W8/W4 Decoder)
# ---------------------------------------------------------------------------
_COHERE_PROMPTS = {
    ("zh", "clean"): [13764, 7, 4, 5, 222, 50],
    ("zh", "verbatim"): [13764, 7, 4, 5, 221, 50],
    ("en", "clean"): [13764, 7, 4, 5, 222, 62],
    ("en", "verbatim"): [13764, 7, 4, 5, 221, 62],
    ("auto", "clean"): [13764, 7, 4, 5, 222, 21],
    ("auto", "verbatim"): [13764, 7, 4, 5, 221, 21],
}


def _map_cohere_lang(language: str) -> tuple[str, str]:
    low = (language or "").strip().lower()
    if low in ("chinese", "zh", "zh-cn", "mandarin"):
        return "zh", "Chinese"
    if low in ("english", "en", "en-us"):
        return "en", "English"
    return "auto", "auto"


def _normalize_cjk_punct(text: str) -> str:
    """Convert half-width punctuation in CJK sentences to full-width Chinese punctuation."""
    if not text or not re.search(r"[\u4e00-\u9fff]", text):
        return text
    # Convert comma/question/exclamation/semicolon when touching CJK
    for half_p, full_p in ((",", "，"), ("?", "？"), ("!", "！"), (";", "；")):
        esc = re.escape(half_p)
        text = re.sub(rf"(?<=[\u4e00-\u9fff])\s*{esc}\s*", full_p, text)
        text = re.sub(rf"\s*{esc}\s*(?=[\u4e00-\u9fff])", full_p, text)
    # Also convert comma between non-digit-pair clause boundary in CJK-dominant sentences (e.g. "调到32,learning")
    text = re.sub(r"(?<=[A-Za-z0-9])\s*,\s*(?=[A-Za-z])", "，", text)
    # Colon after CJK (avoid breaking URLs like http:// or time like 12:30)
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s*:\s*(?!//)", "：", text)
    return text.strip()


class FastCohere2ASR:
    """Cohere-Transcribe-2.0 with GPU Mel + Bucketed FP16 CUDA Graph Encoder + Custom CUDA W8/W4 Decoder."""

    model_name = "cohere-transcribe-2.0"

    def __init__(self) -> None:
        from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

        t0 = time.time()
        self.lib = ctypes.CDLL(COHERE_LIB)
        self.lib.cohere_create.argtypes = [ctypes.c_char_p]
        self.lib.cohere_create.restype = ctypes.c_void_p
        self.lib.cohere_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.cohere_decode.restype = ctypes.c_int
        self.eng = self.lib.cohere_create(COHERE_BIN.encode("utf-8"))
        if not self.eng:
            raise RuntimeError(f"Failed to load Cohere CUDA engine from {COHERE_BIN}")

        self.proc = AutoProcessor.from_pretrained(COHERE_MODEL_DIR)
        full = CohereAsrV2ForConditionalGeneration.from_pretrained(
            COHERE_MODEL_DIR, dtype=torch.float16, device_map="cpu", use_kernels=False
        )
        self.encoder = full.model.encoder.to("cuda:0").eval()
        del full
        torch.cuda.empty_cache()

        self.mel_filters = self.proc.feature_extractor.mel_filters.to("cuda:0", dtype=torch.float32)
        self.hann_win = torch.hann_window(400, periodic=False, device="cuda:0", dtype=torch.float32)

        # Bucketed CUDA Graphs sharing ONE memory pool covering 0..20.5s (99% of dictation & previews);
        # rare >20.5s chunks fall back seamlessly to eager FP16 without holding 35s graph buffers in RAM.
        self.buckets = (256, 512, 768, 1024, 1536, 2048)
        self.graphs = {}
        graph_pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode():
            s = torch.cuda.Stream()
            for B in reversed(self.buckets):
                sf_buf = torch.zeros((1, B, 128), device="cuda:0", dtype=torch.float16)
                sm_buf = torch.ones((1, B), device="cuda:0", dtype=torch.bool)
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _ = self.encoder(sf_buf, attention_mask=sm_buf)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=graph_pool):
                    out = self.encoder(sf_buf, attention_mask=sm_buf)
                    so_buf = out.last_hidden_state
                    som_buf = out.attention_mask
                self.graphs[B] = (g, sf_buf, sm_buf, so_buf, som_buf)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(
            f"FastCohere2ASR ({COHERE_PREC}, mode={COHERE_MODE}) loaded + {len(self.buckets)} graphs in {time.time() - t0:.2f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _gpu_mel(self, wav_16k: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(np.ascontiguousarray(wav_16k, dtype=np.float32)).to("cuda:0")
        n = wav.shape[0]
        if n > 1:
            wav = torch.cat([wav[:1], wav[1:] - 0.97 * wav[:-1]], dim=0)
        stft = torch.stft(
            wav.unsqueeze(0), 512, hop_length=160, win_length=400,
            window=self.hann_win, return_complex=True, pad_mode="constant",
        )
        mag = stft.real.pow(2) + stft.imag.pow(2)
        mel = torch.log(self.mel_filters @ mag + 2**-24).permute(0, 2, 1)
        flen = max(2, n // 160)
        mel = mel[:, :flen, :]
        mean = mel.mean(dim=1, keepdim=True)
        var = ((mel - mean) ** 2).sum(dim=1, keepdim=True) / max(1, flen - 1)
        mel = (mel - mean) / (torch.sqrt(var) + 1e-5)
        return mel.to(torch.float16)

    @torch.inference_mode()
    def _transcribe_chunk(self, wav_16k: np.ndarray, lang_code: str) -> str:
        if wav_16k.size < 3200 or float(np.sqrt(np.mean(wav_16k * wav_16k))) < 1e-4:
            return ""
        mel = self._gpu_mel(wav_16k)
        T = mel.shape[1]
        B = next((b for b in self.buckets if b >= T), None)
        if B is not None:
            g, sf_buf, sm_buf, so_buf, som_buf = self.graphs[B]
            sf_buf.zero_()
            sm_buf.zero_()
            sf_buf[:, :T, :] = mel
            sm_buf[:, :T] = True
            g.replay()
            valid_T = int(som_buf.sum().item())
            enc_out = so_buf[0, :valid_T, :].contiguous()
        else:
            mask = torch.ones((1, T), device="cuda:0", dtype=torch.bool)
            out = self.encoder(mel, attention_mask=mask)
            enc_out = out.last_hidden_state[0].contiguous()
            valid_T = enc_out.shape[0]
        torch.cuda.synchronize()

        pids = _COHERE_PROMPTS.get((lang_code, COHERE_MODE), _COHERE_PROMPTS[("zh", "clean")])
        p_arr = (ctypes.c_int32 * len(pids))(*pids)
        out_arr = (ctypes.c_int32 * 448)()
        cross_ms, dec_ms = ctypes.c_double(), ctypes.c_double()
        n = self.lib.cohere_decode(
            self.eng, ctypes.c_void_p(enc_out.data_ptr()), valid_T,
            p_arr, len(pids), 448, out_arr, ctypes.byref(cross_ms), ctypes.byref(dec_ms),
        )
        text = self.proc.tokenizer.decode([out_arr[i] for i in range(n)], skip_special_tokens=True).strip()
        return _normalize_cjk_punct(text)

    def transcribe_audio(self, audio: np.ndarray, sr: int, context: str, language: str) -> tuple[str, str]:
        if sr != 16000:
            g = math.gcd(sr, 16000)
            audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
        lang_code, lang_label = _map_cohere_lang(language)
        chunks = _split_audio_smart(audio, sr=16000, target_s=30.0, max_s=34.0, search_s=6.0)
        parts = []
        for seg in chunks:
            t = self._transcribe_chunk(seg, lang_code)
            if t:
                parts.append(t)
        return "".join(parts), lang_label


# ---------------------------------------------------------------------------
# Fallback: FastCudaASR (Qwen3-ASR-1.7B W8A8 + DFlash-32k) & PyTorchASR
# ---------------------------------------------------------------------------
class FastCudaASR:
    """Custom C++/CUDA W8A8-Fused + INT8 Tensor Core Prefill + CUDA Graph Qwen3-ASR-1.7B."""

    model_name = "Qwen3-ASR-1.7B"

    def __init__(self) -> None:
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
        from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor

        t0 = time.time()
        self.lib = ctypes.CDLL(FAST_LIB)
        self.lib.engine_create.argtypes = [ctypes.c_char_p]
        self.lib.engine_create.restype = ctypes.c_void_p
        self.lib.engine_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.engine_decode.restype = ctypes.c_int
        self.eng = self.lib.engine_create(FAST_BIN.encode("utf-8"))

        self.proc = Qwen3ASRProcessor.from_pretrained(MODEL_DIR, fix_mistral_regex=True)
        full = Qwen3ASRForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="cpu")
        self.audio_tower = full.thinker.audio_tower.to("cuda:0").eval()
        self.embed_tokens = full.thinker.model.embed_tokens.to("cuda:0").eval()
        self.audio_token_id = full.thinker.config.audio_token_id
        del full
        torch.cuda.empty_cache()

        self.mel_filters = torch.from_numpy(self.proc.feature_extractor.mel_filters).to("cuda:0", dtype=torch.float32)
        self.hann_win = torch.hann_window(400, device="cuda:0", dtype=torch.float32)
        print(f"FastCudaASR loaded in {time.time() - t0:.2f}s", flush=True)

    @torch.inference_mode()
    def _gpu_mel(self, wav_16k: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(wav_16k).to("cuda:0", dtype=torch.float32)
        stft = torch.stft(wav, n_fft=400, hop_length=160, window=self.hann_win, return_complex=True)
        magnitudes = stft[..., :-1].abs().pow(2)
        mel = self.mel_filters.T @ magnitudes
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.to(torch.bfloat16)

    @torch.inference_mode()
    def _transcribe_chunk(self, wav_16k: np.ndarray, context: str, language: str) -> tuple[str, str]:
        mel = self._gpu_mel(wav_16k)
        feat_len = torch.tensor([mel.shape[1]], device="cuda:0", dtype=torch.long)
        audio_embeds = self.audio_tower(mel, feature_lens=feat_len).last_hidden_state.to(torch.bfloat16)
        t_aud = audio_embeds.shape[0]
        msgs = [
            {"role": "system", "content": context or ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        if language:
            prompt = prompt + f"language {language}<asr_text>"
        prompt = prompt.replace("<|audio_pad|>", "<|audio_pad|>" * t_aud, 1)
        ids = self.proc.tokenizer.encode(prompt, add_special_tokens=False)
        input_ids = torch.tensor(ids, device="cuda:0", dtype=torch.long)
        embeds = self.embed_tokens(input_ids).to(torch.bfloat16)
        embeds[input_ids == self.audio_token_id] = audio_embeds
        embeds_f16 = embeds.to(torch.float16).contiguous()
        torch.cuda.synchronize()

        out_ids = (ctypes.c_int32 * 256)()
        pre_ms, dec_ms, rounds = ctypes.c_double(), ctypes.c_double(), ctypes.c_int()
        n = self.lib.engine_decode(
            self.eng, ctypes.c_void_p(embeds_f16.data_ptr()), embeds_f16.shape[0], 1,
            256, 1, out_ids, ctypes.byref(pre_ms), ctypes.byref(dec_ms), ctypes.byref(rounds),
        )
        raw = self.proc.tokenizer.decode([out_ids[i] for i in range(n)], skip_special_tokens=True).strip()
        m = re.match(r"^language\s+(\w+)\s*(?:<asr_text>)?\s*(.*)$", raw, flags=re.S)
        if m:
            return m.group(2).strip(), m.group(1)
        return raw, language or "Chinese"

    def transcribe_audio(self, audio: np.ndarray, sr: int, context: str, language: str) -> tuple[str, str]:
        if sr != 16000:
            g = math.gcd(sr, 16000)
            audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
        chunks = _split_audio_smart(audio, sr=16000, target_s=26.0, max_s=29.0, search_s=5.0)
        parts, lang = [], language or "Chinese"
        for seg in chunks:
            t, l = self._transcribe_chunk(seg, context, language)
            if t:
                parts.append(t)
            lang = l
        return "".join(parts), lang


class PyTorchASR:
    model_name = "Qwen3-ASR-1.7B"

    def __init__(self) -> None:
        from qwen_asr import Qwen3ASRModel
        t0 = time.time()
        self.mdl = Qwen3ASRModel.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0",
            max_inference_batch_size=4, max_new_tokens=256,
        )
        print(f"PyTorchASR loaded in {time.time() - t0:.1f}s", flush=True)

    def transcribe_audio(self, audio: np.ndarray, sr: int, context: str, language: str) -> tuple[str, str]:
        r = self.mdl.transcribe(audio=(audio, sr), context=context, language=language or None)[0]
        return r.text.strip(), r.language


def _get_engine():
    global _engine
    if _engine is None:
        if BACKEND == "cohere_fast" and os.path.isfile(COHERE_LIB) and os.path.isfile(COHERE_BIN):
            _engine = FastCohere2ASR()
        elif BACKEND in ("fast", "qwen_fast") and os.path.isfile(FAST_LIB) and os.path.isfile(FAST_BIN):
            _engine = FastCudaASR()
        else:
            _engine = PyTorchASR()
    return _engine


def _load_audio(raw: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def _normalize_text(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _context_echo(text: str, context: str) -> bool:
    normalized = _normalize_text(text)
    items = [
        item for item in (_normalize_text(part) for part in re.split(r"[,，、;；\n]+", context)) if item
    ]
    if not normalized or not items:
        return False
    remainder = normalized
    for item in sorted(items, key=len, reverse=True):
        remainder = remainder.replace(item, "")
    return not remainder


def _empty_hallucination(text: str) -> bool:
    normalized = _normalize_text(text)
    return bool(normalized) and len(normalized) <= 8 and all(char in "嗯啊呃额哦噢" for char in normalized)


def _strip_trailing_context_echo(text: str, context: str) -> str:
    if not text or not context:
        return text
    items = [it.strip() for it in re.split(r"[,，、;；\n]+", context) if it.strip()]
    if len(items) < 2:
        return text
    norm_items = {_normalize_text(it) for it in items}
    norm_items.discard("")
    m = re.search(r"([。！？!?]\s*)([^。！？!?]+)[。！？!?.，,；;\s]*$", text)
    if m:
        parts = [_normalize_text(x) for x in re.split(r"[,，、;；\s]+", m.group(2).strip())]
        parts = [x for x in parts if x]
        if len(parts) >= 2 and all(x in norm_items for x in parts):
            return text[: m.start(1) + len(m.group(1).rstrip())].strip()
    return text


def _transcribe_with_guard(audio: np.ndarray, sr: int, context: str, language: str) -> tuple[str, str]:
    eng = _get_engine()
    text, result_language = eng.transcribe_audio(audio, sr, context, language)
    if context:
        if _context_echo(text, context):
            text, result_language = eng.transcribe_audio(audio, sr, "", language)
        else:
            text = _strip_trailing_context_echo(text, context)
    if _empty_hallucination(text):
        text = ""
    return text, result_language


@app.on_event("startup")
async def _warmup_on_startup() -> None:
    # Run on the SAME event-loop thread as `async def transcribe` so CUDA Graphs + cuBLAS stay thread-local!
    try:
        eng = _get_engine()
        with _lock:
            eng.transcribe_audio(np.zeros(8000, dtype=np.float32), 16000, "", "Chinese")
    except Exception as exc:
        print(f"Warmup warning: {exc}", flush=True)


@app.get("/health")
def health() -> dict:
    model_name = _engine.model_name if _engine is not None else (
        "cohere-transcribe-2.0" if BACKEND == "cohere_fast" else os.path.basename(MODEL_DIR)
    )
    return {
        "ok": True,
        "model": model_name,
        "backend": BACKEND,
        "loaded": _engine is not None,
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    context: str = Form(""),
    token: str = Form(""),
    preview: str = Form(""),
) -> dict:
    global _final_waiting
    if TOKEN and token != TOKEN:
        return {"error": "unauthorized"}
    audio, sr = _load_audio(await file.read())
    if audio.size < sr * 0.2:
        return {"text": "", "language": "", "seconds": 0.0}

    is_preview = preview.strip().lower() in ("1", "true", "yes")
    t0 = time.time()

    if is_preview:
        # Never block or queue behind an active inference or waiting final request!
        if _final_waiting > 0 or not _lock.acquire(blocking=False):
            return {"text": "", "language": "", "seconds": 0.0, "skipped": True}
        try:
            text, result_language = _transcribe_with_guard(audio, sr, context, language)
        finally:
            _lock.release()
    else:
        with _wait_lock:
            _final_waiting += 1
        try:
            with _lock:
                text, result_language = _transcribe_with_guard(audio, sr, context, language)
        finally:
            with _wait_lock:
                _final_waiting -= 1

    return {"text": text, "language": result_language, "seconds": round(time.time() - t0, 3)}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
