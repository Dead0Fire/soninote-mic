"""Qwen3-ASR-1.7B HTTP service for soninote-mic voice input (Chinese / English).

POST /transcribe  (multipart: file=<wav/any audio>, optional: language, context)
  -> {"text": "...", "language": "Chinese", "seconds": 1.23}
GET  /health
"""
from __future__ import annotations

import io
import os
import re
import threading
import time

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from qwen_asr import Qwen3ASRModel

MODEL_DIR = os.environ.get("ASR_MODEL_DIR", os.path.expanduser("~/asr-server/Qwen3-ASR-1.7B"))
HOST = os.environ.get("ASR_HOST", "127.0.0.1")  # reach it via SSH tunnel
PORT = int(os.environ.get("ASR_PORT", "8765"))
TOKEN = os.environ.get("ASR_TOKEN", "")

app = FastAPI(title="soninote-asr")
_lock = threading.Lock()

print(f"Loading {MODEL_DIR} ...", flush=True)
_t0 = time.time()
model = Qwen3ASRModel.from_pretrained(
    MODEL_DIR,
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_inference_batch_size=4,
    max_new_tokens=256,
)
print(f"Model loaded in {time.time() - _t0:.1f}s", flush=True)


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
        item
        for item in (
            _normalize_text(part)
            for part in re.split(r"[,，、;；\n]+", context)
        )
        if item
    ]
    if not normalized or not items:
        return False
    remainder = normalized
    for item in sorted(items, key=len, reverse=True):
        remainder = remainder.replace(item, "")
    return not remainder


def _empty_hallucination(text: str) -> bool:
    normalized = _normalize_text(text)
    return bool(normalized) and len(normalized) <= 8 and all(
        char in "嗯啊呃额哦噢" for char in normalized
    )


def _transcribe_with_guard(
    audio: np.ndarray,
    sr: int,
    context: str,
    language: str,
) -> tuple[str, str]:
    result = model.transcribe(
        audio=(audio, sr),
        context=context,
        language=language or None,
    )[0]
    text = result.text.strip()
    result_language = result.language
    if _context_echo(text, context):
        retry = model.transcribe(
            audio=(audio, sr),
            context="",
            language=language or None,
        )[0]
        text = retry.text.strip()
        result_language = retry.language
    if _empty_hallucination(text):
        text = ""
    return text, result_language


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": os.path.basename(MODEL_DIR)}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    context: str = Form(""),
    token: str = Form(""),
) -> dict:
    if TOKEN and token != TOKEN:
        return {"error": "unauthorized"}
    audio, sr = _load_audio(await file.read())
    if audio.size < sr * 0.2:
        return {"text": "", "language": "", "seconds": 0.0}
    t0 = time.time()
    with _lock:
        text, result_language = _transcribe_with_guard(audio, sr, context, language)
    return {"text": text, "language": result_language, "seconds": round(time.time() - t0, 3)}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
