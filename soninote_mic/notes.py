"""Local audio inbox. Keep original transcripts even if the editor is offline."""
import json
import math
import os
import re
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from scipy.signal import resample_poly

from .itn import polish_text
from .voice_input import CONFIG_DIR, ROOT, correct_text, is_context_echo, profile, strip_trailing_context_echo, to_wav_bytes

INBOX = Path(os.environ["LOCALAPPDATA"]) / "SoniNote" / "inbox"
_TLS = threading.local()


def client():
    config = json.loads((CONFIG_DIR / "voice_service.json").read_text(encoding="utf-8-sig"))
    session = requests.Session()
    session.trust_env = False
    session.verify = str(CONFIG_DIR / config["certificate"])
    session.headers["Authorization"] = "Bearer " + (CONFIG_DIR / config["token_file"]).read_text().strip()
    return session, config["server"].rstrip("/")


def _cached_client():
    """Per-thread persistent HTTPS session to avoid repeated TLS handshakes on live previews."""
    cfg_path = CONFIG_DIR / "voice_service.json"
    mtime = cfg_path.stat().st_mtime
    cached = getattr(_TLS, "client", None)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]
    if cached:
        try:
            cached[1].close()
        except Exception:
            pass
    session, base = client()
    _TLS.client = (mtime, session, base)
    return session, base


def share_markers():
    """Exchange only microphone session timestamps so the other PC skips them."""
    try:
        session, base = client()
        local = {p.stem for p in INBOX.glob("*.live") if re.fullmatch(r"\d{8}-\d{6}", p.stem)}
        stamps = sorted(local)
        with session:
            for start in range(0, max(1, len(stamps)), 2000):
                result = session.post(base + "/microphone-sessions", json=stamps[start:start+2000], timeout=(1.5, 3))
                result.raise_for_status()
            for stamp in set(result.json()) - local:
                if re.fullmatch(r"[0-9]{8}-[0-9]{6}", stamp):
                    (INBOX / (stamp + ".live")).touch()
        return True
    except (OSError, ValueError, KeyError, requests.RequestException):
        return False


def clean(text):
    text = re.sub(r"[\r\n\x00-\x1f]+", " ", text.strip())
    text = polish_text(text)
    # Strip leading hesitation fillers ("啊，就是...", "嗯，那个...", "呃...")
    text = re.sub(r"^(?:(?:嗯+|呃+|额+|啊+|哦+|喔+|那个|就是说|就是)[，、, ]*)+", "", text)
    # Strip inline isolated hesitation syllables surrounded by commas/spaces
    text = re.sub(r"([，。！？、,；;])\s*(?:(?:嗯+|呃+|额+|啊+)[，、, ]+)+", r"\1", text)
    text = re.sub(r"(?<=[，、,])\s*(?:嗯+|呃+|额+|那个|就是说)\s*(?=[，、,])", "", text)
    # Collapse immediate repeated filler words / short stutters
    text = re.sub(r"(然后|就是|我想|这个|那个|所以)(?:[，, ]*\1)+", r"\1", text)
    # Clean duplicated/orphaned punctuation after deletions
    text = re.sub(r"([，、,])\s*[，、,]+", r"\1", text)
    text = re.sub(r"([。！？])\s*[，、,]+", r"\1", text)
    text = re.sub(r"^[，、,；;\s]+", "", text)
    return " ".join(text.splitlines()).strip()


def _hotword_context() -> str:
    """Read user hotwords from CONFIG_DIR/phrases.txt (one per line, '#' comments)."""
    path = CONFIG_DIR / "phrases.txt"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return ""
    cached = getattr(_hotword_context, "_cache", None)
    if cached and cached[0] == mtime:
        return cached[1]
    words = []
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in words:
            words.append(line)
    ctx = "，".join(words[:80])
    _hotword_context._cache = (mtime, ctx)
    return ctx


def transcribe(audio, preview: bool = False):
    session, base = _cached_client()
    timeout = (1.5, 4.0) if preview else (1.5, 90.0)
    data = {"language": "Chinese", "context": _hotword_context()}
    if preview:
        data["preview"] = "1"
    result = session.post(
        base + "/transcribe",
        files={"file": ("voice.wav", audio, "audio/wav")},
        data=data,
        timeout=timeout,
    )
    result.raise_for_status()
    payload = result.json()
    if payload.get("skipped"):
        return ""
    return (payload.get("text") or "").strip()


def correct_transcript(text):
    if not text:
        return text
    session, base = client()
    with session:
        return correct_text(text, profile(), base, session)


def vault():
    config = Path(os.environ["APPDATA"]) / "obsidian" / "obsidian.json"
    entries = json.loads(config.read_text(encoding="utf-8-sig"))["vaults"].values()
    folders = [Path(v["path"]) for v in entries if v.get("open") or len(entries) == 1]
    if len(folders) != 1 or not (folders[0] / ".obsidian").is_dir():
        raise RuntimeError("请打开一个 Obsidian 库")
    return folders[0]


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _split_pcm_smart(pcm16k: np.ndarray, target_s: float = 28.0, max_s: float = 33.0, search_s: float = 6.0):
    """Split long 16kHz mono audio at the quietest sustained silence valley near target_s."""
    sr = 16000
    total = pcm16k.size
    max_samples = int(max_s * sr)
    if total <= max_samples:
        if total >= int(0.2 * sr):
            yield pcm16k
        return
    target_samples = int(target_s * sr)
    search_samples = int(search_s * sr)
    frame = int(0.025 * sr)
    smooth = 5
    idx = 0
    while idx < total:
        if total - idx <= max_samples:
            seg = pcm16k[idx:total]
            if seg.size >= int(0.2 * sr):
                yield seg
            break
        s_start = max(idx + int(8.0 * sr), idx + target_samples - search_samples)
        s_end = min(total, idx + max_samples)
        window = pcm16k[s_start:s_end]
        n_frames = window.size // frame
        if n_frames <= smooth:
            split = min(total, idx + target_samples)
        else:
            frames = window[: n_frames * frame].reshape(n_frames, frame)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            smoothed = np.convolve(rms, np.ones(smooth, dtype=np.float32) / smooth, mode="valid")
            best_f = int(np.argmin(smoothed)) + smooth // 2
            split = s_start + best_f * frame + frame // 2
        split = max(idx + int(1.0 * sr), min(split, total))
        yield pcm16k[idx:split]
        idx = split


def audio_parts(path):
    with wave.open(str(path), "rb") as src:
        if src.getsampwidth() != 2:
            raise ValueError("录音格式需要 16 位 PCM")
        rate = src.getframerate()
        n_ch = src.getnchannels()
        raw = src.readframes(src.getnframes())
    if not raw:
        return
    mono = np.frombuffer(raw, dtype="<i2").reshape(-1, n_ch).mean(axis=1).astype(np.float32) / 32768.0
    if rate != 16000:
        g = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // g, rate // g).astype(np.float32)
    for seg in _split_pcm_smart(mono):
        yield to_wav_bytes(seg, 16000)


def process(path, folder):
    stamp = datetime.strptime(path.stem[:15], "%Y%m%d-%H%M%S")
    key = path.stem[16:]
    directory = folder / "灵感记录" / stamp.strftime("%Y/%m")
    directory.mkdir(parents=True, exist_ok=True)
    prefix = stamp.strftime("%Y-%m-%d %H%M%S")
    marker = path.with_suffix(".done")
    draft = directory / f"{prefix} 原始转写 {key}.md"
    if any(p != draft for p in directory.glob(f"{prefix} *{key}.md")):
        if draft.exists() and partial_text_matches(draft, path, stamp):
            draft.unlink()
        marker.touch()
        return
    partial = path.with_suffix(".json")
    parts = json.loads(partial.read_text("utf-8")) if partial.exists() else []
    for index, audio in enumerate(audio_parts(path)):
        if index >= len(parts):
            parts.append(transcribe(audio))
            atomic(partial, json.dumps(parts, ensure_ascii=False).encode())
    raw = "\n".join(p for p in parts if p)
    if not raw:
        raise ValueError("录音没有识别出文字")
    original = f"录音时间 {stamp:%Y-%m-%d %H:%M:%S}\n\n## 原始转写\n\n{raw}\n"
    if not draft.exists():
        atomic(draft, original.encode())
    if len(raw) <= 45 and len(raw.splitlines()) == 1:
        short = clean(raw) or raw
        sections = [short[:24] + "\n" + short]
    else:
        session, base = client()
        sections = []
        with session:
            for offset in range(0, len(raw), 2400):
                result = session.post(base + "/organize", json={"text": raw[offset:offset+2400]}, timeout=(4, 160))
                result.raise_for_status()
                sections.append(result.json()["note"])
    title, _, body = sections[0].partition("\n")
    title = re.sub(r'[\\/:*?"<>|\[\]#\r\n]', "", title).strip(" *。.")[:36] or "灵感记录"
    if title == "原始转写":
        title = "灵感记录"
    content = "\n\n".join([body.strip(), *sections[1:]]).strip() or raw
    note = f"# {title}\n\n{content}\n\n---\n\n{original}"
    final = directory / f"{prefix} {title} {key}.md"
    if not final.exists():
        atomic(final, note.encode())
    if draft != final and draft.exists() and draft.read_bytes() == original.encode():
        draft.unlink()
    marker.touch()


def partial_text_matches(draft, path, stamp):
    partial = path.with_suffix(".json")
    if not partial.exists():
        return False
    raw = "\n".join(p for p in json.loads(partial.read_text("utf-8")) if p)
    return draft.read_bytes() == f"录音时间 {stamp:%Y-%m-%d %H:%M:%S}\n\n## 原始转写\n\n{raw}\n".encode()


def worker(stop, status):
    while not stop.is_set():
        for stale in INBOX.glob("*.part"):
            stale.unlink(missing_ok=True)
        cutoff = time.time() - 30 * 86400
        for marker in INBOX.glob("*.live"):
            if marker.stat().st_mtime < cutoff:
                marker.unlink(missing_ok=True)
        for path in sorted(INBOX.glob("*.wav")):
            if stop.is_set():
                return
            if path.with_suffix(".done").exists():
                path.unlink(missing_ok=True)
                path.with_suffix(".json").unlink(missing_ok=True)
                continue
            try:
                process(path, vault())
                status("已归档到 Obsidian")
            except Exception as error:
                status("待重试 · " + type(error).__name__)
        stop.wait(20)

