"""Auto-fix adjacent-letter swaps (teh -> the, nihoa -> nihao) in selected text.

Uses the word-frequency table of SoniNote-Spelling (no model, ~300 KB, loaded lazily).
"""
import gzip
import json
import os
import re
import sqlite3
from pathlib import Path

ROOT = Path(os.environ["LOCALAPPDATA"]) / "SoniNote-Spelling"  # learned choices (preferences.sqlite)
DATA = Path(__file__).with_name("data") / "spelling.gz"
_weights: dict | None = None
TOKEN = re.compile(r"(?<![a-zA-Z0-9_])[a-zA-Z]{3,18}(?![a-zA-Z0-9_])")


def _load() -> dict:
    global _weights
    if _weights is None:
        with gzip.open(DATA if DATA.exists() else ROOT / "spelling.gz", "rt", encoding="ascii") as source:
            _weights = json.load(source)
    return _weights


def _db():
    ROOT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(ROOT / "preferences.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS choices (original TEXT, chosen TEXT, uses INTEGER, PRIMARY KEY(original, chosen))")
    return db


def best(token: str, history: dict) -> str | None:
    weights = _load()
    word = token.lower()
    options = set()
    for i in range(len(word) - 1):
        other = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        if other != word and other in weights and (
            word not in weights or other in history or weights[other] > 20 * weights[word]
        ):
            options.add(other)
    if not options:
        return None
    pick = sorted(options, key=lambda o: (-history.get(o, 0), -weights[o], o))[0]
    if token.isupper():
        return pick.upper()
    if token.istitle():
        return pick.capitalize()
    return pick


def fix_text(text: str) -> tuple[str, list[tuple[str, str]]]:
    changes = []
    with _db() as db:
        def repl(match):
            token = match[0]
            history = dict(db.execute("SELECT chosen, uses FROM choices WHERE original=?", (token.lower(),)))
            new = best(token, history)
            if not new:
                return token
            changes.append((token, new))
            db.execute("INSERT INTO choices VALUES (?, ?, 1) ON CONFLICT(original, chosen) DO UPDATE SET uses=uses+1",
                       (token.lower(), new.lower()))
            return new
        fixed = TOKEN.sub(repl, text)
    return fixed, changes
