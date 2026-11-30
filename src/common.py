"""Shared paths, label names and small helpers for the NLP final project."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
SPLITS = DATA / "splits"
TRANSFER = DATA / "transfer"
RESULTS = ROOT / "results"

# 3i4K label ids (same order as the dataset card and the original repository).
LABELS = [0, 1, 2, 3, 4, 5, 6]
LABEL_EN = [
    "fragment",
    "statement",
    "question",
    "command",
    "rhetorical question",
    "rhetorical command",
    "intonation-dependent",
]
LABEL_KO = ["조각", "진술", "질문", "명령", "수사의문", "수사명령", "억양 의존"]
COMMAND = 3

SEED = 42
SEEDS = [42, 43, 44]

# Pinned upstream revisions (see download_data.py).
GITHUB_COMMIT = "cfa90c15f808becafca2d8ef8649b8b71f6bbe71"
HF_REVISION = "1592c3ec6b1e16ba361f8243513b039504c09a42"

_WS = re.compile(r"\s+")
_JONGSEONG_TO_COMPAT = {0x11A8: "ㄱ", 0x11AB: "ㄴ", 0x11AF: "ㄹ", 0x11B7: "ㅁ", 0x11B8: "ㅂ", 0x11BA: "ㅅ", 0x11BC: "ㅇ"}


def display_form(form: str) -> str:
    """Kiwi writes endings such as -ㅂ니다 with a trailing-consonant jamo; show the readable letter."""
    return "".join(_JONGSEONG_TO_COMPAT.get(ord(ch), ch) for ch in form)


def normalize_text(text: str) -> str:
    """NFC, trim, collapse whitespace. Depends on one sentence only, so it is leak-free."""
    return _WS.sub(" ", unicodedata.normalize("NFC", str(text))).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj) -> str:
    """First 16 hex digits of SHA-256 over a canonical JSON dump."""
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")


def md_table(headers: list[str], rows: list[list]) -> str:
    """Render a GitHub-flavoured markdown table (one row per item)."""
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def read_3i4k_txt(path: Path) -> list[tuple[int, str]]:
    """Parse '<label>\\t<sentence>' lines (CRLF in the original files)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f.read().splitlines(), start=1):
            if not line.strip():
                continue
            label, sep, text = line.partition("\t")
            if not sep:
                raise ValueError(f"{path.name}:{lineno}: no tab separator")
            rows.append((int(label), text))
    return rows
