"""EquinoxAI 1.0 veri seti v2 ortak yardimcilar."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

USER_TAG = "Kullanıcı"
ASSISTANT_TAG = "EquinoxAI"


def chat(turns) -> str:
    out = []
    for role, text in turns:
        text = str(text).strip()
        if not text:
            raise ValueError("Bos tur")
        prefix = f"{USER_TAG}: " if role == "user" else f"{ASSISTANT_TAG}: "
        out.append(prefix + text)
    return "\n".join(out)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()[:16]


def assistant_text(document: str) -> str:
    parts = []
    for line in document.split("\n"):
        if line.startswith(f"{ASSISTANT_TAG}:"):
            parts.append(line[len(ASSISTANT_TAG) + 1:].strip())
    return " ".join(parts).strip()


def skeleton(text: str) -> str:
    value = normalize(text)
    value = re.sub(r"\d+(?:[.,]\d+)?", "#", value)
    value = re.sub(r"[^\w\s#çğıöşü]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


class UniqueAssistant:
    def __init__(self):
        self.seen = set()
        self.rejected = 0

    def accept(self, text: str) -> bool:
        digest = text_hash(text)
        if digest in self.seen:
            self.rejected += 1
            return False
        self.seen.add(digest)
        return True


class CategoryWriter:
    def __init__(self, category: str, root: Path, source: str, license_text: str, provenance: str):
        self.category = category
        self.root = root
        self.source = source
        self.license = license_text
        self.provenance = provenance
        self.rows = []
        self.counter = 0

    def add(self, title: str, document: str, split: str = "train", **extra):
        if split not in {"train", "validation"}:
            raise ValueError(split)
        self.counter += 1
        row = {
            "id": f"v2_{self.category}__{self.counter:06d}",
            "title": title,
            "category": self.category,
            "source_type": "synthetic_verified",
            "license": self.license,
            "provenance": self.provenance,
            "text": document,
            "split": split,
            "split_group": f"v2:{self.category}:{self.counter:06d}",
        }
        if extra:
            row.update(extra)
        self.rows.append(row)
        return row

    def write(self, filename: str):
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / filename
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def counts(self):
        return {
            "train": sum(1 for r in self.rows if r["split"] == "train"),
            "validation": sum(1 for r in self.rows if r["split"] == "validation"),
        }


def val_positions(count: int, validation_fraction: float = 0.08) -> set[int]:
    target = max(1, round(count * validation_fraction))
    if target >= count:
        target = max(1, count // 2)
    step = count / target
    return {min(count - 1, int(i * step + step / 2)) for i in range(target)}


def sample_items(items, n, rng):
    if n <= len(items):
        return rng.sample(items, n)
    out = list(items)
    while len(out) < n:
        out.append(rng.choice(items))
    return out
