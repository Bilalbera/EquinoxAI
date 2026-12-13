#!/usr/bin/env python3
"""EquinoxAI V5 genişletilmiş veri seti — ortak yardımcılar.

Kayıt biçimi ``training/chat_format.py`` ile aynıdır:

    Kullanıcı: <soru>
    EquinoxAI: <cevap>

Her kayıt kaynak bilgisi taşır (``source``, ``source_url``, ``license``,
``attribution``, ``origin``, ``verification``) ve bir ``split_group`` içinde
yer alır. Bir grup ya tamamen train ya tamamen validation tarafındadır.
Token sayıları gerçek EquinoxAI tokenizer'ı ile ölçülür; PAD, BOS ve EOS
içerik tokenı sayılmaz.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokenizer.tokenizer import EquinoxaiTokenizer  # noqa: E402

TOK = EquinoxaiTokenizer()
# Tokenizer'dan okunur; sabit varsayım yapılmaz (pad_probe.py ile doğrulanır).
INNER = TOK.tokenizer
PAD_ID = INNER.token_to_id("<|endoftext|>")
BOS_ID = INNER.token_to_id("<|im_start|>")
EOS_ID = INNER.token_to_id("<|im_end|>")

COLLECTED_AT = "2026-12-13"
USER = "Kullanıcı"
ASSISTANT = "EquinoxAI"

CATEGORIES = (
    "turkish_language",
    "general_knowledge",
    "mathematics_logic",
    "coding_programming",
    "science_technology",
    "instruction_following",
    "technical_explanations",
    "english_translation",
)

TARGET_PER_CATEGORY = 3_000_000
TARGET_TOTAL = 24_000_000

BASE_DIR = ROOT / "training" / "data_v5_balanced"
SEED = 20261213


def _clean_line(line: str) -> str:
    line = line.rstrip()
    match = re.match(r"[ \t]*", line)
    indent = match.group(0).replace("\t", "    ")
    body = re.sub(r"[ \t]+", " ", line[len(match.group(0)):])
    return (indent + body) if body else ""


def clean(text: str) -> str:
    lines = [_clean_line(line)
             for line in str(text).replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).replace("\ufeff", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def digit_mask(text: str) -> str:
    return re.sub(r"\d+", "#", normalize(text))


def ntok(text: str) -> int:
    return len(TOK.encode(text))


def tok_ids(text: str):
    return TOK.encode(text)


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def render_turns(turns) -> str:
    if not turns or len(turns) < 2:
        raise ValueError("Bir belge en az bir kullanıcı ve bir asistan turu içerir")
    parts = []
    expected = "user"
    for role, text in turns:
        if role != expected:
            raise ValueError(f"Tur sırası bozuk: {role!r}, beklenen {expected!r}")
        expected = "assistant" if expected == "user" else "user"
        body = clean(text)
        if not body:
            raise ValueError("Boş tur yazılamaz")
        parts.append(f"{USER}: {body}" if role == "user" else f"{ASSISTANT}: {body}")
    if turns[-1][0] != "assistant":
        raise ValueError("Belge asistan turuyla bitmelidir")
    return "\n".join(parts)


def make_record(category: str, family: str, turns, subtopic: str, *,
                origin: str, verification: str, language: str = "tr",
                source: str, license: str, source_url: str = "",
                attribution: str = "", prefix: str = "v5e",
                extra: dict | None = None):
    if category not in CATEGORIES:
        raise ValueError(f"Bilinmeyen kategori: {category}")
    text = render_turns(turns)
    record = {
        "id": f"{prefix}_{sha16(category + '|' + family + '|' + text)}",
        "text": text,
        "category": category,
        "split": "",
        "split_group": f"{category}:{family}",
        "tokens": ntok(text),
        "source": source,
        "source_url": source_url,
        "license": license,
        "attribution": attribution,
        "origin": origin,
        "verification": verification,
        "collected_at": COLLECTED_AT,
        "language": language,
        "subtopic": subtopic,
    }
    if extra:
        record.update(extra)
    return record


def dedupe(records):
    """Tam ve normalize tekrarları atar; ilk kaydı tutar."""
    seen = set()
    out = []
    dropped = 0
    for record in records:
        key = normalize(record["text"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append(record)
    return out, dropped


def assign_splits(records, val_fraction: float = 0.10):
    """Aile bazlı bölme; her kategoride ~%10 validation token payı hedeflenir.

    Zaten ``split`` değeri atanmış kayıtlar (temel veri setinden gelenler)
    korunur; yalnızca boş olanlar atanır.
    """
    by_category = {}
    for record in records:
        if record["split"]:
            continue
        by_category.setdefault(record["category"], []).append(record)

    for category, items in by_category.items():
        groups = {}
        for record in items:
            groups.setdefault(record["split_group"], []).append(record)
        total = sum(r["tokens"] for r in items)
        target = total * val_fraction
        order = sorted(groups, key=lambda name: sha16(name))
        random.Random(sha16(category)).shuffle(order)
        val_groups = set()
        val_tokens = 0
        for name in order:
            size = sum(r["tokens"] for r in groups[name])
            if val_tokens + size <= target * 1.05:
                val_groups.add(name)
                val_tokens += size
        if val_tokens < target * 0.75:
            for name in sorted(order, key=lambda n: sum(r["tokens"] for r in groups[n])):
                if name in val_groups:
                    continue
                size = sum(r["tokens"] for r in groups[name])
                if val_tokens + size <= target * 1.05:
                    val_groups.add(name)
                    val_tokens += size
        if not val_groups and order:
            smallest = min(order, key=lambda n: sum(r["tokens"] for r in groups[n]))
            val_groups.add(smallest)
        for name, group in groups.items():
            split = "validation" if name in val_groups else "train"
            for record in group:
                record["split"] = split
    for record in records:
        if record["split"] not in {"train", "validation"}:
            raise ValueError(f"Split atanamadı: {record['id']}")
    return records


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_base_records():
    """Mevcut ``data_v5_balanced`` kayıtlarını olduğu gibi okur.

    Split ataması ve kimlikler korunur; dosyalar değiştirilmez.
    """
    records = []
    for category in CATEGORIES:
        for split, name in (("train", "train.jsonl"), ("validation", "val.jsonl")):
            path = BASE_DIR / category / name
            if not path.is_file():
                continue
            for row in load_jsonl(path):
                row = dict(row)
                row["split"] = split
                row.setdefault("source_url", "")
                row.setdefault("attribution", "")
                records.append(row)
    return records
