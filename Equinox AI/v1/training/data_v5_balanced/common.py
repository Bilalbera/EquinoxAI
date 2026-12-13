"""EquinoxAI V5 balanced dataset — common helpers.

Every record is a chat document in the training format used by
``training/chat_format.py``::

    Kullanıcı: <soru>
    EquinoxAI: <cevap>

Records carry provenance (``source``, ``origin``, ``verification``) and a
``split_group``. A whole split group goes to train or to validation, never
both. Token counts come from the real EquinoxAI tokenizer; no padding or
special tokens are counted as content.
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
EOS_ID = 248046
PAD_ID = 248044
BOS_ID = 248045

COLLECTED_AT = "2026-12-12"
USER = "Kullanıcı"
ASSISTANT = "EquinoxAI"
LICENSE = "project-authored"
SOURCE = "EquinoxAI V5 balanced (proje içi özgün içerik)"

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


def _clean_line(line: str) -> str:
    """Trim the line, collapse inner spaces, but keep leading indentation.

    Code blocks keep their indentation; only runs of spaces inside the line
    are collapsed.
    """
    line = line.rstrip()
    match = re.match(r"[ \t]*", line)
    indent = match.group(0).replace("\t", "    ")
    body = re.sub(r"[ \t]+", " ", line[len(match.group(0)):])
    return (indent + body) if body else ""


def clean(text: str) -> str:
    """Trim each line, collapse inner runs of spaces, drop empty edge lines."""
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


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def render_turns(turns) -> str:
    """Render alternating (role, text) turns and validate the structure."""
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
                extra: dict | None = None, source: str = SOURCE):
    if category not in CATEGORIES:
        raise ValueError(f"Bilinmeyen kategori: {category}")
    text = render_turns(turns)
    record = {
        "id": f"v5b_{sha16(category + '|' + family + '|' + text)}",
        "text": text,
        "category": category,
        "split": "",
        "split_group": f"{category}:{family}",
        "tokens": ntok(text),
        "source": source,
        "license": LICENSE,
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
    """Drop exact duplicate documents, keeping the first."""
    seen = set()
    out = []
    for record in records:
        key = normalize(record["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(record)
    return out


def assign_splits(records, val_fraction: float = 0.10):
    """Family-based split with a per-category ~10% validation token share.

    Groups are visited in a deterministic pseudo-random order. A group is
    placed in validation only when the added tokens stay near the target;
    otherwise it goes to train. This keeps whole families on one side.
    """
    by_category = {}
    for record in records:
        by_category.setdefault(record["category"], []).append(record)

    for category, items in by_category.items():
        groups = {}
        for record in items:
            groups.setdefault(record["split_group"], []).append(record)
        total = sum(r["tokens"] for r in items)
        target = total * val_fraction
        order = sorted(groups, key=lambda name: sha16(name))
        # Slight shuffle so hash order does not correlate with family size.
        random.Random(sha16(category)).shuffle(order)
        val_groups = set()
        val_tokens = 0
        for name in order:
            size = sum(r["tokens"] for r in groups[name])
            if val_tokens + size <= target * 1.05:
                val_groups.add(name)
                val_tokens += size
        # Fill up if the greedy pass came in too low.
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
    return records


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
