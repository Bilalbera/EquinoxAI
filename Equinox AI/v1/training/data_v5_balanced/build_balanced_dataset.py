#!/usr/bin/env python3
"""Build the EquinoxAI V5 balanced dataset.

Writes ``training/data_v5_balanced/<category>/{train,val}.jsonl`` and a
manifest in ``training/data_v5_balanced/reports/dataset_v5_balanced.json``.
Existing datasets, checkpoints and tokenizer files are only read, never
modified. No training is started.

Usage:
    python training/data_v5_balanced/build_balanced_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
from common import (CATEGORIES, COLLECTED_AT, TOK, assign_splits, dedupe,
                    write_jsonl)  # noqa: E402

import gen_coding  # noqa: E402
import gen_english  # noqa: E402
import gen_instruction  # noqa: E402
import gen_knowledge  # noqa: E402
import gen_math  # noqa: E402
import gen_science  # noqa: E402
import gen_technical  # noqa: E402
import gen_turkish  # noqa: E402

OUT = HERE
REPORTS = OUT / "reports"
TARGET_PER_CATEGORY = 3_000_000
TARGET_TOTAL = 24_000_000


def collect():
    records = []
    records += gen_turkish.RECORDS
    records += gen_knowledge.RECORDS
    records += gen_math.build()
    records += gen_coding.build()
    records += gen_science.RECORDS
    records += gen_instruction.build()
    records += gen_technical.RECORDS
    records += gen_english.RECORDS
    return records


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    raw = collect()

    # Global de-duplication by normalized text, then uniqueness of ids.
    seen = set()
    records = []
    duplicates = 0
    for record in raw:
        key = common.normalize(record["text"])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        records.append(record)
    if len({r["id"] for r in records}) != len(records):
        raise SystemExit("Duplicate record ids; refusing to write")

    records = assign_splits(records, val_fraction=0.10)

    by_category = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)

    categories_manifest = {}
    total_tokens = 0
    total_docs = 0
    total_train_tokens = 0
    total_val_tokens = 0
    total_train_docs = 0
    total_val_docs = 0

    for category in CATEGORIES:
        rows = by_category.get(category, [])
        if not rows:
            raise SystemExit(f"Category {category} has no records")
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "validation"]
        if not train or not val:
            raise SystemExit(f"Category {category} is missing a split")
        train_path = OUT / category / "train.jsonl"
        val_path = OUT / category / "val.jsonl"
        write_jsonl(train_path, train)
        write_jsonl(val_path, val)

        tokens = sum(r["tokens"] for r in rows)
        train_tokens = sum(r["tokens"] for r in train)
        val_tokens = sum(r["tokens"] for r in val)
        total_tokens += tokens
        total_docs += len(rows)
        total_train_tokens += train_tokens
        total_val_tokens += val_tokens
        total_train_docs += len(train)
        total_val_docs += len(val)

        subtopics = Counter(r["subtopic"] for r in rows)
        categories_manifest[category] = {
            "files": [f"data_v5_balanced/{category}/train.jsonl",
                      f"data_v5_balanced/{category}/val.jsonl"],
            "train_docs": len(train),
            "val_docs": len(val),
            "total_docs": len(rows),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "total_tokens": tokens,
            "target_tokens": TARGET_PER_CATEGORY,
            "gap_tokens": max(0, TARGET_PER_CATEGORY - tokens),
            "completion_percent": round(tokens / TARGET_PER_CATEGORY * 100, 2),
            "subtopics": dict(sorted(subtopics.items())),
            "verification": dict(sorted(Counter(r["verification"] for r in rows).items())),
        }

    fingerprint = json.loads(json.dumps(TOK.fingerprint()))
    manifest = {
        "schema_version": 2,
        "dataset_version": "5.0-balanced",
        "description": ("EquinoxAI V5 için yeni, çeşitlendirilmiş, aile bazlı "
                        "train/validation ayrımı olan veri seti. Eski veri "
                        "setleri ve checkpoint'ler değiştirilmedi."),
        "seed": 20261212,
        "collected_at": COLLECTED_AT,
        "tokenizer": fingerprint,
        "categories": categories_manifest,
        "total_docs": total_docs,
        "total_train_docs": total_train_docs,
        "total_validation_docs": total_val_docs,
        "total_tokens": total_tokens,
        "total_train_tokens": total_train_tokens,
        "total_validation_tokens": total_val_tokens,
        "target_tokens_per_category": TARGET_PER_CATEGORY,
        "target_total_tokens": TARGET_TOTAL,
        "gap_total_tokens": max(0, TARGET_TOTAL - total_tokens),
        "completion_percent": round(total_tokens / TARGET_TOTAL * 100, 2),
        "duplicates_dropped": duplicates,
        "generated_by": "training/data_v5_balanced/build_balanced_dataset.py",
    }
    (REPORTS / "dataset_v5_balanced.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'Kategori':28s} {'belge':>7s} {'train':>7s} {'val':>6s} "
          f"{'token':>10s} {'hedef %':>8s}")
    for category in CATEGORIES:
        info = categories_manifest[category]
        print(f"{category:28s} {info['total_docs']:7d} {info['train_docs']:7d} "
              f"{info['val_docs']:6d} {info['total_tokens']:10d} "
              f"{info['completion_percent']:8.2f}")
    print(f"{'TOPLAM':28s} {total_docs:7d} {total_train_docs:7d} "
          f"{total_val_docs:6d} {total_tokens:10d} "
          f"{total_tokens / TARGET_TOTAL * 100:8.2f}")
    print(f"Tekrar ayıklanan belge: {duplicates}")
    print(f"Manifest: {REPORTS / 'dataset_v5_balanced.json'}")


if __name__ == "__main__":
    main()
