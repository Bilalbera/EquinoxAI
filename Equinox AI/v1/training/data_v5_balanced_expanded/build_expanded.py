#!/usr/bin/env python3
"""Genişletilmiş V5 veri setini üretir.

Girdiler:

* ``training/data_v5_balanced`` — mevcut 675.158 tokenlık temel set.
  Okunur, değiştirilmez; split atamaları ve kimlikleri korunur.
* ``gen_authored.py`` — elle yazılmış yedi kategori (matematik hariç).
* ``gen_coding2.py`` — çalıştırılarak/derlenerek doğrulanan kod örnekleri.
* ``external/tatoeba_pairs.jsonl`` — lisansı doğrulanmış çeviri çiftleri
  (``fetch_tatoeba.py`` üretir; yoksa atlanır ve raporda eksik olarak görünür).

Çıktı: ``<kategori>/train.jsonl``, ``<kategori>/val.jsonl`` ve
``reports/dataset_v5_balanced_expanded.json``. Eğitim başlatmaz.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import gen_authored  # noqa: E402
import gen_coding2  # noqa: E402
from common import CATEGORIES, TARGET_PER_CATEGORY, TARGET_TOTAL, TOK  # noqa: E402

REPORTS = HERE / "reports"
EXTERNAL = HERE / "external" / "tatoeba_pairs.jsonl"


def collect():
    records = []
    origins = {}
    base = common.load_base_records()
    records += base
    origins["base_balanced"] = len(base)

    authored = gen_authored.build()
    records += authored
    origins["authored_expansion"] = len(authored)

    coding = gen_coding2.build()
    records += coding
    origins["coding_expansion"] = len(coding)

    if EXTERNAL.is_file():
        external = common.load_jsonl(EXTERNAL)
        records += external
        origins["tatoeba_external"] = len(external)
    else:
        origins["tatoeba_external"] = 0
    return records, origins


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    raw, origins = collect()
    print({key: value for key, value in origins.items()})

    records, duplicates = common.dedupe(raw)
    if len({r["id"] for r in records}) != len(records):
        raise SystemExit("Tekrarlı kayıt kimliği var; yazma durduruldu")

    common.assign_splits(records, val_fraction=0.10)

    by_category = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)

    categories_manifest = {}
    totals = Counter()
    license_counter = Counter()

    for category in CATEGORIES:
        rows = by_category.get(category, [])
        if not rows:
            raise SystemExit(f"Kategori boş: {category}")
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "validation"]
        if not train or not val:
            raise SystemExit(f"Kategori tek taraflı: {category}")
        common.write_jsonl(HERE / category / "train.jsonl", train)
        common.write_jsonl(HERE / category / "val.jsonl", val)

        tokens = sum(r["tokens"] for r in rows)
        train_tokens = sum(r["tokens"] for r in train)
        val_tokens = sum(r["tokens"] for r in val)
        totals["docs"] += len(rows)
        totals["train_docs"] += len(train)
        totals["val_docs"] += len(val)
        totals["tokens"] += tokens
        totals["train_tokens"] += train_tokens
        totals["val_tokens"] += val_tokens

        for record in rows:
            license_counter[record["license"]] += record["tokens"]

        categories_manifest[category] = {
            "files": [f"data_v5_balanced_expanded/{category}/train.jsonl",
                      f"data_v5_balanced_expanded/{category}/val.jsonl"],
            "train_docs": len(train),
            "val_docs": len(val),
            "total_docs": len(rows),
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "total_tokens": tokens,
            "val_token_share": round(val_tokens / tokens, 4) if tokens else 0.0,
            "target_tokens": TARGET_PER_CATEGORY,
            "gap_tokens": max(0, TARGET_PER_CATEGORY - tokens),
            "completion_percent": round(tokens / TARGET_PER_CATEGORY * 100, 2),
            "val_token_share_flag": "ok" if 0.08 <= (val_tokens / tokens if tokens else 0) <= 0.12
                                     else "outside 8-12%",
            "subtopics": dict(sorted(Counter(r["subtopic"] for r in rows).items())),
            "verification": dict(sorted(Counter(r["verification"] for r in rows).items())),
            "origin": dict(sorted(Counter(r["origin"] for r in rows).items())),
            "licenses": dict(sorted(Counter(r["license"] for r in rows).items())),
            "languages": dict(sorted(Counter(r["language"] for r in rows).items())),
        }

    manifest = {
        "schema_version": 2,
        "dataset_version": "5.1-balanced-expanded",
        "description": ("EquinoxAI V5 için genişletilmiş, aile bazlı train/validation "
                        "ayrımı olan veri seti. Temel set korunur; yeni içerik "
                        "elle yazılmış, çalıştırılarak doğrulanmış veya lisansı "
                        "doğrulanmış dış kaynaktan gelir."),
        "seed": common.SEED,
        "collected_at": common.COLLECTED_AT,
        "tokenizer": json.loads(json.dumps(TOK.fingerprint())),
        "special_tokens": {"pad": common.PAD_ID, "bos": common.BOS_ID,
                           "eos": common.EOS_ID},
        "categories": categories_manifest,
        "total_docs": totals["docs"],
        "total_train_docs": totals["train_docs"],
        "total_validation_docs": totals["val_docs"],
        "total_tokens": totals["tokens"],
        "total_train_tokens": totals["train_tokens"],
        "total_validation_tokens": totals["val_tokens"],
        "target_tokens_per_category": TARGET_PER_CATEGORY,
        "target_total_tokens": TARGET_TOTAL,
        "gap_total_tokens": max(0, TARGET_TOTAL - totals["tokens"]),
        "completion_percent": round(totals["tokens"] / TARGET_TOTAL * 100, 2),
        "duplicates_dropped": duplicates,
        "inputs": origins,
        "license_token_totals": dict(sorted(license_counter.items())),
        "generated_by": "training/data_v5_balanced_expanded/build_expanded.py",
    }
    (REPORTS / "dataset_v5_balanced_expanded.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"{'Kategori':24s} {'belge':>7s} {'train':>7s} {'val':>7s} "
          f"{'token':>9s} {'hedef %':>8s} {'val %':>7s}")
    for category in CATEGORIES:
        info = categories_manifest[category]
        print(f"{category:24s} {info['total_docs']:7d} {info['train_docs']:7d} "
              f"{info['val_docs']:7d} {info['total_tokens']:9d} "
              f"{info['completion_percent']:8.2f} "
              f"{info['val_token_share'] * 100:7.2f}")
    print(f"{'TOPLAM':24s} {totals['docs']:7d} {totals['train_docs']:7d} "
          f"{totals['val_docs']:7d} {totals['tokens']:9d} "
          f"{totals['tokens'] / TARGET_TOTAL * 100:8.2f}")
    print(f"Tekrar ayıklanan: {duplicates}")


if __name__ == "__main__":
    main()
