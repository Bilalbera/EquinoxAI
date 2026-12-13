#!/usr/bin/env python3
"""Audit the balanced dataset: JSONL validity, duplicates, near duplicates,
digit-masked template leakage, split-group leakage and length distribution.

Writes ``reports/audit_balanced_dataset.json`` and
``reports/AUDIT_BALANCED_DATASET.md``. Read-only with respect to data files.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402
from common import CATEGORIES, digit_mask, normalize  # noqa: E402

REPORTS = HERE / "reports"


def load(category):
    rows = []
    for split, name in (("train", "train.jsonl"), ("validation", "val.jsonl")):
        path = HERE / category / name
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    expected = "validation" if split == "validation" else "train"
                    if row.get("split") != expected:
                        raise SystemExit(f"{path}: split alanı {row.get('split')!r}")
                    rows.append(row)
    return rows


def shingles(text, n=5):
    words = normalize(text).split()
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def near_duplicate_pairs(rows, limit_per_category=600):
    """Jaccard >= 0.8 on 5-word shingles; sampled deterministically."""
    texts = rows[:limit_per_category]
    sh = [shingles(r["text"]) for r in texts]
    found = 0
    examples = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = sh[i], sh[j]
            if not a or not b:
                continue
            inter = len(a & b)
            if inter / len(a | b) >= 0.8:
                found += 1
                if len(examples) < 5:
                    examples.append([texts[i]["id"], texts[j]["id"]])
    return found, examples


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {"categories": {}, "checks": {}}
    all_train_groups = defaultdict(set)
    all_val_groups = defaultdict(set)
    global_train_ids = set()
    global_val_ids = set()

    for category in CATEGORIES:
        rows = load(category)
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "validation"]

        tokens = sum(r["tokens"] for r in rows)
        token_mismatch = [r["id"] for r in rows
                          if r["tokens"] != common.ntok(r["text"])]
        exact_dup = len(rows) - len({r["text"] for r in rows})
        norm_dup = len(rows) - len({normalize(r["text"]) for r in rows})
        user_dup = len(rows) - len({normalize(r["text"].split("EquinoxAI:")[0]) for r in rows})
        answer_dup = len(rows) - len({normalize(r["text"].split("EquinoxAI:", 1)[-1]) for r in rows})
        masked = [digit_mask(r["text"]) for r in rows]
        masked_unique = len(set(masked))
        near, near_examples = near_duplicate_pairs(rows)

        train_masked = {digit_mask(r["text"]) for r in train}
        val_masked = {digit_mask(r["text"]) for r in val}
        masked_leak = len(train_masked & val_masked)

        train_groups = {r["split_group"] for r in train}
        val_groups = {r["split_group"] for r in val}
        group_leak = train_groups & val_groups

        train_texts = {normalize(r["text"]) for r in train}
        val_texts = {normalize(r["text"]) for r in val}
        text_overlap = len(train_texts & val_texts)

        all_train_groups[category] = train_groups
        all_val_groups[category] = val_groups
        global_train_ids |= {r["id"] for r in train}
        global_val_ids |= {r["id"] for r in val}
        lens = sorted(r["tokens"] for r in rows)

        report["categories"][category] = {
            "documents": len(rows),
            "train_docs": len(train),
            "val_docs": len(val),
            "tokens": tokens,
            "train_tokens": sum(r["tokens"] for r in train),
            "val_tokens": sum(r["tokens"] for r in val),
            "val_token_share": round(sum(r["tokens"] for r in val) / tokens, 4),
            "token_field_mismatches": len(token_mismatch),
            "exact_duplicates": exact_dup,
            "normalized_duplicates": norm_dup,
            "question_duplicates": user_dup,
            "answer_duplicates": answer_dup,
            "digit_masked_unique": masked_unique,
            "near_duplicate_pairs_sampled": near,
            "near_duplicate_examples": near_examples,
            "train_val_text_overlap": text_overlap,
            "train_val_masked_template_overlap": masked_leak,
            "train_val_split_group_leak": len(group_leak),
            "split_groups": len(train_groups | val_groups),
            "median_tokens": int(statistics.median(lens)),
            "mean_tokens": round(statistics.mean(lens), 1),
            "min_tokens": lens[0],
            "max_tokens": lens[-1],
            "subtopics": len({r["subtopic"] for r in rows}),
            "verification": dict(sorted(Counter(r["verification"] for r in rows).items())),
            "origins": dict(sorted(Counter(r["origin"] for r in rows).items())),
        }

    id_overlap = len(global_train_ids & global_val_ids)
    report["checks"] = {
        "total_documents": sum(c["documents"] for c in report["categories"].values()),
        "all_token_fields_match_tokenizer": all(
            c["token_field_mismatches"] == 0 for c in report["categories"].values()),
        "total_exact_duplicates": sum(c["exact_duplicates"] for c in report["categories"].values()),
        "total_normalized_duplicates": sum(c["normalized_duplicates"] for c in report["categories"].values()),
        "train_val_id_overlap": id_overlap,
        "train_val_text_overlap": sum(c["train_val_text_overlap"] for c in report["categories"].values()),
        "train_val_masked_template_overlap": sum(
            c["train_val_masked_template_overlap"] for c in report["categories"].values()),
        "train_val_split_group_leak": sum(
            c["train_val_split_group_leak"] for c in report["categories"].values()),
    }
    report["checks"]["all_pass"] = (
        report["checks"]["all_token_fields_match_tokenizer"]
        and report["checks"]["total_normalized_duplicates"] == 0
        and id_overlap == 0
        and report["checks"]["train_val_text_overlap"] == 0
        and report["checks"]["train_val_split_group_leak"] == 0
    )

    # Maskeli şablon sızıntısı bilinçli olarak bilgi amaçlıdır: aynı soru
    # kalıbının farklı sayılarla iki tarafta bulunması V5'te en büyük sorundu.
    (REPORTS / "audit_balanced_dataset.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# EquinoxAI V5 Balanced — Denetim Raporu", ""]
    lines.append(f"Toplam belge: **{report['checks']['total_documents']}**")
    lines.append("")
    lines.append("| Kategori | Belge | Train | Val | Token | Val % | Tam tekrar | Normalize tekrar | Yakın tekrar (örneklem) | Maskeli şablon sızıntısı | Grup sızıntısı |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for category in CATEGORIES:
        c = report["categories"][category]
        lines.append(
            f"| {category} | {c['documents']} | {c['train_docs']} | {c['val_docs']} | "
            f"{c['tokens']} | {c['val_token_share'] * 100:.1f} | {c['exact_duplicates']} | "
            f"{c['normalized_duplicates']} | {c['near_duplicate_pairs_sampled']} | "
            f"{c['train_val_masked_template_overlap']} | {c['train_val_split_group_leak']} |")
    lines += ["", "## Kontroller", ""]
    for key, value in report["checks"].items():
        lines.append(f"- `{key}`: **{value}**")
    lines += ["", "Maskeli şablon sızıntısı (rakamlar `#` yapıldıktan sonra ortak metin) "
              "bilgi amaçlı ölçülür. Aile bazlı bölme nedeniyle tam metin, soru, cevap "
              "ve grup sızıntısı hedefi sıfırdır.", ""]
    (REPORTS / "AUDIT_BALANCED_DATASET.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
