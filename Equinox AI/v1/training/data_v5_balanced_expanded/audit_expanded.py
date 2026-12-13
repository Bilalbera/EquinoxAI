#!/usr/bin/env python3
"""Genişletilmiş set için tekrar, sızıntı ve lisans denetimi.

Ölçümler: tam/normalize/soru/cevap tekrarı, yakın tekrar (shingle Jaccard),
train/validation kimlik, metin, aile ve rakam-maskeli şablon sızıntısı, lisans
izin listesi. Hiçbir dosyayı değiştirmez; ``reports/audit_expanded.json`` yazar.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import CATEGORIES, digit_mask, normalize  # noqa: E402

REPORTS = HERE / "reports"
ALLOWED_LICENSES = {"project-authored", "CC BY 2.0 FR", "CC0 1.0"}
NEAR_DUP_THRESHOLD = 0.80
NEAR_DUP_SAMPLE = 400


def load(category, split):
    name = "train.jsonl" if split == "train" else "val.jsonl"
    path = HERE / category / name
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def split_parts(text):
    user, _, rest = text.partition("\n")
    question = user.split(": ", 1)[-1]
    answers = []
    for line in rest.splitlines():
        if line.startswith("EquinoxAI: "):
            answers.append(line[len("EquinoxAI: "):])
    return question, answers


def shingles(text, size=5):
    words = normalize(text).split()
    return {" ".join(words[i:i + size]) for i in range(max(0, len(words) - size + 1))}


def near_duplicates(rows, label):
    """Kategori içinde yakın tekrar; ilk NEAR_DUP_SAMPLE belge üzerinde."""
    sample = rows[:NEAR_DUP_SAMPLE]
    grams = [shingles(r["text"]) for r in sample]
    pairs = 0
    examples = []
    for i in range(len(grams)):
        if not grams[i]:
            continue
        for j in range(i + 1, len(grams)):
            if not grams[j]:
                continue
            if len(grams[i] & grams[j]) == 0:
                continue
            jaccard = len(grams[i] & grams[j]) / len(grams[i] | grams[j])
            if jaccard >= NEAR_DUP_THRESHOLD:
                pairs += 1
                if len(examples) < 3:
                    examples.append({"a": sample[i]["id"], "b": sample[j]["id"],
                                     "jaccard": round(jaccard, 3)})
    return {"label": label, "documents_checked": len(sample),
            "near_duplicate_pairs": pairs, "examples": examples}


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    train = {c: load(c, "train") for c in CATEGORIES}
    val = {c: load(c, "validation") for c in CATEGORIES}

    all_rows = [r for c in CATEGORIES for r in train[c] + val[c]]
    result = {"total_documents": len(all_rows)}

    normalized_text = Counter(normalize(r["text"]) for r in all_rows)
    result["exact_duplicates"] = sum(v - 1 for v in Counter(r["text"] for r in all_rows).values() if v > 1)
    result["normalized_duplicates"] = sum(v - 1 for v in normalized_text.values() if v > 1)

    questions = Counter()
    answers = Counter()
    for row in all_rows:
        question, answer_list = split_parts(row["text"])
        questions[normalize(question)] += 1
        for answer in answer_list:
            answers[normalize(answer)] += 1
    result["question_duplicates"] = sum(v - 1 for v in questions.values() if v > 1)
    result["answer_duplicates"] = sum(v - 1 for v in answers.values() if v > 1)
    result["question_duplicate_share"] = round(
        (sum(v for v in questions.values() if v > 1) / max(1, len(all_rows))), 4)
    result["answer_duplicate_share"] = round(
        (sum(v for v in answers.values() if v > 1) / max(1, sum(answers.values()))), 4)

    ids_train = {r["id"] for r in all_rows if r["split"] == "train"}
    ids_val = {r["id"] for r in all_rows if r["split"] == "validation"}
    texts_train = {normalize(r["text"]) for r in all_rows if r["split"] == "train"}
    texts_val = {normalize(r["text"]) for r in all_rows if r["split"] == "validation"}
    masked_train = {digit_mask(r["text"]) for r in all_rows if r["split"] == "train"}
    masked_val = {digit_mask(r["text"]) for r in all_rows if r["split"] == "validation"}
    groups_train = {r["split_group"] for r in all_rows if r["split"] == "train"}
    groups_val = {r["split_group"] for r in all_rows if r["split"] == "validation"}

    result["train_val_id_overlap"] = len(ids_train & ids_val)
    result["train_val_text_overlap"] = len(texts_train & texts_val)
    result["train_val_masked_template_overlap"] = len(masked_train & masked_val)
    result["train_val_split_group_leak"] = len(groups_train & groups_val)

    result["near_duplicates"] = [near_duplicates(train[c] + val[c], c)
                                 for c in CATEGORIES]
    result["near_duplicate_pairs_total"] = sum(
        item["near_duplicate_pairs"] for item in result["near_duplicates"])

    bad_license = sorted({r["license"] for r in all_rows
                          if not all(part.strip() in ALLOWED_LICENSES
                                     for part in r["license"].split("/"))})
    result["licenses_unexpected"] = bad_license
    license_tokens = Counter()
    for row in all_rows:
        license_tokens[row["license"]] += row["tokens"]
    result["license_token_totals"] = dict(sorted(license_tokens.items()))
    result["license_record_totals"] = dict(sorted(
        Counter(r["license"] for r in all_rows).items()))
    required = {"id", "text", "category", "split", "split_group", "tokens",
                "source", "license", "origin", "verification", "collected_at",
                "language", "subtopic"}
    missing = [r["id"] for r in all_rows if required - set(r)]
    result["missing_provenance_fields"] = len(missing)
    result["external_records"] = sum(1 for r in all_rows if r["origin"] == "external-licensed")
    result["authored_records"] = sum(1 for r in all_rows if r["origin"] != "external-licensed")
    result["origin_counts"] = dict(sorted(Counter(r["origin"] for r in all_rows).items()))

    per_category = {}
    for category in CATEGORIES:
        rows = train[category] + val[category]
        per_category[category] = {
            "documents": len(rows),
            "tokens": sum(r["tokens"] for r in rows),
            "val_tokens": sum(r["tokens"] for r in val[category]),
            "val_share": round(sum(r["tokens"] for r in val[category])
                               / max(1, sum(r["tokens"] for r in rows)), 4),
            "split_groups": len({r["split_group"] for r in rows}),
        }
    result["per_category"] = per_category

    result["all_pass"] = (
        result["exact_duplicates"] == 0
        and result["normalized_duplicates"] == 0
        and result["train_val_id_overlap"] == 0
        and result["train_val_text_overlap"] == 0
        and result["train_val_masked_template_overlap"] == 0
        and result["train_val_split_group_leak"] == 0
        and not bad_license
        and result["missing_provenance_fields"] == 0
    )

    (REPORTS / "audit_expanded.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in {"near_duplicates", "per_category"}},
                     ensure_ascii=False, indent=2))
    if not result["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
