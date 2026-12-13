#!/usr/bin/env python3
"""EOS and window analysis for the balanced dataset.

Measures: content tokens, EOS per assistant turn, loss-mask ratio, answer
endings, truncated replies, and simulated 1000-token windows built the way
CategoryDataset concatenates documents. Also records how the existing
``EOS_BOUNDARY_FRACTION`` setting relates to the new data.

Writes ``reports/eos_analysis.json`` and ``reports/EOS_ANALYSIS.md``.
Read-only.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))

from common import CATEGORIES, EOS_ID, TOK  # noqa: E402
from chat_format import chat_token_labels, parse_chat_turns  # noqa: E402

REPORTS = HERE / "reports"
SEQ = 1000


def load(category, split):
    name = "train.jsonl" if split == "train" else "val.jsonl"
    with (HERE / category / name).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    result = {"per_category": {}, "totals": {}, "window_simulation": {}}
    grand = Counter()
    for category in CATEGORIES:
        stats = Counter()
        endings = Counter()
        turns_total = 0
        truncated = 0
        for split in ("train", "validation"):
            for row in load(category, split):
                turns = parse_chat_turns(row["text"])
                assistant = [t for t in turns if t.role == "assistant"]
                ids, keep = chat_token_labels(row["text"], TOK, EOS_ID)
                turns_total += len(assistant)
                stats["docs"] += 1
                stats["content_tokens"] += len(ids)
                stats["eos_tokens"] += ids.count(EOS_ID)
                stats["loss_tokens"] += sum(keep)
                stats["user_chars"] += sum(len(t.body) for t in turns if t.role == "user")
                for turn in assistant:
                    body = turn.body.rstrip()
                    last = body.splitlines()[-1].strip() if body else ""
                    if body.endswith((".", "!", "?", "`", ")", ":", "}", "]")):
                        endings["terminal"] += 1
                    elif (last.startswith("- ") or (last[:1].isdigit() and ". " in last[:4])
                          or len(body.split()) == 1 or len(last.split()) == 1
                          or row["subtopic"] == "liste"
                          or body.lower() in {"pozitif değil"}):
                        endings["list_or_constrained"] += 1
                    else:
                        endings["no_terminal"] += 1
                        truncated += 1
        stats["assistant_turns"] = turns_total
        stats["truncated_answers"] = truncated
        stats["eos_per_1000_content_tokens"] = round(
            stats["eos_tokens"] / max(1, stats["content_tokens"]) * 1000, 2)
        stats["loss_token_share"] = round(
            stats["loss_tokens"] / max(1, stats["content_tokens"]), 4)
        result["per_category"][category] = dict(stats)
        result["per_category"][category]["endings"] = dict(endings)
        for key in ("docs", "content_tokens", "eos_tokens", "loss_tokens",
                    "assistant_turns", "truncated_answers"):
            grand[key] += stats[key]

        # Pencere benzetimi: belgeler sırayla EOS'larıyla birleştirilir.
        stream = []
        for split in ("train",):
            for row in load(category, split):
                ids, _ = chat_token_labels(row["text"], TOK, EOS_ID)
                stream.extend(ids)
        windows = 0
        eos_mid = 0
        for start in range(0, max(0, len(stream) - 2), SEQ):
            chunk = stream[start:start + SEQ]
            if not chunk:
                continue
            windows += 1
            if EOS_ID in chunk[:-1]:
                eos_mid += 1
        result["window_simulation"][category] = {
            "train_stream_tokens": len(stream),
            "windows_1000": windows,
            "windows_with_mid_eos": eos_mid,
            "mid_eos_share": round(eos_mid / windows, 4) if windows else 0.0,
            "padding_tokens": 0,
            "note": ("CategoryDataset belgeleri aynı split içinde birleştirir; "
                     "pencere dolmazsa son pencere kısaltılır, PAD eklenmez."),
        }

    total_content = grand["content_tokens"]
    result["totals"] = {
        "docs": grand["docs"],
        "content_tokens": total_content,
        "eos_tokens": grand["eos_tokens"],
        "eos_share_of_all_tokens": round(grand["eos_tokens"] / max(1, total_content + grand["eos_tokens"]), 4),
        "assistant_turns": grand["assistant_turns"],
        "loss_tokens": grand["loss_tokens"],
        "loss_token_share": round(grand["loss_tokens"] / max(1, total_content), 4),
        "truncated_answers": grand["truncated_answers"],
        "padding_tokens": 0,
        "eos_boundary_fraction_existing": 0.75,
        "eos_boundary_fraction_used_by_new_records": None,
        "note": ("EOS_BOUNDARY_FRACTION yalnızca eski örnekleme kodunda pencere "
                 "sınırı seçimini etkiler. Bu veri setinde her asistan turu "
                 "kendi EOS'unu taşır; belge sonu EOS'u tur sonu EOS'uyla aynıdır."),
    }
    (REPORTS / "eos_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# EquinoxAI V5 Balanced — EOS ve Pencere Analizi", "",
             "| Kategori | Belge | İçerik token | EOS | Asistan turu | Loss token payı | 1000 token başına EOS | Noktalamasız cevap |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for category in CATEGORIES:
        s = result["per_category"][category]
        lines.append(f"| {category} | {s['docs']} | {s['content_tokens']} | {s['eos_tokens']} | "
                     f"{s['assistant_turns']} | {s['loss_token_share'] * 100:.1f}% | "
                     f"{s['eos_per_1000_content_tokens']:.2f} | {s['truncated_answers']} |")
    lines += ["", "## Toplam", ""]
    for key, value in result["totals"].items():
        lines.append(f"- `{key}`: **{value}**")
    lines += ["", "## Pencere benzetimi (train, 1000 token)", ""]
    for category, w in result["window_simulation"].items():
        lines.append(f"- {category}: {w['windows_1000']} pencere, "
                     f"{w['windows_with_mid_eos']} pencerede ortada EOS "
                     f"({w['mid_eos_share'] * 100:.1f}%), PAD 0")
    lines.append("")
    (REPORTS / "EOS_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
