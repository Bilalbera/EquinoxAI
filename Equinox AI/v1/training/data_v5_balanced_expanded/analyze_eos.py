#!/usr/bin/env python3
"""Genişletilmiş set için EOS, loss maskesi ve pencere analizi.

Ölçümler: içerik tokenı, tur başına EOS, loss'a giren token payı, cevap
sonu noktalama, 1000 tokenlık pencere benzetimi ve padding sayısı. Hiçbir
ayarı değiştirmez; ``EOS_BOUNDARY_FRACTION`` yalnızca raporlanır.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))

from common import CATEGORIES, EOS_ID, PAD_ID, TOK  # noqa: E402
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
        truncated = 0
        for split in ("train", "validation"):
            for row in load(category, split):
                turns = parse_chat_turns(row["text"])
                assistant = [t for t in turns if t.role == "assistant"]
                ids, keep = chat_token_labels(row["text"], TOK, EOS_ID)
                stats["docs"] += 1
                stats["content_tokens"] += len(ids)
                stats["eos_tokens"] += ids.count(EOS_ID)
                stats["pad_tokens"] += ids.count(PAD_ID)
                stats["loss_tokens"] += sum(keep)
                stats["assistant_turns"] += len(assistant)
                for turn in assistant:
                    body = turn.body.rstrip()
                    last = body.splitlines()[-1].strip() if body else ""
                    if body.endswith((".", "!", "?", "`", ")", ":", "}", "]",
                                      "\"", "”", "…")):
                        endings["terminal"] += 1
                    elif (last.startswith("- ") or last.startswith("|")
                          or re.match(r"^\d+\.\s", last)
                          or len(body.split()) == 1
                          or body.strip().lower() == "pozitif değil"
                          or row.get("subtopic") in {"liste", "tablo", "format"}):
                        endings["list_or_short"] += 1
                    else:
                        endings["no_terminal"] += 1
                        truncated += 1
        stats["truncated_answers"] = truncated
        stats["eos_per_1000_tokens"] = round(
            stats["eos_tokens"] / max(1, stats["content_tokens"]) * 1000, 2)
        stats["loss_token_share"] = round(
            stats["loss_tokens"] / max(1, stats["content_tokens"]), 4)
        result["per_category"][category] = dict(stats)
        result["per_category"][category]["endings"] = dict(endings)
        for key in ("docs", "content_tokens", "eos_tokens", "pad_tokens",
                    "loss_tokens", "assistant_turns", "truncated_answers"):
            grand[key] += stats[key]

        stream = []
        for row in load(category, "train"):
            ids, _ = chat_token_labels(row["text"], TOK, EOS_ID)
            stream.extend(ids)
        windows = eos_mid = 0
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
                     "kısa son pencere kırpılır, PAD eklenmez."),
        }

    content = grand["content_tokens"]
    result["totals"] = {
        "docs": grand["docs"],
        "content_tokens": content,
        "eos_tokens": grand["eos_tokens"],
        "pad_tokens": grand["pad_tokens"],
        "eos_share_of_all_tokens": round(
            grand["eos_tokens"] / max(1, content + grand["eos_tokens"]), 4),
        "assistant_turns": grand["assistant_turns"],
        "loss_tokens": grand["loss_tokens"],
        "loss_token_share": round(grand["loss_tokens"] / max(1, content), 4),
        "truncated_answers": grand["truncated_answers"],
        "eos_boundary_fraction_existing": 0.75,
        "eos_boundary_fraction_changed": False,
        "note": ("EOS_BOUNDARY_FRACTION değiştirilmedi. Her asistan turu kendi "
                 "EOS'unu taşır; ayar yalnızca pencere sınırı seçimini etkiler."),
    }
    (REPORTS / "eos_analysis_expanded.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# EquinoxAI V5 Genişletilmiş Set — EOS ve Pencere Analizi", "",
             "| Kategori | Belge | İçerik token | EOS | PAD | Tur | Loss payı | "
             "1000 token başına EOS | Noktalamasız |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for category in CATEGORIES:
        s = result["per_category"][category]
        lines.append(f"| {category} | {s['docs']} | {s['content_tokens']} | "
                     f"{s['eos_tokens']} | {s['pad_tokens']} | {s['assistant_turns']} | "
                     f"{s['loss_token_share'] * 100:.1f}% | "
                     f"{s['eos_per_1000_tokens']:.2f} | {s['truncated_answers']} |")
    lines += ["", "## Toplam", ""]
    for key, value in result["totals"].items():
        lines.append(f"- `{key}`: **{value}**")
    lines += ["", "## Pencere benzetimi (train, 1000 token)", ""]
    for category, w in result["window_simulation"].items():
        lines.append(f"- {category}: {w['windows_1000']} pencere, "
                     f"{w['windows_with_mid_eos']} pencerede ortada EOS "
                     f"({w['mid_eos_share'] * 100:.1f}%), PAD 0")
    (REPORTS / "EOS_ANALYSIS_EXPANDED.md").write_text("\n".join(lines) + "\n",
                                                      encoding="utf-8")
    print(json.dumps(result["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
