# -*- coding: utf-8 -*-
"""K3 144/16 split sonrası kategori ağırlığı ÖNERİSİ.

Mevcut config dosyası DEĞİŞTİRİLMEZ. Yalnızca geçici cache ile gerçek veri
yüklenir, train token hacimleri ölçülür ve karekök-token ağırlıkları
hesaplanıp `_k3_weight_proposal.json` dosyasına yazılır.

Ağırlıklar yalnızca train split'i için geçerlidir; validation doğal dağılımı
korur (dataset.py).
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # .../Equinox AI/v1
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(HERE)]

import config                                        # noqa: E402
from tokenizer import EquinoxaiTokenizer             # noqa: E402
from dataset import CategoryDataset, TOKEN_CACHE_VERSION  # noqa: E402
from k3_split_manifest import (MANIFEST_PATH, TRAIN_PATH, VALIDATION_PATH,
                               load_rows, normalize_weights,
                               sqrt_token_weights)   # noqa: E402

MANIFEST = ROOT / "training" / "dataset.json"
OUT = HERE / "_k3_weight_proposal.json"


def dataset_summary(categories, tokenizer, eos_id, cache_dir, manifest_dir):
    dataset = CategoryDataset(categories, tokenizer, config.MAX_SEQ_LEN, seed=42,
                              validation_fraction=0.1, cache_dir=cache_dir,
                              eos_token_id=eos_id, manifest_dir=manifest_dir)
    return dataset, dataset.summary()


def main() -> int:
    tokenizer = EquinoxaiTokenizer()
    eos_id = tokenizer.special_token_id("<|im_end|>")
    tmp = Path(tempfile.mkdtemp(prefix="k3_weight_proposal_"))
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
        existing_categories = copy.deepcopy(manifest["categories"])
        existing_ds, existing = dataset_summary(
            existing_categories, tokenizer, eos_id, tmp / "existing",
            ROOT / "training")

        combined_categories = copy.deepcopy(manifest["categories"])
        combined_categories["qa_chat"]["documents"].extend([
            {"path": str(TRAIN_PATH), "source": "K3 split train"},
            {"path": str(VALIDATION_PATH), "source": "K3 split validation"},
        ])
        combined_ds, combined = dataset_summary(
            combined_categories, tokenizer, eos_id, tmp / "combined",
            ROOT / "training")

        existing_train = existing["train_tokens"]
        combined_train = combined["train_tokens"]
        proposal = normalize_weights(sqrt_token_weights(combined_train))
        old = dict(config.TRAIN_CATEGORY_WEIGHTS)

        split_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        new_rows = load_rows()
        new_train_tokens = sum(
            entry["tokens"] for entry in split_manifest["documents"]
            if entry["split"] == "train")

        comparison = {}
        for category in sorted(combined_train):
            comparison[category] = {
                "existing_train_tokens": existing_train.get(category, 0),
                "new_train_tokens": combined_train[category] - existing_train.get(category, 0),
                "combined_train_tokens": combined_train[category],
                "old_weight": old.get(category),
                "proposed_weight": proposal.get(category),
                "delta": round(proposal.get(category, 0.0) - old.get(category, 0.0), 6),
                "ratio_new_over_old": round(proposal.get(category, 0.0) / old[category], 4)
                if old.get(category) else None,
            }

        # Eski ağırlıkların aynı formülle ne kadar uyumlu olduğunu göster.
        old_formula = sqrt_token_weights(existing_train) if all(
            value > 0 for value in existing_train.values()) else {}
        old_formula_deviation = {
            name: round(old_formula[name] - old[name], 6)
            for name in sorted(old) if name in old_formula
        }

        mapping = {}
        for category, stats in sorted(split_manifest["category_stats"].items()):
            mapping[category] = {
                "documents": stats["documents"],
                "dataset_category": "qa_chat",
                "in_dataset_json": any(
                    category in entry.get("documents", [])
                    for entry in combined_categories.values()
                    if isinstance(entry, dict)),
                "in_TRAIN_CATEGORY_WEIGHTS": category in old,
                "tokens": stats["tokens"],
                "supervised_tokens": stats["supervised_tokens"],
                "train_tokens": stats["train_tokens"],
                "validation_tokens": stats["validation_tokens"],
            }

        report = {
            "cache_version": TOKEN_CACHE_VERSION,
            "existing": {
                "documents": sum(existing["train_documents"].values())
                + sum(existing["validation_documents"].values()),
                "train_documents": existing["train_documents"],
                "validation_documents": existing["validation_documents"],
                "train_tokens": existing_train,
                "cache_id": existing_ds.cache_id,
            },
            "combined": {
                "documents": sum(combined["train_documents"].values())
                + sum(combined["validation_documents"].values()),
                "train_documents": combined["train_documents"],
                "validation_documents": combined["validation_documents"],
                "train_tokens": combined_train,
                "validation_tokens": combined["validation_tokens"],
                "cache_id": combined_ds.cache_id,
                "qa_chat_train_documents": combined["train_documents"].get("qa_chat"),
                "qa_chat_validation_documents": combined["validation_documents"].get("qa_chat"),
                "new_train_tokens": new_train_tokens,
            },
            "split": {
                "train": split_manifest["train_total"],
                "validation": split_manifest["validation_total"],
                "per_category": split_manifest["per_category"],
                "source_unchanged": split_manifest["source_integrity"]["unchanged"],
            },
            "category_mapping": mapping,
            "weights": {
                "formula": "sqrt(train_tokens) / sum(sqrt(train_tokens))",
                "old": old,
                "old_sum": round(sum(old.values()), 12),
                "proposed": proposal,
                "proposed_sum": round(sum(proposal.values()), 12),
                "comparison": comparison,
                "old_formula_deviation": old_formula_deviation,
                "old_formula_max_abs_deviation": max(
                    (abs(value) for value in old_formula_deviation.values()), default=0.0),
                "normalization": {
                    "all_positive": all(value > 0 for value in proposal.values()),
                    "sum_is_one": abs(sum(proposal.values()) - 1.0) < 1e-9,
                    "max_to_min_ratio": round(max(proposal.values()) / min(proposal.values()), 3),
                },
            },
            "qa_chat": {
                "train_tokens_before": existing_train.get("qa_chat"),
                "train_tokens_after": combined_train.get("qa_chat"),
                "growth_percent": round(
                    (combined_train.get("qa_chat", 0) - existing_train.get("qa_chat", 0))
                    / existing_train["qa_chat"] * 100, 2),
                "weight_before": old.get("qa_chat"),
                "weight_after": proposal.get("qa_chat"),
            },
            "notes": [
                "Config değiştirilmedi; bu yalnızca öneridir.",
                "Yeni 8 staging kategorisi dataset_category=qa_chat altında birleşir; alt kategori payları ağırlıkla değil qa_chat içi doğal token dağılımıyla belirlenir.",
                "Yeni kategoriler ayrı üst düzey kategori yapılırsa TRAIN_CATEGORY_WEIGHTS'te bulunmadıkları için ağırlıkları 0 olur.",
            ],
        }
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")

        print(f"existing docs={report['existing']['documents']} "
              f"combined docs={report['combined']['documents']}")
        print(f"qa_chat train docs={combined['train_documents'].get('qa_chat')} "
              f"val={combined['validation_documents'].get('qa_chat')}")
        print(f"weights sum={sum(proposal.values()):.12f} "
              f"max/min={max(proposal.values())/min(proposal.values()):.3f}")
        for name in sorted(proposal):
            print(f"  {name:28s} {old.get(name, 0):.6f} -> {proposal[name]:.6f} "
                  f"({proposal[name]-old.get(name, 0):+.6f})")
        print("written:", OUT.relative_to(ROOT))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
