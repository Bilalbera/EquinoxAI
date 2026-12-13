"""EquinoxAI 1.0 cekirdek iyilestirme — yeni manifest denetimi.

Dataset'i gerçekten olusturur (cache .token_cache_core) ve olcer:
kategori bazli train/validation belge ve token sayilari, assistant (loss'a
giren) token orani, karekok-token agirlik onerisi.

Cikti: training/core_fix/reports/audit_core.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

MANIFEST = ROOT / "training" / "dataset_core.json"
CACHE = ROOT / "training" / ".token_cache_core"
OUT = ROOT / "training" / "core_fix" / "reports" / "audit_core.json"


def main() -> int:
    tokenizer = EquinoxaiTokenizer()
    dataset = CategoryDataset.from_json(
        MANIFEST, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=CACHE,
        eos_token_id=chat_format.eos_token_id(tokenizer),
    )
    summary = dataset.summary()
    rows = {}
    for category in dataset.train:
        train_docs = dataset.train[category]
        val_docs = dataset.validation[category]
        train_tokens = sum(d.token_count for d in train_docs)
        train_supervised = sum(int(d.masks().sum().item()) for d in train_docs)
        val_tokens = sum(d.token_count for d in val_docs)
        val_supervised = sum(int(d.masks().sum().item()) for d in val_docs)
        rows[category] = {
            "train_documents": len(train_docs),
            "validation_documents": len(val_docs),
            "train_tokens": train_tokens,
            "validation_tokens": val_tokens,
            "train_supervised_tokens": train_supervised,
            "assistant_token_ratio": round(train_supervised / train_tokens, 4) if train_tokens else 0,
            "validation_assistant_token_ratio": round(val_supervised / val_tokens, 4) if val_tokens else 0,
        }
    total_train = sum(r["train_tokens"] for r in rows.values())
    weights = {name: round(math.sqrt(r["train_tokens"]) / sum(
        math.sqrt(x["train_tokens"]) for x in rows.values()), 6) for name, r in rows.items()}
    weights = {k: v for k, v in weights.items()}
    report = {
        "manifest": str(MANIFEST),
        "cache_id": summary["cache_id"],
        "total_train_documents": sum(r["train_documents"] for r in rows.values()),
        "total_validation_documents": sum(r["validation_documents"] for r in rows.values()),
        "total_train_tokens": total_train,
        "total_validation_tokens": sum(r["validation_tokens"] for r in rows.values()),
        "per_category": rows,
        "sqrt_token_weights": weights,
        "sqrt_token_weights_sum": round(sum(weights.values()), 6),
        "categories_without_validation": summary["categories_without_validation"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
