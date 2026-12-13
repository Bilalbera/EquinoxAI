"""K3 refinement: EOS örnekleme ölçümü (eğitim başlatmaz, ağırlık yazmaz).

Ölçer:
- EOS token id'leri ve chat_format'ın seçtiği id
- Belgelerin kaçta kaçının sonu EOS (train / validation)
- Farklı ``eos_boundary_fraction`` değerlerinde pencerelerin kaçta kaçının
  hedef (y) dizisinin son tokenı EOS ile bitiyor
- Aynı örneklemede kategori paylarının bozulup bozulmadığı
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CACHE = ROOT / "training" / ".token_cache"


def build(tokenizer, eos_id, cache_dir):
    return CategoryDataset.from_json(
        ROOT / "training" / "dataset.json", tokenizer, config.MAX_SEQ_LEN,
        seed=42, validation_fraction=0.1, cache_dir=cache_dir,
        eos_token_id=eos_id,
    )


def main():
    tokenizer = EquinoxaiTokenizer()
    im_end = tokenizer.tokenizer.token_to_id("<|im_end|>")
    eot = tokenizer.tokenizer.token_to_id("<|endoftext|>")
    eos = chat_format.eos_token_id(tokenizer)
    print(f"vocab={config.VOCAB_SIZE} <|im_end|>={im_end} <|endoftext|>={eot} "
          f"chat_format.eos={eos}")
    assert eos == im_end, "chat_format EOS, eğitimde kullanılan tokenla aynı değil"
    print(f"decode([{eos}]) = {tokenizer.decode([eos])!r}")

    tmp = Path(tempfile.mkdtemp(prefix="eos_measure_"))
    dataset = build(tokenizer, eos, CACHE)
    for split in ("train", "validation"):
        docs = [doc for docs in getattr(dataset, split).values() for doc in docs]
        ending = sum(1 for doc in docs if doc.tokens()[-1].item() == eos)
        print(f"{split}: {len(docs)} belge | sonu EOS: {ending} "
              f"({100 * ending / max(1, len(docs)):.2f}%)")
    qa = dataset.train["qa_chat"]
    print(f"qa_chat train: {len(qa)} belge | sonu EOS: "
          f"{sum(1 for doc in qa if doc.tokens()[-1].item() == eos)}")

    N = 1000
    for fraction in (0.0, 0.25, 0.50):
        ds = build(tokenizer, eos, tmp / f"f{fraction}")
        last = any_eos = 0
        for _ in range(N // config.BATCH_SIZE):
            _, y = ds.sample_batch(
                "train", config.BATCH_SIZE, torch.device("cpu"),
                category_weights=config.TRAIN_CATEGORY_WEIGHTS,
                pin_memory=False, eos_boundary_fraction=fraction,
            )
            last += int((y[:, -1] == eos).sum())
            any_eos += int((y == eos).any(dim=1).sum())
        counts = ds.train_category_counts
        total = sum(counts.values())
        shares = {name: round(100 * value / total, 2)
                  for name, value in sorted(counts.items())}
        print(f"fraction {fraction:.2f}: son token EOS {last}/{N} "
              f"({100 * last / N:.1f}%) | en az bir EOS {any_eos}/{N} "
              f"({100 * any_eos / N:.1f}%) | boundary {ds.train_boundary_windows}")
        print(f"   kategori %: {shares}")


if __name__ == "__main__":
    main()
