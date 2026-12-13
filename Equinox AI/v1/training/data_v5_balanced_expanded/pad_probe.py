#!/usr/bin/env python3
"""PAD / BOS / EOS gerçek kimlik sondası.

Hiçbir dosyayı değiştirmez. Tokenizer'ın gerçek kimliklerini, 0 ID'sinin
geçerli bir token olup olmadığını ve eğitim/üretim hattında hangi kimliğin
kullanıldığını ölçer. Çıktı: reports/pad_probe.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import torch  # noqa: E402

import chat_format  # noqa: E402
import config  # noqa: E402
from dataset import CategoryDataset, tokenizer_fingerprint  # noqa: E402
from tokenizer.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, EquinoxaiTokenizer  # noqa: E402

OUT = HERE / "reports" / "pad_probe.json"


def inner(tokenizer):
    return tokenizer.tokenizer


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tok = EquinoxaiTokenizer()
    raw = inner(tok)

    ids = {name: raw.token_to_id(name) for name in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN)}
    result = {
        "vocabulary_size": raw.get_vocab_size(),
        "config_vocab_size": config.VOCAB_SIZE,
        "special_token_names": {"pad": PAD_TOKEN, "bos": BOS_TOKEN, "eos": EOS_TOKEN},
        "special_token_ids": ids,
        "chat_eos_token_id": chat_format.eos_token_id(tok),
        "tokenizer_fingerprint": tokenizer_fingerprint(tok, chat_format.eos_token_id(tok)),
        "decode": {},
        "id_zero": {},
        "encode_special_text": {},
    }

    for label, token_id in (("pad", ids[PAD_TOKEN]), ("bos", ids[BOS_TOKEN]),
                            ("eos", ids[EOS_TOKEN])):
        result["decode"][label] = raw.decode([token_id]) if token_id is not None else None
    result["decode"]["id_0"] = raw.decode([0])
    result["id_zero"] = {
        "id": 0,
        "is_valid_token": raw.id_to_token(0) is not None,
        "token": raw.id_to_token(0),
        "equals_pad": ids[PAD_TOKEN] == 0,
    }
    for name in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN):
        result["encode_special_text"][name] = tok.encode(name)

    # Gerçek eğitim verisinde PAD kimliği geçiyor mu?
    base = ROOT / "training" / "data_v5_balanced" / "reports" / "dataset_v5_balanced.json"
    if base.is_file():
        import tempfile

        manifest = json.loads(base.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            ds = CategoryDataset(
                manifest["categories"], tok, seq_len=1000, seed=20261212,
                validation_fraction=0.1, cache_dir=tmp,
                eos_token_id=chat_format.eos_token_id(tok),
                manifest_dir=ROOT / "training")
            pad_occurrences = 0
            eos_occurrences = 0
            bos_occurrences = 0
            total = 0
            for pools in (ds.train, ds.validation):
                for docs in pools.values():
                    for doc in docs:
                        row = doc.tokens()
                        total += row.numel()
                        pad_occurrences += int((row == ids[PAD_TOKEN]).sum())
                        eos_occurrences += int((row == ids[EOS_TOKEN]).sum())
                        bos_occurrences += int((row == ids[BOS_TOKEN]).sum())
            x, y, mask = ds.sample_batch_masked("train", 2, torch.device("cpu"))
            overlapping = int(((x == ids[PAD_TOKEN]) & mask).sum())
        result["real_dataset"] = {
            "documents": sum(len(v) for v in ds.train.values())
            + sum(len(v) for v in ds.validation.values()),
            "tokens_on_disk": total,
            "pad_tokens": pad_occurrences,
            "bos_tokens": bos_occurrences,
            "eos_tokens": eos_occurrences,
            "pad_tokens_inside_supervised_targets": overlapping,
            "sample_batch_shape": list(x.shape),
        }

    # initialize_eos değeri: config EOS_BOUNDARY_FRACTION
    result["eos_boundary_fraction"] = config.EOS_BOUNDARY_FRACTION

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
