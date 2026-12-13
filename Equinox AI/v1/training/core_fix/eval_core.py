"""EquinoxAI 1.0 cekirdek iyilestirme — egitim sonrasi degerlendirme.

Bir checkpoint icin validation metrikleri (overall / macro / PPL / accuracy),
6 gerçek sohbet testi ve 18 istemli benchmark'i ayni protokolle calistirir;
birden fazla decoding varyantini olcer.

    python training/core_fix/eval_core.py --checkpoint <ckpt> --label <ad> \
        --data training/dataset_core.json --out training/core_fix/reports/<ad>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "core_fix"))
sys.path.insert(0, str(ROOT / "tests" / "generation"))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
import chat_format  # noqa: E402
import diagnose as D  # noqa: E402
import test_conversation_benchmark as benchmark  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from evaluate import category_macro_metrics  # noqa: E402

VARIANTS = {
    "chat_default": dict(tokens=80, temperature=0.8, top_k=40),
    "bench_default": dict(tokens=96, temperature=0.7, top_k=40),
    "tuned": dict(tokens=96, temperature=0.6, top_k=40, top_p=0.9, rep=1.1, ngram=4),
    "tuned_low": dict(tokens=96, temperature=0.5, top_k=40, top_p=0.9, rep=1.15, ngram=3),
}


def bench_args(settings):
    return Namespace(tokens=settings.get("tokens", 96),
                     temperature=settings.get("temperature", 0.7),
                     top_k=settings.get("top_k", 40),
                     top_p=settings.get("top_p"),
                     repetition_penalty=settings.get("rep"),
                     no_repeat_ngram=settings.get("ngram", 0),
                     quiet=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--data", default=str(ROOT / "training" / "dataset_core.json"))
    parser.add_argument("--cache-dir", default=str(ROOT / "training" / ".token_cache_core"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--windows", type=int, default=100)
    parser.add_argument("--variants", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = D.EquinoxaiTokenizer()

    model, state = D.load_model(Path(args.checkpoint), device)
    report = {"label": args.label, "checkpoint": str(args.checkpoint),
              "sha256": D.sha256_file(Path(args.checkpoint)),
              "step": state.get("step"),
              "best_macro_val_loss": state.get("best_macro_val_loss")}

    dataset = CategoryDataset.from_json(
        Path(args.data), tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=Path(args.cache_dir),
        eos_token_id=chat_format.eos_token_id(tokenizer),
    )
    metrics = category_macro_metrics(
        model, dataset, device=device, amp_enabled=amp_enabled,
        amp_dtype=amp_dtype, windows=args.windows,
        batch_size=getattr(config, "BATCH_SIZE", 2))
    report["metrics"] = metrics
    print(f"[{args.label}] overall={metrics['overall']['loss']:.4f} "
          f"macro={metrics['macro_loss']:.4f} "
          f"ppl={metrics['overall']['perplexity']:.2f} "
          f"acc={metrics['overall']['accuracy'] * 100:.2f}%", flush=True)
    del dataset

    selected = VARIANTS if args.variants else {"chat_default": VARIANTS["chat_default"]}
    report["real_chat"] = {}
    report["benchmark_18"] = {}
    for name, settings in selected.items():
        real = D.run_real_tests(model, tokenizer, device, amp_dtype,
                                tokens=settings["tokens"],
                                temperature=settings["temperature"],
                                top_k=settings["top_k"],
                                top_p=settings.get("top_p"),
                                rep=settings.get("rep"),
                                ngram=settings.get("ngram"))
        report["real_chat"][name] = real
        bench = benchmark.run_with_model(model, f"{args.label}:{name}", device,
                                         bench_args(settings),
                                         step=state.get("step"),
                                         macro_val_loss=state.get("best_macro_val_loss"))
        report["benchmark_18"][name] = bench
        print(f"[{args.label}:{name}] real={real['passed']}/6 "
              f"bench={bench['passed']}/18 meaningful={bench['meaningful']} "
              f"eos={bench['eos_hits']} repeat={bench['avg_repeat']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[eval] yazildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
