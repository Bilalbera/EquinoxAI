"""K3 Stage A — eğitim sonrası değerlendirme (salt okunur).

Checkpoint'leri strict yükler, SHA-256 hesaplar, birleşik validation metriklerini
ve 18 istem generation benchmark'ını K2 baseline protokolüyle çalıştırır.
Ağırlık yazmaz; yalnızca JSON raporu üretir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tests" / "generation"))

import config  # noqa: E402
import in_memory_benchmark  # noqa: E402
import test_conversation_benchmark as benchmark  # noqa: E402
from chat_format import eos_token_id as chat_eos_token_id  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from evaluate import category_macro_metrics, load_model_checkpoint  # noqa: E402
from stage_eval import PROMPTS, build_generation_prompt  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TRAIN = ROOT / "training"
CKPT_DIR = TRAIN / "checkpoints"
MANIFEST = TRAIN / "dataset_k3.json"
CACHE_DIR = TRAIN / ".token_cache_k3"
BASELINE = TRAIN / "k3_prep" / "data_development" / "_k2_k3_baseline.json"
BASE_GEN = TRAIN / "k3_prep" / "data_development" / "_k2_baseline_generation.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def eos_first_token(model, tokenizer, device, eos_id):
    """5 sabit istemde ilk üretim pozisyonunda EOS olasılığı ve rank'ı."""
    out = []
    model.eval()
    with torch.inference_mode():
        for item in PROMPTS:
            text = build_generation_prompt(item["prompt"])
            ids = tokenizer.encode(text)
            x = torch.tensor([ids[-config.MAX_SEQ_LEN:]], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(x)
            last = logits[0, -1].float()
            probs = torch.softmax(last, dim=-1)
            eos_prob = float(probs[eos_id].item())
            rank = int((last > last[eos_id]).sum().item()) + 1
            out.append({"prompt": item["name"], "eos_prob": round(eos_prob, 6),
                        "eos_rank": rank, "top1": int(torch.argmax(last).item())})
    return out


def evaluate(ckpt: Path, dataset, tokenizer, device, label):
    model = load_model_checkpoint(ckpt, device)
    metrics = category_macro_metrics(model, dataset, device=device, amp_enabled=True,
                                     amp_dtype=torch.bfloat16, windows=100, batch_size=2)
    args = in_memory_benchmark.benchmark_args(tokens=60, temperature=0.8, top_k=40)
    gen = benchmark.run_with_model(model, label, device, args)
    eos = eos_first_token(model, tokenizer, device, chat_eos_token_id(tokenizer))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, gen, eos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(TRAIN / "k3_prep" / "k3_training" / "stage_a_eval.json"))
    options = parser.parse_args()

    device = torch.device("cuda")
    tokenizer = EquinoxaiTokenizer()
    dataset = CategoryDataset.from_json(
        MANIFEST, tokenizer, config.MAX_SEQ_LEN, seed=42, validation_fraction=0.1,
        cache_dir=CACHE_DIR, eos_token_id=chat_eos_token_id(tokenizer),
    )
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    base_gen = json.loads(BASE_GEN.read_text(encoding="utf-8"))

    report = {
        "baseline": {
            "overall": base["metrics"]["overall"], "macro_loss": base["metrics"]["macro_loss"],
            "per_category": {k: v["loss"] for k, v in base["metrics"]["per_category"].items()},
            "generation": {k: base_gen[k] for k in ("passed", "total", "meaningful", "eos_hits", "avg_tokens", "avg_repeat")},
            "eos_first_token": base["eos_first_token"],
        },
        "checkpoints": {},
    }

    for name in ("equinoxai_k3_chat_a_best.pt", "equinoxai_k3_chat_b_best.pt", "equinoxai_k3_chat_b.pt"):
        path = CKPT_DIR / name
        if not path.is_file():
            report["checkpoints"][name] = {"error": "missing"}
            continue
        print(f"\n=== {name} ===", flush=True)
        sha = sha256_file(path)
        state = torch.load(path, map_location="cpu", weights_only=False)
        step = int(state.get("step", 0))
        best_macro = state.get("best_macro_val_loss")
        del state
        metrics, gen, eos = evaluate(path, dataset, tokenizer, device, label=name.replace(".pt", ""))
        report["checkpoints"][name] = {
            "sha256": sha, "step": step, "best_macro_val_loss": best_macro,
            "size": path.stat().st_size,
            "metrics": metrics,
            "generation": {k: gen[k] for k in ("passed", "total", "meaningful", "empty", "avg_tokens",
                                               "avg_seconds", "avg_repeat", "avg_digits", "ran_to_max", "eos_hits")},
            "generation_results": gen["results"],
            "eos_first_token": eos,
        }
        print(f"{name}: overall={metrics['overall']['loss']:.6f} macro={metrics['macro_loss']:.6f} "
              f"ppl={metrics['overall']['perplexity']:.2f} acc={metrics['overall']['accuracy']*100:.3f}% "
              f"gen={gen['passed']}/{gen['total']} meaningful={gen['meaningful']} eos={gen['eos_hits']}", flush=True)

    out = Path(options.output)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {out}", flush=True)


if __name__ == "__main__":
    main()
