"""Yeni turnstop checkpoint'lerini 4 kriter icin degerlendir (read-only)."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(ROOT / "tests" / "generation"), str(HERE)]

import config
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer
from dataset import CategoryDataset
from chat_format import eos_token_id as chat_eos
from evaluate import category_macro_metrics
import test_conversation_benchmark as benchmark
from in_memory_benchmark import greedy_args, benchmark_args
from k3_final_diagnose import first_token_and_eos, role_echo_count, sha256

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = EquinoxaiTokenizer()
eos = chat_eos(tok)
ds = CategoryDataset.from_json(
    str(ROOT / "training" / "dataset.json"), tok, config.MAX_SEQ_LEN,
    seed=getattr(config, "DATASET_SEED", 42),
    validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
    cache_dir=ROOT / "training" / ".token_cache", eos_token_id=eos,
)

specs = [
    ("turnstop_best", ROOT / "training/checkpoints/equinoxai_k3_turnstop_best.pt"),
    ("turnstop", ROOT / "training/checkpoints/equinoxai_k3_turnstop.pt"),
]
out = {}
for label, path in specs:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    m = category_macro_metrics(model, ds, device=device, amp_enabled=(device.type == "cuda"),
                               amp_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16),
                               windows=100, batch_size=2)
    ft = first_token_and_eos(model, tok, device, eos, tokens=96)
    entry = {
        "file": path.name, "sha256": sha256(path), "step": state.get("step"),
        "saved_best_macro": state.get("best_macro_val_loss"),
        "macro_loss": round(m["macro_loss"], 6), "overall_loss": round(m["overall"]["loss"], 6),
        "per_category": {n: round(i["loss"], 6) for n, i in m["per_category"].items()},
        "first_token": {k: ft[k] for k in ("unique_first_tokens", "normalized_entropy",
                                          "eos_median_rank", "eos_in_top10", "eos_mean_prob")},
        "first_tokens": ft["first_tokens"],
    }
    for variant, make_args in (("greedy", greedy_args), ("sampling", benchmark_args)):
        s = benchmark.run_with_model(model, label, device, make_args(), step=state.get("step"))
        entry[variant] = {
            "passed": s["passed"], "total": s["total"], "meaningful": s["meaningful"],
            "eos_hits": s["eos_hits"], "role_echo": role_echo_count(s),
            "avg_repeat": s["avg_repeat"], "avg_digits": s["avg_digits"], "empty": s["empty"],
            "results": [{"key": r["key"], "passed": r["passed"], "echo": r["echo"],
                         "tokens": r["tokens"], "text": r["text"][:200]} for r in s["results"]],
        }
    out[label] = entry
    print(f"\n=== {label} ({path.name}) step {entry['step']} ===")
    print(f"macro={entry['macro_loss']} overall={entry['overall_loss']}")
    print(f"eos_med_rank={entry['first_token']['eos_median_rank']} eos_top10={entry['first_token']['eos_in_top10']}")
    print(f"uniq1={entry['first_token']['unique_first_tokens']} normH={entry['first_token']['normalized_entropy']}")
    print(f"greedy pass={entry['greedy']['passed']} echo={entry['greedy']['role_echo']} eos={entry['greedy']['eos_hits']}")
    print(f"sampling pass={entry['sampling']['passed']} echo={entry['sampling']['role_echo']} eos={entry['sampling']['eos_hits']} repeat={entry['sampling']['avg_repeat']}")
    del model
    torch.cuda.empty_cache()

Path(HERE / "k3_eval_new.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print("\nWROTE k3_eval_new.json")
