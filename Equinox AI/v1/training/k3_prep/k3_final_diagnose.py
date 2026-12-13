"""K3 kapsamli teshis: uc checkpoint karsilastirmasi (salt-okunur).

Hicbir agirlik yazilmaz; checkpoint'ler yalnizca okunur. Cikti JSON + ozet.

Olculenler (her checkpoint icin):
  * SHA-256 / adim / config uyumu / parametre sayisi
  * kategori + overall + makro validation loss (sabit 100 pencere)
  * 18 istem, greedy ilk-token dagilimi ve normalize entropi
  * EOS median rank + ortalama olasilik (ilk uretim adimi, 18 istem)
  * rol-etiketi echo orani (greedy + sampling)
  * 4-gram tekrar orani
  * 18 istem benchmark: greedy (T=1.0 top-k 1) + sampling (T=0.7 top-k 40)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(ROOT / "tests" / "generation")]

import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from chat_format import eos_token_id as chat_eos  # noqa: E402
from evaluate import category_macro_metrics  # noqa: E402
import test_conversation_benchmark as benchmark  # noqa: E402
from in_memory_benchmark import greedy_args, benchmark_args  # noqa: E402

ROLE_LABELS = ("EquinoxAI:", "Kullanıcı:", "Hasta:", "Doktor:", "Can:", "Öğretmen:", "Asistan:")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    return model, state, params


def build_prompt(tokenizer, prompt_text, budget):
    """test_conversation_benchmark.generate_results ile birebir ayni istem kurucu."""
    body = prompt_text
    history = []
    if body.startswith(chat_format.USER_PREFIX) and "\n" in body:
        lines = body.split("\n")
        turns = []
        for line in lines:
            if line.startswith(chat_format.USER_PREFIX):
                turns.append(("user", line[len(chat_format.USER_PREFIX):]))
            elif line.startswith(chat_format.ASSISTANT_PREFIX):
                turns.append(("assistant", line[len(chat_format.ASSISTANT_PREFIX):]))
        if turns and turns[-1][0] == "assistant" and turns[-1][1] == "":
            turns = turns[:-1]
        while turns and turns[-1][0] == "assistant":
            turns = turns[:-1]
        if turns:
            last = turns[-1][1]
            for role, text in turns[:-1]:
                if role == "user":
                    history.append([text, ""])
                else:
                    history[-1][1] = text
            body = last
    ids, _ = chat_format.encode_prompt(tokenizer, [tuple(h) for h in history], body, budget)
    return ids


def first_token_and_eos(model, tokenizer, device, eos_id, tokens=96):
    """Her istem icin greedy ilk token + EOS rank/olasilik."""
    amp = device.type == "cuda"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if amp else torch.float32
    first_tokens = []
    entropies = []
    eos_ranks = []
    eos_probs = []
    for key, group, prompt_text, criterion, expectation in benchmark.TESTS:
        ids = build_prompt(tokenizer, prompt_text, config.MAX_SEQ_LEN - tokens - 4)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            logits = model(inp)[0, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        top1 = int(torch.argmax(logits).item())
        first_tokens.append(tokenizer.decode([top1]))
        p = probs.clamp_min(1e-12)
        entropies.append(float(-(p * p.log()).sum().item()))
        # EOS rank: kac token EOS'tan daha olasi
        if eos_id is not None:
            eos_prob = float(probs[eos_id].item())
            rank = int((probs > probs[eos_id]).sum().item())
            eos_ranks.append(rank)
            eos_probs.append(eos_prob)
    entropies_sorted = sorted(entropies)
    counts = Counter(first_tokens)
    uniq = len(counts)
    norm_entropy = 0.0
    total = len(first_tokens)
    for c in counts.values():
        pr = c / total
        norm_entropy -= pr * math.log(pr)
    norm_entropy = norm_entropy / math.log(total) if total > 1 else 0.0
    return {
        "first_tokens": first_tokens,
        "unique_first_tokens": uniq,
        "normalized_entropy": round(norm_entropy, 4),
        "mean_token_entropy": round(sum(entropies) / len(entropies), 3),
        "first_token_counts": [[k, v] for k, v in counts.most_common()],
        "eos_median_rank": int(sorted(eos_ranks)[len(eos_ranks) // 2]) if eos_ranks else None,
        "eos_best_rank": min(eos_ranks) if eos_ranks else None,
        "eos_worst_rank": max(eos_ranks) if eos_ranks else None,
        "eos_in_top10": int(sum(1 for r in eos_ranks if r < 10)),
        "eos_mean_prob": float(sum(eos_probs) / len(eos_probs)) if eos_probs else None,
    }


def role_echo_count(summary):
    """Ozet sonuclarinda rol etiketi iceren istem sayisi."""
    n = 0
    for r in summary["results"]:
        text = r["text"]
        if any(lbl in text for lbl in ROLE_LABELS):
            n += 1
    return n


def verify_integrity():
    pre = {
        "equinoxai_k3_masked_best.pt": "2ac7b7cfdb431defd7cce531f682cd46720eb748a2869f1e6b3ab855c602442d",
        "equinoxai_k3_repair_best.pt": "b71652344f11d3fb6b6051bf8527437821a8fe124cd014f26657274ae6187aa6",
        "equinoxai_k3_repair.pt": "2bb2445ae123df1ffee882576cbda22143b25f8b4e0cfe98112206321a22dc06",
    }
    out = {}
    for name, expected in pre.items():
        p = ROOT / "training" / "checkpoints" / name
        got = sha256(p)
        out[name] = {"sha256": got, "matches_expected": got == expected}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--out", default=str(ROOT / "training" / "k3_prep" / "k3_final_diagnose.json"))
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    assert tokenizer.tokenizer.get_vocab_size() == config.VOCAB_SIZE
    eos_id = chat_eos(tokenizer)

    integrity = verify_integrity()
    print(json.dumps(integrity, ensure_ascii=False, indent=2), flush=True)

    dataset = None
    if not args.skip_validation:
        dataset = CategoryDataset.from_json(
            str(ROOT / "training" / "dataset.json"), tokenizer, config.MAX_SEQ_LEN,
            seed=getattr(config, "DATASET_SEED", 42),
            validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
            cache_dir=ROOT / "training" / ".token_cache",
            eos_token_id=eos_id,
        )
        print(f"Dataset summary: {dataset.summary()}", flush=True)

    checkpoints = [
        ("masked_best", ROOT / "training/checkpoints/equinoxai_k3_masked_best.pt"),
        ("repair_best", ROOT / "training/checkpoints/equinoxai_k3_repair_best.pt"),
        ("repair", ROOT / "training/checkpoints/equinoxai_k3_repair.pt"),
    ]

    report = {"integrity": integrity, "windows": args.windows, "checkpoints": {}}
    for label, path in checkpoints:
        print(f"\n===== {label} : {path.name} =====", flush=True)
        model, state, params = load_model(path, device)
        entry = {
            "file": path.name,
            "sha256": sha256(path),
            "step": state.get("step"),
            "best_macro_val_loss_saved": state.get("best_macro_val_loss"),
            "parameters": params,
            "config_match": True,
        }
        if dataset is not None:
            metrics = category_macro_metrics(
                model, dataset, device=device, amp_enabled=(device.type == "cuda"),
                amp_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16),
                windows=args.windows, batch_size=args.batch_size,
            )
            entry["validation"] = {
                "overall_loss": round(metrics["overall"]["loss"], 6),
                "overall_accuracy": round(metrics["overall"]["accuracy"], 6),
                "macro_loss": round(metrics["macro_loss"], 6),
                "per_category": {n: {"loss": round(i["loss"], 6), "accuracy": round(i["accuracy"], 6)}
                                 for n, i in metrics["per_category"].items()},
            }
            print(f"macro={metrics['macro_loss']:.6f} overall={metrics['overall']['loss']:.6f}", flush=True)

        ft = first_token_and_eos(model, tokenizer, device, eos_id, tokens=args.tokens)
        entry["first_token"] = ft
        print(f"unique_first={ft['unique_first_tokens']} normH={ft['normalized_entropy']} "
              f"eos_med_rank={ft['eos_median_rank']} eos_top10={ft['eos_in_top10']}", flush=True)

        # 18-prompt benchmark: greedy + sampling
        for variant, make_args in (("greedy", greedy_args), ("sampling", benchmark_args)):
            summary = benchmark.run_with_model(model, label, device, make_args(),
                                               step=state.get("step"), macro_val_loss=None,
                                               checkpoint=None)
            entry[variant] = {
                "passed": summary["passed"], "total": summary["total"],
                "meaningful": summary["meaningful"], "empty": summary["empty"],
                "eos_hits": summary["eos_hits"], "avg_repeat": summary["avg_repeat"],
                "avg_digits": summary["avg_digits"],
                "role_echo": role_echo_count(summary),
                "results": [{"key": r["key"], "passed": r["passed"], "echo": r["echo"],
                             "tokens": r["tokens"], "text": r["text"][:240]} for r in summary["results"]],
            }
            print(f"[{variant}] pass={summary['passed']}/{summary['total']} "
                  f"meaningful={summary['meaningful']} eos={summary['eos_hits']} "
                  f"echo={role_echo_count(summary)} repeat={summary['avg_repeat']}", flush=True)

        report["checkpoints"][label] = entry
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # post integrity
    report["integrity_post"] = verify_integrity()
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nWROTE {args.out}", flush=True)

    # compact comparison table
    print("\n=== COMPARISON ===")
    hdr = f"{'ckpt':<12}{'macro':>10}{'overall':>10}{'uniq1':>7}{'normH':>8}{'eosRank':>9}{'greedy':>8}{'sample':>8}{'echo_g':>8}{'echo_s':>8}"
    print(hdr)
    for label, e in report["checkpoints"].items():
        macro = e.get("validation", {}).get("macro_loss", float("nan"))
        overall = e.get("validation", {}).get("overall_loss", float("nan"))
        print(f"{label:<12}{macro:>10.4f}{overall:>10.4f}{e['first_token']['unique_first_tokens']:>7}"
              f"{e['first_token']['normalized_entropy']:>8.3f}{str(e['first_token']['eos_median_rank']):>9}"
              f"{e['greedy']['passed']:>8}{e['sampling']['passed']:>8}"
              f"{e['greedy']['role_echo']:>8}{e['sampling']['role_echo']:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
