"""K3 masked egitim sonrasi olcum/analiz (salt-okunur).

Hicbir checkpoint yazilmaz, hicbir agirlik degistirilmez. Yalnizca:

1. ``k3_masked_train.log`` icindeki step 0-1000 validation egrileri,
2. egitim/validation verisindeki assistant-only maske oranlari,
3. uc checkpoint icin kategori bazli validation loss (maskeli + maskesiz),
4. 18 istem uzerinde generation teshisleri (ilk token, EOS, echo, tekrar),

olculur ve ``k3_masked_post_analysis.json`` dosyasina yazilir.

Kullanim:
    PYTHONIOENCODING=utf-8 python training/k3_prep/k3_masked_post_analysis.py
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
_GENERATION_TESTS = str(ROOT / "tests" / "generation")
if _GENERATION_TESTS not in sys.path:
    sys.path.insert(0, _GENERATION_TESTS)

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from evaluate import batch_metrics, category_macro_metrics, load_model_checkpoint  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from chat_format import eos_token_id as chat_eos_token_id  # noqa: E402
import in_memory_benchmark  # noqa: E402  (tests/generation yolunu da ekler)

PREP = ROOT / "training" / "k3_prep"
LOG_PATH = PREP / "k3_masked_train.log"
OUT_PATH = PREP / "k3_masked_post_analysis.json"
PARTIAL_PATH = PREP / "k3_masked_post_analysis.partial.json"
DATA_PATH = ROOT / "training" / "dataset.json"

CHECKPOINTS = (
    ("refined_best", ROOT / "training" / "checkpoints" / "equinoxai_k3_refined_best.pt"),
    ("masked_best", ROOT / "training" / "checkpoints" / "equinoxai_k3_masked_best.pt"),
    ("masked_1000", ROOT / "training" / "checkpoints" / "equinoxai_k3_masked.pt"),
)

WINDOWS = 100
BATCH_SIZE = 2
FIRST_TOKEN_LIMIT = 12


# ----------------------------------------------------------------------
# 1) LOG: step 0-1000 validation egrileri
# ----------------------------------------------------------------------

VAL_RE = re.compile(
    r"\[VALIDATION\] Step: (?P<step>\d+) \| Train Loss: (?P<train>[\d.]+) \| "
    r"Overall Validation Loss: (?P<overall>[\d.]+) \| Macro Validation Loss: (?P<macro>[\d.]+)"
)
CAT_RE = re.compile(
    r"^\s*\[(?P<name>\w+)\] loss (?P<loss>[\d.]+) \| ppl (?P<ppl>[^\s|]+) \| "
    r"acc (?P<acc>[\d.]+)% \| tokens (?P<tokens>\d+)"
)


def parse_log(path: Path) -> list[dict]:
    steps: list[dict] = []
    current = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.rstrip("\r")
        match = VAL_RE.search(line)
        if match:
            current = {
                "step": int(match["step"]),
                "train_loss": float(match["train"]),
                "overall": float(match["overall"]),
                "macro": float(match["macro"]),
                "per_category": {},
            }
            steps.append(current)
            continue
        if current is not None:
            cat = CAT_RE.match(line)
            if cat:
                current["per_category"][cat["name"]] = {
                    "loss": float(cat["loss"]),
                    "perplexity": float(cat["ppl"]),
                    "accuracy": float(cat["acc"]) / 100.0,
                    "tokens": int(cat["tokens"]),
                }
    return steps


def curve_analysis(steps: list[dict]) -> dict:
    if not steps:
        return {}
    best = min(steps, key=lambda item: item["macro"])
    last = steps[-1]
    deltas = {}
    for index in range(1, len(steps)):
        prev, cur = steps[index - 1], steps[index]
        deltas[cur["step"]] = {
            "macro_delta": round(cur["macro"] - prev["macro"], 6),
            "overall_delta": round(cur["overall"] - prev["overall"], 6),
            "train_delta": round(cur["train_loss"] - prev["train_loss"], 6),
            "gap": round(cur["macro"] - cur["train_loss"], 6),
        }
    categories = sorted(best["per_category"])
    per_category_trend = {}
    for name in categories:
        series = [s["per_category"].get(name, {}).get("loss") for s in steps]
        series = [value for value in series if value is not None]
        if not series:
            continue
        bi = min(range(len(series)), key=lambda i: series[i])
        per_category_trend[name] = {
            "at_best_step": round(series[bi], 6),
            "best_index_step": steps[bi]["step"],
            "at_1000": round(series[-1], 6),
            "delta_best_to_1000": round(series[-1] - series[bi], 6),
            "min": round(min(series), 6),
            "max": round(max(series), 6),
            "series": [round(value, 6) for value in series],
        }
    return {
        "steps": [s["step"] for s in steps],
        "best_step": best["step"],
        "best_macro": best["macro"],
        "best_overall": best["overall"],
        "last_step": last["step"],
        "last_macro": last["macro"],
        "last_overall": last["overall"],
        "macro_gain_best_vs_last": round(last["macro"] - best["macro"], 6),
        "step_deltas": deltas,
        "per_category_trend": per_category_trend,
    }


# ----------------------------------------------------------------------
# 2) MASKE DAGILIMLARI
# ----------------------------------------------------------------------

def mask_statistics(dataset: CategoryDataset) -> dict:
    result = {"train": {}, "validation": {}}
    for split, pools in (("train", dataset.train), ("validation", dataset.validation)):
        total_all = total_kept = docs = 0
        for name, documents in pools.items():
            cat_all = cat_kept = 0
            for doc in documents:
                mask = doc.masks()
                cat_all += doc.token_count
                cat_kept += int(mask.sum().item())
            docs += len(documents)
            total_all += cat_all
            total_kept += cat_kept
            result[split][name] = {
                "documents": len(documents),
                "tokens_all": cat_all,
                "tokens_supervised": cat_kept,
                "supervised_fraction": round(cat_kept / cat_all, 6) if cat_all else 0.0,
            }
        result[split]["_total"] = {
            "documents": docs,
            "tokens_all": total_all,
            "tokens_supervised": total_kept,
            "supervised_fraction": round(total_kept / total_all, 6) if total_all else 0.0,
        }

    # Egitim pencerelerinde pencere basina denetlenen token sayisi (batch 2 x 8).
    rng = random.Random(42)
    window_kept = {}
    for name, documents in dataset.train.items():
        if not documents:
            continue
        counts = []
        for _ in range(100):
            _, mask = dataset._sample_window(documents, rng, with_mask=True)
            counts.append(int(mask[1:].sum().item()))
        window_kept[name] = {
            "mean_supervised_tokens_per_window": round(sum(counts) / len(counts), 2),
            "mean_window_tokens": config.MAX_SEQ_LEN,
            "mean_supervised_fraction": round(
                (sum(counts) / len(counts)) / config.MAX_SEQ_LEN, 6),
        }
    result["train_windows"] = window_kept

    # Etkin denetlenen token: 1000 adim x batch 2 x grad_accum 8 x pencere.
    means = [item["mean_supervised_tokens_per_window"] for item in window_kept.values()]
    overall_mean = sum(means) / len(means) if means else 0.0
    train_tokens = result["train"]["_total"]["tokens_all"]
    steps, batch, accum = 1000, config.BATCH_SIZE, config.GRAD_ACCUM_STEPS
    supervised_seen = steps * batch * accum * overall_mean
    result["effective_training"] = {
        "mean_supervised_tokens_per_sequence": round(overall_mean, 2),
        "supervised_token_slots": int(round(supervised_seen)),
        "train_corpus_tokens": train_tokens,
        "approx_epochs_over_supervised_tokens": round(supervised_seen / train_tokens, 3),
        "approx_epochs_over_all_tokens": round(steps * batch * accum * config.MAX_SEQ_LEN / train_tokens, 3),
    }
    return result


# ----------------------------------------------------------------------
# 3) CHECKPOINT OLCUMLERI
# ----------------------------------------------------------------------

def measure_checkpoint(model, dataset, device, amp_enabled, amp_dtype) -> dict:
    metrics = category_macro_metrics(model, dataset, device=device,
                                     amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                                     windows=WINDOWS, batch_size=BATCH_SIZE)
    # Ayni pencerelerde maskesiz (tum token) loss: maskelemenin disladigi sinyal.
    unmasked = {}
    for name in dataset.validation:
        batches = [(x.long().to(device), y.long().to(device))
                   for x, y, _ in dataset.validation_batches(WINDOWS, BATCH_SIZE, name)]
        loss_sum = correct = count = 0
        for x, y in batches:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
            loss, hits, tokens = batch_metrics(logits, y, valid_mask=None)
            loss_sum += loss
            correct += hits
            count += tokens
        unmasked[name] = {
            "loss": round(loss_sum / max(1, count), 6),
            "accuracy": round(correct / max(1, count), 6),
            "tokens": count,
        }
    batches = [(x.long().to(device), y.long().to(device))
               for x, y, _ in dataset.validation_batches(WINDOWS, BATCH_SIZE, None)]
    loss_sum = correct = count = 0
    for x, y in batches:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(x)
        loss, hits, tokens = batch_metrics(logits, y, valid_mask=None)
        loss_sum += loss
        correct += hits
        count += tokens
    unmasked_total = {
        "loss": round(loss_sum / max(1, count), 6),
        "accuracy": round(correct / max(1, count), 6),
        "tokens": count,
    }
    result = {
        "macro_loss": round(metrics["macro_loss"], 6),
        "macro_perplexity": round(metrics["macro_perplexity"], 4),
        "overall": {k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in metrics["overall"].items()},
        "per_category": {
            name: {key: (round(value, 6) if isinstance(value, float) else value)
                   for key, value in item.items()}
            for name, item in metrics["per_category"].items()
        },
        "unmasked": {name: item for name, item in unmasked.items()},
        "unmasked_overall": unmasked_total,
    }
    for name, item in result["per_category"].items():
        full = unmasked.get(name)
        if full:
            item["masked_minus_unmasked_loss"] = round(item["loss"] - full["loss"], 6)
    result["masked_minus_unmasked_overall"] = round(
        result["overall"]["loss"] - unmasked_total["loss"], 6)
    return result


# ----------------------------------------------------------------------
# 4) GENERATION TESHISLERI
# ----------------------------------------------------------------------

ROLE_PREFIXES = (chat_format.USER_PREFIX, chat_format.ASSISTANT_PREFIX,
                 "Hasta:", "Can:", "Doktor:", "Kullanıcı:", "Asistan:")


def decode_token(tokenizer, token_id: int) -> str:
    text = tokenizer.decode([token_id])
    return text.replace("\n", "\\n") if text else f"<{token_id}>"


def first_token_probe(model, tokenizer, device, prompts) -> dict:
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported()
                 else torch.float16 if amp_enabled else torch.float32)
    eos = chat_eos_token_id(tokenizer)
    greedy_ids, sampling_ids = [], []
    per_prompt = []
    for key, _group, prompt, _expect in prompts:
        ids, _ = chat_format.encode_prompt(tokenizer, [], prompt,
                                           config.MAX_SEQ_LEN - 96 - 4)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type=device.type,
                                                    dtype=amp_dtype, enabled=amp_enabled):
            logits = model(input_ids)[0, -1, :].float()
        greedy = int(torch.argmax(logits).item())
        scaled = logits / 0.7
        cutoff = torch.topk(scaled, 40).values[-1]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        sampled = int(torch.multinomial(torch.softmax(scaled, dim=-1), 1).item())
        greedy_ids.append(greedy)
        sampling_ids.append(sampled)
        per_prompt.append({
            "key": key,
            "greedy_first_token": greedy,
            "greedy_first_text": decode_token(tokenizer, greedy),
            "greedy_is_eos": greedy == eos,
            "sampled_first_token": sampled,
            "sampled_first_text": decode_token(tokenizer, sampled),
            "sampled_is_eos": sampled == eos,
        })

    def top(ids):
        counter = Counter(decode_token(tokenizer, token) for token in ids)
        return [{"token_text": text, "count": count}
                for text, count in counter.most_common(FIRST_TOKEN_LIMIT)]

    def spread(ids):
        counts = Counter(ids)
        total = len(ids)
        entropy = -sum((c / total) * math.log(c / total) for c in counts.values()) if total else 0.0
        return {"unique": len(counts), "total": total,
                "normalized_entropy": round(entropy / math.log(total), 4) if total > 1 else 0.0}

    return {
        "greedy": {"top": top(greedy_ids), "spread": spread(greedy_ids),
                   "eos_first": sum(1 for t in greedy_ids if t == eos)},
        "sampling": {"top": top(sampling_ids), "spread": spread(sampling_ids),
                     "eos_first": sum(1 for t in sampling_ids if t == eos)},
        "per_prompt": per_prompt,
    }


def generation_diagnostics(benchmark, model, tokenizer, device, label) -> dict:
    variants = {}
    for name, make_args in (("raw", in_memory_benchmark.greedy_args),
                            ("sampling", in_memory_benchmark.benchmark_args)):
        results = benchmark.generate_results(model, f"{label}-{name}", device, make_args(quiet=True))
        reasons = Counter()
        for record in results:
            if record["passed"]:
                continue
            if record["echo"]:
                reasons["role_prefix_echo"] += 1
            if record["empty"]:
                reasons["empty"] += 1
            if record["to_max"]:
                reasons["ran_to_max_tokens"] += 1
            if record["digits"] > 0.15:
                reasons["digit_pile"] += 1
            if record["repeat"] >= 0.15:
                reasons["high_4gram_repeat"] += 1
            if not record["hit_eos"]:
                reasons["no_eos"] += 1
        role_echo = sum(
            1 for record in results
            if any(prefix in record["text"] for prefix in ROLE_PREFIXES))
        variants[name] = {
            "passed": sum(1 for record in results if record["passed"]),
            "total": len(results),
            "eos_hits": sum(1 for record in results if record["hit_eos"]),
            "avg_repeat": round(sum(r["repeat"] for r in results) / len(results), 4),
            "avg_digits": round(sum(r["digits"] for r in results) / len(results), 4),
            "role_prefix_echo": role_echo,
            "ran_to_max": sum(1 for record in results if record["to_max"]),
            "failure_reasons": dict(reasons),
            "per_prompt": [
                {key: record[key] for key in
                 ("key", "group", "passed", "tokens", "repeat", "digits",
                  "hit_eos", "echo", "to_max")}
                for record in results
            ],
        }
    return variants


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported()
                 else torch.float16 if amp_enabled else torch.float32)
    print(f"Device: {device} | amp: {amp_dtype}", flush=True)

    payload: dict = {"device": str(device)}
    if PARTIAL_PATH.is_file():
        try:
            payload = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
            print(f"kismi onbellek yuklendi: {sorted(payload.get('checkpoints', {}))}", flush=True)
        except json.JSONDecodeError:
            payload = {"device": str(device)}

    def save_partial():
        payload["device"] = str(device)
        PARTIAL_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                                encoding="utf-8")

    print("1/4 log egrileri...", flush=True)
    steps = parse_log(LOG_PATH)
    payload["log_curve"] = curve_analysis(steps)
    payload["log_steps"] = steps

    print("2/4 maske dagilimlari...", flush=True)
    save_partial()
    dataset = CategoryDataset.from_json(
        DATA_PATH, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=DATA_PATH.parent / ".token_cache",
        eos_token_id=chat_eos_token_id(tokenizer),
    )
    payload["dataset_summary"] = dataset.summary()
    payload["mask_statistics"] = mask_statistics(dataset)
    save_partial()

    import test_conversation_benchmark as benchmark
    prompts = [(key, group, prompt, expect)
               for key, group, prompt, _criterion, expect in benchmark.TESTS]

    print("3/4 checkpoint olcumleri...", flush=True)
    payload.setdefault("checkpoints", {})
    for label, path in CHECKPOINTS:
        print(f"  -> {label}", flush=True)
        if label in payload.get("checkpoints", {}):
            print("     onbellekten atlandi", flush=True)
            continue
        model = load_model_checkpoint(path, device)
        model.eval()
        measured = measure_checkpoint(model, dataset, device, amp_enabled, amp_dtype)
        measured["sha256"] = None
        measured["first_tokens"] = first_token_probe(model, tokenizer, device, prompts)
        print("     generation...", flush=True)
        measured["generation"] = generation_diagnostics(
            benchmark, model, tokenizer, device, label)
        payload["checkpoints"][label] = measured
        save_partial()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                        encoding="utf-8")
    print(f"kayit: {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
