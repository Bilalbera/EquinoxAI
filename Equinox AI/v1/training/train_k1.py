"""Fresh 2000-step EquinoxAI training run with the K1 embedding scaling active.

This runner is separate from ``train.py`` on purpose:
  * it always starts from random weights (no resume, no old checkpoint),
  * it writes a per-optimizer-step JSONL trace,
  * it uses the K1 checkpoint names (``equinoxai_k1_2000.pt`` / ``equinoxai_k1_best.pt``),
  * it runs the K1 milestone evaluation at 1000 and 2000 steps.

Existing checkpoints (``equinoxai.pt``, ``equinoxai_best.pt``) are never read or
written by this script.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config
from dataset import CategoryDataset
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer
from train import create_scheduler, save_checkpoint
import k1_eval

EXPECTED = {
    "VOCAB_SIZE": 151669,
    "D_MODEL": 512,
    "N_LAYERS": 6,
    "N_HEADS": 8,
    "FFN_DIM": 2048,
    "MAX_SEQ_LEN": 1000,
    "TIE_EMBEDDINGS": True,
}


# ----------------------------------------------------------------------
# Pre-flight
# ----------------------------------------------------------------------

def check_k1_scaling(model, tokenizer, device):
    """Prove at runtime that sqrt(D_MODEL) is applied exactly once."""
    probe = torch.tensor([tokenizer.encode("Selam")], dtype=torch.long, device=device)
    captured = {}

    def pre_hook(module, args):
        captured["x"] = args[0].detach().float()

    handle = model.positional_encoding.register_forward_pre_hook(pre_hook)
    try:
        with torch.no_grad():
            model(probe)
    finally:
        handle.remove()

    scale = math.sqrt(config.D_MODEL)
    with torch.no_grad():
        raw = model.embedding(probe).float()
        expected = raw * scale
    actual = captured["x"]
    result = {
        "source_has_scaling": "math.sqrt(config.D_MODEL)" in inspect.getsource(EquinoxAI.forward),
        "forward_embedding_calls": inspect.getsource(EquinoxAI.forward).count("self.embedding("),
        "scale": scale,
        "runtime_max_abs_diff_vs_scaled": float((actual - expected).abs().max()),
        "runtime_max_abs_diff_vs_unscaled": float((actual - raw).abs().max()),
        "raw_embedding_norm": round(float(raw.norm(dim=-1).mean()), 4),
        "scaled_embedding_norm": round(float(expected.norm(dim=-1).mean()), 4),
        "pe_norm": round(float(model.positional_encoding.pe[:, :probe.size(1)].norm(dim=-1).mean()), 4),
    }
    result["ok"] = (
        result["source_has_scaling"]
        and result["forward_embedding_calls"] == 1
        and result["runtime_max_abs_diff_vs_scaled"] == 0.0
        and result["runtime_max_abs_diff_vs_unscaled"] > 1.0
    )
    return result


def preflight(args, tokenizer, device):
    print("\n========== PRE-FLIGHT ==========", flush=True)
    failures = []

    actual = {name: getattr(config, name) for name in EXPECTED}
    print(f"config: {json.dumps(actual)}", flush=True)
    for name, value in EXPECTED.items():
        if actual[name] != value:
            failures.append(f"config {name}={actual[name]!r}, expected {value!r}")

    print(f"torch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)
    print(f"cuda available: {torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        failures.append("CUDA is not available (CPU fallback forbidden)")
    else:
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"bf16 supported: {torch.cuda.is_bf16_supported()}", flush=True)
        if not torch.cuda.is_bf16_supported():
            failures.append("GPU does not support BF16")

    if tokenizer.tokenizer.get_vocab_size() != config.VOCAB_SIZE:
        failures.append("tokenizer vocabulary does not match config.VOCAB_SIZE")

    model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}", flush=True)
    if n_params != 96569856:
        failures.append(f"unexpected parameter count {n_params}")

    k1 = check_k1_scaling(model, tokenizer, device)
    print(f"k1 check: {json.dumps(k1)}", flush=True)
    if not k1["ok"]:
        failures.append("K1 embedding scaling is not active exactly once")

    dataset = CategoryDataset.from_json(
        args.data, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=Path(args.data).parent / ".token_cache",
        eos_token_id=(tokenizer.tokenizer.token_to_id("<|im_end|>")
                      or tokenizer.tokenizer.token_to_id("<|endoftext|>")),
    )
    summary = dataset.summary()
    print(f"dataset: {json.dumps(summary, default=str)}", flush=True)
    train_tokens = sum(summary["train_tokens"].values())
    val_tokens = sum(summary["validation_tokens"].values())
    if train_tokens <= 0 or val_tokens <= 0:
        failures.append("dataset is empty on one side of the split")
    if summary["categories_without_validation"]:
        failures.append(f"categories without validation: {summary['categories_without_validation']}")

    if any(p.exists() for p in (Path(args.checkpoint), Path(args.best))):
        failures.append("K1 checkpoint path already exists; refusing to overwrite")

    if failures:
        for item in failures:
            print(f"FAILED CHECK: {item}", flush=True)
        raise SystemExit("Pre-flight checks failed; training was NOT started.")

    print("pre-flight: OK", flush=True)
    return model, dataset, summary


# ----------------------------------------------------------------------
# Milestones
# ----------------------------------------------------------------------

def previous_run_reference():
    path = Path(ROOT / "training" / "stage_reports" / "stage_0001000.json")
    if not path.is_file():
        return None
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    overall = old.get("overall_validation", {})
    return {
        "step": old.get("step"),
        "val_loss": overall.get("loss"),
        "perplexity": overall.get("perplexity"),
        "accuracy": overall.get("accuracy"),
        "first_generation_completion": (old.get("generation") or [{}])[0].get("completion"),
        "note": "K1 öncesi 1000 adımlık koşu (ölçeklemesiz embedding).",
    }


def build_comparison(report, previous):
    if not previous:
        return None
    current = report["overall_validation"]
    result = {
        "previous": previous,
        "current": {"step": report["step"], "val_loss": current["loss"],
                    "perplexity": current["perplexity"], "accuracy": current["accuracy"]},
        "val_loss_change": (current["loss"] - previous["val_loss"]
                            if previous.get("val_loss") is not None else None),
        "current_first_completion": (report["generation"] or [{}])[0].get("completion"),
    }
    return result


def milestone(args, model, dataset, tokenizer, optimizer, scheduler, scaler,
              device, amp_enabled, amp_dtype, step, total_steps,
              train_loss, best_val_loss, bad_evals, history):
    print(f"\n[milestone] step {step}: running K1 evaluation", flush=True)
    report = k1_eval.evaluate_model(
        model, dataset, tokenizer, device, amp_enabled, amp_dtype,
        train_loss=train_loss, step=step,
    )
    val_loss = report["overall_validation"]["loss"]
    checkpoints = {}
    improved = val_loss < best_val_loss
    if improved:
        best_val_loss = val_loss
        bad_evals = 0
        save_checkpoint(
            args.best, model, optimizer, scheduler, scaler, step,
            best_val_loss, bad_evals, dataset=dataset,
            last_val_loss=val_loss, scheduler_total_steps=config.SCHEDULER_TOTAL_STEPS,
        )
        print(f"[milestone] best checkpoint saved: {args.best}", flush=True)
        checkpoints["best"] = k1_eval.checkpoint_integrity(args.best)
    else:
        bad_evals += 1
        if Path(args.best).is_file():
            checkpoints["best"] = k1_eval.checkpoint_integrity(args.best)

    if step == total_steps:
        save_checkpoint(
            args.checkpoint, model, optimizer, scheduler, scaler, step,
            best_val_loss, bad_evals, dataset=dataset,
            last_val_loss=val_loss, scheduler_total_steps=config.SCHEDULER_TOTAL_STEPS,
        )
        print(f"[milestone] final checkpoint saved: {args.checkpoint}", flush=True)
        checkpoints["final"] = k1_eval.checkpoint_integrity(args.checkpoint)

    report["checkpoints"] = checkpoints
    report["checkpoint"] = str(args.checkpoint) if step == total_steps else str(args.best)
    report["comparison"] = build_comparison(report, previous_run_reference())
    report["run_summary"] = history
    json_path, md_path = k1_eval.write_reports(report, args.report_dir)
    print(f"[milestone] report: {json_path} / {md_path}", flush=True)
    return report, best_val_loss, bad_evals


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "training" / "dataset.json"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=config.GRAD_ACCUM_STEPS)
    parser.add_argument("--checkpoint",
                        default=str(ROOT / "training" / "checkpoints" / "equinoxai_k1_2000.pt"))
    parser.add_argument("--best",
                        default=str(ROOT / "training" / "checkpoints" / "equinoxai_k1_best.pt"))
    parser.add_argument("--log",
                        default=str(ROOT / "training" / "stage_reports" / "train_steps_k1.jsonl"))
    parser.add_argument("--report-dir", default=str(ROOT / "training" / "stage_reports"))
    parser.add_argument("--eval-steps", default="1000,2000")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    eval_steps = {int(value) for value in args.eval_steps.split(",") if value.strip()}
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.batch_size != 2 or args.grad_accum != 8:
        parser.error("This run is fixed to batch_size=2 and grad_accum=8")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = EquinoxaiTokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, dataset, summary = preflight(args, tokenizer, device)
    if args.preflight_only:
        print("\npreflight-only: no optimizer step was taken.", flush=True)
        return

    assert device.type == "cuda", "CPU fallback is forbidden"
    torch.cuda.reset_peak_memory_stats()

    amp_enabled = True
    amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY, fused=True,
    )
    scheduler = create_scheduler(optimizer, config.SCHEDULER_TOTAL_STEPS)
    scheduler.total_steps = config.SCHEDULER_TOTAL_STEPS

    print(f"optimizer: AdamW(fused=True) lr={config.LEARNING_RATE} wd={config.WEIGHT_DECAY}",
          flush=True)
    print(f"scheduler: warmup={getattr(config, 'WARMUP_STEPS', 100)} steps, "
          f"cosine horizon={config.SCHEDULER_TOTAL_STEPS}", flush=True)
    print(f"precision: BF16 autocast | grad checkpointing: {config.GRADIENT_CHECKPOINTING}",
          flush=True)
    print(f"batch={args.batch_size} x accum={args.grad_accum} x seq={config.MAX_SEQ_LEN} "
          f"= {args.batch_size * args.grad_accum * config.MAX_SEQ_LEN:,} token positions/step",
          flush=True)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("a", encoding="utf-8")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    started_at = time.time()
    best_val_loss = float("inf")
    bad_evals = 0
    last_val_loss = None
    running_loss = 0.0
    completed = 0

    print("\n========== TRAINING STARTED ==========", flush=True)

    for step in range(1, args.steps + 1):
        step_started = time.time()
        micro_losses = []

        for _ in range(args.grad_accum):
            x, y = dataset.sample_batch(
                "train", args.batch_size, device,
                category_weights=getattr(config, "TRAIN_CATEGORY_WEIGHTS", None),
                pin_memory=getattr(config, "PIN_MEMORY", True),
            )
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, config.VOCAB_SIZE),
                    y.reshape(-1),
                )
                scaled_loss = loss / args.grad_accum
            if not torch.isfinite(scaled_loss):
                log_handle.write(json.dumps({
                    "global_step": step, "train_loss": None,
                    "error": "non-finite training loss", "elapsed_time": time.time() - started_at,
                }) + "\n")
                log_handle.flush()
                os.fsync(log_handle.fileno())
                log_handle.close()
                raise FloatingPointError(f"Non-finite training loss at step {step}; stopped safely.")
            scaled_loss.backward()
            micro_losses.append(float(loss.detach().float().item()))

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        grad_norm_value = float(grad_norm)
        if not math.isfinite(grad_norm_value):
            log_handle.write(json.dumps({
                "global_step": step, "train_loss": None,
                "gradient_norm": grad_norm_value,
                "error": "non-finite gradient norm", "elapsed_time": time.time() - started_at,
            }) + "\n")
            log_handle.flush()
            os.fsync(log_handle.fileno())
            log_handle.close()
            raise FloatingPointError(f"Non-finite gradient norm at step {step}; stopped safely.")

        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        train_loss = sum(micro_losses) / len(micro_losses)
        running_loss += train_loss
        completed += 1
        elapsed = time.time() - started_at
        step_seconds = time.time() - step_started

        record = {
            "global_step": step,
            "train_loss": round(train_loss, 6),
            "learning_rate": learning_rate,
            "gradient_norm": round(grad_norm_value, 6),
            "step_seconds": round(step_seconds, 3),
            "elapsed_time": round(elapsed, 3),
            "cuda_memory_allocated": round(torch.cuda.memory_allocated() / (1024 ** 3), 4),
            "cuda_memory_reserved": round(torch.cuda.memory_reserved() / (1024 ** 3), 4),
        }
        log_handle.write(json.dumps(record) + "\n")
        log_handle.flush()
        os.fsync(log_handle.fileno())

        if step == 1 or step % 10 == 0:
            print(f"step {step}/{args.steps} | loss {train_loss:.4f} | "
                  f"lr {learning_rate:.6e} | grad {grad_norm_value:.3f} | "
                  f"{step_seconds:.2f}s/step | elapsed {elapsed:.0f}s | "
                  f"vram {record['cuda_memory_reserved']:.2f} GB", flush=True)

        if step in eval_steps:
            history = {
                "steps": step,
                "avg_train_loss_last_100": round(
                    sum(float(json.loads(line)["train_loss"])
                        for line in log_path.read_text(encoding="utf-8").splitlines()[-100:]
                        if json.loads(line).get("train_loss") is not None) / min(100, step), 6),
                "elapsed_seconds": round(elapsed, 1),
                "tokens_processed": completed * args.batch_size * args.grad_accum * config.MAX_SEQ_LEN,
            }
            _, best_val_loss, bad_evals = milestone(
                args, model, dataset, tokenizer, optimizer, scheduler, scaler,
                device, amp_enabled, amp_dtype, step, args.steps,
                train_loss, best_val_loss, bad_evals, history,
            )
            last_val_loss = best_val_loss
            model.train()

    log_handle.close()

    stage_time = time.time() - started_at
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
    summary_record = {
        "completed_optimizer_steps": completed,
        "avg_train_loss": round(running_loss / completed, 6),
        "stage_time_seconds": round(stage_time, 1),
        "avg_step_seconds": round(stage_time / completed, 3),
        "tokens_processed": completed * args.batch_size * args.grad_accum * config.MAX_SEQ_LEN,
        "peak_allocated_gb": round(peak_alloc, 3),
        "peak_reserved_gb": round(peak_reserved, 3),
        "final_checkpoint": str(args.checkpoint),
        "best_checkpoint": str(args.best),
        "best_val_loss": best_val_loss,
        "last_val_loss": last_val_loss,
    }
    summary_path = Path(args.report_dir) / "train_k1_summary.json"
    summary_path.write_text(json.dumps(summary_record, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print("\n========== TRAINING FINISHED ==========", flush=True)
    print(json.dumps(summary_record, ensure_ascii=False, indent=2), flush=True)
    print("Stopped at the requested step count; no further training was started.", flush=True)


if __name__ == "__main__":
    main()
