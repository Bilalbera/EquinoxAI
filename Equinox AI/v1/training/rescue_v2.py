"""EquinoxAI V2 - kontrollü devam eğitimi (en fazla 200 adım).

Orijinal checkpoint'e DOKUNMAZ. Ağırlıklar bellek içinde kopyalanır ve
sonuç ayrı bir dosyaya yazılır. Amaç: düzeltilmiş EOS (248046) ile eğitim
kodunun gerçekten öğrendiğini ölçmek.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config
from dataset import CategoryDataset
from chat_format import eos_token_id, build_prompt, encode_prompt
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

PROMPTS = [
    "Selam!",
    "Türkiye'nin başkenti neresidir?",
    "Python nedir?",
    "2 + 2 kaç eder?",
    "Yapay zekâ nedir?",
]


def log(msg, fh=None):
    print(msg.encode("ascii", "replace").decode("ascii"), flush=True)
    if fh is not None:
        fh.write(msg + "\n")
        fh.flush()


@torch.no_grad()
def eval_loss(model, dataset, device, windows, batch_size=2):
    """Sabit validation pencerelerinde maskeli CE ve EOS metrikleri."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    eos_total = 0
    eos_top1 = 0
    eos_rank_sum = 0.0
    wrong_top1 = 0
    batches = dataset.validation_batches(windows, batch_size)
    for x, y, mask in batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        target = y.masked_fill(~mask, -100)
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                   target.reshape(-1), ignore_index=-100, reduction="sum")
        valid = int((target != -100).sum())
        total_loss += float(loss_sum)
        total_tokens += valid
        eos_pos = target == 248046
        if eos_pos.any():
            sel = logits[eos_pos]
            tgt = target[eos_pos]
            pred = sel.argmax(-1)
            eos_total += int(eos_pos.sum())
            eos_top1 += int((pred == 248046).sum())
            wrong_top1 += int((pred == 88807).sum())
            ranks = (sel > sel.gather(1, tgt[:, None])).sum(1).float() + 1.0
            eos_rank_sum += float(ranks.sum())
    model.train()
    return {
        "loss": total_loss / max(1, total_tokens),
        "tokens": total_tokens,
        "eos_count": eos_total,
        "eos_top1_acc": eos_top1 / eos_total if eos_total else None,
        "eos_mean_rank": eos_rank_sum / eos_total if eos_total else None,
        "wrong_eos_88807_top1": wrong_top1,
    }


@torch.no_grad()
def generate_all(model, tokenizer, device, max_new_tokens=40):
    model.eval()
    out = []
    for prompt in PROMPTS:
        ids, text = encode_prompt(tokenizer, [], prompt, config.MAX_SEQ_LEN - max_new_tokens - 1)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        result = model.generate(
            input_ids, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40,
            eos_token_id=248046, repetition_penalty=1.1,
        )
        new_ids = result[0, len(ids):].tolist()
        out.append({
            "prompt": prompt,
            "prompt_text": text,
            "prompt_ids": ids,
            "new_ids": new_ids,
            "decoded": tokenizer.decode(new_ids),
            "eos_hit": bool(new_ids and new_ids[-1] == 248046),
            "length": len(new_ids),
        })
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "training" / "checkpoints" / "equinoxai_v2_best.pt"))
    ap.add_argument("--out", default=str(ROOT / "training" / "checkpoints" / "rescue_v2_step200.pt"))
    ap.add_argument("--data", default=str(ROOT / "training" / "dataset.json"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-windows", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log", default=str(ROOT / "training" / "rescue_v2_log.txt"))
    args = ap.parse_args()

    log_path = Path(args.log)
    report_path = log_path.with_name(log_path.stem + "_report.json")
    fh = open(log_path, "w", encoding="utf-8")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | {torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}", fh)
    log(f"BF16 supported: {torch.cuda.is_bf16_supported() if device.type=='cuda' else False}", fh)

    tokenizer = EquinoxaiTokenizer()
    eid = eos_token_id(tokenizer)
    log(f"eos_token_id = {eid} (must be 248046); wrong 88807 forbidden", fh)
    assert eid == 248046

    log("Loading dataset...", fh)
    dataset = CategoryDataset.from_json(
        args.data, tokenizer, config.MAX_SEQ_LEN, seed=42, validation_fraction=0.1,
        cache_dir=Path(args.data).parent / ".rescue_cache", eos_token_id=eid,
    )
    log(f"Dataset: {dataset.summary()['train_documents']}", fh)
    log(f"Validation: {dataset.summary()['validation_documents']}", fh)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = state["model_state_dict"]
    log(f"Checkpoint: step={state.get('step')} best_val_loss={state.get('best_val_loss')} "
        f"keys={list(state.keys())}", fh)
    log("Checkpoint has optimizer: False | scheduler: False | config: False (weights-only snapshot)", fh)

    model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
    model.load_state_dict(sd, strict=True)
    log(f"Model params (tied counted once): {sum(p.numel() for p in model.parameters()):,}", fh)
    log(f"emb==lm_head in checkpoint: {torch.equal(sd['embedding.weight'], sd['lm_head.weight'])}", fh)

    # Referans kopyalar (ağırlıkların gerçekten değiştiğini kanıtlamak için)
    snap_names = ["embedding.weight", "lm_head.weight", "blocks.0.attention.qkv.weight",
                  "blocks.5.feed_forward.linear2.weight", "final_layer_norm.weight"]
    before = {n: model.state_dict()[n].detach().clone() for n in snap_names}

    log("\n=== GENERATIONS BEFORE (original weights) ===", fh)
    gen_before = generate_all(model, tokenizer, device)
    for g in gen_before:
        log(f"[{g['prompt']}] ids={g['new_ids']}", fh)
        log(f"  text={g['decoded']!r} eos_hit={g['eos_hit']}", fh)

    val_before = eval_loss(model, dataset, device, args.eval_windows, args.batch_size)
    log(f"\nValidation BEFORE: {val_before}", fh)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=config.WEIGHT_DECAY, fused=(device.type == "cuda"))

    def lr_lambda(step):
        warm = min(args.warmup, max(0, args.steps - 1))
        if warm > 0 and step < warm:
            return float(step + 1) / float(warm)
        progress = (step - warm) / max(1, args.steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    weights = config.TRAIN_CATEGORY_WEIGHTS

    history = []
    eval_history = [{"step": 0, **val_before}]
    eos_seen = 0
    eos_kept = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.time()

    for step in range(1, args.steps + 1):
        step_t = time.time()
        micro_losses = []
        for _ in range(args.grad_accum):
            x, y, mask = dataset.sample_batch_masked(
                "train", args.batch_size, device, category_weights=weights,
                pin_memory=True, eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
            target = y.masked_fill(~mask, -100)
            eos_seen += int((y == eid).sum())
            eos_kept += int((target == eid).sum())
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, config.VOCAB_SIZE), target.reshape(-1),
                                       ignore_index=-100)
                loss = loss / args.grad_accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            micro_losses.append(float(loss.detach()) * args.grad_accum)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        gn = float(grad_norm.detach())
        if not math.isfinite(gn):
            raise FloatingPointError(f"Non-finite grad norm at step {step}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        mean_loss = sum(micro_losses) / len(micro_losses)
        history.append({"step": step, "loss": mean_loss, "grad_norm": gn,
                        "lr": optimizer.param_groups[0]["lr"], "sec": round(time.time() - step_t, 3)})
        if step == 1 or step % 10 == 0:
            log(f"step {step:4d} | loss {mean_loss:.4f} | grad_norm {gn:.3f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {time.time()-step_t:.2f}s", fh)
        if step % args.eval_every == 0:
            val = eval_loss(model, dataset, device, args.eval_windows, args.batch_size)
            eval_history.append({"step": step, **val})
            log(f"  VALIDATION step {step}: loss {val['loss']:.4f} | eos_top1 "
                f"{val['eos_top1_acc']} | eos_rank {val['eos_mean_rank']}", fh)
            model.train()

    total_sec = time.time() - started
    first_loss = history[0]["loss"]
    last_loss = history[-1]["loss"]
    tail = [h["loss"] for h in history[-20:]]
    log(f"\nTraining done: {args.steps} steps in {total_sec:.1f}s "
        f"({total_sec/args.steps:.2f}s/step)", fh)
    log(f"Loss first={first_loss:.4f} last={last_loss:.4f} last20_mean={sum(tail)/len(tail):.4f}", fh)
    log(f"Grad norm: min={min(h['grad_norm'] for h in history):.3f} "
        f"max={max(h['grad_norm'] for h in history):.3f}", fh)
    log(f"EOS target tokens seen={eos_seen} kept_in_loss={eos_kept} "
        f"({100*eos_kept/max(1,eos_seen):.1f}%)", fh)

    after = {n: model.state_dict()[n].detach().clone() for n in snap_names}
    param_diffs = {}
    for n in snap_names:
        d = (after[n] - before[n]).abs().max().item()
        param_diffs[n] = d
        log(f"param delta {n}: max_abs={d:.3e}", fh)

    val_after = eval_loss(model, dataset, device, args.eval_windows, args.batch_size)
    eval_history.append({"step": args.steps, **val_after})
    log(f"\nValidation AFTER: {val_after}", fh)

    log("\n=== GENERATIONS AFTER (200-step rescue copy) ===", fh)
    gen_after = generate_all(model, tokenizer, device)
    for g in gen_after:
        log(f"[{g['prompt']}] ids={g['new_ids']}", fh)
        log(f"  text={g['decoded']!r} eos_hit={g['eos_hit']}", fh)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": args.steps,
        "best_val_loss": min(e["loss"] for e in eval_history),
        "last_val_loss": val_after["loss"],
        "config": {
            "vocab_size": config.VOCAB_SIZE, "d_model": config.D_MODEL,
            "n_layers": config.N_LAYERS, "n_heads": config.N_HEADS,
            "ffn_dim": config.FFN_DIM, "max_seq_len": config.MAX_SEQ_LEN,
            "dropout": config.DROPOUT, "tie_embeddings": config.TIE_EMBEDDINGS,
            "batch_size": args.batch_size, "grad_accum_steps": args.grad_accum,
        },
        "eos_token_id": eid,
        "rescue_note": "Continuation copy trained from equinoxai_v2_best.pt with corrected EOS 248046",
    }, out_path)
    log(f"\nSaved test checkpoint: {out_path}", fh)

    report = {
        "checkpoint_in": args.checkpoint,
        "checkpoint_out": str(out_path),
        "eos_token_id": eid,
        "steps": args.steps,
        "train_seconds": round(total_sec, 1),
        "loss_first": first_loss,
        "loss_last": last_loss,
        "loss_last20_mean": sum(tail) / len(tail),
        "grad_norm_min": min(h["grad_norm"] for h in history),
        "grad_norm_max": max(h["grad_norm"] for h in history),
        "eos_target_seen": eos_seen,
        "eos_kept_in_loss": eos_kept,
        "param_max_abs_delta": param_diffs,
        "validation": eval_history,
        "generations_before": gen_before,
        "generations_after": gen_after,
        "history": history,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fh.close()
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
