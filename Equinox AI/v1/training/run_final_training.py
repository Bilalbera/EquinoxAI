#!/usr/bin/env python3
"""Run 10,000 optimizer step training on final merged dataset."""

import sys
sys.path.insert(0, '.')
import torch
from torch.optim import AdamW
from torch.cuda import amp
from pathlib import Path
import time
import random
import math
import json
import os

ROOT = Path('.')
sys.path.insert(0, str(ROOT))

import config
from dataset import CategoryDataset
from chat_format import eos_token_id as chat_eos_token_id
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

# Setup device
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f'Device: {device}', flush=True)
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    torch.cuda.reset_peak_memory_stats()

# Tokenizer
tokenizer = EquinoxaiTokenizer()
vocab_size = tokenizer.tokenizer.get_vocab_size()
print(f'Vocab: {vocab_size}', flush=True)
assert vocab_size == config.VOCAB_SIZE, f'Tokenizer vocab {vocab_size} != config {config.VOCAB_SIZE}'

# Dataset - use final
print('Loading final dataset...', flush=True)
dataset = CategoryDataset.from_json(
    'training/dataset_v5_final.json',
    tokenizer,
    config.MAX_SEQ_LEN,
    seed=20261208,
    validation_fraction=0.1,
    cache_dir='training/data_v5_final/.token_cache',
    eos_token_id=chat_eos_token_id(tokenizer),
)

summary = dataset.summary()
print(f'Dataset train docs: {sum(summary["train_documents"].values())}', flush=True)
print(f'Dataset val docs: {sum(summary["validation_documents"].values())}', flush=True)
print(f'Dataset train tokens: {sum(summary["train_tokens"].values()):,}', flush=True)
print(f'Dataset val tokens: {sum(summary["validation_tokens"].values()):,}', flush=True)

# Model
model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
params = sum(p.numel() for p in model.parameters())
print(f'Model params: {params:,} (target: 145,930,752)', flush=True)
assert params == 145930752, f'Wrong param count: {params}'

# Optimizer
optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY, fused=True)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 0.5 * (1. + math.cos(math.pi * step / config.SCHEDULER_TOTAL_STEPS)))

# Scaler
use_bf16 = (device.type == 'cuda' and torch.cuda.is_bf16_supported())
amp_enabled = device.type == 'cuda'
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled and not use_bf16)

print(f'LR: {config.LEARNING_RATE}', flush=True)
print(f'AMP: {"BF16" if use_bf16 else "FP16" if amp_enabled else "Disabled"}', flush=True)
print(f'Total scheduler steps: {config.SCHEDULER_TOTAL_STEPS}', flush=True)

# Training loop for 10,000 successful optimizer steps
VOCAB_SIZE = config.VOCAB_SIZE
MAX_SEQ_LEN = config.MAX_SEQ_LEN
GRAD_CLIP = config.GRAD_CLIP
LOG_EVERY = 100
SAVE_EVERY = 500
BATCH_SIZE = config.BATCH_SIZE
GRAD_ACCUM = config.GRAD_ACCUM_STEPS

start_step = 0
total_steps = 10000
consecutive_overflows = 0
MAX_CONSECUTIVE_OVERFLOWS = 100

# Setup checkpoint directory
ckpt_dir = Path('training/checkpoints_final')
ckpt_dir.mkdir(parents=True, exist_ok=True)
best_ckpt = ckpt_dir / 'equinoxai_v5_best.pt'
final_ckpt = ckpt_dir / 'equinoxai_v5.pt'

# Training state
best_macro_loss = float('inf')
start_wall = time.time()
step = start_step
skipped_total = 0

print(f'\n=== STARTING {total_steps} OPTIMIZER STEPS TRAINING ===', flush=True)
print(f'Steps: {start_step} -> {total_steps}', flush=True)
print(f'Batch size: {BATCH_SIZE}, Grad accum: {GRAD_ACCUM}', flush=True)
print(f'SEQ_LEN: {MAX_SEQ_LEN}', flush=True)
print(f'Every {LOG_EVERY} steps: log; every {SAVE_EVERY}: checkpoint', flush=True)
print(flush=True)

# Helpers
def compute_macro_metrics(model, dataset, device, amp_enabled, amp_dtype):
    from evaluate import category_macro_metrics
    try:
        return category_macro_metrics(model, dataset, device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, windows=20, batch_size=BATCH_SIZE)
    except Exception as e:
        print(f'  Macro metrics error: {e}', flush=True)
        return None

def save_checkpoint(path, cur_step, mdl, opt, sched, sc, macro, assistant, allt):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'model': mdl.state_dict(),
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(),
        'scaler': sc.state_dict() if sc.is_enabled() else None,
        'step': cur_step,
        'best_macro_loss': macro,
        'assistant_answer_macro_loss': assistant,
        'all_token_macro_loss': allt,
        'best_macro_val_loss': macro,
        'bad_evals': 0,
        'rng': {'python': random.getstate(), 'torch': torch.get_rng_state()},
        'config': {
            'vocab_size': config.VOCAB_SIZE,
            'd_model': config.D_MODEL,
            'n_layers': config.N_LAYERS,
            'n_heads': config.N_HEADS,
            'ffn_dim': config.FFN_DIM,
            'max_seq_len': config.MAX_SEQ_LEN,
        },
    }
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(checkpoint, temporary)
        with temporary.open('rb+') as f:
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass

# Training loop
while step < total_steps:
    step_start = time.time()
    
    losses = []
    for _ in range(GRAD_ACCUM):
        x, y, valid_mask = dataset.sample_batch_masked(
            'train', BATCH_SIZE, device,
            category_weights=config.TRAIN_CATEGORY_WEIGHTS,
            pin_memory=True,
            eos_boundary_fraction=0.75
        )
        if not bool(valid_mask.any()):
            continue
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
            logits = model(x)
            target = y.clone()
            target = target.masked_fill(~valid_mask.bool(), -100)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), target.reshape(-1), ignore_index=-100)
        loss = loss / GRAD_ACCUM
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {step + 1}')
        losses.append(loss.item())
    
    if not losses:
        consecutive_overflows += 1
        if consecutive_overflows >= MAX_CONSECUTIVE_OVERFLOWS:
            print(f'Too many consecutive overflows at step {step + 1}', flush=True)
            break
        skipped_total += 1
        continue
    
    consecutive_overflows = 0
    
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError(f'Non-finite grad norm at step {step + 1}: {grad_norm}')
    
    scaler.step(optimizer)
    scaler.update()
    
    scheduler.step()
    
    step += 1
    current_lr = optimizer.param_groups[0]['lr']
    
    if step % LOG_EVERY == 0 or step == 1:
        elapsed = time.time() - start_wall
        gpu_alloc = torch.cuda.memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0
        gpu_peak = torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0
        avg_loss = sum(losses) / len(losses)
        step_time = time.time() - step_start
        tokens_per_step = BATCH_SIZE * len(losses) * MAX_SEQ_LEN
        tps = tokens_per_step / step_time if step_time > 0 else 0
        print(f'Step {step}/{total_steps} | Loss: {avg_loss:.4f} | LR: {current_lr:.8f} | Grad: {float(grad_norm):.4f} | Step: {step_time:.2f}s | Tok/s: {tps:,.0f} | GPU: {gpu_alloc:.2f}GB peak:{gpu_peak:.2f}GB', flush=True)
    
    if step % SAVE_EVERY == 0:
        macro = compute_macro_metrics(model, dataset, device, amp_enabled, amp_dtype)
        if macro:
            amacro = macro.get('assistant_answer_macro_loss', float('nan'))
            all_macro = macro.get('all_token_macro_loss', float('nan'))
            print(f'  [EVAL] Step {step} | Macro answer loss: {amacro:.4f} | Macro all-token loss: {all_macro:.4f}', flush=True)
            
            if amacro is not None and amacro < best_macro_loss:
                best_macro_loss = amacro
                save_checkpoint(best_ckpt, step, model, optimizer, scheduler, scaler, amacro, amacro, all_macro)
                print(f'  [BEST] Saved best checkpoint (macro={amacro:.4f})', flush=True)
            
            save_checkpoint(final_ckpt, step, model, optimizer, scheduler, scaler, amacro, amacro, all_macro)
            print(f'  [CKPT] Saved step {step}', flush=True)

# Final summary
total_time = time.time() - start_wall
print(f'\n=== TRAINING COMPLETE ===', flush=True)
print(f'Successful optimizer steps: {step} (target: {total_steps})', flush=True)
print(f'Skipped optimizer steps: {skipped_total}', flush=True)
print(f'Duration: {total_time:.1f}s', flush=True)
if torch.cuda.is_available():
    print(f'Peak GPU memory: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB', flush=True)
print(f'Final checkpoint: {final_ckpt}', flush=True)
print(f'Best checkpoint: {best_ckpt}', flush=True)
print('Training process completed.', flush=True)