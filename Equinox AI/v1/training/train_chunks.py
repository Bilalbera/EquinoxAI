#!/usr/bin/env python3
"""Train in fixed-size chunks (default 100 optimizer steps per run).

Continues from the existing V5 checkpoint (read-only) or from the latest
chunk checkpoint. Saves one checkpoint per chunk. Counts only successful
optimizer steps.

Checkpoints are written OUTSIDE OneDrive to avoid sync freezes.
"""
import sys, os, math, time, random, argparse, json
from pathlib import Path

sys.path.insert(0, '.')
sys.path.insert(0, 'training')

# Reduce CPU load so the PC stays responsive.
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import torch
from torch.optim import AdamW

torch.set_num_threads(4)

import config
from dataset import CategoryDataset
from chat_format import eos_token_id as chat_eos_token_id
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

# Local disk (not OneDrive) to prevent OneDrive sync freezes.
_LOCAL = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / 'AppData' / 'Local'))
CKPT_DIR = _LOCAL / 'EquinoxAI' / 'checkpoints_final'
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# Old location (OneDrive); used only to resume if local is empty.
OLD_DIR = Path('training/checkpoints_final')

LATEST_CANDIDATES = [
    CKPT_DIR / 'equinoxai_v5_10k_latest.pt',
    OLD_DIR / 'equinoxai_v5_10k_latest.pt',
]
SOURCE_CKPT = Path('training/checkpoints/equinoxai_v5.pt')  # protected, read only


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=100, help='optimizer steps in this chunk')
    p.add_argument('--total', type=int, default=config.TRAIN_STEPS, help='total target optimizer steps')
    p.add_argument('--batch-size', type=int, default=config.BATCH_SIZE)
    p.add_argument('--grad-accum', type=int, default=config.GRAD_ACCUM_STEPS)
    return p.parse_args()


def atomic_save(payload, path: Path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    with tmp.open('rb+') as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    args = parse_args()
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    tokenizer = EquinoxaiTokenizer()
    assert tokenizer.tokenizer.get_vocab_size() == config.VOCAB_SIZE

    dataset = CategoryDataset.from_json(
        'training/dataset_v5_final.json', tokenizer, config.MAX_SEQ_LEN,
        seed=20261208, validation_fraction=0.1,
        cache_dir='training/data_v5_final/.token_cache',
        eos_token_id=chat_eos_token_id(tokenizer),
    )

    model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
    assert sum(p.numel() for p in model.parameters()) == 145930752

    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE,
                      weight_decay=config.WEIGHT_DECAY, fused=(device.type == 'cuda'))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: 0.5 * (1.0 + math.cos(math.pi * s / config.SCHEDULER_TOTAL_STEPS)))

    use_bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    amp_enabled = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled and not use_bf16)

    start_step = 0
    hist = []

    found = next((p for p in LATEST_CANDIDATES if p.is_file()), None)
    if found is not None:
        ck = torch.load(found, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        if ck.get('optimizer'):
            optimizer.load_state_dict(ck['optimizer'])
        if ck.get('scaler'):
            try:
                scaler.load_state_dict(ck['scaler'])
            except Exception:
                pass
        start_step = int(ck.get('step', 0))
        hist = ck.get('history', [])
        # scheduler follows the step count (fresh 10k cosine horizon)
        for _ in range(start_step):
            scheduler.step()
        if ck.get('rng'):
            try:
                random.setstate(ck['rng']['python'])
                torch.set_rng_state(ck['rng']['torch'])
            except Exception:
                pass
        src = f'{found} (step {start_step})'
    else:
        # Continue from the protected V5 checkpoint: model + optimizer only.
        ck = torch.load(SOURCE_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        try:
            optimizer.load_state_dict(ck['optimizer'])
        except Exception as e:
            print(f'optimizer state not loaded: {e}', flush=True)
        start_step = int(ck.get('step', 0))
        for _ in range(min(start_step, config.SCHEDULER_TOTAL_STEPS)):
            scheduler.step()
        src = f'protected V5 checkpoint (step {start_step})'

    print('=== CHUNK TRAIN ===', flush=True)
    print(f'source: {src}', flush=True)
    print(f'checkpoint dir: {CKPT_DIR}', flush=True)
    print(f'start_step={start_step} target={args.total} chunk={args.steps}', flush=True)
    print(f'batch={args.batch_size} grad_accum={args.grad_accum} amp={"bf16" if use_bf16 else "fp16"}', flush=True)

    model.train()
    V = config.VOCAB_SIZE
    end_step = min(start_step + args.steps, args.total)
    overflows = 0
    new_steps = 0
    chunk_start = time.time()
    last = {}

    while new_steps < (end_step - start_step):
        t0 = time.time()
        micro = 0
        acc_loss = 0.0
        norm = 0.0
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y, valid = dataset.sample_batch_masked(
                'train', args.batch_size, device,
                category_weights=config.TRAIN_CATEGORY_WEIGHTS,
                pin_memory=True, eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
            if not bool(valid.any()):
                continue
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                target = y.clone().masked_fill(~valid.bool(), -100)
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, V), target.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at step {start_step + new_steps + 1}')
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.item())
            micro += 1

        if micro == 0:
            overflows += 1
            if overflows > 50:
                raise RuntimeError('too many empty batches')
            continue

        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP))
        if not math.isfinite(norm):
            raise FloatingPointError('non-finite grad norm')

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        new_steps += 1

        last = {
            'step': start_step + new_steps,
            'loss': acc_loss / micro,
            'grad_norm': norm,
            'lr': optimizer.param_groups[0]['lr'],
            'step_time': time.time() - t0,
            'gpu_alloc_gb': (torch.cuda.memory_allocated() / 1024**3) if device.type == 'cuda' else 0.0,
            'gpu_peak_gb': (torch.cuda.max_memory_allocated() / 1024**3) if device.type == 'cuda' else 0.0,
        }
        if new_steps % 10 == 0 or new_steps == 1:
            print(f"step {last['step']}/{args.total} loss {last['loss']:.4f} "
                  f"grad {last['grad_norm']:.4f} lr {last['lr']:.8f} "
                  f"t {last['step_time']:.2f}s gpu {last['gpu_alloc_gb']:.2f}GB", flush=True)

    step_now = start_step + new_steps
    hist.append({**last, 'chunk': len(hist) + 1})

    payload = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict() if scaler.is_enabled() else None,
        'step': step_now,
        'history': hist,
        'rng': {'python': random.getstate(), 'torch': torch.get_rng_state()},
        'config': {
            'vocab_size': config.VOCAB_SIZE, 'd_model': config.D_MODEL,
            'n_layers': config.N_LAYERS, 'n_heads': config.N_HEADS,
            'ffn_dim': config.FFN_DIM, 'max_seq_len': config.MAX_SEQ_LEN,
        },
        'data_manifest': 'training/dataset_v5_final.json',
    }
    chunk_ckpt = CKPT_DIR / f'chunk_{step_now:05d}.pt'
    atomic_save(payload, chunk_ckpt)
    atomic_save(payload, CKPT_DIR / 'equinoxai_v5_10k_latest.pt')
    print(f'chunk done: step {step_now}, saved {chunk_ckpt}, '
          f'{time.time() - chunk_start:.1f}s', flush=True)


if __name__ == '__main__':
    main()