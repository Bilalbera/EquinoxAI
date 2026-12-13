"""EquinoxAI v2 Training - DATASET V2 Integration"""

import sys
import os

# Resolve paths based on where this script lives
# Script is at: .../EquinoxAI/training/run_training_v2.py
# Workspace root: .../EquinoxAI/
# Actual project: .../EquinoxAI/Equinox AI/v1/

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  # .../EquinoxAI/training
WORKSPACE_ROOT = os.path.dirname(SCRIPT_DIR)  # .../EquinoxAI
# The actual project directory
PROJECT_DIR = os.path.join(WORKSPACE_ROOT, "Equinox AI", "v1")  # .../EquinoxAI/Equinox AI/v1
TRAINING_DIR = os.path.join(PROJECT_DIR, "training")  # .../EquinoxAI/Equinox AI/v1/training
DATA_DIR = os.path.join(TRAINING_DIR, "data_v2")  # .../EquinoxAI/Equinox AI/v1/training/data_v2
CHECKPOINT_DIR = os.path.join(TRAINING_DIR, "checkpoints")

# Add module paths
sys.path.insert(0, os.path.join(PROJECT_DIR, "tokenizer"))  # tokenizer subdir
sys.path.insert(0, os.path.join(PROJECT_DIR, "training"))  # training subdir
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "Equinox AI", "v1"))  # for config

import json
import torch
import math
import time
from pathlib import Path

from tokenizer import EquinoxaiTokenizer
import config
from model.model import EquinoxAI

# ==========================================
# CONFIGURATION
# ==========================================
VOCAB_SIZE = config.VOCAB_SIZE
MAX_SEQ_LEN = config.MAX_SEQ_LEN
LEARNING_RATE = config.LEARNING_RATE
WEIGHT_DECAY = config.WEIGHT_DECAY
BATCH_SIZE = config.BATCH_SIZE
GRAD_ACCUM_STEPS = config.GRAD_ACCUM_STEPS
GRAD_CLIP = config.GRADIENT_CHECKPOINTING

# ==========================================
# DATA LOADING - RAW JSONL FILES
# ==========================================
print(f"Loading data from {DATA_DIR}")

jsonl_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".jsonl")])
print(f"Found {len(jsonl_files)} JSONL files")

all_documents = []
for jf in jsonl_files:
    category_name = jf.replace(".jsonl", "")
    with open(os.path.join(DATA_DIR, jf), "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 2000:
                break
            doc = json.loads(line)
            if "text" in doc:
                all_documents.append((doc["text"], category_name))

print(f"Loaded {len(all_documents)} documents across {len(set([c for _, c in all_documents]))} categories")

# TOKENIZE
tok = EquinoxaiTokenizer()
eos_id = tok.special_token_id("<|endoftext|>")
category_tokens = {}
for text, cat in all_documents:
    if cat not in category_tokens:
        category_tokens[cat] = []
    encoded = tok.encode(text)
    if eos_id is not None:
        encoded.append(eos_id)
    keep = [True] * len(encoded)
    category_tokens[cat].append((encoded, keep))

cat_token_counts = {}
for cat, docs in category_tokens.items():
    total = sum(len(tokens) for tokens, _ in docs)
    cat_token_counts[cat] = total
    print(f"  {cat}: {len(docs)} docs, {total} tokens")

total_tokens = sum(cat_token_counts.values())
print(f"Total tokens: {total_tokens}")

# TRAIN/VALID SPLIT
train_ratio = 0.9
train_tokens = {}
valid_tokens = {}
for cat, count in cat_token_counts.items():
    train_tokens[cat] = int(count * train_ratio)
    valid_tokens[cat] = count - train_tokens[cat]
print(f"Train: {sum(train_tokens.values())} tokens, Valid: {sum(valid_tokens.values())} tokens")

# ==========================================
# MODEL SETUP
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
print(f"Model on {device}: {sum(p.numel() for p in model.parameters()):,} parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)

# ==========================================
# TRAINING LOOP - 1000 OPTIMIZER STEPS
# ==========================================
total_steps = 100
print(f"\nStarting training for {total_steps} optimizer steps...")

start_time = time.time()
best_val_loss = float("inf")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

log_file = open(os.path.join(SCRIPT_DIR, "training_v2_log.txt"), "w", encoding="utf-8")

# Gradient accumulation setup
effective_batch = BATCH_SIZE * GRAD_ACCUM_STEPS

for step in range(1, total_steps + 1):
    # Zero gradients at start of step
    optimizer.zero_grad()

    # Accumulate gradients over multiple steps
    for accum_step in range(GRAD_ACCUM_STEPS):
        # Sample random category weighted by token count
        cats = list(cat_token_counts.keys())
        weights = [float(cat_token_counts[c]) for c in cats]
        cat_idx = torch.multinomial(torch.tensor(weights), 1).item()
        cat_name = cats[cat_idx]
        # category_tokens[cat_name] is a list of (tokens_list, keep_list) tuples
        pair = category_tokens[cat_name][torch.randint(0, len(category_tokens[cat_name]), (1,)).item()]
        tokens = torch.tensor(pair[0], dtype=torch.long)  # list of token IDs
        keep = torch.tensor(pair[1], dtype=torch.bool)  # keep mask list

        # Get random window
        if len(tokens) > MAX_SEQ_LEN + 1:
            start = torch.randint(0, len(tokens) - MAX_SEQ_LEN - 1, (1,)).item()
            window = tokens[start : start + MAX_SEQ_LEN + 1]
            window_keep = keep[start : start + MAX_SEQ_LEN + 1]
        else:
            window = tokens
            window_keep = keep

        # Pad if too short
        if len(window) < MAX_SEQ_LEN + 1:
            padding = MAX_SEQ_LEN + 1 - len(window)
            window = torch.cat(
                [
                    torch.full(
                        (padding,),
                        tok.tokenizer.token_to_id("<|endoftext|>"),
                        dtype=torch.long,
                    ),
                    window,
                ]
            )
            window_keep = torch.cat(
                [
                    torch.zeros(padding, dtype=torch.bool),
                    window_keep,
                ]
            )

        # Prepare input/target
        x = window[:-1].unsqueeze(0).to(device)  # [1, seq_len]
        y = window[1:].unsqueeze(0).to(device)  # [1, seq_len]
        valid_mask = window_keep[1:].unsqueeze(0).to(device)  # [1, seq_len]
        target = y.clone()
        target[~valid_mask.bool()] = -100

        # Forward pass with mixed precision
        with torch.autocast(
            device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.float32
        ):
            logits = model(x)

        # Compute loss
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            target.reshape(-1),
            ignore_index=-100,
        ) / GRAD_ACCUM_STEPS

        # Backward pass (accumulate gradients)
        loss.backward()

    # After accumulation steps, clip and step optimizer
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    scheduler.step()

    # Compute average loss across accumulation steps
    # (We need to recompute since we only kept accumulated_losses for logging)
    # Recompute with a forward pass for logging
    with torch.no_grad():
        cats = list(cat_token_counts.keys())
        weights = [float(cat_token_counts[c]) for c in cats]
        cat_idx = torch.multinomial(torch.tensor(weights), 1).item()
        cat_name = cats[cat_idx]
        pair = category_tokens[cat_name][torch.randint(0, len(category_tokens[cat_name]), (1,)).item()]
        tokens = torch.tensor(pair[0], dtype=torch.long)
        if len(tokens) > MAX_SEQ_LEN + 1:
            start = torch.randint(0, len(tokens) - MAX_SEQ_LEN - 1, (1,)).item()
            window = tokens[start : start + MAX_SEQ_LEN + 1]
        else:
            window = tokens
        x = window[:-1].unsqueeze(0).to(device)
        y = window[1:].unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.float32):
            logits = model(x)
        target = y.clone()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), target.reshape(-1), ignore_index=-100
        )
    avg_loss = loss.item()

    # Logging
    if step % 10 == 0 or step == 1:
        elapsed = time.time() - start_time
        lr = scheduler.get_last_lr()[0]
        gpu_mem = (
            torch.cuda.memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0
        )
        print(
            f"Step {step}/{total_steps} | Loss: {avg_loss:.4f} | LR: {lr:.8f} | Grad: {float(grad_norm):.4f} | GPU: {gpu_mem:.2f} GB"
        )
        log_file.write(
            f"Step {step}/{total_steps} | Loss: {avg_loss:.4f} | LR: {lr:.8f} | Grad: {float(grad_norm):.4f} | GPU: {gpu_mem:.2f} GB\n"
        )
        log_file.flush()

    # Validation every 100 steps
    if step % 100 == 0 or step == total_steps:
        model.eval()
        val_losses = []
        with torch.no_grad():
            for _ in range(3):
                cats = list(cat_token_counts.keys())
                weights = [float(cat_token_counts[c]) for c in cats]
                cat_idx = torch.multinomial(torch.tensor(weights), 1).item()
                cat_name = cats[cat_idx]
                pair = category_tokens[cat_name][torch.randint(0, len(category_tokens[cat_name]), (1,)).item()]
                tokens = torch.tensor(pair[0], dtype=torch.long)
                if len(tokens) > MAX_SEQ_LEN + 1:
                    start = torch.randint(0, len(tokens) - MAX_SEQ_LEN - 1, (1,)).item()
                    window = tokens[start : start + MAX_SEQ_LEN + 1]
                else:
                    window = tokens
                x = window[:-1].unsqueeze(0).to(device)
                y = window[1:].unsqueeze(0).to(device)
                valid_mask = torch.ones_like(y, dtype=torch.bool, device=device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16 if device.type == "cuda" else torch.float32,
                ):
                    logits = model(x)
                target = y.clone()
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE),
                    target.reshape(-1),
                    ignore_index=-100,
                )
                val_losses.append(loss.item())

        model.train()
        avg_val_loss = sum(val_losses) / len(val_losses) if val_losses else float("inf")
        print(f"Step {step} | Val Loss: {avg_val_loss:.4f}")
        log_file.write(f"Step {step} | Val Loss: {avg_val_loss:.4f}\n")
        log_file.flush()

        # Save checkpoint
        if step % 100 == 0 or step == total_steps:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"equinoxai_v2_step{step}.pt")
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                ckpt_path,
            )
            print(f"Saved checkpoint: {ckpt_path}")
            log_file.write(f"Saved checkpoint: {ckpt_path}\n")
            log_file.flush()

            # Update best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_ckpt = os.path.join(CHECKPOINT_DIR, "equinoxai_v2_best.pt")
                torch.save(
                    {"step": step, "model_state_dict": model.state_dict(), "best_val_loss": best_val_loss},
                    best_ckpt,
                )
                print(f"New best model saved: {best_ckpt}")

print(f"\nTraining completed! Final step: {total_steps}")
print(f"Best validation loss: {best_val_loss:.4f}")
log_file.close()