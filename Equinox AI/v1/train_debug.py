#!/usr/bin/env python3
"""Debug training step to find the issue."""
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'training')
import torch
from torch.optim import AdamW
from pathlib import Path
import time
import random
import math
import json

# Setup
import config
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f'Device: {device}')

# Tokenizer
from tokenizer import EquinoxaiTokenizer
tokenizer = EquinoxaiTokenizer()

# Dataset
from dataset import CategoryDataset
from chat_format import eos_token_id as chat_eos_token_id
dataset = CategoryDataset.from_json(
    'training/dataset_v5_final.json',
    tokenizer,
    1000,
    seed=20261208,
    validation_fraction=0.1,
    cache_dir='training/data_v5_final/.token_cache',
    eos_token_id=chat_eos_token_id(tokenizer),
)
summary = dataset.summary()
print(f'Train docs: {summary["train_documents"]}')
print(f'Val docs: {summary["validation_documents"]}')

# Model
from model.model import EquinoxAI
model = EquinoxAI(gradient_checkpointing=True).to(device)
params = sum(p.numel() for p in model.parameters())
print(f'Model params: {params:,}')

# Optimizer
optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY, fused=True)

# Try a single training step
model.train()
x, y, valid_mask = dataset.sample_batch_masked(
    'train', 2, device,
    category_weights=config.TRAIN_CATEGORY_WEIGHTS,
    pin_memory=True,
    eos_boundary_fraction=0.75
)
print(f'Batch x shape: {x.shape}')
print(f'valid_mask any: {bool(valid_mask.any())}')

if not bool(valid_mask.any()):
    print('No valid mask - skipping this batch')
    sys.exit(0)

# Forward with autocast
amp_dtype = torch.bfloat16 if (device.type == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float16
with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=device.type == 'cuda'):
    logits = model(x)
    print(f'Logits shape: {logits.shape}')
    target = y.clone()
    target = target.masked_fill(~valid_mask.bool(), -100)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, config.VOCAB_SIZE), target.reshape(-1), ignore_index=-100)
print(f'Loss: {loss.item()}')

# Backward
loss = loss / 8  # grad accum = 8
loss.backward()

# Check gradient
for name, param in model.named_parameters():
    if param.grad is not None:
        g = param.grad.norm().item()
        print(f'{name} grad norm: {g:.6f}')
        if g == 0:
            print('WARNING: Zero gradient!')

# Optimizer step
optimizer.step()
optimizer.zero_grad()
print('Single step completed successfully!')