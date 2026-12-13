#!/usr/bin/env python3
"""Checkpoint bazli sabit validation loss karsilastirmasi (yalnizca okuma)."""
import os, sys
from pathlib import Path

sys.path.insert(0, '.')
sys.path.insert(0, 'training')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import torch
torch.set_num_threads(4)

import config
from dataset import CategoryDataset
from chat_format import eos_token_id as chat_eos
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

LOCAL = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / 'AppData' / 'Local'))
DIR = LOCAL / 'EquinoxAI' / 'checkpoints_final'
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
tok = EquinoxaiTokenizer(); EOS = chat_eos(tok)

ds = CategoryDataset.from_json(
    'training/dataset_v5_final.json', tok, config.MAX_SEQ_LEN,
    seed=20261208, validation_fraction=0.1,
    cache_dir='training/data_v5_final/.token_cache', eos_token_id=EOS)

# Sabit pencereler: ayni belgeler her checkpointe uygulanir.
def gather(windows=16, batch=2, category=None):
    out = []
    for x, y, valid in ds.validation_batches(windows, batch, category=category):
        out.append((x.to(device), y.to(device), valid.to(device)))
    return out


fixed_all = gather()
fixed_chat = gather(windows=8, category='qa_chat')


def evaluate(model, batches):
    total = 0.0
    with torch.inference_mode():
        for x, y, valid in batches:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(x)
            target = y.clone().masked_fill(~valid.bool(), -100)
            total += float(torch.nn.functional.cross_entropy(
                logits.reshape(-1, config.VOCAB_SIZE), target.reshape(-1),
                ignore_index=-100))
    return total / len(batches)


model = EquinoxAI(gradient_checkpointing=False).to(device)
print('checkpoint           val(mask)   qa_chat   train(mask)')
for name in ('chunk_01500.pt', 'chunk_01800.pt', 'chunk_02000.pt',
             'chunk_02500.pt', 'chunk_03000.pt'):
    path = DIR / name
    if not path.is_file():
        print(f'{name:20s} yok'); continue
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model']); model.eval()
    tr = 0.0
    for _ in range(8):
        x, y, valid = ds.sample_batch_masked(
            'train', 2, device, category_weights=config.TRAIN_CATEGORY_WEIGHTS,
            eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16,
                                                    enabled=device.type == 'cuda'):
            logits = model(x)
        target = y.clone().masked_fill(~valid.bool(), -100)
        tr += float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, config.VOCAB_SIZE), target.reshape(-1), ignore_index=-100))
    print(f'{name:20s} {evaluate(model, fixed_all):9.4f} {evaluate(model, fixed_chat):9.4f} {tr/8:11.4f}',
          flush=True)
    del ck
