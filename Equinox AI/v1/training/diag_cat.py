#!/usr/bin/env python3
"""Kategori bazli train/validation loss ve dogru teacher-forcing olcumu."""
import os, sys, json
from pathlib import Path

sys.path.insert(0, '.')
sys.path.insert(0, 'training')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import torch
torch.set_num_threads(4)

import config
from dataset import CategoryDataset
from chat_format import build_prompt, parse_chat_turns, eos_token_id as chat_eos
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

LOCAL = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / 'AppData' / 'Local'))
CKPT = LOCAL / 'EquinoxAI' / 'checkpoints_final' / 'equinoxai_v5_10k_latest.pt'
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
tok = EquinoxaiTokenizer(); EOS = chat_eos(tok)

ds = CategoryDataset.from_json(
    'training/dataset_v5_final.json', tok, config.MAX_SEQ_LEN,
    seed=20261208, validation_fraction=0.1,
    cache_dir='training/data_v5_final/.token_cache', eos_token_id=EOS)

model = EquinoxAI(gradient_checkpointing=False).to(device)
ck = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ck['model']); model.eval()
print('step:', ck.get('step'), '| ckpt:', CKPT.name)


def loss_masked(x, y, valid):
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16,
                                                enabled=device.type == 'cuda'):
        logits = model(x)
        target = y.clone().masked_fill(~valid.bool(), -100)
        return float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, config.VOCAB_SIZE), target.reshape(-1), ignore_index=-100))


def val_loss(category, windows=6, batch=2):
    total, kept = 0.0, 0
    batches = ds.validation_batches(windows, batch, category=category)
    for x, y, valid in batches:
        x, y, valid = x.to(device), y.to(device), valid.to(device)
        total += loss_masked(x, y, valid)
        kept += int(valid.sum())
    return total / len(batches), kept


def train_loss(category, windows=6, batch=2):
    total, kept = 0.0, 0
    for _ in range(windows):
        x, y, valid = ds.sample_batch_masked(
            'train', batch, device, category_weights={category: 1.0},
            eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
        total += loss_masked(x, y, valid)
        kept += int(valid.sum())
    return total / windows, kept


print('\nkategori            train(mask)  val(mask)   valid-token/val')
for cat in ds.train:
    if not ds.validation.get(cat):
        print(f'{cat:20s} atlandi (validation yok)')
        continue
    tr, _ = train_loss(cat)
    va, kept = val_loss(cat)
    print(f'{cat:20s} {tr:10.4f}  {va:9.4f}   {kept}')

print('\n=== TEACHER FORCING (dogru hiza: prompt + tam cevap) ===')
rows = []
with Path('training/data_v5_final/qa_chat.jsonl').open(encoding='utf-8-sig') as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

checked = 0
for row in rows:
    text = (row.get('text') or '').strip()
    try:
        turns = parse_chat_turns(text)
    except Exception:
        continue
    if len(turns) < 2 or turns[0].role != 'user' or turns[1].role != 'assistant':
        continue
    user_text, answer = turns[0].body, turns[1].body
    if not (10 <= len(answer) <= 90) or len(user_text) > 70:
        continue
    prompt = build_prompt([], user_text)
    pids = tok.encode(prompt)
    ans = tok.encode(' ' + answer.strip()) + [EOS]
    ids = pids + ans
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16,
                                                enabled=device.type == 'cuda'):
        logits = model(x)
    start = len(pids) - 1
    lp = torch.log_softmax(logits[0, start:start + len(ans)].float(), dim=-1)
    tg = y[0, start:start + len(ans)]
    loss = float(torch.nn.functional.cross_entropy(lp, tg))
    acc = float((lp.argmax(-1) == tg).float().mean())
    print(f'\nsoru : {user_text}')
    print(f'cevap: {answer[:70]}')
    print(f'loss : {loss:.3f} | top1 dogru: {acc*100:.0f}% | token: {len(ans)}')
    checked += 1
    if checked >= 5:
        break
