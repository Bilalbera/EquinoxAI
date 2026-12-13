#!/usr/bin/env python3
"""Teacher-forcing hizasini tek belgede adim adim kontrol eder."""
import os, sys, json
from pathlib import Path

sys.path.insert(0, '.')
sys.path.insert(0, 'training')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import torch
torch.set_num_threads(4)

import config
from chat_format import build_prompt, document_token_labels, eos_token_id as chat_eos, parse_chat_turns
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

LOCAL = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / 'AppData' / 'Local'))
CKPT = LOCAL / 'EquinoxAI' / 'checkpoints_final' / 'equinoxai_v5_10k_latest.pt'
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
tok = EquinoxaiTokenizer(); EOS = chat_eos(tok)

row = None
with Path('training/data_v5_final/qa_chat.jsonl').open(encoding='utf-8-sig') as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        t = (r.get('text') or '').strip()
        if 'Bana bir kahve tarifi ver.' in t:
            row = r; break

text = row['text'].strip()
turns = parse_chat_turns(text)
user_text, answer = turns[0].body, turns[1].body
prompt = build_prompt([], user_text)
pids = tok.encode(prompt)
plain = tok.tokenizer.encode(text).ids
full, keep = document_token_labels(text, tok, EOS)

print('prompt           :', repr(prompt))
print('len(prompt ids)  :', len(pids))
print('prefix esit mi   :', plain[:len(pids)] == pids)
print('full[:len]==plain:', full[:len(plain)] == plain)

model = EquinoxAI(gradient_checkpointing=False).to(device)
ck = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ck['model']); model.eval()
print('step             :', ck.get('step'))

# prompt + cevap: teacher forcing, yalnizca cevap bolgesi
ids = list(pids) + [t for t in plain[len(pids):]]
ids.append(EOS)
x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
    logits = model(x)
start = len(pids) - 1
lp = torch.log_softmax(logits[0, start:start + len(ids) - len(pids)].float(), dim=-1)
tg = y[0, start:start + len(ids) - len(pids)]
loss = torch.nn.functional.cross_entropy(lp, tg)
pred = lp.argmax(-1)
print('cevap token      :', len(tg))
print('teacher loss     :', float(loss))
print('dogru oran       :', f'{float((pred == tg).float().mean()):.3f}')
print('gercek           :', repr(tok.decode(tg.tolist())))
print('argmax           :', repr(tok.decode(pred.tolist())))
print('argmax id/target :', list(zip(pred.tolist()[:12], tg.tolist()[:12])))
print('--- target tokenlar ---')
for i, t in enumerate(tg.tolist()[:12]):
    print(i, t, repr(tok.tokenizer.id_to_token(t)),
          '| model top1:', pred[i].item(), repr(tok.tokenizer.id_to_token(pred[i].item())),
          '| logp target:', f'{float(lp[i, t]):.3f}')
