"""Kategori bazli veri denetimi (salt-okunur; gercek maskelerden sayar)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config
from dataset import CategoryDataset
from chat_format import eos_token_id
from tokenizer import EquinoxaiTokenizer

tok = EquinoxaiTokenizer()
eos = eos_token_id(tok)
ds = CategoryDataset.from_json(
    str(ROOT / "training" / "dataset.json"), tok, config.MAX_SEQ_LEN,
    seed=getattr(config, "DATASET_SEED", 42),
    validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
    cache_dir=ROOT / "training" / ".token_cache", eos_token_id=eos,
)

def stats(docs):
    n = len(docs)
    toks = sum(d.token_count for d in docs)
    sup = 0
    eosn = 0
    for d in docs:
        m = d.masks()
        sup += int(m.sum().item())
        t = d.tokens()
        eosn += int((t == eos).sum().item())
    return n, toks, sup, eosn

rows = []
grand = {"train_n": 0, "train_tok": 0, "train_sup": 0, "train_eos": 0,
         "val_n": 0, "val_tok": 0, "val_sup": 0, "val_eos": 0}
for cat in ds.train:
    tn, tt, ts, te = stats(ds.train[cat])
    vn, vt, vs, ve = stats(ds.validation[cat])
    avg = (tt + vt) / max(1, tn + vn)
    rows.append((cat, tn, vn, tt, vt, ts, vs, te, ve, avg))
    grand["train_n"] += tn; grand["train_tok"] += tt; grand["train_sup"] += ts; grand["train_eos"] += te
    grand["val_n"] += vn; grand["val_tok"] += vt; grand["val_sup"] += vs; grand["val_eos"] += ve

print(f"{'category':<28}{'tr_doc':>7}{'va_doc':>7}{'tr_tok':>10}{'va_tok':>9}{'tr_sup':>10}{'va_sup':>9}{'eos':>6}{'avg_len':>9}")
for r in rows:
    print(f"{r[0]:<28}{r[1]:>7}{r[2]:>7}{r[3]:>10}{r[4]:>9}{r[5]:>10}{r[6]:>9}{r[7]+r[8]:>6}{r[9]:>9.1f}")
print(f"{'TOTAL':<28}{grand['train_n']:>7}{grand['val_n']:>7}{grand['train_tok']:>10}{grand['val_tok']:>9}"
      f"{grand['train_sup']:>10}{grand['val_sup']:>9}{grand['train_eos']+grand['val_eos']:>6}")

total_sup = grand["train_sup"] + grand["val_sup"]
qa = next(r for r in rows if r[0] == "qa_chat")
qa_sup = qa[5] + qa[6]
total_tok = grand["train_tok"] + grand["val_tok"]
print(f"\nqa_chat supervised share of all supervised: {100.0*qa_sup/total_sup:.2f}%")
print(f"qa_chat token share of all tokens: {100.0*(qa[3]+qa[4])/total_tok:.2f}%")
print(f"qa_chat doc share: {100.0*(qa[1]+qa[2])/(grand['train_n']+grand['val_n']):.2f}%")
print(f"EOS per qa doc: {(qa[7]+qa[8])/max(1,qa[1]+qa[2]):.2f}")
print(f"total EOS count: {grand['train_eos']+grand['val_eos']}")
print(f"train sampling weights: {config.TRAIN_CATEGORY_WEIGHTS}")
print(f"sum weights: {sum(config.TRAIN_CATEGORY_WEIGHTS.values()):.6f}")
