#!/usr/bin/env python3
"""Verify final dataset files: counts, split hints, group/family/template overlaps."""
import json, re, shutil
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data_v5_final'

def load(name):
    p = DATA / name
    rows = []
    with p.open('r', encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

train_all = load('train.jsonl')
val_all = load('val.jsonl')
print(f'train.jsonl rows: {len(train_all)}')
print(f'val.jsonl rows: {len(val_all)}')
print('train split field values:', Counter(r.get('split') for r in train_all))
print('val split field values:', Counter(r.get('split') for r in val_all))
print('train categories:', Counter(r.get('category') for r in train_all))
print('val categories:', Counter(r.get('category') for r in val_all))

def group_of(r):
    return r.get('split_group', '')
def family_of(r):
    g = group_of(r)
    parts = g.split(':')
    return ':'.join(parts[:2]) if len(parts) >= 2 else g

def digit_mask(text):
    return re.sub(r'\d+', '#', text)

tr_groups = set(group_of(r) for r in train_all)
va_groups = set(group_of(r) for r in val_all)
print(f'\nsplit_group overlap: {len(tr_groups & va_groups)} (train groups={len(tr_groups)}, val groups={len(va_groups)})')

tr_fam = set(family_of(r) for r in train_all)
va_fam = set(family_of(r) for r in val_all)
print(f'family (cat:fam) overlap: {len(tr_fam & va_fam)} (train fams={len(tr_fam)}, val fams={len(va_fam)})')
print(' overlapping families:', sorted(tr_fam & va_fam)[:20])

tr_tmpl = set(digit_mask(r.get('text','')) for r in train_all)
va_docs = val_all
va_tmpl_hit = sum(1 for r in va_docs if digit_mask(r.get('text','')) in tr_tmpl)
print(f'digit-masked template: val docs whose template exists in train: {va_tmpl_hit}/{len(va_docs)} ({va_tmpl_hit/len(va_docs):.1%})')

# per-category file consistency
for cat in sorted(set(r.get('category') for r in train_all+val_all)):
    rows = load(f'{cat}.jsonl')
    tr = sum(1 for r in rows if r.get('split')=='train')
    va = sum(1 for r in rows if r.get('split')=='validation')
    other = len(rows)-tr-va
    print(f'  {cat}: file rows={len(rows)} train={tr} val={va} other={other}')

# group split-hint conflicts (same group both splits)
g2splits = defaultdict(set)
for r in train_all+val_all:
    g2splits[group_of(r)].add(r.get('split'))
conflicts = {g:s for g,s in g2splits.items() if len(s)>1}
print(f'\ngroups with conflicting split hints: {len(conflicts)}')

total, used, free = shutil.disk_usage(BASE)
print(f'\ndisk free: {free/1e9:.1f} GB of {total/1e9:.1f} GB')
