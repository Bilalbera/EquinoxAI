import sys
sys.path.insert(0, '.')
sys.path.append('training')
from tokenizer import EquinoxaiTokenizer
from training.dataset import CategoryDataset
from pathlib import Path

tokenizer = EquinoxaiTokenizer()
eos_id = 248046

# Use manifest_dir = v1 root so paths "training/data_v4/..." resolve correctly
ds = CategoryDataset.from_json('training/dataset_v4.json', tokenizer, seq_len=100, eos_token_id=eos_id, seed=42, validation_fraction=0.1, manifest_dir='.')
print('Dataset created')

summary = ds.summary()
for k, v in summary.items():
    print(f'{k}: {v}')

print('---')
for cat in ds.train:
    tr = len(ds.train[cat])
    val = len(ds.validation[cat])
    tr_tok = sum(d.token_count for d in ds.train[cat])
    val_tok = sum(d.token_count for d in ds.validation[cat])
    print(f'{cat}: train_docs={tr}, val_docs={val}, train_tokens={tr_tok}, val_tokens={val_tok}, total={tr_tok+val_tok}')