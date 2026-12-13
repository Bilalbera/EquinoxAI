"""Build dataset fresh from manifest with correct config, count supervised tokens. Read-only w.r.t. training."""
import sys, json, tempfile
from pathlib import Path
from array import array

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from tokenizer import EquinoxaiTokenizer
from dataset import CategoryDataset
import config

tok = EquinoxaiTokenizer()
EOS = 248046
MANIFEST = ROOT / "training/dataset.json"

tmp = Path(tempfile.mkdtemp(prefix="audit_fresh_"))
ds = CategoryDataset.from_json(MANIFEST, tok, config.MAX_SEQ_LEN,
                               seed=getattr(config,"DATASET_SEED",42),
                               validation_fraction=getattr(config,"VALIDATION_FRACTION",0.1),
                               cache_dir=tmp, eos_token_id=EOS)

s = ds.summary()
train_docs = sum(s["train_documents"].values())
val_docs = sum(s["validation_documents"].values())

def count_cat(cache_root):
    """Count supervised tokens per split from cache files."""
    total = sup = eos_count = 0
    docs = 0
    for p32 in sorted(Path(cache_root).rglob("*.i32")):
        p8 = p32.with_suffix(".i8")
        if not p8.exists():
            continue
        arr = array("i"); arr.fromfile(p32.open("rb"), p32.stat().st_size // 4)
        m = array("b"); m.fromfile(p8.open("rb"), p8.stat().st_size)
        total += len(arr); sup += sum(1 for v in m if v)
        eos_count += sum(1 for t in arr if t == EOS); docs += 1
    return docs, total, sup, eos_count

docs, total, sup, eos = count_cat(ds.cache_root)
print("=== TAZE DATASET (manifest, config.MAX_SEQ_LEN=%d, seed=42) ===" % config.MAX_SEQ_LEN)
print(f"cache_root: {ds.cache_root}")
print(f"Train docs={train_docs}  Val docs={val_docs}  Total docs={docs}")
print(f"Total tokens       : {total:,}")
print(f"Supervised tokens  : {sup:,}")
print(f"Unsupervised(masked): {total - sup:,}")
print(f"EOS count          : {eos:,}")
print(f"740000 hedef       : {sup:,} -> {sup/740000*100:.1f}%  eksik={max(0,740000-sup):,}")
print(f"invalid={s['invalid_documents']}  duplicate_sources={s['duplicate_sources']}")

# Per-category supervised
print("\n--- Kategori bazında supervised ---")
for cat in ds.train:
    tr = sum(d.token_count for d in ds.train[cat])
    va = sum(d.token_count for d in ds.validation[cat])
    print(f"  {cat}: train_docs={len(ds.train[cat])} val_docs={len(ds.validation[cat])} train_tokens={tr}")

# Train vs validation supervised split
tr_cache = ds.cache_root
# maskeden split bilgisi dosya adında: _train_ / _validation_
def count_split(cache_root, keyword):
    total = sup = 0
    for p32 in sorted(Path(cache_root).rglob(f"*{keyword}*.i32")):
        p8 = p32.with_suffix(".i8")
        if not p8.exists():
            continue
        arr = array("i"); arr.fromfile(p32.open("rb"), p32.stat().st_size // 4)
        m = array("b"); m.fromfile(p8.open("rb"), p8.stat().st_size)
        total += len(arr); sup += sum(1 for v in m if v)
    return total, sup

trt, trs = count_split(tr_cache, "_train_")
vat, vas = count_split(tr_cache, "_validation_")
print(f"\nTrain split    : tokens={trt:,} supervised={trs:,}")
print(f"Validation split: tokens={vat:,} supervised={vas:,}")
