"""Recursive token/mask counting over real .i32/.i8 caches. Read-only."""
import sys, json
from pathlib import Path
from array import array

ROOT = Path(__file__).resolve().parents[3]

def count_recursive(cache_dir, eos_id):
    cache_dir = Path(cache_dir)
    files = sorted(cache_dir.rglob("*.i32"))
    total = sup = eos_count = 0
    docs = 0
    mismatched = 0
    maxid = -1
    minid = 10**9
    for p32 in files:
        p8 = p32.with_suffix(".i8")
        if not p8.exists():
            continue
        arr = array("i")
        with p32.open("rb") as h:
            arr.fromfile(h, p32.stat().st_size // 4)
        ids = array("b")
        with p8.open("rb") as h:
            ids.fromfile(h, p8.stat().st_size)
        if len(arr) != len(ids):
            mismatched += 1
        total += len(arr)
        sup += sum(1 for v in ids if v)
        eos_count += sum(1 for t in arr if t == eos_id)
        if arr:
            maxid = max(maxid, max(arr))
            minid = min(minid, min(arr))
        docs += 1
    return {"docs": docs, "total": total, "supervised": sup,
            "unsupervised": total - sup, "eos": eos_count,
            "mismatched": mismatched, "min_id": minid, "max_id": maxid}

target = ROOT / "training/k3_prep/data_development/.token_cache_target"
new = ROOT / "training/k3_prep/data_development/.token_cache_new"
base = ROOT / "training/k3_prep/data_development"

print("=== .token_cache_target (recursive) ===")
r = count_recursive(target, 248046)
print(json.dumps(r, indent=2))

print("=== .token_cache_new (recursive) ===")
r2 = count_recursive(new, 248046)
print(json.dumps(r2, indent=2))

# Alt cache dizinlerinin dağılımı (hangi cache_id 2240'a yakın?)
subs = [d for d in target.iterdir() if d.is_dir()]
counts = sorted(((len(list(d.rglob('*.i32'))), d.name) for d in subs), reverse=True)
print(f"\n.target_cache_target alt dizin sayısı: {len(subs)}")
print("En büyük 5 alt dizin (dosya sayısı):")
for n, name in counts[:5]:
    print(f"  {name}: {n} .i32")
