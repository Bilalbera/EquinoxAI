"""EquinoxAI final pretraining audit — read-only.

Model eğitimi BAŞLATMAZ, optimizer step ÇALIŞTIRMAZ, checkpoint OKUMAZ/YAZMAZ.
Yalnızca tokenizer, veri ve cache durumunu denetler.
"""
import sys, json, hashlib, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from tokenizer import EquinoxaiTokenizer
import config

OUT = {}

def section(name):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)


# ================= AŞAMA 2: PAD / TOKENIZER =================
section("AŞAMA 2 — PAD TOKEN DENETİMİ")
tok = EquinoxaiTokenizer()
inner = tok.tokenizer

# Gerçek tokenizer davranışı
vocab_size = len(inner.get_vocab())
pad_id = inner.token_to_id("<|endoftext|>")
eos_id_cfg = inner.token_to_id("<|im_end|>")
bos_id_cfg = inner.token_to_id("<|im_start|>")
unk_id = inner.token_to_id("<unk>")

print(f"VOCAB_SIZE (get_vocab)      : {vocab_size}")
print(f"config.VOCAB_SIZE           : {config.VOCAB_SIZE}")
print(f"pad_token  '<|endoftext|>'  : {pad_id}")
print(f"eos_token  '<|im_end|>'     : {eos_id_cfg}")
print(f"bos_token  '<|im_start|>'   : {bos_id_cfg}")
print(f"unk_token                   : {unk_id}")

# ID 63 testi: gerçekten pad mi?
print("\n--- ID 63 araştırması ---")
print(f"decode([63])                : {tok.decode([63])!r}")
print(f"encode('`')                 : {tok.encode('`')}")
print(f"encode('')                  : {tok.encode('')}")
print(f"decode([248044])            : {tok.decode([248044])!r}")
print(f"decode([248046])            : {tok.decode([248046])!r}")

# 63 özel token mı? added_tokens'ta mı?
added = inner.get_added_tokens_decoder() if hasattr(inner, "get_added_tokens_decoder") else {}
id63_special = None
for tid, added_tok in added.items():
    if int(tid) == 63:
        id63_special = added_tok
print(f"ID 63 added_tokens'ta mı     : {id63_special}")

# 63 normal metin tokeni mi? (vocab içinde backtick)
vocab = inner.get_vocab()
id63_token = {v: k for k, v in vocab.items()}.get(63)
print(f"Vocab[63]                   : {id63_token!r}")

pad_is_63 = (pad_id == 63)
pad_collision = (id63_token == "`" and pad_id == 63)
OUT["pad"] = {
    "vocab_size": vocab_size,
    "pad_id": pad_id,
    "eos_id": eos_id_cfg,
    "bos_id": bos_id_cfg,
    "id63_token": id63_token,
    "pad_is_63": pad_is_63,
    "pad_collision_with_backtick": pad_collision,
    "pad_equals_eos": pad_id == eos_id_cfg,
    "encode_backtick": tok.encode("`"),
    "encode_empty": tok.encode(""),
}

# ================= AŞAMA 3: TOKEN SAYIMI =================
section("AŞAMA 3 — SUPERVISED TOKEN DENETİMİ")

from array import array

def count_cache(cache_dir, eos_id):
    """(toplam_token, supervised_token, eos_sayisi) gerçek .i32/.i8'den."""
    cache_dir = Path(cache_dir)
    i32_files = sorted(cache_dir.glob("*.i32"))
    total = sup = eos_count = 0
    docs = 0
    for p32 in i32_files:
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
            print(f"UYUMSUZ: {p32.name} ids={len(arr)} mask={len(ids)}")
        total += len(arr)
        sup += sum(1 for v in ids if v)
        eos_count += sum(1 for t in arr if t == eos_id)
        docs += 1
    return docs, total, sup, eos_count

cache_target = ROOT / "training/k3_prep/data_development/.token_cache_target"
cache_new = ROOT / "training/k3_prep/data_development/.token_cache_new"

# target cache: her alt dizin bir cache_id; en dolu olanı bul
target_candidates = [d for d in cache_target.iterdir() if d.is_dir()]
print(f".token_cache_target alt cache dizinleri: {len(target_candidates)}")
for d in sorted(target_candidates, key=lambda x: -len(list(x.glob('*.i32'))))[:3]:
    n = len(list(d.glob("*.i32")))
    print(f"  {d.name}: {n} .i32")

# 2240 belge beklenen cache'i seç (en yakın)
best = None
for d in target_candidates:
    n = len(list(d.glob("*.i32")))
    if best is None or abs(n - 2240) < abs(best[1] - 2240):
        best = (d, n)
print(f"Seçilen target cache: {best[0].name} ({best[1]} .i32)")

if best[1] > 0:
    d_target, d_tot, d_sup, d_eos = count_cache(best[0], eos_id_cfg)
    print(f"Target cache: docs={d_target} total={d_tot:,} supervised={d_sup:,} eos={d_eos:,}")
    OUT["target_cache"] = {"dir": best[0].name, "docs": d_target, "total": d_tot,
                            "supervised": d_sup, "eos": d_eos}

if cache_new.exists():
    cn = len(list(cache_new.glob("*.i32")))
    print(f".token_cache_new: {cn} .i32")
    if cn:
        s_new, t_new, sup_new, eos_new = count_cache(cache_new, eos_id_cfg)
        print(f"New cache: docs={s_new} total={t_new:,} supervised={sup_new:,} eos={eos_new:,}")
        OUT["new_cache"] = {"docs": s_new, "total": t_new, "supervised": sup_new, "eos": eos_new}

# Ayrıca manifest üzerinden dataset summary (train/val ayrımı)
section("AŞAMA 3b — Dataset üzerinden train/val token sayımı")
from dataset import CategoryDataset
MANIFEST = ROOT / "training/dataset.json"
manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
import tempfile
tmpcache = Path(tempfile.mkdtemp(prefix="audit_ds_"))
ds = CategoryDataset.from_json(MANIFEST, tok, config.MAX_SEQ_LEN, seed=42,
                               validation_fraction=0.1, cache_dir=tmpcache, eos_token_id=eos_id_cfg)
s = ds.summary()
train_docs = sum(s["train_documents"].values())
val_docs = sum(s["validation_documents"].values())
train_tok = sum(s["train_tokens"].values())
val_tok = sum(s["validation_tokens"].values())
print(f"Train docs={train_docs}  Val docs={val_docs}  Total docs={train_docs+val_docs}")
print(f"Train tokens={train_tok:,}  Val tokens={val_tok:,}  Total={train_tok+val_tok:,}")
print(f"invalid_documents={s['invalid_documents']}  duplicate_sources={s['duplicate_sources']}")
OUT["dataset"] = {"train_docs": train_docs, "val_docs": val_docs,
                  "train_tokens": train_tok, "val_tokens": val_tok,
                  "invalid": s["invalid_documents"], "dup": s["duplicate_sources"]}

# Supervised token (maskeden) dataset cache'inden
d2, t2, sup2, eos2 = count_cache(tmpcache, eos_id_cfg)
print(f"Dataset cache (fresh): docs={d2} total={t2:,} supervised={sup2:,} eos={eos2:,}")
OUT["dataset_masked"] = {"docs": d2, "total": t2, "supervised": sup2, "eos": eos2}
print(f"\n740000 hedef: supervised={sup2:,}  oran={sup2/740000*100:.1f}%  eksik={max(0,740000-sup2):,}")

# ================= AŞAMA 4: CACHE / TOKENIZER UYUMLUĞU =================
section("AŞAMA 4 — CACHE DOĞRULAMA")
print(f"Global max token ID (vocab-1): {vocab_size-1}")
print(f"EOS id: {eos_id_cfg}  BOS id: {bos_id_cfg}")

# Tüm cache'lerdeki max token ID kontrolü
for label, cdir in [("target", best[0]), ("new", cache_new)]:
    if not cdir or not Path(cdir).exists():
        continue
    mx = -1
    mn = 10**9
    bad = 0
    files = sorted(Path(cdir).glob("*.i32"))[:500]  # örnekleme (hız)
    for p32 in files:
        arr = array("i")
        with p32.open("rb") as h:
            arr.fromfile(h, p32.stat().st_size // 4)
        if arr:
            mx = max(mx, max(arr))
            mn = min(mn, min(arr))
            if mx >= vocab_size:
                bad += 1
    print(f"[{label}] örneklenen {len(files)} dosyada min={mn} max={mx} (geçerli <{vocab_size}) out_of_range={bad}")
    OUT.setdefault("token_range", {})[label] = {"min": mn, "max": mx, "bad": bad, "sampled": len(files)}

# ================= AŞAMA 5: BÜTÜNLÜK =================
section("AŞAMA 5 — VERİ BÜTÜNLÜĞÜ")
data_dir = ROOT / "training/data"
jsonl_files = sorted(data_dir.rglob("*.jsonl"))
total_rows = 0
parse_err = 0
empty_assistant = 0
missing_eos_text = 0
for f in jsonl_files:
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            parse_err += 1
            continue
        total_rows += 1
        text = row.get("text", "") if isinstance(row, dict) else ""
        if isinstance(text, dict):
            text = text.get("text", "")
        if isinstance(text, str) and "EquinoxAI:" in text:
            for seg in text.split("EquinoxAI:")[1:]:
                if not seg.strip():
                    empty_assistant += 1
print(f"JSONL dosya sayısı: {len(jsonl_files)}")
print(f"Toplam satır: {total_rows:,}  parse hatası: {parse_err}  boş assistant={empty_assistant}")
OUT["integrity"] = {"files": len(jsonl_files), "rows": total_rows, "parse_errors": parse_err,
                   "empty_assistant": empty_assistant}

# Benchmark
bench = ROOT / "training/k3_prep/data_development/EXPANDED_BENCHMARK_90.jsonl"
if bench.exists():
    blines = [l for l in bench.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    print(f"Benchmark 90 dosyası: {bench.name} satır={len(blines)}")
    OUT["benchmark"] = {"file": bench.name, "rows": len(blines)}

print("\nAUDIT JSON:")
print(json.dumps(OUT, ensure_ascii=False, indent=2, default=str))
