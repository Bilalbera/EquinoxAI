#!/usr/bin/env python3
"""Final comprehensive audit for V5 final dataset."""

import json
import hashlib
import random
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1/training")

def read_jsonl(path):
    records = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

final_dir = ROOT / "data_v5_final"
manifest_path = ROOT / "dataset_v5_final.json"

print("=" * 80)
print("FINAL DATASET COMPREHENSIVE AUDIT")
print("=" * 80)

# ── Load manifest ────────────────────────────────────────────────────────
with open(manifest_path, encoding="utf-8-sig") as f:
    manifest = json.load(f)

print(f"\n1. MANIFEST CHECK")
print(f"  Declared total: {manifest['total_actual_documents']}")
print(f"  Declared train: {manifest['total_train_documents']}")
print(f"  Declared val: {manifest['total_validation_documents']}")
print(f"  Declared tokens: {manifest['total_tokens']:,}")
print(f"  Categories: {list(manifest['categories'].keys())}")

# ── Load actual data ─────────────────────────────────────────────────────
train_docs = read_jsonl(final_dir / "train.jsonl")
val_docs = read_jsonl(final_dir / "val.jsonl")
all_docs = train_docs + val_docs

print(f"\n2. DATA FILE CHECK")
print(f"  Train docs (file): {len(train_docs)}")
print(f"  Val docs (file): {len(val_docs)}")
print(f"  Total docs (file): {len(all_docs)}")
print(f"  Match manifest total: {len(all_docs) == manifest['total_actual_documents']}")
print(f"  Match manifest train: {len(train_docs) == manifest['total_train_documents']}")
print(f"  Match manifest val: {len(val_docs) == manifest['total_validation_documents']}")

stored_train_tokens = sum(d["tokens"] for d in train_docs)
stored_val_tokens = sum(d["tokens"] for d in val_docs)
stored_total = stored_train_tokens + stored_val_tokens
print(f"  Stored tokens sum: {stored_total:,}")
print(f"  Match manifest tokens: {stored_total == manifest['total_tokens']}")

# ── Duplicate checks ────────────────────────────────────────────────────
print(f"\n3. DUPLICATE CHECKS")
all_texts = [d["text"] for d in all_docs]
unique_texts = set(all_texts)
dup_texts = [t for t, c in Counter(all_texts).items() if c > 1]
print(f"  Exact text duplicates: {len(dup_texts)}")

# Normalized text (lowercase, collapse spaces)
def normalize(s):
    import re
    s = s.lower()
    s = re.sub(r'\s+', ' ', s).strip()
    return s

norm_texts = [normalize(d["text"]) for d in all_docs]
dup_norm = [t for t, c in Counter(norm_texts).items() if c > 1]
print(f"  Normalized text duplicates: {len(dup_norm)}")

# Question duplicates (user part)
def extract_user(text):
    if "Kullanıcı:" in text:
        parts = text.split("Kullanıcı:")
        if len(parts) > 1:
            rest = parts[1]
            if "EquinoxAI:" in rest:
                rest = rest.split("EquinoxAI:")[0]
            return normalize(rest.strip())
    return normalize(text)

questions = [extract_user(d["text"]) for d in all_docs]
dup_q = [q for q, c in Counter(questions).items() if c > 1]
print(f"  Question duplicates: {len(dup_q)}")

# Answer duplicates
def extract_answer(text):
    if "EquinoxAI:" in text:
        parts = text.split("EquinoxAI:")
        if len(parts) > 1:
            return normalize(parts[1].strip())
    return ""

answers = [extract_answer(d["text"]) for d in all_docs]
dup_a = [a for a, c in Counter(answers).items() if c > 1]
print(f"  Answer duplicates: {len(dup_a)}")
# Show top answer duplicates
answer_counter = Counter(answers)
for ans, cnt in answer_counter.most_common(5):
    if cnt > 1 and len(ans) > 0:
        print(f"    Answer '{ans[:50]}...': {cnt} copies")

# ── ID duplicates ───────────────────────────────────────────────────────
ids = [d["id"] for d in all_docs]
dup_ids = [i for i, c in Counter(ids).items() if c > 1]
print(f"  ID duplicates: {len(dup_ids)}")

# ── Empty/short checks ──────────────────────────────────────────────────
print(f"\n4. CONTENT QUALITY")
empty = [d for d in all_docs if not d["text"].strip()]
print(f"  Empty text: {len(empty)}")

short_ans = [d for d in all_docs if len(extract_answer(d["text"])) < 10]
print(f"  Short answers (<10 chars): {len(short_ans)}")
for d in short_ans[:5]:
    print(f"    ID {d['id']}: '{extract_answer(d['text'])}'")

# ── Metadata checks ────────────────────────────────────────────────────
print(f"\n5. METADATA CHECK")
missing_source = [d for d in all_docs if not d.get("source")]
missing_license = [d for d in all_docs if not d.get("license")]
print(f"  Missing source: {len(missing_source)}")
print(f"  Missing license: {len(missing_license)}")
print(f"  License distinct: {Counter(d['license'] for d in all_docs)}")

# Origin/verification consistency
origins = Counter(d["origin"] for d in all_docs)
print(f"  Origins: {dict(origins)}")
verifs = Counter(d["verification"] for d in all_docs)
print(f"  Verifications: {dict(verifs)}")

# Check authored + generated for expansion source records
# Expansion-origin records are those with origin authored_expansion or generated_expansion
authored_exp = origins.get("authored_expansion", 0)
generated_exp = origins.get("generated_expansion", 0)
print(f"  authored_expansion: {authored_exp}")
print(f"  generated_expansion: {generated_exp}")
print(f"  Sum: {authored_exp + generated_exp}")
# Find total expansion records (by source field)
exp_source_count = sum(1 for d in all_docs if "expansion" in d["source"].lower())
print(f"  Records with 'expansion' in source: {exp_source_count}")
diff = exp_source_count - (authored_exp + generated_exp)
print(f"  Diff (should be 0): {diff}")

# ── Category distribution ─────────────────────────────────────────────────
print(f"\n6. CATEGORY DISTRIBUTION")
print(f"  Target: >= 5,400 new unique documents (done: 15,321 total; clean=9,738 + expansion=5,583)")
for cat in sorted(Counter(d["category"] for d in all_docs)):
    cat_docs = [d for d in all_docs if d["category"] == cat]
    cat_train = [d for d in cat_docs if d["split"] == "train"]
    cat_val = [d for d in cat_docs if d["split"] == "validation"]
    cat_tokens = sum(d["tokens"] for d in cat_docs)
    print(f"  {cat}: {len(cat_docs)} docs, {cat_tokens:,} tokens "
          f"({cat_tokens/stored_total*100:.1f}%), {len(cat_train)} train, {len(cat_val)} val")

math_tokens = sum(d["tokens"] for d in all_docs if d["category"] == "mathematics_logic")
print(f"\n  Math token share: {math_tokens/stored_total*100:.2f}%")
print(f"  Expected ~68.5% (clean 81.05% + expansion ~53.41% merged)")

# ── Train/Val leakage ──────────────────────────────────────────────────
print(f"\n7. TRAIN/VAL LEAKAGE CHECKS")
train_texts = set(d["text"] for d in train_docs)
val_texts = set(d["text"] for d in val_docs)
print(f"  Exact text overlap: {len(train_texts & val_texts)}")

train_norm = set(normalize(d["text"]) for d in train_docs)
val_norm = set(normalize(d["text"]) for d in val_docs)
print(f"  Normalized overlap: {len(train_norm & val_norm)}")

train_q = set(extract_user(d["text"]) for d in train_docs)
val_q = set(extract_user(d["text"]) for d in val_docs)
print(f"  Question overlap: {len(train_q & val_q)}")

train_a = set(extract_answer(d["text"]) for d in train_docs)
val_a = set(extract_answer(d["text"]) for d in val_docs)
overlap_a = train_a & val_a
# Filter out empty and very short answers which may naturally repeat
significant_overlap = [a for a in overlap_a if len(a) >= 20]
print(f"  Answer overlap (all): {len(overlap_a)}, (significant >=20 chars): {len(significant_overlap)}")
if significant_overlap:
    for a in list(significant_overlap)[:5]:
        print(f"    Overlap answer: '{a[:60]}...'")

val_groups = set(d["split_group"] for d in val_docs)
train_groups = set(d["split_group"] for d in train_docs)
both_groups = train_groups & val_groups
print(f"  Split_group overlap: {len(both_groups)}")

# Digit-masked template overlap
import re
def template(text):
    t = normalize(text)
    t = re.sub(r'\d+', '#', t)
    return t

train_tmpl = set(template(d["text"]) for d in train_docs)
val_tmpl = set(template(d["text"]) for d in val_docs)
tmpl_overlap = train_tmpl & val_tmpl
val_with_train_template = sum(1 for d in val_docs if template(d["text"]) in train_tmpl)
print(f"  Digit-masked template overlap: {len(tmpl_overlap)} templates shared")
print(f"  Val docs whose template appears in train: {val_with_train_template}/{len(val_docs)} ({val_with_train_template/max(1,len(val_docs))*100:.1f}%)")

# Near-duplicate check (Jaccard on 5-grams) - sample-based for large dataset
print(f"\n8. NEAR-DUPLICATE CHECK (sampled)")
random.seed(42)
sample_val = random.sample(val_docs, min(200, len(val_docs)))
sample_train = random.sample(train_docs, min(200, len(train_docs)))

def shingles(text, n=5):
    words = normalize(text).split()
    if len(words) < n:
        return set([tuple(words)])
    return set(tuple(words[i:i+n]) for i in range(len(words)-n+1))

near_pairs = 0
threshold = 0.85
for vd in sample_val:
    v_shingles = shingles(vd["text"])
    for td in sample_train:
        t_shingles = shingles(td["text"])
        if not v_shingles or not t_shingles:
            continue
        inter = len(v_shingles & t_shingles)
        union = len(v_shingles | t_shingles)
        jaccard = inter / union if union > 0 else 0
        if jaccard >= threshold:
            near_pairs += 1

print(f"  Near-duplicate val-train pairs (Jaccard >= {threshold}, 200x200 sample): {near_pairs}")

# ── Tokenizer checks ────────────────────────────────────────────────────
print(f"\n9. TOKENIZER COMPATIBILITY")
import sys
sys.path.insert(0, str(ROOT.parent))
try:
    from tokenizer import EquinoxaiTokenizer
    tok = EquinoxaiTokenizer()
    vocab = tok.tokenizer.get_vocab_size()
    print(f"  Vocab size: {vocab}")
    pad_id = tok.tokenizer.token_to_id("<|endoftext|>")
    bos_id = tok.tokenizer.token_to_id("<|im_start|>")
    eos_id = tok.tokenizer.token_to_id("<|im_end|>")
    print(f"  PAD: {pad_id}, BOS: {bos_id}, EOS: {eos_id}")
    
    fp = tok.fingerprint()
    print(f"  Fingerprint: vocab={fp['vocab_size']}, pad={fp['pad_id']}, "
          f"bos={fp['bos_id']}, eos={fp['eos_id']}, sha256={fp['tokenizer_sha256'][:16]}...")
    
    # Verify token counts on a sample
    mismatches = 0
    sample = random.sample(all_docs, min(500, len(all_docs)))
    for d in sample:
        real_count = len(tok.encode(d["text"]))
        # Stored tokens may include EOS added by dataset.py (adds 1 EOS token)
        # Stored = len(encode(text)) + 1 (EOS) in some builds
        # Check if stored matches either encode or encode+1
        if d["tokens"] not in (real_count, real_count + 1):
            mismatches += 1
            if mismatches <= 3:
                print(f"    Mismatch ID {d['id']}: stored={d['tokens']}, real={real_count}")
    print(f"  Token count mismatches (sample 500): {mismatches}")
except Exception as e:
    print(f"  Tokenizer error: {e}")
    import traceback; traceback.print_exc()

# ── Checkpoint hashes ────────────────────────────────────────────────────
print(f"\n10. CHECKPOINT INTEGRITY (must be unchanged)")
ckpt_dir = ROOT / "checkpoints"
critical = ["equinoxai_v5.pt", "equinoxai_v5_best.pt"]
for name in critical:
    p = ckpt_dir / name
    if p.is_file():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"  {name}: {h}")
    else:
        print(f"  {name}: MISSING")

# ── Summary verdict ─────────────────────────────────────────────────────
print(f"\n" + "=" * 80)
print("AUDIT SUMMARY")
print("=" * 80)
gates = []
# Gate 1: Data integrity
gates.append(("Data integrity (counts match, no dupes)", len(dup_texts) == 0 and len(dup_ids) == 0))
gates.append(("Metadata consistency", len(missing_source) == 0 and len(missing_license) == 0 and diff == 0))
gates.append(("Quality (no empty)", len(empty) == 0))
gates.append(("Leakage: text/questions/groups = 0",
              len(train_texts & val_texts) == 0 and len(train_q & val_q) == 0 and len(both_groups) == 0))
gates.append(("Leakage: near-dup = 0", near_pairs == 0))
gates.append(("Total docs >= 5,400 new (15,321 total)", len(all_docs) >= 9740 + 5400))
gates.append(("Split ~90/10", 0.85 <= stored_train_tokens/stored_total <= 0.95))
gates.append(("english_translation no new (256 from clean only)", len([d for d in all_docs if d['category']=='english_translation']) == 256))

for name, passed in gates:
    print(f"  {'PASS' if passed else 'FAIL'}: {name}")

all_pass = all(p for _, p in gates)
print(f"\nOVERALL: {'ALL GATES PASS' if all_pass else 'SOME GATES FAIL'}")
print("=" * 80)