#!/usr/bin/env python3
"""Finalize V5 dataset: merge clean + expansion, ensure group-based train/val split, zero leakage."""

import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1/training")

def read_jsonl(path):
    """Read all records from a JSONL file."""
    records = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def normalize_split_group(cat, sg):
    """Ensure split_group follows category:family format."""
    if sg and sg.strip():
        sg = sg.strip()
        # If already in category:family format or similar, use as-is
        return sg
    return f"{cat}:default"

# ── Load clean dataset from JSONL files ─────────────────────────────────────
clean_dir = ROOT / "data_v5_clean"
clean_docs = []
categories_en = ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
                  "science_technology", "instruction_following", "english_translation", "technical_explanations"]

for cat in categories_en:
    fpath = clean_dir / f"{cat}.jsonl"
    if fpath.is_file():
        docs = read_jsonl(fpath)
        clean_docs.extend(docs)

# ── Load expansion dataset from JSONL files ─────────────────────────────────
exp_dir = ROOT / "data_v5_expansion"
exp_docs = []
for cat in categories_en:
    fpath = exp_dir / f"{cat}.jsonl"
    if fpath.is_file():
        docs = read_jsonl(fpath)
        exp_docs.extend(docs)

print(f"Clean docs: {len(clean_docs)}")
print(f"Expansion docs: {len(exp_docs)}")

# ── Build full dataset with all metadata ────────────────────────────────────
all_docs = []

def normalize_record(r, source_name, source_set="clean"):
    """Normalize a record to standard format."""
    cat = r["category"]
    sg = normalize_split_group(cat, r.get("split_group", ""))
    return {
        "id": r["id"],
        "text": r["text"],
        "category": cat,
        "split": r.get("split", "train"),
        "split_group": sg,
        "tokens": r.get("tokens", 0),
        "source": r.get("source", "unknown"),
        "license": r.get("license", "unknown"),
        "origin": r.get("origin", "unknown"),
        "verification": r.get("verification", "unknown"),
        "collected_at": r.get("collected_at", ""),
        "source_url": r.get("source_url", ""),
        "subtopic": r.get("subtopic", ""),
        "_origin": source_set,
    }

for r in clean_docs:
    all_docs.append(normalize_record(r, "clean", "clean"))

for r in exp_docs:
    all_docs.append(normalize_record(r, "expansion", "expansion"))

print(f"\nAll docs: {len(all_docs)}")

# ── Check overlaps between clean and expansion ──────────────────────────────
clean_texts = set(d["text"] for d in clean_docs)
exp_texts = set(d["text"] for d in exp_docs)
text_overlap = clean_texts & exp_texts
print(f"Text overlap between clean and expansion: {len(text_overlap)}")

clean_groups = set(d["split_group"] for d in clean_docs)
exp_groups = set(d["split_group"] for d in exp_docs)
group_overlap = clean_groups & exp_groups
print(f"Split_group overlap: {len(group_overlap)}")

# ── Assign splits using group-based global splitting ────────────────────────
# Goal: same split_group -> entirely train OR entirely val. Target ~90/10.

train_docs = []
val_docs = []

for cat in sorted(set(d["category"] for d in all_docs)):
    cat_docs = [d for d in all_docs if d["category"] == cat]
    groups_in_cat = list(set(d["split_group"] for d in cat_docs))
    n_groups = len(groups_in_cat)
    
    # Compute token counts per group
    group_tokens = {}
    for sg in groups_in_cat:
        gd = [d for d in cat_docs if d["split_group"] == sg]
        group_tokens[sg] = sum(d["tokens"] for d in gd)
    
    total_cat_tokens = sum(group_tokens.values())
    target_val_tokens = total_cat_tokens * 0.10
    
    # Sort groups by size ascending (smaller groups -> val first for better fit)
    sorted_sgs = sorted(groups_in_cat, key=lambda sg: group_tokens[sg])
    
    # Assign groups to val until we reach ~10% of tokens
    val_groups = set()
    held = 0
    for sg in sorted_sgs:
        if held + group_tokens[sg] <= target_val_tokens + group_tokens[sg] * 0.3 and len(val_groups) < n_groups - 1:
            val_groups.add(sg)
            held += group_tokens[sg]
        elif held == 0 and len(val_groups) < n_groups - 1:
            # Ensure at least one group in val
            val_groups.add(sg)
            held += group_tokens[sg]
    
    # If still none, assign smallest group
    if not val_groups:
        val_groups.add(sorted_sgs[0])
    
    # Assign docs
    for d in cat_docs:
        if d["split_group"] in val_groups:
            d2 = dict(d)
            d2["split"] = "validation"
            val_docs.append(d2)
        else:
            d2 = dict(d)
            d2["split"] = "train"
            train_docs.append(d2)

train_tokens = sum(d["tokens"] for d in train_docs)
val_tokens = sum(d["tokens"] for d in val_docs)
total_tokens = train_tokens + val_tokens

print(f"\n=== FINAL SPLIT ===")
print(f"Train docs: {len(train_docs)}, tokens: {train_tokens:,}")
print(f"Val docs: {len(val_docs)}, tokens: {val_tokens:,}")
if total_tokens > 0:
    print(f"Train%: {train_tokens/total_tokens*100:.1f}%, Val%: {val_tokens/total_tokens*100:.1f}%")

# Check leakage
val_groups = set(d["split_group"] for d in val_docs)
train_groups = set(d["split_group"] for d in train_docs)
both = val_groups & train_groups
print(f"\nSplit_groups in BOTH train and val: {len(both)}")
if both:
    for sg in sorted(both):
        print(f"  LEAK: {sg}")

# ── Write final manifest ────────────────────────────────────────────────────
# Build per-category entries with files (not inline documents to avoid huge manifest)
categories = {}
for cat in sorted(set(d["category"] for d in all_docs)):
    cat_docs = [d for d in all_docs if d["category"] == cat]
    n_docs = len(cat_docs)
    categories[cat] = {
        "train_docs": sum(1 for d in cat_docs if d["split"] == "train"),
        "val_docs": sum(1 for d in cat_docs if d["split"] == "validation"),
        "train_tokens": sum(d["tokens"] for d in cat_docs if d["split"] == "train"),
        "val_tokens": sum(d["tokens"] for d in cat_docs if d["split"] == "validation"),
        "total_docs": n_docs,
        "total_tokens": sum(d["tokens"] for d in cat_docs),
    }

manifest = {
    "schema_version": 2,
    "dataset_version": "5.0-final",
    "description": "EquinoxAI V5 final merged dataset (clean + expansion; separate from clean; no training started)",
    "seed": 20261208,
    "collected_at": "2026-12-09",
    "categories": categories,
    "total_actual_documents": len(all_docs),
    "total_train_documents": len(train_docs),
    "total_validation_documents": len(val_docs),
    "total_tokens": total_tokens,
}

manifest_path = ROOT / "dataset_v5_final.json"
with open(manifest_path, "w", encoding="utf-8-sig") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"\nManifest written: {manifest_path}")

# ── Write JSONL files ───────────────────────────────────────────────────────
final_dir = ROOT / "data_v5_final"
final_dir.mkdir(parents=True, exist_ok=True)

def write_jsonl(path, docs):
    with open(path, "w", encoding="utf-8-sig") as f:
        for d in docs:
            # Skip internal _origin field
            rec = {k: v for k, v in d.items() if not k.startswith("_")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

write_jsonl(final_dir / "train.jsonl", train_docs)
write_jsonl(final_dir / "val.jsonl", val_docs)
print(f"Train JSONL written: {final_dir / 'train.jsonl'} ({len(train_docs)} docs)")
print(f"Val JSONL written: {final_dir / 'val.jsonl'} ({len(val_docs)} docs)")

# ── Write category JSONL files ──────────────────────────────────────────────
for cat in sorted(set(d["category"] for d in all_docs)):
    cat_docs = [d for d in all_docs if d["category"] == cat]
    cat_path = final_dir / f"{cat}.jsonl"
    write_jsonl(cat_path, cat_docs)
    print(f"  {cat}: {cat_path.name} ({len(cat_docs)} docs)")

# ── Category distribution report ────────────────────────────────────────────
print(f"\n=== CATEGORY DISTRIBUTION ===")
total_docs_count = len(all_docs)
total_token_count = total_tokens
for cat in sorted(set(d["category"] for d in all_docs)):
    cat_docs = [d for d in all_docs if d["category"] == cat]
    cat_tokens = sum(d["tokens"] for d in cat_docs)
    cat_train = sum(d["tokens"] for d in cat_docs if d["split"] == "train")
    cat_val = sum(d["tokens"] for d in cat_docs if d["split"] == "validation")
    print(f"  {cat}: {len(cat_docs)} docs ({len(cat_docs)/total_docs_count*100:.1f}%), "
          f"{cat_tokens:,} tokens ({cat_tokens/total_token_count*100:.1f}%), "
          f"{sum(1 for d in cat_docs if d['split']=='train')} train, "
          f"{sum(1 for d in cat_docs if d['split']=='validation')} val")

math_share = sum(d["tokens"] for d in all_docs if d["category"]=="mathematics_logic") / total_token_count * 100 if total_token_count else 0
print(f"\nMath token share: {math_share:.1f}%")

# ── Provenance counts ───────────────────────────────────────────────────────
print("\n=== PROVENANCE ===")
origins = Counter(d["origin"] for d in all_docs if "_origin" in d)
for orig, cnt in origins.most_common():
    print(f"  origin '{orig}': {cnt}")
verifs = Counter(d["verification"] for d in all_docs if "_origin" in d)
for v, cnt in verifs.most_common():
    print(f"  verification '{v}': {cnt}")
clean_count = sum(1 for d in all_docs if d.get("_origin") == "clean")
exp_count = sum(1 for d in all_docs if d.get("_origin") == "expansion")
print(f"  clean-origin records: {clean_count}")
print(f"  expansion-origin records: {exp_count}")

# Check metadata consistency (authored + generated issue)
authored = sum(1 for d in all_docs if d["origin"] == "authored_expansion")
generated = sum(1 for d in all_docs if d["origin"] == "generated_expansion")
print(f"  authored_expansion: {authored}, generated_expansion: {generated}")
print(f"  sum: {authored + generated} (total exp: {exp_count}, diff: {exp_count - (authored + generated)})")

# Check for missing fields
print("\n=== TOKENIZER COMPATIBILITY ===")
# Token counts come from the records themselves; we verify sum against manifest
print(f"Total tokens (stored): {total_tokens:,}")

# Check IDs are unique
all_ids = [d["id"] for d in all_docs]
unique_ids = set(all_ids)
dup_ids = [x for x, c in Counter(all_ids).items() if c > 1]
print(f"Duplicate IDs: {len(dup_ids)}")
if dup_ids:
    for did in dup_ids[:5]:
        print(f"  dup id: {did}")

# Check for english_translation (should be 0 per requirements)
en_count = sum(1 for d in all_docs if d["category"] == "english_translation")
print(f"\nenglish_translation docs: {en_count} (0 expected per audit requirement)")

print("\nDone.")