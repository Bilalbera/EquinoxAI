#!/usr/bin/env python3
import sys
PROJECT_ROOT = "C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1"
TRAINING_ROOT = PROJECT_ROOT + "/training"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, TRAINING_ROOT)

import json
import hashlib
from pathlib import Path
from tokenizer.tokenizer import EquinoxaiTokenizer
from dataset import CategoryDataset
from chat_format import eos_token_id

# 1. Load tokenizer
tok = EquinoxaiTokenizer()
print("Tokenizer loaded")

# 2. Verify EOS token ID
eos_id = eos_token_id(tok)
print("EOS token ID:", eos_id)
assert eos_id == 248046, "EOS token ID must be 248046"

# 3. Load manifest with CategoryDataset.from_json
manifest_path = Path(PROJECT_ROOT) / "training" / "dataset_v4.json"
dataset = CategoryDataset.from_json(
    manifest_path, tok, seq_len=512, eos_token_id=eos_id, seed=42,
    validation_fraction=0.1)
print("Dataset loaded successfully")
print(dataset.summary())

# 4. Verify tokenization and loss mask
print("\n--- Tokenization & Loss Mask Check ---")
for cat in ["qa_chat", "mathematics_logic"]:
    if dataset.train.get(cat):
        doc = dataset.train[cat][0]
        ids = doc.tokens()
        masks = doc.masks()
        print(f"  {cat} train doc 0: {len(ids)} tokens, mask sum={masks.sum().item()}, mask len={len(masks)}")
        assert len(ids) == len(masks), "Token count must match mask count"
        print(f"    Last 5 tokens: {ids[-5:].tolist()}")
        print(f"    Last 5 masks:  {masks[-5:].tolist()}")

# 5. Verify manifest counts match actual files
print("\n--- Manifest vs File Check ---")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
for cat, info in manifest["categories"].items():
    for doc in info["documents"]:
        path = Path(PROJECT_ROOT) / doc["path"]
        if path.exists():
            lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            print(f"  {cat}: manifest={doc['document_count']}, actual={len(lines)}")
            assert doc["document_count"] == len(lines), f"Count mismatch for {cat}"
        else:
            print(f"  {cat}: FILE MISSING {path}")

print("\n--- V3 SHA256 Baseline ---")
V3_ROOT = Path(PROJECT_ROOT) / "training" / "data_v3"
v3_files = {
    "qa_chat": "chat.jsonl",
    "general_knowledge": "general_knowledge.jsonl",
    "mathematics_logic": "math_logic.jsonl",
    "coding_programming": "programming.jsonl",
    "science_technology": "science_technology.jsonl",
    "instruction_following": "instruction_following.jsonl",
    "english_translation": "english_translation.jsonl",
    "technical_explanations": "technical_explanations.jsonl",
}
for cat, fname in v3_files.items():
    path = V3_ROOT / fname
    if path.exists():
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"  V3 {cat}: sha={sha[:16]}... size={path.stat().st_size}")

print("\nValidation complete!")
PYEOF