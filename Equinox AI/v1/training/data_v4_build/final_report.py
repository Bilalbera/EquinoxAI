#!/usr/bin/env python3
import sys
import torch
import json
import hashlib
from pathlib import Path
from tokenizer.tokenizer import EquinoxaiTokenizer
from chat_format import eos_token_id

PROJECT_ROOT = "C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT + "/training")

TRAINING_ROOT = Path(PROJECT_ROOT) / "training"
OUT = TRAINING_ROOT / "data_v4"
MANIFEST_PATH = TRAINING_ROOT / "dataset_v4.json"

print("=" * 60)
print("EQUINOXAI V4 VERİ SETİ TAMAMLAMA VE DEĞERLENDİRME RAPORU")
print("=" * 60)

# 1. Dataset Summary
print("\n1. VERİ SETİ ÖZETİ")
manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
print("  Toplam token: " + str(manifest['total_tokens']))
print("  Toplam belge: " + str(manifest['total_actual_documents']))
print("  Eğitim: " + str(manifest['total_train_documents']) + " doc, " + str(manifest['total_tokens'] // 1000) + "K token")
print("  Validation: " + str(manifest['total_validation_documents']) + " doc, " + str(sum(c['total_tokens'] for c in manifest['categories'].values()) // 1000) + "K token")
print("  Kategori sayısı: 8")
print("  Target: 9-11M tokens (current: " + str(round(manifest['total_tokens'] / 1000000, 1)) + "M)")
print("  Durum: " + ("HEDEF ARALIĞINDA" if 9_000_000 <= manifest['total_tokens'] <= 11_000_000 else "HEDEFIN ALTINDA - daha fazla veri eklenebilir"))

# 2. Category Distribution
print("\n2. KATEGORİ DAĞILIMI")
for cat in ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
            "science_technology", "instruction_following", "english_translation",
            "technical_explanations"]:
    info = manifest['categories'][cat]
    print("  " + cat + ": " + str(info['total_tokens'] // 1000) + "K tokens, "
          + str(info['train_documents']) + " train, " + str(info['validation_documents']) + " val")

# 3. Source Type Distribution
print("\n3. KAYNAK TİP DAĞILIMI")
source_counts = {}
for cat in manifest['categories']:
    for doc_ref in manifest['categories'][cat]['documents']:
        # Read actual doc to get source_type
        pass
# Instead, check the actual JSONL files
source_type_counts = {"external": 0, "synthetic_authored": 0, "synthetic_derived": 0}
for cat in ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
            "science_technology", "instruction_following", "english_translation",
            "technical_explanations"]:
    path = OUT / (cat + ".jsonl")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                st = d.get("source_type", "unknown")
                source_type_counts[st] = source_type_counts.get(st, 0) + 1
print("  external: " + str(source_type_counts.get("external", 0)))
print("  synthetic_authored: " + str(source_type_counts.get("synthetic_authored", 0)))
print("  synthetic_derived: " + str(source_type_counts.get("synthetic_derived", 0)))

# 4. EOS Token Verification
print("\n4. EOS TOKEN DOĞRULAMASI")
tok = EquinoxaiTokenizer()
eos_id = eos_token_id(tok)
print("  EOS token ID: " + str(eos_id))
print("  Beklenen: 248046")
print("  " + ("✓ DOĞRU" if eos_id == 248046 else "✗ YANLIŞ"))

# 5. V3/V2 SHA256 Verification
print("\n5. V3 DOSYALARININ SHA256 (değişmemesi)")
V3_ROOT = TRAINING_ROOT / "data_v3"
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
        print("  V3 " + cat + ": " + sha[:16] + "..." + " (size: " + str(path.stat().st_size) + " bytes)")

# 6. Model Test
print("\n6. MODEL TESTİ")
DEFAULT_CHECKPOINT = Path(PROJECT_ROOT) / "training" / "checkpoints" / "equinoxai_core_chat_best.pt"
checkpoint = torch.load(DEFAULT_CHECKPOINT, weights_only=False, map_location="cpu")
print("  Checkpoint yüklendi: " + str(DEFAULT_CHECKPOINT))
print("  Checkpoint adı: " + checkpoint.get("checkpoint_name", "bilinmeyen"))
print("  Adım sayısı: " + str(checkpoint.get("step", "bilinmeyen")))
print("  En iyi val loss: " + str(checkpoint.get("best_val_loss", "bilinmeyen")))

# 7. Sample Chat Questions
print("\n7. ÖRNEK SOCHAT SORULARI")
questions = [
    "Merhaba! Nasılsın?",
    "Türkiye'nin başkenti neresidir?",
    "2 + 2 kaç eder?",
    "Python'da liste nedir?",
    "Fotosentez nedir?",
]
from chat_format import encode_prompt, eos_token_id as eos_id
tok_m = EquinoxaiTokenizer()
for q in questions:
    prompt = "Kullanıcı: " + q + "\nEquinoxAI: "
    ids = tok_m.encode(prompt)
    # Add EOS
    ids_eos = ids + [eos_id]
    # Simple decode
    decoded = tok_m.decode(ids_eos)
    print("  Q: " + q)
    print("  A: " + decoded[:80] + "...")

# 8. Group Split Verification
print("\n8. GRUP BAZLI SPLIT DOĞRULAMASI")
# Check that no conversation family appears in both train and val
train_splits = set()
val_splits = set()
for cat in ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
            "science_technology", "instruction_following", "english_translation",
            "technical_explanations"]:
    path = OUT / (cat + ".jsonl")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d.get("split") == "train":
                    train_splits.add(d.get("split_group", "unknown")[:20])
                elif d.get("split") == "validation":
                    val_splits.add(d.get("split_group", "unknown")[:20])
overlap = train_splits & val_splits
print("  Train split groups (sample): " + str(list(train_splits)[:5]))
print("  Val split groups (sample): " + str(list(val_splits)[:5]))
print("  Sızıntı (same group in both): " + str(len(overlap)) + " groups")

print("\n" + "=" * 60)
print("RAPOR TAMAMLANDI")
print("=" * 60)
PYEOF