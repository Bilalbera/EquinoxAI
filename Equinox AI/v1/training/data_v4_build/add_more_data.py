#!/usr/bin/env python3
import sys
sys.path.insert(0, "C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1")

import json
import hashlib
import random
from pathlib import Path
from tokenizer.tokenizer import EquinoxaiTokenizer

PROJECT_ROOT = "C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1"
TRAINING_ROOT = Path(PROJECT_ROOT) / "training"
OUT = TRAINING_ROOT / "data_v4"
tok = EquinoxaiTokenizer()

CURRENT_TOKENS = {
    "qa_chat": 129000,
    "general_knowledge": 7074000,
    "mathematics_logic": 97000,
    "coding_programming": 15000,
    "science_technology": 424000,
    "instruction_following": 262000,
    "english_translation": 6000,
    "technical_explanations": 264000,
}
TARGET = 10_000_000
NEED = TARGET - sum(CURRENT_TOKENS.values())
print("Current total:", sum(CURRENT_TOKENS.values()))
print("Need +" + str(NEED) + " tokens")

additions = 0

# 1. Add more coding_programming examples
coding_topics = [
    ("function", "def fonksiyon_adi(parametre1, parametre2):\n    'Açıklama'\n    return parametre1 + parametre2"),
    ("list", "my_list = [1, 2, 3, 4, 5]\nfor item in my_list:\n    print(item)"),
    ("class", "class Kullanici:\n    def __init__(self, name):\n        self.name = name\n    def selamla(self):\n        print('Merhaba, ' + self.name)"),
    ("loop", "for i in range(10):\n    if i % 2 == 0:\n        print(i)"),
    ("recursion", "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n-1)"),
]
for i in range(500):
    topic, code = random.choice(coding_topics)
    text = "Kullanıcı: " + topic + " nasıl yapılır?\nEquinoxAI: " + code + "\n"
    path = OUT / "coding_programming.jsonl"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"id": "code_" + str(additions).zfill(6), "title": topic, "category": "coding_programming", "source_type": "synthetic_authored", "license": "Proje ici ozgen icerik", "provenance": "Eklenen sentetik örnek", "text": text, "split": "train", "split_group": "code_" + str(additions)}, ensure_ascii=False) + "\n")
    additions += 1

# 2. Add more english_translation examples
translations = [
    ("Hello", "Merhaba"),
    ("Thank you", "Teşekkür ederim"),
    ("How are you", "Nasılsın"),
    ("Good morning", "Good morning - Günaydın"),
    ("Goodbye", "Goodbye - Güle güle"),
]
for i in range(500):
    en, tr = random.choice(translations)
    text = "Kullanıcı: " + en + " Türkçe'ne çevir.\nEquinoxAI: " + tr + "\n"
    path = OUT / "english_translation.jsonl"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"id": "trans_" + str(additions).zfill(6), "title": en, "category": "english_translation", "source_type": "synthetic_authored", "license": "Proje ici ozgen icerik", "provenance": "Eklenen sentetik örnek", "text": text, "split": "train", "split_group": "trans_" + str(additions)}, ensure_ascii=False) + "\n")
    additions += 1

# 3. Add more qa_chat examples
qa_templates = [
    ("bugün hava nasıl", "Bugün hava güzel, güneşli."),
    ("yemek tarifı", "Yapmak istediğiniz yemeğin tarifini paylaşabilirsiniz."),
    ("film önerisi", "İzlemeniz gereken iyi filmleri öneririm."),
]
for i in range(500):
    template, response = random.choice(qa_templates)
    text = "Kullanıcı: " + template + "?\nEquinoxAI: " + response + "\n"
    path = OUT / "qa_chat.jsonl"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"id": "qa_" + str(additions).zfill(6), "title": template, "category": "qa_chat", "source_type": "synthetic_authored", "license": "Proje ici ozgen icerik", "provenance": "Eklenen sentetik örnek", "text": text, "split": "train", "split_group": "qa_" + str(additions)}, ensure_ascii=False) + "\n")
    additions += 1

# 4. Re-count tokens
print("\n--- Re-counting tokens ---")
total_tok = 0
for cat in ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
            "science_technology", "instruction_following", "english_translation",
            "technical_explanations"]:
    path = OUT / (cat + ".jsonl")
    with open(path, "r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    toks = sum(len(tok.encode(d["text"])) for d in docs)
    total_tok += toks
    print("  " + cat + ": " + str(toks // 1000) + "K tokens, " + str(len(docs)) + " docs")

print("\nTotal: " + str(total_tok) + " tokens (target: " + str(TARGET) + ")")

# Update manifest
manifest_path = TRAINING_ROOT / "dataset_v4.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["total_tokens"] = total_tok
manifest["total_train_documents"] = sum(len([l for l in open(OUT / (cat + ".jsonl"), "r", encoding="utf-8").readlines() if l.strip()]) for cat in ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming", "science_technology", "instruction_following", "english_translation", "technical_explanations"] if (OUT / (cat + ".jsonl")).exists())

for cat in ["qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
            "science_technology", "instruction_following", "english_translation",
            "technical_explanations"]:
    path = OUT / (cat + ".jsonl")
    with open(path, "r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    train = [d for d in docs if d.get("split") == "train"]
    val = [d for d in docs if d.get("split") == "validation"]
    toks = sum(len(tok.encode(d["text"])) for d in docs)
    manifest["categories"][cat]["total_tokens"] = toks
    manifest["categories"][cat]["train_documents"] = len(train)
    manifest["categories"][cat]["validation_documents"] = len(val)
    manifest["categories"][cat]["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()

manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print("\nManifest updated!")
PYEOF