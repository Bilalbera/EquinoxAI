"""Tum v2 veri setini uretir."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

from tokenizer import EquinoxaiTokenizer
from common import CategoryWriter
import gen_chat, gen_general, gen_math, gen_code, gen_science, gen_instruction, gen_english, gen_technical

OUT = ROOT / "training" / "data_v2"
OUT.mkdir(parents=True, exist_ok=True)

tokenizer = EquinoxaiTokenizer()

SPECS = [
    ("qa_chat", "chat.jsonl", "Turkce sohbet", gen_chat, 3_000_000),
    ("general_knowledge", "general_knowledge.jsonl", "Genel kultur", gen_general, 2_000_000),
    ("mathematics_logic", "math_logic.jsonl", "Matematik ve mantik", gen_math, 2_000_000),
    ("coding_programming", "programming.jsonl", "Python ve programlama", gen_code, 3_000_000),
    ("science_technology", "science_technology.jsonl", "Bilim ve teknoloji", gen_science, 2_000_000),
    ("instruction_following", "instruction_following.jsonl", "Talimat takip", gen_instruction, 3_000_000),
    ("english_translation", "english_translation.jsonl", "Ingilizce ve ceviri", gen_english, 1_000_000),
    ("technical_explanations", "technical_explanations.jsonl", "Teknik aciklamalar", gen_technical, 2_000_000),
]

manifest_categories = {}
for cat, fname, title, mod, target in SPECS:
    print(f"\n=== {cat} (target {target}) ===", flush=True)
    writer = CategoryWriter(cat, OUT, "EquinoxAI proje ici ozgun icerik",
                            "Proje ici ozgun icerik", "EquinoxAI 1.0 v2 uretimi")
    if cat == "instruction_following":
        from gen_general import FACTS
        n = mod.generate(writer, tokenizer, target, seed=601, facts=FACTS)
    else:
        n = mod.generate(writer, tokenizer, target, seed=hash(cat) % 10000)
    path = writer.write(fname)
    counts = writer.counts()
    print(f"wrote {path} counts={counts} tokens~{n}", flush=True)
    manifest_categories[cat] = {
        "target_score_percent": 90,
        "documents": [{
            "path": f"data_v2/{fname}",
            "title": title,
            "document_count": len(writer.rows),
            "source": "EquinoxAI proje ici ozgun icerik (v2)",
            "license": "Proje ici ozgun icerik",
            "source_type": "synthetic_verified",
        }],
    }

manifest = {"schema_version": 2, "categories": manifest_categories}
manifest_path = ROOT / "training" / "dataset_v2.json"
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nmanifest written", manifest_path)
