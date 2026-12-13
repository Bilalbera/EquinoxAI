import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from tokenizer import EquinoxaiTokenizer
from common import CategoryWriter
import gen_code, gen_science, gen_instruction, gen_english, gen_technical

OUT = ROOT / "training" / "data_v2"
OUT.mkdir(parents=True, exist_ok=True)
tokenizer = EquinoxaiTokenizer()

SPECS = [
    ("coding_programming", "programming.jsonl", "Python ve programlama", gen_code, 3_000_000, 401),
    ("science_technology", "science_technology.jsonl", "Bilim ve teknoloji", gen_science, 2_000_000, 201),
    ("instruction_following", "instruction_following.jsonl", "Talimat takip", gen_instruction, 3_000_000, 601),
    ("english_translation", "english_translation.jsonl", "Ingilizce ve ceviri", gen_english, 1_000_000, 801),
    ("technical_explanations", "technical_explanations.jsonl", "Teknik aciklamalar", gen_technical, 2_000_000, 301),
]

for cat, fname, title, mod, target, seed in SPECS:
    print(f"\n=== {cat} (target {target}) ===", flush=True)
    writer = CategoryWriter(cat, OUT, "EquinoxAI proje ici ozgun icerik",
                            "Proje ici ozgun icerik", "EquinoxAI 1.0 v2 uretimi")
    if cat == "instruction_following":
        from gen_general import FACTS
        n = mod.generate(writer, tokenizer, target, seed=seed, facts=FACTS)
    else:
        n = mod.generate(writer, tokenizer, target, seed=seed)
    path = writer.write(fname)
    print(f"wrote {path} counts={writer.counts()} tokens~{n}", flush=True)
print("DONE")
