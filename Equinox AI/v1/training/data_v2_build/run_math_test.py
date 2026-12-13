import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding="utf-8")
from tokenizer import EquinoxaiTokenizer
from common import CategoryWriter
from gen_math import generate

tok = EquinoxaiTokenizer()
root = Path("training/data_v2_tmp")
writer = CategoryWriter("math_logic", root, "EquinoxAI", "Proje ici ozgun icerik", "v2")
n = generate(writer, tok, 200000, seed=1)
print("docs", len(writer.rows), "counts", writer.counts())
writer.write("math_logic.jsonl")
print("written")