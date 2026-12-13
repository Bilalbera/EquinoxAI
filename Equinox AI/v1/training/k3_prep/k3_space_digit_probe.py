"""K3 failure: bosluk->rakam gecislerinin kaynagi ve tokenizer davranisi."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from tokenizer import EquinoxaiTokenizer  # noqa: E402

DATA = ROOT / "training" / "dataset.json"
tok = EquinoxaiTokenizer()
id2 = tok.tokenizer.id_to_token
space_id = tok.encode(" ")[0]
digit_ids = {tok.encode(str(d))[0] for d in "0123456789"}


def iter_docs():
    data = json.loads(DATA.read_text(encoding="utf-8-sig"))
    for category, entry in data["categories"].items():
        for source in entry.get("documents", []):
            p = Path(source["path"])
            if not p.is_absolute():
                p = DATA.parent / p
            for line in p.open("r", encoding="utf-8-sig"):
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row.get("text"), str):
                        yield category, row["text"]


tokenizer_probe = {
    "space": tok.encode(" "),
    "space_1": tok.encode(" 1"),
    "space_25": tok.encode(" 25"),
    "space_2026": tok.encode(" 2026"),
    "1": tok.encode("1"),
    "25": tok.encode("25"),
}

by_cat = Counter()
examples = []
for cat, text in iter_docs():
    ids = tok.encode(text)
    for i in range(len(ids) - 1):
        if ids[i] == space_id and ids[i + 1] in digit_ids:
            by_cat[cat] += 1
            if len(examples) < 12 and i > 6:
                left = "".join((id2(t) or "") for t in ids[max(0, i - 6):i]).replace("Ġ", " ").replace("Ċ", "\n")
                right = "".join((id2(t) or "") for t in ids[i:i + 6]).replace("Ġ", " ").replace("Ċ", "\n")
                examples.append({"category": cat, "left": left, "right": right})

print(json.dumps({"tokenizer_probe": tokenizer_probe,
                  "space_digit_transitions_by_category": dict(by_cat),
                  "total": sum(by_cat.values()),
                  "examples": examples}, ensure_ascii=False, indent=2))
(ROOT / "training" / "k3_prep" / "k3_space_digit_probe.json").write_text(
    json.dumps({"tokenizer_probe": tokenizer_probe,
                "space_digit_transitions_by_category": dict(by_cat),
                "total": sum(by_cat.values()),
                "examples": examples}, ensure_ascii=False, indent=2), encoding="utf-8")
