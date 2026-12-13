"""K3 failure ek olcum: format kirliligi (Kaynak/URL basligi, senaryo formati)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import chat_format  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

DATA = ROOT / "training" / "dataset.json"
tok = EquinoxaiTokenizer()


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


stats = {
    "header_docs": 0, "header_tokens": 0, "all_tokens": 0,
    "wayback": 0, "url_docs": 0, "chat_in_format_tokens": 0,
    "chat_in_format_docs": 0, "chat_narrative_tokens": 0, "chat_narrative_docs": 0,
    "docs": 0,
}
per_cat_header = {}
for cat, text in iter_docs():
    stats["docs"] += 1
    ids = tok.encode(text)
    stats["all_tokens"] += len(ids)
    stripped = text.lstrip()
    if stripped.startswith("Kaynak:"):
        stats["header_docs"] += 1
        head = "\n".join(stripped.splitlines()[:2])
        stats["header_tokens"] += len(tok.encode(head))
        per_cat_header[cat] = per_cat_header.get(cat, 0) + 1
    if "Wayback Machine" in text:
        stats["wayback"] += 1
    if "URL:" in text or "http" in text:
        stats["url_docs"] += 1
    has_user = chat_format.USER_PREFIX in text and chat_format.ASSISTANT_PREFIX in text
    if has_user:
        stats["chat_in_format_docs"] += 1
        stats["chat_in_format_tokens"] += len(ids)
    elif cat == "qa_chat":
        stats["chat_narrative_docs"] += 1
        stats["chat_narrative_tokens"] += len(ids)

stats["header_token_share"] = round(stats["header_tokens"] / max(1, stats["all_tokens"]), 6)
stats["per_cat_header_docs"] = per_cat_header
stats["chat_narrative_token_share_of_qa"] = round(
    stats["chat_narrative_tokens"] /
    max(1, stats["chat_in_format_tokens"] + stats["chat_narrative_tokens"]), 4)
print(json.dumps(stats, ensure_ascii=False, indent=2))
(ROOT / "training" / "k3_prep" / "k3_format_probe.json").write_text(
    json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
