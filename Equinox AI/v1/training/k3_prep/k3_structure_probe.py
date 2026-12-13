"""Masking + turn-boundary + EOS structure probe (read-only)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import chat_format
from tokenizer import EquinoxaiTokenizer

tok = EquinoxaiTokenizer()
eos = chat_format.eos_token_id(tok)
print("EOS id:", eos, "token:", tok.tokenizer.id_to_token(eos) if eos is not None else None)

# 1) Mask probe on a real multi-turn qa doc
path = ROOT / "training" / "data" / "qa_chat" / "qa_chat_02.jsonl"
row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
text = row["text"]
ids, keep = chat_format.chat_token_labels(text, tok, eos)
turns = chat_format.parse_chat_turns(text)
print("turns:", [(t.role, len(t.body)) for t in turns])
print("ids:", len(ids), "keep true:", sum(keep), "keep false:", len(keep)-sum(keep))
# decode supervised span
sup = [i for i,k in zip(ids,keep) if k]
print("first supervised token text:", repr(tok.tokenizer.id_to_token(sup[0])) if sup else None)
print("last supervised token id==eos:", ids[-1]==eos)

# 2) Turn-boundary EOS structure: does each assistant turn end with EOS in corpus?
import glob
docs = []
for f in glob.glob(str(ROOT / "training" / "data" / "qa_chat" / "*.jsonl")):
    for line in Path(f).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        t = r.get("text") if isinstance(r, dict) else r
        if isinstance(t, str) and chat_format.is_chat_text(t):
            docs.append(t)
print("chat docs:", len(docs))
asst_total = 0
asst_followed_by_user = 0
asst_at_doc_end = 0
for t in docs:
    try:
        trs = chat_format.parse_chat_turns(t)
    except Exception:
        continue
    for idx, tr in enumerate(trs):
        if tr.role != "assistant":
            continue
        asst_total += 1
        if idx + 1 < len(trs):
            asst_followed_by_user += 1
        else:
            asst_at_doc_end += 1
print(f"assistant turns: {asst_total}; followed by another turn (no EOS): {asst_followed_by_user}; "
      f"at doc end (EOS): {asst_at_doc_end}")

# 3) How many EOS tokens total vs supervised tokens across all qa chat docs
tot_ids = tot_eos = 0
for t in docs:
    i, k = chat_format.chat_token_labels(t, tok, eos)
    tot_ids += len(i)
    tot_eos += sum(1 for x in i if x == eos)
print(f"qa chat supervised-ish ids: {tot_ids}, EOS occurrences: {tot_eos} "
      f"({100.0*tot_eos/max(1,tot_ids):.4f}%)")
