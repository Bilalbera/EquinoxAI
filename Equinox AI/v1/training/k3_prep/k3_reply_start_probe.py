"""K3 failure: 'EquinoxAI:' sonrası gerçek devam tokenları (prompt uyumu)."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import chat_format  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

DATA = ROOT / "training" / "dataset.json"
tok = EquinoxaiTokenizer()
id2 = tok.tokenizer.id_to_token
colon_run = tok.encode("EquinoxAI:")  # [24509,3313,14673,40,25]
with_space_run = tok.encode(chat_format.ASSISTANT_PREFIX)  # ... + 220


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


after_colon = Counter()
after_space_prefix = Counter()
prompt_seq_with_space = 0
prompt_seq_no_space = 0
for cat, text in iter_docs():
    ids = tok.encode(text)
    for i in range(len(ids)):
        if ids[i:i + len(colon_run)] == colon_run:
            j = i + len(colon_run)
            if j < len(ids):
                after_colon[ids[j]] += 1
                prompt_seq_no_space += 1
                if ids[j] == 220 and j + 1 < len(ids):
                    after_space_prefix[ids[j + 1]] += 1
                    prompt_seq_with_space += 1

payload = {
    "colon_ids": colon_run,
    "prompt_ids_with_trailing_space": with_space_run,
    "replies_after_colon": prompt_seq_no_space,
    "replies_where_next_token_is_220": prompt_seq_with_space,
    "after_colon_top": [(id2(i), c) for i, c in after_colon.most_common(15)],
    "after_bare_space_top": [(id2(i), c) for i, c in after_space_prefix.most_common(10)],
}
print(json.dumps(payload, ensure_ascii=False, indent=2))
(ROOT / "training" / "k3_prep" / "k3_reply_start_probe.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
