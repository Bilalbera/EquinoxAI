"""K3 failure: sohbet prefixi sikligi ve lokal n-gram istatistigi."""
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
space_id = tok.encode(" ")[0]
prefix_ids = tok.encode(chat_format.ASSISTANT_PREFIX)
user_ids = tok.encode(chat_format.USER_PREFIX)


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


after_space = Counter()
after_prefix = Counter()
after_user = Counter()
assistant_prefix_count = 0
user_prefix_count = 0
space_count = 0
all_tokens = 0
for cat, text in iter_docs():
    assistant_prefix_count += text.count(chat_format.ASSISTANT_PREFIX)
    user_prefix_count += text.count(chat_format.USER_PREFIX)
    ids = tok.encode(text)
    all_tokens += len(ids)
    for i, tid in enumerate(ids[:-1]):
        nxt = ids[i + 1]
        if tid == space_id:
            after_space[nxt] += 1
            space_count += 1
        # prefix eslesmesi
        if ids[i:i + len(prefix_ids)] == prefix_ids:
            after_prefix[ids[i + len(prefix_ids)]] += 1
        if ids[i:i + len(user_ids)] == user_ids:
            after_user[ids[i + len(user_ids)]] += 1


def top(counter, n=15):
    return [(id2(i), c, round(c / max(1, sum(counter.values())), 4))
            for i, c in counter.most_common(n)]


payload = {
    "total_tokens": all_tokens,
    "assistant_prefix_string_count": assistant_prefix_count,
    "user_prefix_string_count": user_prefix_count,
    "assistant_prefix_rate_per_1k_tokens": round(1000 * assistant_prefix_count / all_tokens, 3),
    "space_token": {"id": space_id, "piece": id2(space_id), "count": space_count},
    "after_space_top": top(after_space),
    "after_assistant_prefix_top": top(after_prefix),
    "after_assistant_prefix_samples": sum(after_prefix.values()),
    "after_user_prefix_top": top(after_user),
    "after_user_prefix_samples": sum(after_user.values()),
    "prefix_ids": {"assistant": prefix_ids, "user": user_ids},
}
print(json.dumps(payload, ensure_ascii=False, indent=2))
(ROOT / "training" / "k3_prep" / "k3_ngram_probe.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
