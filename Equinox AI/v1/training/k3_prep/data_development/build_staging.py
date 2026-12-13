"""Staging veri setini üretir: JSONL dosyaları, manifestler, karantina.

Hiçbir mevcut veri, checkpoint, tokenizer veya config değiştirilmez. Çıktılar
yalnızca ``data_development/staging`` altına yazılır.

Adımlar:
1. Kategori üreticilerini çalıştır (matematik ve Python üretim sırasında
   bağımsız doğrulanır; hatalı örnek üretilmez).
2. Yakın kopyaları ayıkla; ayıklananlar nedeniyle ``quarantine.jsonl``'a gider.
3. Grup duyarlı %95/%5 train/validation bölmesi yap (aynı grup asla iki
   split'e dağılmaz).
4. Gerçek tokenizer ile token ve supervised token ölç.
5. ``train_manifest.json`` ve ``validation_manifest.json`` yaz.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
V1 = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(V1))

from chat_format import render_messages_preserving  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

import gen_chat  # noqa: E402
import gen_instruction  # noqa: E402
import gen_math  # noqa: E402
import gen_python  # noqa: E402

STAGING = HERE / "staging"
VALIDATION_FRACTION = 0.05
SEED = 20261202
NEAR_DUP_THRESHOLD = 0.85


# ---------------------------------------------------------------- toplama

def math_docs():
    docs = []
    for item in gen_math.generate("qa", 22):
        docs.append({
            "category": "math_qa", "group": f"math:{item['family']}",
            "messages": gen_math.to_messages(item),
            "meta": {"kind": "math_qa", "family": item["family"],
                     "params": item["params"]},
        })
    for item in gen_math.generate("reasoning", 20):
        docs.append({
            "category": "math_reasoning", "group": f"mathr:{item['family']}",
            "messages": gen_math.to_messages(item),
            "meta": {"kind": "math_reasoning", "family": item["family"],
                     "params": item["params"]},
        })
    return docs


def python_docs():
    docs = []
    for item in gen_python.coding_docs():
        docs.append({
            "category": "python_coding", "group": f"py:{item['task']}",
            "messages": [("user", item["prompt"]), ("assistant", item["assistant"])],
            "meta": {"kind": "python_coding", "func": item["task"],
                     "func_name": item["code"].split("(")[0].split()[-1],
                     "cases": item["cases"],
                     # JSON tamsayı anahtarlarını metne çevirdiği için
                     # test durumlarının birebir temsili de saklanır.
                     "cases_repr": repr(item["cases"])},
        })
    for item in gen_python.debugging_docs():
        docs.append({
            "category": "python_debugging", "group": f"dbg:{item['bug']}",
            "messages": [("user", item["prompt"]), ("assistant", item["assistant"])],
            "meta": {"kind": "python_debugging",
                     "func_name": item["fixed"].split("(")[0].split()[-1],
                     "cases": item["cases"],
                     "cases_repr": repr(item["cases"])},
        })
    for item in gen_python.explanation_docs():
        docs.append({
            "category": "code_explanation", "group": f"exp:{item['task']}",
            "messages": [("user", item["prompt"]), ("assistant", item["assistant"])],
            "meta": {"kind": "code_explanation"},
        })
    return docs


def chat_docs():
    docs = []
    for index, (question, answer) in enumerate(gen_chat.SINGLES):
        docs.append({
            "category": "chat_single", "group": f"cs:{index}",
            "messages": [("user", question), ("assistant", answer)],
            "meta": {"kind": "chat_single"},
        })
    for index, turns in enumerate(gen_chat.MULTI):
        docs.append({
            "category": "chat_multi", "group": f"cm:{index}",
            "messages": turns,
            "meta": {"kind": "chat_multi", "turns": len(turns)},
        })
    for index, (question, answer) in enumerate(gen_chat.EXPLANATIONS):
        docs.append({
            "category": "turkish_explanations", "group": f"ex:{index}",
            "messages": [("user", question), ("assistant", answer)],
            "meta": {"kind": "turkish_explanations"},
        })
    return docs


def instruction_docs():
    docs = []
    for item in gen_instruction.instruction_docs(6):
        docs.append({
            "category": "instruction_following", "group": f"ins:{item['kind']}",
            "messages": [("user", item["prompt"]), ("assistant", item["assistant"])],
            "meta": {"kind": "instruction_following", "check": item["kind"],
                     "expect": item["assistant"]},
        })
    for item in gen_instruction.reasoning_docs(14):
        docs.append({
            "category": "general_reasoning", "group": f"rsn:{item['kind']}",
            "messages": [("user", item["prompt"]), ("assistant", item["assistant"])],
            "meta": {"kind": "general_reasoning", "family": item["kind"],
                     "answer": item["answer"]},
        })
    return docs


CATEGORY_ORDER = ["chat_single", "chat_multi", "instruction_following",
                  "turkish_explanations", "math_qa", "math_reasoning",
                  "python_coding", "python_debugging", "code_explanation",
                  "general_reasoning"]


# ---------------------------------------------------------------- ayıklama

def shingles(text: str, n: int = 5) -> set[int]:
    words = text.split()
    if len(words) < n:
        return {hash(text)}
    return {hash(" ".join(words[i:i + n])) for i in range(len(words) - n + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dedupe(docs):
    """Aynı kategori içinde yakın kopyaları ayıklar (ilk görülen kalır)."""
    kept, quarantined = [], []
    by_category: dict[str, list] = {}
    for doc in docs:
        category = doc["category"]
        text = doc["text"]
        signature = shingles(text)
        duplicate_of = None
        for other_text, other_sig, other_id in by_category.get(category, []):
            if jaccard(signature, other_sig) >= NEAR_DUP_THRESHOLD:
                duplicate_of = other_id
                break
        if duplicate_of is not None:
            quarantined.append({"id": doc["id"], "category": category,
                                "reason": "near_duplicate",
                                "duplicate_of": duplicate_of,
                                "text": text})
            continue
        by_category.setdefault(category, []).append((text, signature, doc["id"]))
        kept.append(doc)
    return kept, quarantined


# ---------------------------------------------------------------- bölme

def split_groups(docs):
    """Grup duyarlı bölme: bir grubun tüm belgeleri aynı split'e gider."""
    train, validation = {}, {}
    for category in CATEGORY_ORDER:
        items = [d for d in docs if d["category"] == category]
        if not items:
            continue
        groups: dict[str, list] = {}
        for doc in items:
            groups.setdefault(doc["group"], []).append(doc)
        keys = sorted(groups)
        rng = random.Random(f"{SEED}:{category}:split")
        rng.shuffle(keys)
        target = len(items) * VALIDATION_FRACTION
        val_keys = set()
        held = 0
        for key in keys[:-1]:
            if held >= target:
                break
            val_keys.add(key)
            held += len(groups[key])
        for key in keys:
            destination = validation if key in val_keys else train
            destination.setdefault(category, []).extend(groups[key])
    return train, validation


# ---------------------------------------------------------------- ölçüm

def build_records(docs, split, tokenizer, eos_id):
    records = []
    for doc in docs:
        text = doc["text"]
        ids, keep = __import__("chat_format").document_token_labels(text, tokenizer, eos_id)
        records.append({
            "id": doc["id"], "category": doc["category"], "group": doc["group"],
            "split": split, "text": text, "messages": doc["messages"],
            "meta": doc["meta"], "tokens": len(ids),
            "supervised_tokens": int(sum(1 for flag in keep if flag)),
            "ends_with_eos": bool(ids and ids[-1] == eos_id),
        })
    return records


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    STAGING.mkdir(parents=True, exist_ok=True)
    tokenizer = EquinoxaiTokenizer()
    from chat_format import eos_token_id
    eos_id = eos_token_id(tokenizer)
    if eos_id is None:
        raise SystemExit("EOS token bulunamadı")

    docs = math_docs() + python_docs() + chat_docs() + instruction_docs()
    for index, doc in enumerate(docs):
        doc["text"] = render_messages_preserving(doc["messages"])
        doc["id"] = f"{doc['category']}_{index:05d}_{hashlib.sha256(doc['text'].encode()).hexdigest()[:8]}"

    kept, quarantined = dedupe(docs)
    train, validation = split_groups(kept)

    all_train = [r for c in CATEGORY_ORDER for r in build_records(
        train.get(c, []), "train", tokenizer, eos_id)]
    all_val = [r for c in CATEGORY_ORDER for r in build_records(
        validation.get(c, []), "validation", tokenizer, eos_id)]

    write_jsonl(STAGING / "quarantine.jsonl", quarantined)
    for category in CATEGORY_ORDER:
        rows = [r for r in all_train if r["category"] == category]
        write_jsonl(STAGING / f"{category}.jsonl", rows)

    write_jsonl(STAGING / "train.jsonl", all_train)
    write_jsonl(STAGING / "validation.jsonl", all_val)

    train_groups = {r["group"] for r in all_train}
    val_groups = {r["group"] for r in all_val}
    overlap = sorted(train_groups & val_groups)

    def summary(rows):
        return {
            "documents": len(rows),
            "tokens": sum(r["tokens"] for r in rows),
            "supervised_tokens": sum(r["supervised_tokens"] for r in rows),
        }

    per_category = {}
    for category in CATEGORY_ORDER:
        train_rows = [r for r in all_train if r["category"] == category]
        val_rows = [r for r in all_val if r["category"] == category]
        per_category[category] = {"train": summary(train_rows),
                                  "validation": summary(val_rows),
                                  "files": [f"{category}.jsonl"]}

    manifest_common = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "equinoxai_k3_new_sft_staging",
        "validation_fraction_target": VALIDATION_FRACTION,
        "group_sensitive_split": True,
        "group_overlap": overlap,
        "quarantined": len(quarantined),
        "eos_token_id": eos_id,
        "chat_format": "Kullanıcı:/EquinoxAI: (chat_format.render_messages_preserving)",
    }
    train_manifest = dict(manifest_common, split="train", totals=summary(all_train),
                          categories=per_category)
    val_manifest = dict(manifest_common, split="validation", totals=summary(all_val),
                        categories=per_category)
    (STAGING / "train_manifest.json").write_text(
        json.dumps(train_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "validation_manifest.json").write_text(
        json.dumps(val_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "generated": len(docs), "kept": len(kept), "quarantined": len(quarantined),
        "train": summary(all_train), "validation": summary(all_val),
        "group_overlap": len(overlap),
        "per_category": {c: per_category[c]["train"]["documents"] + per_category[c]["validation"]["documents"]
                         for c in CATEGORY_ORDER},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
