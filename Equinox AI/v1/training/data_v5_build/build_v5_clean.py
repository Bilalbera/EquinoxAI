"""Build the cleaned V5 dataset (``training/data_v5_clean``).

What it does
------------
1. Reads the original ``training/data_v5/*.jsonl`` files (read only) and
   classifies every row: empty, broken JSON, broken UTF-8, template answer,
   unverifiable arithmetic, verified arithmetic.
2. Keeps only verified arithmetic rows from the old data. All other old rows
   are template answers (1-5 unique answers per category) and are rejected.
3. Adds authored content (``curated_facts``, ``curated_language``) and
   programmatically computed content (``generators``).
4. Normalizes, de-duplicates (exact and normalized), and checks that the same
   question never maps to two different answers.
5. Splits 90/10 by content group per category, then removes any cross-split
   near-duplicate by moving it to train.
6. Writes per-category JSONL, train/val JSONL, the new manifest and
   ``build_stats.json``.

The original V5 files, manifest and checkpoints are never written.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "training")]

import curated_extra
import curated_facts
import curated_language
import generators
from tokenizer import EquinoxaiTokenizer

CATEGORIES = [
    "qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
    "science_technology", "instruction_following", "english_translation",
    "technical_explanations",
]

OLD_DIR = ROOT / "training" / "data_v5"
OUT_DIR = ROOT / "training" / "data_v5_clean"
MANIFEST = ROOT / "training" / "dataset_v5_clean.json"
COLLECTED = "2026-12-08"
SEED = 20261208

# Answers that the audit showed to be templates or factually wrong.
BAD_ANSWERS = (
    "Tabii, bunu yapabilirim. İşlem tamamlandı.",
    "İstanbul'dur",
    "Bu konu hakkında bilgi",
    "bilimsel ilkelerin birleşimiyle",
    "temel olarak şöyle çalışır: Bu süreç.",
    "def count_vowels(n): return n",
    "Bu süreç.",
)

ARITH = re.compile(
    r"^Kullanıcı: (-?\d+) ([-+*/]) (-?\d+) kaç eder\?\n"
    r"EquinoxAI: (-?\d+) ([-+*/]) (-?\d+) = (-?\d+)\.$"
)


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_arithmetic(text: str):
    match = ARITH.match(text)
    if not match:
        return False, "unparseable"
    a, op1, b, ra, op2, rb, result = match.groups()
    a, b, result = int(a), int(b), int(result)
    if op1 != op2 or ra != str(a) or rb != str(b):
        return False, "mismatched-operands"
    if op1 == "+":
        value = a + b
    elif op1 == "-":
        value = a - b
    elif op1 == "*":
        value = a * b
    else:
        if b == 0 or a % b:
            return False, "non-integer-division"
        value = a // b
    return (value == result), "verified"


def chat_text(question: str, answer: str) -> str:
    return f"Kullanıcı: {normalize(question)}\nEquinoxAI: {normalize(answer)}"


def source_meta(origin: str) -> dict:
    if origin == "v5-verified-arithmetic":
        return {
            "source": "EquinoxAI V5 (dogrulanmis aritmetik alt kume)",
            "license": "generated",
            "origin": origin,
            "verification": "computed",
            "collected_at": COLLECTED,
        }
    if origin == "generated":
        return {
            "source": "EquinoxAI V5 clean (programatik uretim)",
            "license": "project-authored (CC0-1.0 uyumlu)",
            "origin": origin,
            "verification": "computed",
            "collected_at": COLLECTED,
        }
    return {
        "source": "EquinoxAI V5 clean (elle yazilmis)",
        "license": "project-authored",
        "origin": origin,
        "verification": "authored",
        "collected_at": COLLECTED,
    }


def collect_old():
    """Return verified rows and per-category cleaning counters."""
    stats = {}
    kept = []
    for category in CATEGORIES:
        path = OLD_DIR / f"{category}.jsonl"
        counters = {
            "rows": 0, "empty": 0, "bad_json": 0, "bad_utf8": 0,
            "template": 0, "duplicate": 0, "verified": 0, "rejected_math": 0,
        }
        texts = []
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                counters["rows"] += 1
                if "\ufffd" in line:
                    counters["bad_utf8"] += 1
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    counters["bad_json"] += 1
                    continue
                text = normalize(row.get("text", "")) if isinstance(row, dict) else ""
                if not text:
                    counters["empty"] += 1
                    continue
                if any(marker in text for marker in BAD_ANSWERS):
                    counters["template"] += 1
                    continue
                if category == "mathematics_logic":
                    ok, reason = verify_arithmetic(text)
                    if not ok:
                        counters["rejected_math"] += 1
                        continue
                    counters["verified"] += 1
                    texts.append(text)
                elif category == "english_translation":
                    # Old rows are case-shifted copies, not translations.
                    counters["template"] += 1
                else:
                    counters["template"] += 1
        unique = list(dict.fromkeys(texts))
        counters["duplicate"] = len(texts) - len(unique)
        for text in unique:
            record = {"category": category, "text": text,
                      "topic": "math-verified-v5", "origin": "v5-verified-arithmetic"}
            kept.append(record)
        stats[category] = counters
    return kept, stats


def collect_authored():
    records = []
    for item in curated_facts.ITEMS + curated_extra.ITEMS:
        records.append({
            "category": item["category"],
            "topic": item["topic"],
            "text": chat_text(item["q"], item["a"]),
            "origin": "curated",
        })
    for tr, en in curated_language.TRANSLATION_PAIRS:
        records.append({
            "category": "english_translation", "topic": "tr-en",
            "text": chat_text(f"Şu cümleyi İngilizceye çevir: {tr}", en),
            "origin": "curated",
        })
        records.append({
            "category": "english_translation", "topic": "en-tr",
            "text": chat_text(f"Şu cümleyi Türkçeye çevir: {en}", tr),
            "origin": "curated",
        })
    for question, answer in curated_language.CHAT_PAIRS:
        records.append({"category": "qa_chat", "topic": "chat",
                        "text": chat_text(question, answer), "origin": "curated"})
    for topic, question, code, call, expected in curated_language.PYTHON_ITEMS:
        records.append({
            "category": "coding_programming", "topic": topic,
            "text": chat_text(question, code), "origin": "curated",
            "language": "python", "check_call": call, "check_expected": expected,
        })
    for topic, language, question, code in curated_language.CODE_ITEMS:
        records.append({
            "category": "coding_programming", "topic": topic,
            "text": chat_text(question, code), "origin": "curated",
            "language": language.lower().split("/")[0],
        })
    return records


def collect_generated():
    records = []
    for item in generators.math_items(SEED):
        records.append({
            "category": "mathematics_logic", "topic": item["topic"],
            "text": chat_text(item["q"], item["a"]), "origin": "generated",
        })
    for item in generators.instruction_items():
        records.append({
            "category": "instruction_following", "topic": item["topic"],
            "text": chat_text(item["q"], item["a"]), "origin": "generated",
        })
    for item in generators.coding_variants():
        records.append({
            "category": "coding_programming", "topic": item["topic"],
            "text": chat_text(item["q"], item["a"]), "origin": "generated",
            "language": item["language"], "check_call": item.get("call"),
            "check_expected": item.get("expected"),
        })
    return records


def answer_of(text: str) -> str:
    marker = "\nEquinoxAI: "
    return text.split(marker, 1)[1] if marker in text else text


def question_of(text: str) -> str:
    return text.split("\n", 1)[0]


def shingles(text: str, size: int = 5) -> set:
    words = re.findall(r"\w+", text.casefold())
    if len(words) < size:
        return {tuple(words)}
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def split_records(records):
    """90/10 content-disjoint split per category, then fix near-duplicates."""
    rng = random.Random(SEED)
    by_category = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)

    for category, rows in by_category.items():
        rng.shuffle(rows)
        target = int(len(rows) * 0.10)
        validation = set()
        count = 0
        for index, record in enumerate(rows):
            if count >= target or index == len(rows) - 1:
                break
            validation.add(record["key"])
            count += 1
        for record in rows:
            record["split"] = "validation" if record["key"] in validation else "train"

    # Near-duplicate guard: a validation row that is close to a train row moves
    # to train. Runs twice; the move only makes the split stricter. An inverted
    # 5-gram index keeps this linear instead of quadratic.
    for _ in range(2):
        moved = 0
        for category, rows in by_category.items():
            train = [(r, shingles(r["text"])) for r in rows if r["split"] == "train"]
            index = defaultdict(list)
            for position, (_record, grams) in enumerate(train):
                for gram in grams:
                    index[gram].append(position)
            for record in rows:
                if record["split"] != "validation":
                    continue
                grams = shingles(record["text"])
                candidates = set()
                for gram in grams:
                    candidates.update(index.get(gram, ()))
                if any(jaccard(grams, train[position][1]) >= 0.85
                       for position in candidates):
                    record["split"] = "train"
                    moved += 1
        if not moved:
            break
    return by_category


def main() -> int:
    tokenizer = EquinoxaiTokenizer()
    old_records, old_stats = collect_old()
    authored = collect_authored()
    generated = collect_generated()

    raw = old_records + authored + generated
    seen_text = set()
    seen_question = {}
    records = []
    duplicates = 0
    conflicts = 0
    conflict_examples = []

    for item in raw:
        text = normalize(item["text"])
        key = digest(text)
        if key in seen_text:
            duplicates += 1
            continue
        seen_text.add(key)
        question = question_of(text).casefold()
        answer = answer_of(text)
        if question in seen_question and seen_question[question] != answer:
            conflicts += 1
            if len(conflict_examples) < 5:
                conflict_examples.append(question)
            continue
        seen_question[question] = answer
        record = {
            "id": "v5c_" + key[:16],
            "text": text,
            "category": item["category"],
            "split_group": f"{item['category']}:{item['topic']}:{key[:12]}",
            "split": "train",
            "key": key,
            "tokens": len(tokenizer.encode(text)),
        }
        record.update(source_meta(item["origin"]))
        for extra in ("language", "check_call", "check_expected"):
            if extra in item and item[extra] is not None:
                record[extra] = item[extra]
        records.append(record)

    by_category = split_records(records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 2,
        "dataset_version": "5.0-clean",
        "description": "EquinoxAI V5 temizlenmis veri seti (orijinal V5 korunur)",
        "total_target_documents": len(records),
        "seed": SEED,
        "collected_at": COLLECTED,
        "categories": {},
    }

    stats = {"old": old_stats, "new": {}, "totals": {}}
    order = ["id", "text", "category", "split", "split_group", "tokens",
             "source", "license", "origin", "verification", "collected_at",
             "language", "check_call", "check_expected"]

    def write_jsonl(path, rows):
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in rows:
                row = {key: record[key] for key in order if key in record}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_train, all_val = [], []
    for category in CATEGORIES:
        rows = sorted(by_category.get(category, []), key=lambda r: r["id"])
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "validation"]
        if not train or not val:
            raise SystemExit(f"{category}: empty split (train={len(train)}, val={len(val)})")
        write_jsonl(OUT_DIR / f"{category}.jsonl", rows)
        all_train.extend(train)
        all_val.extend(val)
        answers = Counter(answer_of(r["text"]) for r in rows)
        stats["new"][category] = {
            "rows": len(rows),
            "unique_texts": len({r["key"] for r in rows}),
            "unique_answers": len(answers),
            "top_answer_count": answers.most_common(1)[0][1],
            "top_answer_share": round(answers.most_common(1)[0][1] / len(rows), 4),
            "train": len(train),
            "validation": len(val),
            "tokens": sum(r["tokens"] for r in rows),
            "origins": dict(Counter(r["origin"] for r in rows)),
        }
        manifest["categories"][category] = {
            "documents": [{
                "path": f"data_v5_clean/{category}.jsonl",
                "title": f"V5 clean {category}",
                "document_count": len(rows),
                "source": "EquinoxAI V5 clean",
                "license": "project-authored",
                "source_type": "generated+authored+verified",
            }],
            "files": [],
        }

    random.Random(SEED).shuffle(all_train)
    random.Random(SEED + 1).shuffle(all_val)
    write_jsonl(OUT_DIR / "train.jsonl", all_train)
    write_jsonl(OUT_DIR / "val.jsonl", all_val)

    manifest["total_actual_documents"] = len(records)
    manifest["total_train_documents"] = len(all_train)
    manifest["total_validation_documents"] = len(all_val)
    manifest["total_tokens"] = sum(r["tokens"] for r in records)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")

    stats["totals"] = {
        "records": len(records),
        "unique_texts": len({r["key"] for r in records}),
        "duplicates_removed": duplicates,
        "question_answer_conflicts_skipped": conflicts,
        "conflict_examples": conflict_examples,
        "train": len(all_train),
        "validation": len(all_val),
        "tokens": sum(r["tokens"] for r in records),
        "origins": dict(Counter(r["origin"] for r in records)),
    }
    (OUT_DIR / "build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(stats["totals"], ensure_ascii=False, indent=2))
    for category in CATEGORIES:
        item = stats["new"][category]
        print(f"{category:<24} rows={item['rows']:>5} uniq={item['unique_texts']:>5} "
              f"ans={item['unique_answers']:>5} train={item['train']:>5} val={item['validation']:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
