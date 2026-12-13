"""V2 veri setini salt-okunur analiz eder; V3 kararlari icin gercek olcum uretir.

Hicbir girdi dosyasi degistirilmez. Cikti:
  training/data_v3/reports/v2_analysis.json
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

V1_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = V1_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))
sys.path.insert(0, str(V1_ROOT))

from chat_format import ChatFormatError, parse_chat_turns  # noqa: E402

DATA_DIR = TRAINING_ROOT / "data_v2"
REPORT_DIR = TRAINING_ROOT / "data_v3" / "reports"

CATEGORY_FILES = {
    "qa_chat": "chat.jsonl",
    "general_knowledge": "general_knowledge.jsonl",
    "mathematics_logic": "math_logic.jsonl",
    "coding_programming": "programming.jsonl",
    "science_technology": "science_technology.jsonl",
    "instruction_following": "instruction_following.jsonl",
    "english_translation": "english_translation.jsonl",
    "technical_explanations": "technical_explanations.jsonl",
}

_WORD = re.compile(r"[\wçğıöşüâîû]+", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Birebir karsilastirma anahtari: NFC + casefold + bosluk sadelestirme."""
    value = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"\s+", " ", value).strip()


def skeleton_answer(text: str) -> str:
    """Yakin-tekrar anahtari: sayilar ve noktalama notrlenir."""
    value = normalize_answer(text)
    value = re.sub(r"\d+(?:[.,]\d+)?", "#", value)
    value = re.sub(r"[^\w\s#]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def opening(text: str, words: int = 3) -> str:
    tokens = _WORD.findall(normalize_answer(text))
    return " ".join(tokens[:words])


def percentiles(values, points=(10, 25, 50, 75, 90, 99)):
    if not values:
        return {}
    ordered = sorted(values)
    out = {}
    for p in points:
        index = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
        out[f"p{p}"] = ordered[index]
    return out


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "equinox_v2_analysis_v1",
        "source_dir": str(DATA_DIR.relative_to(V1_ROOT)).replace("\\", "/"),
        "categories": {},
        "totals": {},
        "duplicate_analysis": {},
        "length_analysis": {},
        "template_analysis": {},
        "split_analysis": {},
    }

    per_category_rows = {}
    all_answers = []            # (category, doc_id, joined answer, turn count)
    turn_texts: list[str] = []  # her assistant turu ayri bir cevaptir
    parse_errors = []

    for category, filename in CATEGORY_FILES.items():
        path = DATA_DIR / filename
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        per_category_rows[category] = rows
        infos = []
        for row in rows:
            try:
                turns = parse_chat_turns(row["text"])
            except ChatFormatError as exc:
                parse_errors.append({"id": row.get("id"), "error": str(exc)})
                continue
            assistant = [t.body for t in turns if t.role == "assistant"]
            turn_texts.extend(assistant)
            joined = "\n".join(assistant)
            infos.append({
                "id": row.get("id"),
                "doc_turns": len(turns),
                "assistant_turns": len(assistant),
                "answer": joined,
                "chars": len(joined),
                "split": row.get("split"),
            })
            all_answers.append((category, row.get("id"), joined, len(turns)))

        exact = Counter(i["answer"] for i in infos)
        normalized = Counter(normalize_answer(i["answer"]) for i in infos)
        skeletons = Counter(skeleton_answer(i["answer"]) for i in infos)
        turn_hist = Counter(i["doc_turns"] for i in infos)
        split_counts = Counter(i["split"] for i in infos)
        report["categories"][category] = {
            "file": filename,
            "documents": len(rows),
            "parsed_documents": len(infos),
            "assistant_answers": sum(i["assistant_turns"] for i in infos),
            "documents_exact_unique_answers": len(exact),
            "documents_normalized_unique_answers": len(normalized),
            "documents_near_unique_skeletons": len(skeletons),
            "exact_duplicate_documents": len(infos) - len(exact),
            "near_duplicate_documents": len(infos) - len(skeletons),
            "multi_turn_documents": sum(1 for i in infos if i["doc_turns"] >= 4),
            "turn_histogram": {str(k): v for k, v in sorted(turn_hist.items())},
            "split": dict(split_counts),
            "mean_chars": round(statistics.fmean(i["chars"] for i in infos), 2) if infos else 0,
            "median_chars": statistics.median(i["chars"] for i in infos) if infos else 0,
        }

    total_docs = sum(len(r) for r in per_category_rows.values())
    all_text = turn_texts          # tek birim = tek assistant cevabi
    exact_all = Counter(all_text)
    norm_all = Counter(normalize_answer(a) for a in all_text)
    skel_all = Counter(skeleton_answer(a) for a in all_text)

    report["totals"] = {
        "documents": total_docs,
        "parsed_documents": len(all_answers),
        "parse_errors": len(parse_errors),
        "assistant_answers": len(all_text),
        "exact_unique_answers": len(exact_all),
        "normalized_unique_answers": len(norm_all),
        "near_unique_skeletons": len(skel_all),
        "exact_duplicate_rate": round(1 - len(exact_all) / max(1, len(all_text)), 6),
        "normalized_duplicate_rate": round(1 - len(norm_all) / max(1, len(all_text)), 6),
        "near_duplicate_rate": round(1 - len(skel_all) / max(1, len(all_text)), 6),
        "documents_joined_unique": len({a for _, _, a, _ in all_answers}),
    }

    # --- Tekrar analizi: hangi cevaplar kac kez, hangi kategorilerde ---
    categories_by_answer = defaultdict(Counter)
    for category, rows in per_category_rows.items():
        for row in rows:
            try:
                turns = parse_chat_turns(row["text"])
            except ChatFormatError:
                continue
            for turn in turns:
                if turn.role == "assistant":
                    categories_by_answer[normalize_answer(turn.body)][category] += 1

    top_answers = []
    for answer, count in norm_all.most_common(40):
        cats = categories_by_answer[answer]
        top_answers.append({
            "answer_preview": answer[:160],
            "chars": len(answer),
            "count": count,
            "categories": dict(cats),
        })
    report["duplicate_analysis"]["top_repeated_answers"] = top_answers

    fence_only = sum(1 for a in all_text if normalize_answer(a) in {"```python", "```", "```js", "```javascript"})
    fence_starts = sum(1 for a in all_text if a.strip().startswith("```"))
    report["duplicate_analysis"]["bare_code_fence_answers"] = fence_only
    report["duplicate_analysis"]["answers_starting_with_fence"] = fence_starts
    report["duplicate_analysis"]["answers_starting_with_fence_ratio"] = round(
        fence_starts / max(1, len(all_text)), 6)

    # Tek bir normalize cevaba kac farkli belge bagli?
    questions_per_answer = defaultdict(set)
    for category, doc_id, answer, _turns in all_answers:
        questions_per_answer[normalize_answer(answer)].add(doc_id)
    distribution = Counter(len(v) for v in questions_per_answer.values())
    report["duplicate_analysis"]["questions_per_normalized_answer"] = {
        str(k): v for k, v in sorted(distribution.items())[:20]
    }

    # --- Uzunluk ---
    chars = [len(a) for a in all_text]
    word_counts = [len(_WORD.findall(a)) for a in all_text]
    report["length_analysis"] = {
        "chars_mean": round(statistics.fmean(chars), 2),
        "chars_median": statistics.median(chars),
        "chars_percentiles": percentiles(chars),
        "words_mean": round(statistics.fmean(word_counts), 2),
        "words_median": statistics.median(word_counts),
        "words_percentiles": percentiles(word_counts),
        "single_word_ratio": round(sum(1 for w in word_counts if w <= 1) / max(1, len(word_counts)), 6),
        "under_20_chars_ratio": round(sum(1 for c in chars if c < 20) / max(1, len(chars)), 6),
        "under_40_chars_ratio": round(sum(1 for c in chars if c < 40) / max(1, len(chars)), 6),
    }

    # --- Sablon analizi: hangi cumleler binlerce farkli cevaba eklenmis? ---
    sentence_docs = Counter()
    for answer in set(norm_all):
        for sentence in set(sentences(answer)):
            sentence_docs[sentence] += 1
    report["template_analysis"]["boilerplate_sentences"] = [
        {"sentence": s, "distinct_answers": c}
        for s, c in sentence_docs.most_common(30)
        if c >= 50
    ]

    opening_counter = Counter(opening(a) for a in all_text)
    report["template_analysis"]["top_answer_openings"] = [
        {"opening": o, "count": c, "ratio": round(c / max(1, len(all_text)), 6)}
        for o, c in opening_counter.most_common(20)
    ]

    question_openings = Counter()
    question_forms = Counter()
    for category, rows in per_category_rows.items():
        for row in rows:
            try:
                turns = parse_chat_turns(row["text"])
            except ChatFormatError:
                continue
            for turn in turns:
                if turn.role == "user":
                    question_openings[opening(turn.body)] += 1
                    tail = _WORD.findall(normalize_answer(turn.body))[-3:]
                    question_forms[" ".join(tail)] += 1
    report["template_analysis"]["top_question_openings"] = [
        {"opening": o, "count": c} for o, c in question_openings.most_common(20)
    ]
    report["template_analysis"]["top_question_endings"] = [
        {"ending": e, "count": c} for e, c in question_forms.most_common(20)
    ]

    # --- Split ---
    split_docs = Counter()
    split_groups = defaultdict(set)
    for category, rows in per_category_rows.items():
        for row in rows:
            split_docs[row.get("split")] += 1
            split_groups[row.get("split")].add(row.get("split_group"))
    validation_groups = split_groups.get("validation", set())
    train_groups = split_groups.get("train", set())
    report["split_analysis"] = {
        "documents": dict(split_docs),
        "groups": {k: len(v) for k, v in split_groups.items()},
        "group_overlap": len(validation_groups & train_groups),
        "validation_ratio": round(split_docs.get("validation", 0) / max(1, sum(split_docs.values())), 6),
    }
    report["parse_error_samples"] = parse_errors[:5]

    out = REPORT_DIR / "v2_analysis.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "totals": report["totals"],
        "length": report["length_analysis"],
        "split": report["split_analysis"],
        "bare_fence": report["duplicate_analysis"]["bare_code_fence_answers"],
        "fence_starts": report["duplicate_analysis"]["answers_starting_with_fence"],
        "top_answers": [t["count"] for t in top_answers[:6]],
        "top_answer_previews": [t["answer_preview"][:60] for t in top_answers[:6]],
        "boilerplate": report["template_analysis"]["boilerplate_sentences"][:8],
        "report": str(out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
