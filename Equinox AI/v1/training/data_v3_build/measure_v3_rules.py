"""V3 kurallarini gercek veriden kalibre eder (salt okunur).

Olcumler:
  * assistant TURU bazinda birebir / normalize / iskelet tekrar oranlari
  * cevap ilk satiri (```python gibi) frekansi
  * cumle -> kac farkli baslik (konu) ve kac farkli cevap icinde geciyor
    (jenerik dolgu cumlelerini konuya ozgu gercek cumlelerden ayirmak icin)
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

V1_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = V1_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))
sys.path.insert(0, str(V1_ROOT))

from chat_format import ChatFormatError, parse_chat_turns  # noqa: E402
from data_v3_build.analyse_v2 import (  # noqa: E402
    CATEGORY_FILES, DATA_DIR, normalize_answer, skeleton_answer, sentences,
)

GREETING_USER = re.compile(
    r"^Merhaba, ben [\wçğıöşü]+\. Sana birkaç soru sormak istiyorum\.$", re.UNICODE)
GREETING_ASSISTANT = re.compile(
    r"^Merhaba [\wçğıöşü]+! Tabii, sormak istediğin her şeyi sorabilirsin\. "
    r"Nasıl yardımcı olabilirim\?$", re.UNICODE)


def strip_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def main() -> int:
    turns_all = []          # (category, title, answer)
    first_lines = Counter()
    sentence_titles = defaultdict(set)
    sentence_answers = defaultdict(set)
    greeting_docs = 0
    docs = 0

    for category, filename in CATEGORY_FILES.items():
        with (DATA_DIR / filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                docs += 1
                try:
                    turns = parse_chat_turns(row["text"])
                except ChatFormatError:
                    continue
                if (len(turns) >= 2 and GREETING_USER.match(turns[0].body)
                        and GREETING_ASSISTANT.match(turns[1].body)):
                    greeting_docs += 1
                for turn in turns:
                    if turn.role != "assistant":
                        continue
                    turns_all.append((category, row.get("title"), turn.body))
                    first_lines[turn.body.strip().split("\n")[0][:40]] += 1
                    for sentence in set(sentences(normalize_answer(turn.body))):
                        sentence_titles[sentence].add(row.get("title"))
                        sentence_answers[sentence].add(normalize_answer(turn.body))

    exact = Counter(a for _, _, a in turns_all)
    norm = Counter(normalize_answer(a) for _, _, a in turns_all)
    skel = Counter(skeleton_answer(a) for _, _, a in turns_all)

    print(json.dumps({
        "documents": docs,
        "assistant_turns": len(turns_all),
        "exact_unique": len(exact),
        "normalized_unique": len(norm),
        "skeleton_unique": len(skel),
        "exact_dup_rate": round(1 - len(exact) / len(turns_all), 4),
        "normalized_dup_rate": round(1 - len(norm) / len(turns_all), 4),
        "skeleton_dup_rate": round(1 - len(skel) / len(turns_all), 4),
        "greeting_template_docs": greeting_docs,
        "top_first_lines": first_lines.most_common(6),
        "top_normalized_turns": [
            {"answer": k[:100], "count": v} for k, v in norm.most_common(6)],
    }, ensure_ascii=False, indent=2))

    multi_topic = []
    for sentence, titles in sentence_titles.items():
        answers = sentence_answers[sentence]
        if len(answers) < 200:
            continue
        multi_topic.append({
            "sentence": sentence[:110],
            "distinct_titles": len(titles),
            "distinct_answers": len(answers),
            "has_digit": bool(re.search(r"\d", sentence)),
            "chars": len(sentence),
        })
    multi_topic.sort(key=lambda r: -r["distinct_titles"])
    print("--- sentences in >=200 distinct answers, by topic spread ---")
    print(json.dumps(multi_topic[:25], ensure_ascii=False, indent=2))
    print("count_with_titles_ge_10:", sum(1 for r in multi_topic if r["distinct_titles"] >= 10))
    print("count_with_titles_ge_20:", sum(1 for r in multi_topic if r["distinct_titles"] >= 20))
    print("count_with_titles_ge_50:", sum(1 for r in multi_topic if r["distinct_titles"] >= 50))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
