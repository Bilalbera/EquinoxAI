"""Atilan belgeleri ve kalan ornekleri gosterir (teshis araci)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

V1_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V1_ROOT))
sys.path.insert(0, str(V1_ROOT / "training"))

from data_v3_build.build_v3 import (  # noqa: E402
    CATEGORY_FILES, DATA_DIR, clean_document, load_v2_rows,
)


def main() -> int:
    _, filler = load_v2_rows()
    print("filler:", sorted(filler))
    reasons = Counter()
    samples = {}
    for category in ("general_knowledge", "qa_chat", "instruction_following"):
        with (DATA_DIR / CATEGORY_FILES[category]).open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                doc, reason = clean_document(row, filler)
                reasons[f"{category}:{reason}"] += 1
                if reason and reason not in samples:
                    samples[reason] = row["text"][:400]
                if reason == "too_short_answer" and category == "general_knowledge":
                    samples.setdefault("gk_short_examples", [])
                    if len(samples["gk_short_examples"]) < 6:
                        samples["gk_short_examples"].append(doc["messages"] if doc else row["text"][:300])
    print(json.dumps({k: v for k, v in reasons.items() if k.endswith(("None", "too_short_answer", "empty_turn"))},
                     ensure_ascii=False, indent=1))
    print(json.dumps(samples, ensure_ascii=False, indent=1)[:3000])

    print("--- kalan ornekler ---")
    for category in ("qa_chat", "general_knowledge", "science_technology"):
        path = V1_ROOT / "training" / "data_v3" / CATEGORY_FILES[category]
        with path.open("r", encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                if i >= 3:
                    break
                print(json.dumps(json.loads(line)["text"], ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
