"""Held-out değerlendirme manifesti üretir ve sızıntı denetimi yapar.

Girdi: ``eval_holdout_raw.json`` (bu oturumda yazılmış, eğitimde kullanılmamış
özgün belgeler). Çıktı: ``eval_holdout.json`` — ``training/evaluate.py``'nin
beklediği ``{"categories": {name: {"documents": [...], ...}}}`` biçimi.

Sızıntı denetimi: held-out belgelerin 8-kelime dizileri, eğitim korpusunun
**tamamında** (``training/dataset.json`` üzerinden okunan tüm kaynaklar)
aranır. Ayrıca tam eşleşme ve en uzun ortak kelime dizisi raporlanır.

Eğitim başlatmaz; yalnızca JSON okur/yazar.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from dataset import CategoryDataset  # noqa: E402

RAW = ROOT / "training" / "k3_prep" / "eval_holdout_raw.json"
OUT = ROOT / "training" / "k3_prep" / "eval_holdout.json"
MANIFEST = ROOT / "training" / "dataset.json"
N = 8
MAX_CONTAINMENT = 0.10

TARGETS = {
    "turkish_general_knowledge": 95,
    "coding_programming": 85,
    "mathematics_logic": 80,
    "science_technology": 90,
    "qa_chat": 95,
    "technical_explanations": 85,
    "english_other_languages": 15,
}


def words(text: str) -> list[str]:
    return re.findall(r"[0-9a-zA-ZçğıöşüÇĞİÖŞÜ]+", text.casefold())


def ngrams(tokens: list[str], n: int = N) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def load_training_texts() -> list[str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    texts: list[str] = []
    for entry in manifest["categories"].values():
        for doc in entry.get("documents", []):
            if isinstance(doc, str):
                if doc.strip():
                    texts.append(doc)
                continue
            if not isinstance(doc, dict):
                continue
            # Manifest iki biçim kullanıyor: satır içi "text" veya "path"
            # (kaynak .jsonl dosyası). İkisi de okunur.
            text = doc.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
            path = doc.get("path")
            if isinstance(path, str):
                resolved = Path(path)
                if not resolved.is_absolute():
                    resolved = MANIFEST.parent / resolved
                texts.extend(CategoryDataset._read_file(resolved))
        for item in entry.get("files", []):
            path = Path(item)
            if not path.is_absolute():
                path = MANIFEST.parent / path
            texts.extend(CategoryDataset._read_file(path))
    return texts


def longest_common_run(a: list[str], b: list[str]) -> int:
    """İki dizideki en uzun ortak ardışık kelime dizisi uzunluğu (O(n·m))."""
    if not a or not b:
        return 0
    best = 0
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0] * (len(b) + 1)
        for j, other in enumerate(b, start=1):
            if token == other:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def main() -> int:
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    training_texts = load_training_texts()
    training_norm = " ".join(" ".join(words(t)) for t in training_texts)
    training_ngrams = ngrams(training_norm.split())
    print(f"eğitim kaynağı: {len(training_texts)} belge | "
          f"{len(training_ngrams)} adet {N}-gram")

    categories = {}
    worst = 0.0
    failures = []
    for entry in raw:
        name = entry["category"]
        docs = []
        for index, text in enumerate(entry["documents"]):
            tokens = words(text)
            grams = ngrams(tokens)
            hit = len(grams & training_ngrams)
            share = hit / max(1, len(grams))
            longest = longest_common_run(tokens, training_norm.split())
            duplicate = " ".join(tokens) in training_norm
            worst = max(worst, share)
            print(f"{name}#{index}: kelime={len(tokens)} {N}-gram sızıntı="
                  f"{share:.2%} ({hit}/{len(grams)}) en uzun ortak dizi={longest} "
                  f"tam eşleşme={duplicate}")
            if share > MAX_CONTAINMENT or longest >= N or duplicate:
                failures.append((name, index, share, longest, duplicate))
            docs.append({"text": text})
        categories[name] = {
            "documents": docs,
            "target_score_percent": TARGETS[name],
            "source": "k3_prep/eval_holdout_raw.json (bu oturumda yazıldı)",
        }

    missing = set(TARGETS) - set(categories)
    extra = set(categories) - set(TARGETS)
    if missing or extra:
        raise SystemExit(f"kategori uyuşmazlığı: eksik={sorted(missing)} fazla={sorted(extra)}")

    OUT.write_text(json.dumps({"categories": categories}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nyazıldı: {OUT.relative_to(ROOT)} | en kötü {N}-gram sızıntısı={worst:.2%}")
    if failures:
        print("SIZINTI DENETİMİ BAŞARISIZ:")
        for item in failures:
            print("  ", item)
        return 1
    print(f"SIZINTI DENETİMİ TEMİZ (eşik: {N}-gram payı ≤ {MAX_CONTAINMENT:.0%}, "
          f"ortak dizi < {N} kelime, tam eşleşme yok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
