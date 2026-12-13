"""Kodlama kategorisinde birebir yinelenen paragrafları güvenli biçimde kaldırır.

Politika:
  * Aynı kaynak URL'ye ait belgeler gruplanır.
  * ``coding_python_advanced.jsonl`` içindeki yeni parçalar kanonik kopyadır.
  * Eski tam sayfa belgelerden yalnızca kanonik sette **birebir** (yalnızca
    boşluk normalizasyonu ile) bulunan paragraflar çıkarılır.
  * Başlıklar (``#``), kaynak/lisans metadata satırları ve 40 karakterden kısa
    bloklar hiçbir zaman silinmez.
  * Yaklaşık benzerlik kullanılmaz; eşleşme birebir metin eşitliğidir.
  * Her satıra mevcut train/validation atamasını donduran ``split`` alanı
    eklenir; böylece tekilleştirme bölmeyi değiştiremez.

Varsayılan çalışma kuru provadır. Yazmak için ``--apply`` gerekir.

Kullanım:
    python training/dedupe_coding.py [--apply]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from tokenizer import EquinoxaiTokenizer  # noqa: E402

DATA = ROOT / "training" / "data" / "coding_programming"
BACKUP = ROOT / "training" / "k2_prep" / "backup_before_dedupe"
CANONICAL_FILE = "coding_python_advanced.jsonl"
VALIDATION_URLS = {
    "https://docs.python.org/3/tutorial/introduction.html",
    "https://docs.python.org/3/tutorial/venv.html",
}
MIN_PARAGRAPH_CHARS = 40


def normalize(block: str) -> str:
    return re.sub(r"\s+", " ", block).strip()


def split_blocks(text: str) -> tuple[str, list[str]]:
    """Metni (metadata başlığı, paragraflar) olarak ayırır."""
    blocks = [block for block in re.split(r"\n\s*\n", text)]
    header = ""
    if blocks and blocks[0].lstrip().startswith("Kaynak:"):
        header = blocks[0]
        blocks = blocks[1:]
    return header, [block for block in blocks if block.strip()]


def is_protected(block: str) -> bool:
    body = normalize(block)
    return (not body or body.startswith("#") or body.startswith("> Kaynak:")
            or body.startswith("Kaynak:") or len(body) < MIN_PARAGRAPH_CHARS)


def is_duplicate(block: str, seen: set[str]) -> bool:
    return not is_protected(block) and normalize(block) in seen


def url_of(text: str) -> str:
    match = re.search(r"URL:\s*(\S+)", text)
    return match.group(1) if match else ""


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def plan_and_apply(apply: bool) -> dict:
    files = sorted(DATA.glob("*.jsonl"))
    rows_by_file = {path.name: load(path) for path in files}
    by_url: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for name, rows in rows_by_file.items():
        for row in rows:
            by_url[url_of(row["text"])].append((name, row))

    tokenizer = EquinoxaiTokenizer()
    stats = {
        "groups": 0,
        "documents_before": 0,
        "documents_after": 0,
        "documents_affected": 0,
        "paragraphs_removed": 0,
        "tokens_before": 0,
        "tokens_after": 0,
        "tokens_removed": 0,
        "documents": [],
        "residual_short_duplicates": 0,
    }

    for rows in rows_by_file.values():
        for row in rows:
            stats["tokens_before"] += token_count(tokenizer, row["text"])
    stats["documents_before"] = sum(len(rows) for rows in rows_by_file.values())

    for url, items in by_url.items():
        if len(items) < 2:
            continue
        stats["groups"] += 1
        canonical = [row for name, row in items if name == CANONICAL_FILE]
        seen = set()
        for row in canonical:
            _, blocks = split_blocks(row["text"])
            for block in blocks:
                if not is_protected(block):
                    seen.add(normalize(block))
        if not seen:
            continue
        for name, row in items:
            if name == CANONICAL_FILE:
                continue
            header, blocks = split_blocks(row["text"])
            kept, removed = [], []
            for block in blocks:
                if is_duplicate(block, seen):
                    removed.append(normalize(block))
                else:
                    kept.append(block)
            if not removed:
                continue
            stats["documents_affected"] += 1
            stats["paragraphs_removed"] += len(removed)
            removed_tokens = sum(token_count(tokenizer, block) for block in removed)
            stats["tokens_removed"] += removed_tokens
            stats["documents"].append({
                "file": name,
                "title": row.get("title"),
                "url": url,
                "removed_paragraphs": len(removed),
                "removed_tokens": removed_tokens,
                "before_tokens": token_count(tokenizer, row["text"]),
            })
            if not kept:
                raise SystemExit(f"Refusing to empty document: {name} / {row.get('title')}")
            new_text = header + ("\n\n" if header else "") + "\n\n".join(kept)
            if apply:
                row["text"] = new_text.strip()
                row["split"] = "validation" if url in VALIDATION_URLS else "train"
            else:
                stats["tokens_after"] += token_count(tokenizer, new_text)

    if not apply:
        # Kuru provada değişmeyen dosyaların tokenları da eklenmeli.
        changed = {(doc["file"], doc["title"]) for doc in stats["documents"]}
        for name, rows in rows_by_file.items():
            for row in rows:
                if (name, row.get("title")) not in changed:
                    stats["tokens_after"] += token_count(tokenizer, row["text"])
        stats["documents_after"] = stats["documents_before"]
        return stats

    # Bu noktada bütün kodlama satırlarına split ipucu eklenmeli; yalnızca
    # etkilenen belgeler değil, grubu aynı olan kanonik parçalar da dondurulur.
    for name, rows in rows_by_file.items():
        for row in rows:
            if "split" not in row:
                row["split"] = ("validation" if url_of(row["text"]) in VALIDATION_URLS
                                else "train")

    BACKUP.mkdir(parents=True, exist_ok=True)
    for path in files:
        backup_path = BACKUP / path.name
        if not backup_path.exists():
            shutil.copy2(path, backup_path)
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False)
                                  for row in rows_by_file[path.name]) + "\n",
                        encoding="utf-8")
    stats["documents_after"] = sum(len(rows) for rows in rows_by_file.values())
    # Nihai token toplamı yazılan dosyalardan yeniden hesaplanır.
    stats["tokens_after"] = sum(token_count(tokenizer, row["text"])
                                for rows in rows_by_file.values() for row in rows)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="değişiklikleri yaz")
    args = parser.parse_args()
    stats = plan_and_apply(args.apply)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\nDRY RUN" if not args.apply else "\nUYGULANDI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
