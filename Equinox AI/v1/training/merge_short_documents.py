"""512 token sınırında kalan belgeleri içerik kaybı olmadan birleştirir.

dataset.py, seq_len'e eşit veya daha kısa belgeleri eğitim dışında bırakır.
Bu araç, aynı konunun ardışık bölümlerini (veya aynı kategoride kalan çok kısa
bağımsız belgeleri) tek bir belgede toplar; metin silmez, kesmez, yeniden
yazmaz. Birleştirme sonrası her belge yeniden tokenize edilir ve hâlâ 512 token
veya altındaysa işlem başarısız sayılır.

Kullanım:
    python training/merge_short_documents.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import EquinoxaiTokenizer

SEQ_LEN = 512
DATA_DIR = ROOT / "training" / "data"


def tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def merge_file(path: Path, tokenizer) -> tuple[list[dict], int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    counts = [tokens(tokenizer, row["text"]) for row in rows]
    merged = 0
    output: list[dict] = []
    leftovers: list[dict] = []

    index = 0
    while index < len(rows):
        row, count = rows[index], counts[index]
        if count > SEQ_LEN:
            output.append(row)
            index += 1
            continue

        # 1) Aynı konunun önceki bölümüne ekle.
        previous = output[-1] if output else None
        if (previous is not None and previous.get("topic") == row.get("topic")
                and tokens(tokenizer, previous["text"] + "\n\n" + row["text"]) <= 4000):
            previous["text"] = previous["text"].rstrip() + "\n\n" + row["text"].lstrip()
            previous["title"] = previous["title"].split(" (birleşik)")[0] + " (birleşik)"
            merged += 1
            index += 1
            continue

        # 2) Aynı konunun sonraki bölümleriyle birleştir.
        combined = dict(row)
        next_index = index + 1
        while (next_index < len(rows)
               and rows[next_index].get("topic") == row.get("topic")
               and tokens(tokenizer, combined["text"] + "\n\n" + rows[next_index]["text"]) <= 4000):
            combined["text"] = combined["text"].rstrip() + "\n\n" + rows[next_index]["text"].lstrip()
            next_index += 1
        if next_index > index + 1 and tokens(tokenizer, combined["text"]) > SEQ_LEN:
            combined["title"] = combined["title"].split(" (birleşik)")[0] + " (birleşik)"
            output.append(combined)
            merged += next_index - index - 1
            index = next_index
            continue

        # 3) Bağımsız kısa belge: aynı dosyadaki diğer kısalarla gruplanır.
        leftovers.append(row)
        index += 1

    # Aynı dosyada hâlâ kısa kalan bağımsız belgeler birlikte gruplanır.
    buffer: list[dict] = []
    buffer_tokens = 0
    for row in leftovers:
        buffer.append(row)
        buffer_tokens += tokens(tokenizer, row["text"])
        if buffer_tokens > SEQ_LEN:
            combined = dict(buffer[0])
            combined["text"] = "\n\n".join(r["text"] for r in buffer)
            combined["title"] = "Birleşik kısa belgeler: " + ", ".join(
                r.get("title", "?") for r in buffer)
            combined["merged_topics"] = [r.get("topic", "") for r in buffer]
            output.append(combined)
            merged += len(buffer) - 1
            buffer, buffer_tokens = [], 0
    if buffer:
        combined = dict(buffer[0])
        combined["text"] = "\n\n".join(r["text"] for r in buffer)
        combined["title"] = "Birleşik kısa belgeler: " + ", ".join(
            r.get("title", "?") for r in buffer)
        combined["merged_topics"] = [r.get("topic", "") for r in buffer]
        if tokens(tokenizer, combined["text"]) <= SEQ_LEN and output:
            # Son çare: tek başına sınırın altında kalan belge, dosyadaki son
            # doğrulanmış belgeye eklenir; hiçbir metin atılmaz.
            output[-1]["text"] = output[-1]["text"].rstrip() + "\n\n" + combined["text"]
            output[-1]["title"] = (output[-1]["title"].split(" (birleşik)")[0]
                                   + " + " + combined["title"] + " (birleşik)")
            merged += len(buffer)
        else:
            output.append(combined)
            merged += max(0, len(buffer) - 1)

    for row in output:
        row["text"] = row["text"].strip()
    return output, merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tokenizer = EquinoxaiTokenizer()
    total_before = total_after = total_merged = 0
    failures = []

    for path in sorted(DATA_DIR.rglob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        before = len(rows)
        output, merged = merge_file(path, tokenizer)
        after_counts = [tokens(tokenizer, row["text"]) for row in output]
        short = [row.get("title") for row, count in zip(output, after_counts)
                 if count <= SEQ_LEN]
        total_before += before
        total_after += len(output)
        total_merged += merged
        print(f"{path.name:<34} {before:>3} -> {len(output):>3} belge, "
              f"{merged:>3} birleştirme, en kısa {min(after_counts)} token")
        if short:
            failures.append((path.name, short))
        if not args.dry_run:
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
                            encoding="utf-8", newline="\n")

    print(f"\nTOPLAM {total_before} -> {total_after} belge ({total_merged} birleştirme)")
    if failures:
        print("HÂLÂ KISA:", failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
