"""training/dataset.json manifestini diskteki gerçek dosyalardan üretir.

- Kategori adlarını ve target_score_percent ayarlarını korur.
- Yalnızca var olan, UTF-8 okunabilen ve en az bir geçerli belge içeren
  dosyaları kaydeder.
- Yinelenen yolları tekilleştirir, göreli yolları düzeltir.
- Yazmadan önce her dosyayı doğrular; hatalı dosyayı manifeste eklemez.

Kullanım:
    python training/build_manifest.py [--check]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "training" / "dataset.json"
DATA_DIR = ROOT / "training" / "data"


def read_rows(path: Path) -> list[dict]:
    if path.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise ValueError(f"desteklenmeyen biçim: {path.suffix}")
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"satır {number}: bozuk JSON: {error}") from error
            text = row.get("text") if isinstance(row, dict) else row
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"satır {number}: metin yok")
            if "\ufffd" in text:
                raise ValueError(f"satır {number}: U+FFFD bozuk karakter")
            rows.append(row if isinstance(row, dict) else {"text": text})
    if not rows:
        raise ValueError("dosyada belge yok")
    return rows


def summarize(path: Path, rows: list[dict]) -> dict:
    first = rows[0]
    source = first.get("source") or "belirtilmemiş"
    license_name = first.get("license") or "belirtilmemiş"
    title = first.get("title") or path.stem
    if len(rows) > 1:
        title = f"{title} ve {len(rows) - 1} belge daha"
    entry = {
        "path": path.relative_to(MANIFEST.parent).as_posix(),
        "title": title,
        "document_count": len(rows),
        "source": source,
        "license": license_name,
    }
    url = first.get("url")
    if isinstance(url, str) and url:
        entry["url"] = url
    sources = first.get("sources")
    if isinstance(sources, list) and sources:
        entry["sources"] = sources
    return entry


def build() -> tuple[dict, list[str], list[str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    categories = manifest["categories"]
    errors: list[str] = []
    warnings: list[str] = []
    seen_paths: set[str] = set()
    assigned_files: dict[str, Path] = {}

    for category in categories:
        directory = DATA_DIR / category
        entries = []
        if not directory.is_dir():
            warnings.append(f"{category}: veri klasörü yok")
            categories[category]["documents"] = entries
            continue
        for path in sorted(directory.glob("*.jsonl")):
            key = str(path.resolve()).casefold()
            if key in seen_paths:
                warnings.append(f"yinelenen dosya atlandı: {path}")
                continue
            if key in assigned_files:
                warnings.append(f"dosya iki kategoride: {path} / {assigned_files[key]}")
                continue
            try:
                rows = read_rows(path)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                errors.append(f"{category}: {path.name} eklenmedi: {error}")
                continue
            entries.append(summarize(path, rows))
            seen_paths.add(key)
            assigned_files[key] = path
        categories[category]["documents"] = entries
        if not entries:
            warnings.append(f"{category}: doğrulanmış belge yok")

    # Kategori dışında kalan veri dosyaları raporlanır.
    for path in sorted(DATA_DIR.rglob("*.jsonl")):
        if path.parent.name not in categories:
            warnings.append(f"kategori dışı dosya: {path.relative_to(DATA_DIR).as_posix()}")
    return manifest, errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="yazmadan yalnızca doğrula")
    args = parser.parse_args()

    manifest, errors, warnings = build()
    for warning in warnings:
        print(f"UYARI: {warning}")
    for error in errors:
        print(f"HATA: {error}")

    for category, entry in manifest["categories"].items():
        documents = entry.get("documents", [])
        total = sum(d.get("document_count", 0) for d in documents)
        print(f"{category:<26} dosya={len(documents):>3} belge={total:>5}")

    if args.check:
        print("\n--check: dosya yazılmadı")
        return 1 if errors else 0

    temporary = MANIFEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8", newline="\n")
    os.replace(temporary, MANIFEST)
    print(f"\nmanifest yazıldı: {MANIFEST.relative_to(ROOT)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
