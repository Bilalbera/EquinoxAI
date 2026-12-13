"""EquinoxAI 1.0 veri seti denetimi.

Manifesti ve diskteki belgeleri karşılaştırır; kayıtlı olmayan dosyaları,
eksik dosyaları, kodlama hatalarını, yinelenen içerikleri, kaynak/lisans
eksiklerini ve gerçek tokenizer token sayılarını raporlar.

Kullanım:
    python training/audit_dataset.py [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import EquinoxaiTokenizer

MANIFEST = ROOT / "training" / "dataset.json"
DATA_DIR = ROOT / "training" / "data"
SEQ_LEN = 512
SHORT_CHAR_LIMIT = 500

SOURCE_RE = re.compile(r"Kaynak\s*:", re.IGNORECASE)
LICENSE_RE = re.compile(r"Lisans\s*:", re.IGNORECASE)


def norm_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def read_docs(path: Path):
    """dataset.py ile aynı okuma mantığı (jsonl/json/txt/md)."""
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"satır {number}: geçersiz JSON ({error})") from error
                if isinstance(row, str):
                    yield {"text": row}
                elif isinstance(row, dict) and isinstance(row.get("text"), str):
                    yield row
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8-sig")
        yield {"text": text}
    elif suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = value if isinstance(value, list) else [value]
        for row in rows:
            if isinstance(row, str):
                yield {"text": row}
            elif isinstance(row, dict) and isinstance(row.get("text"), str):
                yield row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="makine okunur çıktı")
    parser.add_argument("--max-examples", type=int, default=8)
    args = parser.parse_args()

    tokenizer = EquinoxaiTokenizer()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    categories = manifest["categories"]

    manifest_entries = []
    for category, entry in categories.items():
        for document in entry.get("documents", []):
            path = document.get("path") if isinstance(document, dict) else None
            manifest_entries.append((category, path, document))

    manifest_paths = Counter()
    missing_in_disk = []
    for category, path, _ in manifest_entries:
        if not isinstance(path, str):
            missing_in_disk.append((category, path, "geçersiz kayıt (path yok)"))
            continue
        full = (MANIFEST.parent / path)
        key = str(full.resolve()).casefold()
        manifest_paths[key] += 1
        if not full.is_file():
            missing_in_disk.append((category, path, "dosya yok"))

    disk_files = sorted(path for path in DATA_DIR.rglob("*") if path.is_file())
    unlisted_files = []
    disk_keys = {}
    for path in disk_files:
        key = str(path.resolve()).casefold()
        disk_keys[key] = path
        if manifest_paths.get(key, 0) == 0:
            unlisted_files.append(path.relative_to(MANIFEST.parent).as_posix())

    stats = defaultdict(lambda: {
        "files": 0, "documents": 0, "chars": 0, "tokens": 0,
        "broken": 0, "short": 0, "dup": 0, "no_source": 0, "no_license": 0,
        "over_limit": 0, "unreadable": 0,
    })
    seen_hashes = {}
    duplicate_pairs = []
    broken_docs = []
    short_docs = []
    category_docs = defaultdict(list)

    # Diskteki tüm dosyaları kategori dizininden türet.
    for path in disk_files:
        rel = path.relative_to(DATA_DIR)
        category = rel.parts[0] if len(rel.parts) > 1 else "_root"
        st = stats[category]
        st["files"] += 1
        try:
            documents = list(read_docs(path))
        except (UnicodeDecodeError, ValueError, OSError) as error:
            st["unreadable"] += 1
            broken_docs.append((category, path.name, f"okunamadı: {error}"))
            continue
        for doc in documents:
            text = doc.get("text", "")
            st["documents"] += 1
            st["chars"] += len(text)
            category_docs[category].append((path, doc))
            if "\ufffd" in text:
                st["broken"] += 1
                broken_docs.append((category, f"{path.name}:{doc.get('title', '?')}",
                                    "U+FFFD (bozuk karakter)"))
            if len(text) < SHORT_CHAR_LIMIT:
                st["short"] += 1
                short_docs.append((category, doc.get("title", path.name), len(text)))
            if not SOURCE_RE.search(text):
                st["no_source"] += 1
            if not LICENSE_RE.search(text):
                st["no_license"] += 1
            ids = tokenizer.encode(text)
            st["tokens"] += len(ids)
            if len(ids) > SEQ_LEN:
                st["over_limit"] += 1
            digest = hashlib.sha256(norm_for_dedup(text).encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                st["dup"] += 1
                duplicate_pairs.append((seen_hashes[digest], (category, path.name, doc.get("title"))))
            else:
                seen_hashes[digest] = (category, path.name, doc.get("title"))

    total = {k: sum(s[k] for s in stats.values()) for k in
             ("files", "documents", "chars", "tokens", "broken", "short", "dup",
              "no_source", "no_license", "over_limit", "unreadable")}

    result = {
        "manifest_entries": len(manifest_entries),
        "manifest_missing_files": [
            {"category": c, "path": p, "reason": r} for c, p, r in missing_in_disk
        ],
        "disk_files": len(disk_files),
        "unlisted_files": unlisted_files,
        "duplicate_manifest_paths": [
            p for p, count in manifest_paths.items() if count > 1
        ],
        "categories": {name: stats[name] for name in categories},
        "unknown_category_files": sorted(set(stats) - set(categories)),
        "totals": total,
        "duplicate_pairs": [
            {"first": list(a), "second": list(b)} for a, b in duplicate_pairs[:20]
        ],
        "broken_docs": broken_docs[: args.max_examples],
        "short_docs": short_docs[: args.max_examples],
        "empty_categories": [name for name, entry in categories.items()
                             if not entry.get("documents")],
    }

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print("=== EQUINOXAI 1.0 VERİ DENETİMİ ===")
    print(f"Manifest kaydı: {result['manifest_entries']} | Diskteki dosya: {len(disk_files)}")
    print(f"Manifestte olup diskte olmayan: {len(missing_in_disk)}")
    for item in missing_in_disk:
        print(f"  ! {item}")
    print(f"Diskte olup manifestte olmayan dosya: {len(unlisted_files)}")
    for name in unlisted_files:
        print(f"  + {name}")
    if result["duplicate_manifest_paths"]:
        print("Yinelenen manifest yolu:", len(result["duplicate_manifest_paths"]))
    print("\nKategori                Dosya  Belge   Karakter    Token  Kısa  Bozuk  Tekrar  Kaynaksız  Lisanssız  >512")
    for name in categories:
        s = stats.get(name, {})
        if not s:
            print(f"{name:<23} {0:>5}  {0:>5}  {0:>10}  {0:>8}  {'-':>4}  {'-':>5}  {'-':>6}  {'-':>9}  {'-':>9}  {'-':>4}")
            continue
        print(f"{name:<23} {s['files']:>5}  {s['documents']:>5}  {s['chars']:>10,}  {s['tokens']:>8,}  "
              f"{s['short']:>4}  {s['broken']:>5}  {s['dup']:>6}  {s['no_source']:>9}  "
              f"{s['no_license']:>9}  {s['over_limit']:>4}")
    for name in result["unknown_category_files"]:
        s = stats[name]
        print(f"[bilinmeyen kategori] {name}: {s}")
    print(f"\nTOPLAM: {total['documents']} belge | {total['chars']:,} karakter | {total['tokens']:,} token")
    print(f"Kısa (<{SHORT_CHAR_LIMIT} karakter): {total['short']} | Bozuk: {total['broken']} | "
          f"Tekrar: {total['dup']} | Kaynaksız: {total['no_source']} | Lisanssız: {total['no_license']}")
    if duplicate_pairs:
        print("\nYinelenen örnekler:")
        for a, b in duplicate_pairs[: args.max_examples]:
            print(f"  = {a} <-> {b}")
    if short_docs:
        print("\nKısa belge örnekleri:")
        for item in short_docs[: args.max_examples]:
            print(f"  - {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
