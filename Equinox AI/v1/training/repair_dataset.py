"""EquinoxAI 1.0 veri seti metadata ve konu bütünlüğü onarımı.

Yalnızca metadata, kaynak başlığı ve belge sınırlarını düzeltir; hiçbir içerik
paragrafı silinmez, özetlenmez veya yeniden yazılmaz. Her dosya için işlem
öncesi ve sonrası "gövde metni" (kaynak başlıkları hariç) normalize edilerek
karşılaştırılır; fark varsa dosya yazılmaz.

Kullanım:
    python training/repair_dataset.py [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
import urllib.parse
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "training" / "data"

INTERNAL = {
    "mathematics_logic": ("EquinoxAI proje içi özgün matematik içeriği",
                          "Proje içi özgün içerik"),
    "qa_chat": ("EquinoxAI proje içi üretilmiş eğitim diyaloğu",
                "Proje içi özgün içerik"),
}

WIKI_URL_FIX = {
    "https://tr.wikipedia.org/wiki/T%C3%BCrkiye%27de_n%C3%BCfus":
        "https://tr.wikipedia.org/wiki/T%C3%BCrkiye_demografisi",
    "https://tr.wikipedia.org/wiki/Geleneksel_T%C3%BCrk_tiyatrosu":
        "https://tr.wikipedia.org/wiki/T%C3%BCrk_tiyatrosu",
    "https://tr.wikipedia.org/wiki/T%C3%BCrk_mimarisi":
        "https://tr.wikipedia.org/wiki/Osmanl%C4%B1_mimarisi",
}

PY_DOC_SOURCE = "Python Software Foundation, The Python Tutorial"
PY_DOC_LICENSE = "Python Software Foundation License 2.0"
URL_RE = re.compile(r"URL:\s*(\S+)")
BODY_SOURCE_RE = re.compile(r"Kaynak:\s*(https://docs\.python\.org/\S+)")


def split_header(text: str) -> tuple[str, str]:
    first, sep, rest = text.partition("\n\n")
    if first.startswith("Kaynak:"):
        return first, rest
    return "", text


def body_of(text: str) -> str:
    return split_header(text)[1]


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def blocks_of(text: str) -> list[tuple[str, str]]:
    """(başlık, gövde) listesi; çoklu kaynak bloklarını ayırır."""
    pieces = text.split("\n\nKaynak:")
    blocks = []
    for index, piece in enumerate(pieces):
        candidate = piece if index == 0 else "Kaynak:" + piece
        header, body = split_header(candidate)
        blocks.append((header, body))
    return blocks


def content_of(text: str) -> str:
    """Kaynak başlıkları hariç tüm gövde bloklarını birleştirir."""
    return "\n\n".join(body.strip() for _, body in blocks_of(text) if body.strip())


def title_from_url(url: str) -> str:
    slug = urllib.parse.unquote(url.split("/wiki/")[-1]).replace("_", " ").strip()
    return slug


def fix_internal(row: dict, category: str) -> bool:
    source, license_name = INTERNAL[category]
    if row.get("source") == source and row.get("license") == license_name:
        header, body = split_header(row["text"])
        if header == f"Kaynak: {source}. Lisans: {license_name}.":
            return False
    row["source"] = source
    row["license"] = license_name
    row["url"] = ""
    row["text"] = f"Kaynak: {source}. Lisans: {license_name}.\n\n" + body_of(row["text"])
    return True


def fix_wiki_url(row: dict) -> bool:
    url = row.get("url", "")
    if "wikipedia.org/wiki/" not in url:
        return False
    changed = False
    for old, new in WIKI_URL_FIX.items():
        if old == url or old == urllib.parse.unquote(url):
            row["url"] = new
            if old in row["text"]:
                row["text"] = row["text"].replace(old, new)
            header, body = split_header(row["text"])
            if not header:
                header = (f"Kaynak: {row.get('source')}. Lisans: {row.get('license')}. "
                          f"URL: {new}")
                row["text"] = header + "\n\n" + body
            changed = True
            break
    return changed


def fix_python_url(row: dict) -> bool:
    if row.get("source_type") != "external":
        return False
    if row.get("url", "").startswith("https://docs.python.org/3/tutorial/") is False:
        return False
    if not row["url"].endswith("/index.html"):
        return False
    body = body_of(row["text"])
    found = list(dict.fromkeys(BODY_SOURCE_RE.findall(body)))
    if not found:
        return False
    primary = found[0]
    sources = []
    for url in found:
        sources.append({"url": url, "source": PY_DOC_SOURCE, "license": PY_DOC_LICENSE})
    row["url"] = primary
    row["sources"] = sources
    header, body = split_header(row["text"])
    old = row.get("url")
    header = re.sub(r"URL:\s*\S+", f"URL: {primary}", header, count=1)
    if not header.startswith("Kaynak:"):
        header = (f"Kaynak: {PY_DOC_SOURCE}. Lisans: {PY_DOC_LICENSE}. URL: {primary}")
    row["text"] = header + "\n\n" + body
    return True


def split_cross_topic(row: dict) -> list[dict] | None:
    blocks = blocks_of(row["text"])
    urls = []
    for header, _ in blocks:
        match = URL_RE.search(header)
        if match:
            urls.append(match.group(1))
    if len(set(urls)) < 2:
        return None
    output = []
    for header, body in blocks:
        match = URL_RE.search(header)
        url = match.group(1) if match else ""
        title = title_from_url(url) if url else row.get("title", "")
        output.append({
            "title": title,
            "topic": title,
            "text": header + "\n\n" + body,
            "source": row.get("source", ""),
            "license": row.get("license", ""),
            "url": url,
            "source_type": "external",
            "split_from": row.get("title", ""),
        })
    return output


def remove_repeated_headers(row: dict) -> bool:
    blocks = blocks_of(row["text"])
    if len(blocks) < 2:
        return False
    urls = {URL_RE.search(h).group(1) for h, _ in blocks if URL_RE.search(h)}
    if len(urls) != 1:
        return False
    header = blocks[0][0]
    body = "\n\n".join(b.strip() for _, b in blocks if b.strip())
    row["text"] = header + "\n\n" + body
    row["title"] = row.get("title", "").replace(" (birleşik)", "").strip()
    row.pop("merged_topics", None)
    return True


def process_file(path: Path, category: str, dry_run: bool) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    before_bodies = [normalized(content_of(row["text"])) for row in rows]
    counts = defaultdict(int)
    output: list[dict] = []
    for row in rows:
        if row.get("source_type") in {"original", "generated"}:
            if fix_internal(row, category):
                counts["internal_metadata_fixed"] += 1
            output.append(row)
            continue
        if fix_wiki_url(row):
            counts["wiki_url_fixed"] += 1
        if fix_python_url(row):
            counts["python_url_fixed"] += 1
        split = split_cross_topic(row)
        if split:
            output.extend(split)
            counts["cross_topic_split"] += 1
            continue
        if remove_repeated_headers(row):
            counts["repeated_header_removed"] += 1
        output.append(row)

    after_bodies = [normalized(content_of(row["text"])) for row in output]
    # Gövde metni birebir korunmalı: ayrılan belgelerde parçaların birleşimi
    # orijinal gövdeye eşit olmalıdır.
    before_all = normalized(" ".join(before_bodies))
    after_all = normalized(" ".join(after_bodies))
    if before_all != after_all:
        raise RuntimeError(f"İçerik bütünlüğü ihlali: {path}")
    if not dry_run:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
            encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    if rows and output:
        counts["documents_before"] = len(rows)
        counts["documents_after"] = len(output)
    return dict(counts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    totals = defaultdict(int)
    for path in sorted(DATA.rglob("*.jsonl")):
        category = path.parent.name
        counts = process_file(path, category, args.dry_run)
        if counts and (counts.get("documents_before") != counts.get("documents_after")
                       or any(v for k, v in counts.items() if not k.startswith("documents"))):
            print(f"{path.name:<34} {dict(counts)}")
        for key, value in counts.items():
            totals[key] += value
    print("\nTOPLAM:", dict(totals))
    print("kuru çalıştırma" if args.dry_run else "dosyalar güncellendi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
