#!/usr/bin/env python3
"""Tatoeba'dan Türkçe–İngilizce çeviri kayıtları üretir.

Kaynak (resmî indirme adresleri, Tatoeba projesi):

* https://downloads.tatoeba.org/exports/per_language/tur/tur_sentences.tsv.bz2
* https://downloads.tatoeba.org/exports/per_language/tur/tur-eng_links.tsv.bz2

Lisans: Tatoeba metin cümleleri için varsayılan lisans CC BY 2.0 FR'dir
(https://tatoeba.org/en/terms_of_use, bölüm 6.2). Bu lisans ticari kullanıma ve
türev veriye izin verir; tek koşul atıftır ve her kayıtta ``attribution`` alanı
vardır.

SINIR (açıkça kaydedilir): Tatoeba toplu dışa aktarımında cümle başına lisans
alanı yoktur. Bu yüzden burada lisans, site varsayılanı düzeyinde belgelenir;
cümle bazında lisans doğrulaması iddia edilmez. ``--exclude-tatoeba`` bayrağı
bu kaynağı tamamen dışarıda bırakır.

Hiçbir şeyi eğitmez, mevcut dosyaları değiştirmez. Çıktı:

    external/tatoeba_pairs.jsonl         (kayıtlar, split atanmamış)
    sources/tatoeba_manifest.json        (indirme, filtre ve lisans bilgileri)
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import clean, ntok, sha16  # noqa: E402

SENTENCES_URL = "https://downloads.tatoeba.org/exports/per_language/tur/tur_sentences.tsv.bz2"
ENGLISH_URL = "https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2"
LINKS_URL = "https://downloads.tatoeba.org/exports/per_language/tur/tur-eng_links.tsv.bz2"
LICENSE = "CC BY 2.0 FR"
ATTRIBUTION = "Tatoeba contributors, https://tatoeba.org (CC BY 2.0 FR)"
SOURCE_NAME = "Tatoeba — Türkçe/İngilizce cümle çiftleri"
CACHE = HERE / ".cache"
OUT = HERE / "external" / "tatoeba_pairs.jsonl"
MANIFEST = HERE / "sources" / "tatoeba_manifest.json"

PROMPTS = [
    "Şu cümleyi İngilizceye çevir: {text}",
    "Bu cümlenin İngilizcesi nedir: {text}",
    "İngilizceye çevir: {text}",
    "Şunu İngilizce olarak nasıl söylerim: {text}",
    "Türkçeden İngilizceye çeviri: {text}",
]

BAD_CHARS = re.compile(r"[<>{}\[\]\\|~^]|https?://|www\.")


def download(url: str, target: Path) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.stat().st_size == 0:
        print(f"indiriliyor: {url}")
        urllib.request.urlretrieve(url, target)
    return {"url": url, "file": target.name, "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def is_clean(text: str) -> bool:
    if not text or BAD_CHARS.search(text):
        return False
    words = text.split()
    if not 3 <= len(words) <= 22:
        return False
    if text[-1] not in ".!?…\"":
        return False
    return sum(ch.isalpha() for ch in text) >= 0.55 * len(text)


def load_sentences(path: Path, lang: str):
    """Dil sütunu ``lang`` olan, filtreyi geçen cümleleri okur."""
    sentences = {}
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            sentence_id, row_lang, text = parts
            if row_lang != lang or not is_clean(text):
                continue
            sentences[sentence_id] = text
    return sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pairs", type=int, default=150000)
    parser.add_argument("--max-tokens", type=int, default=3_050_000)
    parser.add_argument("--exclude-tatoeba", action="store_true")
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    if args.exclude_tatoeba:
        OUT.write_text("", encoding="utf-8")
        MANIFEST.write_text(json.dumps({"excluded": True}, indent=2) + "\n",
                            encoding="utf-8")
        print("Tatoeba hariç tutuldu; çıktı boş.")
        return

    downloads = [download(SENTENCES_URL, CACHE / "tur_sentences.tsv.bz2"),
                 download(LINKS_URL, CACHE / "tur-eng_links.tsv.bz2"),
                 download(ENGLISH_URL, CACHE / "eng_sentences.tsv.bz2")]
    eng = load_sentences(CACHE / "eng_sentences.tsv.bz2", "eng")
    tur = load_sentences(CACHE / "tur_sentences.tsv.bz2", "tur")
    print(f"filtreden geçen Türkçe cümle: {len(tur)}, İngilizce cümle: {len(eng)}")
    records = []
    seen_tr = set()
    seen_en = set()
    total_tokens = 0
    skipped = Counter()
    license_notes = Counter()

    with bz2.open(CACHE / "tur-eng_links.tsv.bz2", "rt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            tur_id, eng_id = parts
            if tur_id not in tur or eng_id not in eng:
                skipped["sentence_filtered"] += 1
                continue
            tr_text, en_text = tur[tur_id], eng[eng_id]
            key_tr = unicodedata.normalize("NFC", tr_text).casefold()
            key_en = unicodedata.normalize("NFC", en_text).casefold()
            if key_tr in seen_tr or key_en in seen_en:
                skipped["duplicate_text"] += 1
                continue
            seen_tr.add(key_tr)
            seen_en.add(key_en)

            family = f"tatoeba-{tur_id}-{eng_id}"
            variant = int(sha16(family)[:4], 16) % len(PROMPTS)
            prompt = PROMPTS[variant].format(text=tr_text)
            text = f"Kullanıcı: {clean(prompt)}\nEquinoxAI: {clean(en_text)}"
            tokens = ntok(text)
            records.append({
                "id": f"v5x_{sha16('english_translation|' + family + '|' + text)}",
                "text": text,
                "category": "english_translation",
                "split": "",
                "split_group": f"english_translation:{family}",
                "tokens": tokens,
                "source": SOURCE_NAME,
                "source_url": SENTENCES_URL,
                "license": LICENSE,
                "license_basis": "tatoeba-site-default (cümle bazlı lisans dışa aktarımı yok)",
                "attribution": ATTRIBUTION,
                "origin": "external-licensed",
                "verification": "license-documented",
                "collected_at": "2026-12-13",
                "language": "tr-en",
                "subtopic": "ceviri-tr-en",
                "tatoeba_ids": [tur_id, eng_id],
                "prompt_variant": variant,
            })
            total_tokens += tokens
            if len(records) >= args.max_pairs or total_tokens >= args.max_tokens:
                break

    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "source": SOURCE_NAME,
        "downloads": downloads,
        "license": LICENSE,
        "license_url": "https://creativecommons.org/licenses/by/2.0/fr/",
        "terms_url": "https://tatoeba.org/en/terms_of_use",
        "license_basis": "Site varsayılanı. Toplu dışa aktarımda cümle bazlı lisans alanı yok.",
        "commercial_use": True,
        "derivatives": True,
        "attribution_required": True,
        "attribution": ATTRIBUTION,
        "records": len(records),
        "tokens": total_tokens,
        "filters": {"word_range": [3, 22], "min_letter_ratio": 0.55,
                    "unique_text_both_sides": True},
        "skipped": dict(skipped),
        "license_notes": dict(license_notes),
        "output": str(OUT.relative_to(HERE)),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps({"records": len(records), "tokens": total_tokens,
                      "skipped": dict(skipped)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
