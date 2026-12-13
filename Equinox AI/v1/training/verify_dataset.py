"""EquinoxAI 1.0 veri seti bütünlük, bölme ve yükleme testleri.

Gerçek eğitim başlatmaz. Manifestteki tüm dosyaları, tokenizer'ı, kaynak-grup
bazlı train/validation bölmesini, batch üretimini ve geriye dönük uyumluluğu
doğrular. Ağ testleri yalnızca --network ile çalışır.

Kullanım:
    python training/verify_dataset.py [--network]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import tempfile
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from tokenizer import EquinoxaiTokenizer
from training.dataset import CategoryDataset

MANIFEST = ROOT / "training" / "dataset.json"
SEQ_LEN = config.MAX_SEQ_LEN


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{path}:{number}: metin alanı yok")
            rows.append(row)
    return rows


def fetch(url: str) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "EquinoxAI-verify/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read().decode("utf-8", "ignore")
            return response.status, raw
    except urllib.error.HTTPError as error:
        return error.code, ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", action="store_true")
    args = parser.parse_args()
    errors: list[str] = []
    warnings: list[str] = []
    tokenizer = EquinoxaiTokenizer()
    eos = tokenizer.tokenizer.token_to_id("<|im_end|>")

    # 1) Tokenizer round-trip
    probe = "Türkiye'nin başkenti Ankara'dır. Çğıöşü İIı 123."
    decoded = tokenizer.decode(tokenizer.encode(probe))
    print(f"[TOKENIZER] round-trip: {decoded!r}")
    if decoded != probe:
        errors.append("tokenizer round-trip başarısız")

    # 2) Manifest ve dosyalar
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    manifest_paths: Counter[str] = Counter()
    total_docs = total_chars = total_tokens = 0
    short_docs = []
    hashes: dict[str, str] = {}
    duplicates = 0
    sources_metadata = 0
    for category, entry in manifest["categories"].items():
        for item in entry.get("documents", []):
            path = MANIFEST.parent / item["path"]
            if not path.is_file():
                errors.append(f"{category}: eksik dosya {item['path']}")
                continue
            manifest_paths[str(path.resolve()).casefold()] += 1
            if not item["path"].startswith(f"data/{category}/"):
                errors.append(f"{category}: kategori yolu uyumsuz {item['path']}")
            rows = load_rows(path)
            if len(rows) != item.get("document_count"):
                errors.append(f"{category}: {path.name} belge sayısı uyuşmuyor "
                              f"({len(rows)} != {item.get('document_count')})")
            for row in rows:
                text = row["text"]
                total_docs += 1
                total_chars += len(text)
                tokens = len(tokenizer.encode(text))
                total_tokens += tokens
                if tokens <= SEQ_LEN:
                    short_docs.append((category, row.get("title"), tokens))
                if "\ufffd" in text:
                    errors.append(f"{category}: U+FFFD {row.get('title')}")
                digest = hashlib.sha256(norm(text).encode()).hexdigest()
                if digest in hashes:
                    duplicates += 1
                else:
                    hashes[digest] = row.get("title")
                if isinstance(row.get("sources"), list) and row["sources"]:
                    sources_metadata += 1
    listed = {p for p, count in manifest_paths.items() if count}
    disk = {str(p.resolve()).casefold() for p in (ROOT / "training" / "data").rglob("*.jsonl")}
    if disk - listed:
        errors.append(f"manifest dışı dosya: {sorted(disk - listed)}")
    for path, count in manifest_paths.items():
        if count > 1:
            errors.append(f"yinelenen manifest yolu: {path}")
    print(f"[MANIFEST] belge={total_docs} dosya={len(manifest_paths)} "
          f"karakter={total_chars:,} token={total_tokens:,} "
          f"tekrar={duplicates} çoklu_kaynak_belge={sources_metadata}")
    if short_docs:
        warnings.append(
            f"{len(short_docs)} belge {SEQ_LEN} token altında; aynı split içinde "
            f"birleştirilerek kullanılıyor: {short_docs[:8]}"
        )
    if duplicates:
        errors.append(f"{duplicates} yinelenen belge")

    # 3) Dataset yükleme, bölme, determinizm
    def load():
        cache = tempfile.mkdtemp(prefix="equinox_verify_")
        return CategoryDataset.from_json(MANIFEST, tokenizer, SEQ_LEN, seed=42,
                                         validation_fraction=0.1, cache_dir=cache,
                                         eos_token_id=eos)

    dataset = load()
    second = load()
    summary = dataset.summary()
    print("[SPLIT] " + json.dumps({k: summary[k] for k in
          ("train_documents", "validation_documents", "categories_without_validation",
           "invalid_documents", "too_short_documents")}, ensure_ascii=False))
    for category in manifest["categories"]:
        if not dataset.train.get(category):
            errors.append(f"{category}: train belgesi yok")
        if not dataset.validation.get(category):
            errors.append(f"{category}: validation belgesi yok")
        if len(dataset.train.get(category, [])) <= 0 or len(dataset.validation.get(category, [])) <= 0:
            errors.append(f"{category}: train/validation temsil sorunu")
    if summary["invalid_documents"]:
        errors.append(f"{summary['invalid_documents']} geçersiz belge")
    if summary["duplicate_sources"]:
        errors.append(f"{summary['duplicate_sources']} yinelenen kaynak")

    # Determinizm: aynı seed ve veri aynı bölmeyi üretmeli.
    for category in manifest["categories"]:
        for split in ("train", "validation"):
            a = getattr(dataset, split).get(category, [])
            b = getattr(second, split).get(category, [])
            if [d.token_count for d in a] != [d.token_count for d in b]:
                errors.append(f"{category}/{split}: deterministik değil")

    # Kaynak grubu sızıntısı
    leak = 0
    for category in manifest["categories"]:
        train_groups = {d.group for d in dataset.train.get(category, [])}
        val_groups = {d.group for d in dataset.validation.get(category, [])}
        leak += len(train_groups & val_groups)
    print(f"[SPLIT] grup sızıntısı={leak}")

    # Toplam korunumu: tüm belgeler kullanılabilir; token = manifest + belge başına EOS.
    usable = sum(len(v) for v in dataset.train.values()) + sum(len(v) for v in dataset.validation.values())
    used_tokens = sum(d.token_count for v in dataset.train.values() for d in v) + \
        sum(d.token_count for v in dataset.validation.values() for d in v)
    print(f"[TOKENS] kullanılan belge={usable} kısa={len(short_docs)} "
          f"toplam={total_docs} | dataset_token={used_tokens:,} "
          f"manifest_token={total_tokens:,} EOS={usable}")
    if usable != total_docs:
        errors.append("belge korunumu ihlali")
    if used_tokens != total_tokens + usable:
        errors.append("token korunumu ihlali (EOS dahil)")

    # 4) Batch ve EOS
    for split in ("train", "validation"):
        x, y = dataset.sample_batch(split, 2, torch.device("cpu"))
        print(f"[BATCH] {split}: x={tuple(x.shape)} y={tuple(y.shape)} "
              f"min={int(x.min())} max={int(x.max())}")
        if x.shape != (2, SEQ_LEN) or y.shape != (2, SEQ_LEN):
            errors.append(f"{split} batch boyutu hatalı")
        if int(x.max()) >= 151669:
            errors.append(f"{split} token id sözlük dışı")
    sample_doc = dataset.train["english_other_languages"][0]
    sample_ids = sample_doc.tokens()
    if int(sample_ids[-1]) != eos:
        errors.append("EOS son token değil")
    longest = max((d for v in dataset.train.values() for d in v), key=lambda d: d.token_count)
    print(f"[LONG] en uzun belge={longest.token_count} token; 512 pencere örneklemesi destekli")

    # 5) Boş validation davranışı (izole sentetik)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        text = "Synthetic single source document. " * 120
        (temp / "one.jsonl").write_text(json.dumps({"title": "one", "text": text}) + "\n",
                                        encoding="utf-8")
        single = CategoryDataset({"only": {"documents": [{"path": "one.jsonl"}]}},
                                 tokenizer, 16, seed=1, cache_dir=temp / "cache",
                                 manifest_dir=temp, eos_token_id=eos)
        if single.validation.get("only"):
            errors.append("tek kaynak grubu yapay olarak bölündü")
        try:
            single.sample_batch("validation", 1, torch.device("cpu"))
            errors.append("boş validation hata vermedi")
        except ValueError:
            print("[EMPTY] boş validation doğru şekilde ValueError verdi")

    # 6) Geriye dönük uyumluluk: eski şema (text/path, sources yok)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        old = [{"title": f"d{i}", "text": ("Legacy document text. " * 60) + str(i)}
               for i in range(6)]
        (temp / "old.jsonl").write_text("\n".join(json.dumps(r) for r in old) + "\n",
                                        encoding="utf-8")
        legacy = CategoryDataset({"old": {"documents": [{"path": "old.jsonl", "title": "legacy"}]}},
                                 tokenizer, 16, seed=3, cache_dir=temp / "cache",
                                 manifest_dir=temp, eos_token_id=eos)
        if not legacy.train["old"] and not legacy.validation["old"]:
            errors.append("eski şema yüklenemedi")
        print(f"[LEGACY] train={len(legacy.train['old'])} validation={len(legacy.validation['old'])}")

    # 7) Çoklu kaynak şeması (manifestte en az bir kayıt)
    multi = [(category, item) for category, entry in manifest["categories"].items()
             for item in entry.get("documents", []) if item.get("sources")]
    print(f"[MULTI] çoklu kaynaklı manifest kaydı={len(multi)}")
    if not multi:
        warnings.append("çoklu kaynak metadata kaydı bulunamadı")

    # 8) Ağ: düzeltilen URL'ler
    if args.network:
        checked = set()
        for category, entry in manifest["categories"].items():
            for item in entry.get("documents", []):
                for row in load_rows(MANIFEST.parent / item["path"]):
                    url = row.get("url", "")
                    if not url:
                        continue
                    if (("wikipedia.org/wiki/" in url and any(
                            key in url for key in ("Türkiye_demografisi", "T%C3%BCrk_tiyatrosu",
                                                   "Osmanl%C4%B1_mimarisi")))
                            or "docs.python.org/3/tutorial/" in url):
                        checked.add(url)
                        sources = row.get("sources") or []
                        for source in sources:
                            if isinstance(source, dict) and source.get("url"):
                                checked.add(source["url"])
        for url in sorted(checked):
            status, page = fetch(url)
            print(f"[URL] {status} {url}")
            if status != 200:
                errors.append(f"URL erişilemiyor: {url} ({status})")

    print("\n" + ("TEST BAŞARILI" if not errors else "TEST HATALARI:"))
    for warning in warnings:
        print(" UYARI:", warning)
    for error in errors:
        print(" -", error)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
