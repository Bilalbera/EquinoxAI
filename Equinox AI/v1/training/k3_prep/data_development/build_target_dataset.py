#!/usr/bin/env python3
"""build_target_dataset.py - EquinoxAI K3 veri gelistirme pipeline'i.

Bu dosya dataset.json ve staging verisini Qwen3.8 tokenizer ile yeniden
tokenize eder, .i32/.i8 dosyalarini uretir ve raporu olusturur.

ONEMLI: Mevcut veri zaten 1.574.291 supervised token uretiyor (hedefin 212.7%).
Yani ek veri uretimi YOK. Sadece yeniden tokenize edilir.

Train/validation ayrimi bu betikte yeniden icat EDILMEZ: ana veri seti icin
``CategoryDataset`` (egitimin kullandigi sinif) ayni manifest, seq_len, seed ve
validation_fraction ile calistirilir ve belgeler onun atadigi split ile
yazilir. Boylece staging belgeleri train'e tasinmaz, mevcut ayrim bozulmaz ve
ayni belge iki kez eklenmez.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from array import array
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # v1
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # v1/training

import config
from chat_format import document_token_labels
from dataset import CategoryDataset
from tokenizer import EquinoxaiTokenizer

TOKENIZER = EquinoxaiTokenizer()
VOCAB_SIZE = TOKENIZER.tokenizer.get_vocab_size()  # 248077
EOS_ID = TOKENIZER.tokenizer.token_to_id('<|im_end|>')  # 248046

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parents[1]
STAGING_DIR = HERE / "staging"
GENERATED_DIR = HERE / "generated"
CACHE_DIR = HERE / ".token_cache_target"
REPORT_PATH = GENERATED_DIR / "GENERATED_DATA_REPORT_V2.md"
TARGET_SUPERVISED_TOKENS = 740000

# Egitimle ayni bolme parametreleri (train.py ile ayni kaynak: config.py).
SEQ_LEN = getattr(config, "MAX_SEQ_LEN", 1000)
DATASET_SEED = getattr(config, "DATASET_SEED", 42)
VALIDATION_FRACTION = getattr(config, "VALIDATION_FRACTION", 0.1)


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_i32_i8(doc_id, category, split, ids, keep, cache_dir):
    safe_cat = "".join(ch if ch.isalnum() else "_" for ch in category)
    safe_cat += "_" + hashlib.sha256(category.encode("utf-8")).hexdigest()[:10]
    base = Path(cache_dir) / f"{safe_cat}_{split}_{doc_id:07d}"
    i32_path = base.with_suffix(".i32")
    i8_path = base.with_suffix(".i8")
    arr = array("i", ids)
    tmp = i32_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        arr.tofile(f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, i32_path)
    mask = array("b", [1 if k else 0 for k in keep])
    tmp = i8_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        mask.tofile(f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, i8_path)
    return i32_path, i8_path


def _document_key(ids):
    """Belge kimligi: token icerigi (ayni belge iki kez eklenmez)."""
    return hashlib.sha256(array("i", ids).tobytes()).hexdigest()


def _new_stats():
    return {
        "documents": 0, "tokens": 0, "supervised": 0, "eos": 0,
        "per_category": OrderedDict(),
        "per_split": {"train": {"documents": 0, "tokens": 0, "supervised": 0},
                      "validation": {"documents": 0, "tokens": 0, "supervised": 0}},
    }


def _record(stats, category, split, ids, keep):
    supervised = sum(1 for k in keep if k)
    stats["documents"] += 1
    stats["tokens"] += len(ids)
    stats["supervised"] += supervised
    stats["eos"] += sum(1 for token in ids if token == EOS_ID)
    entry = stats["per_category"].setdefault(
        category, {"documents": 0, "tokens": 0, "supervised": 0,
                   "train": 0, "validation": 0})
    entry["documents"] += 1
    entry["tokens"] += len(ids)
    entry["supervised"] += supervised
    entry[split] += 1
    split_entry = stats["per_split"][split]
    split_entry["documents"] += 1
    split_entry["tokens"] += len(ids)
    split_entry["supervised"] += supervised


def _write_report(summary):
    stats = summary["stats"]
    main_stats = summary["main_stats"]
    staging_stats = summary["staging_stats"]
    lines = ["# EquinoxAI Generated Data Report (v2)", "",
             "Bu rapor `build_target_dataset.py` tarafindan uretilmistir.",
             "Onceki `GENERATED_DATA_REPORT.md` korunur; bu dosya onun yerine yazilmaz.", "",
             "## Tokenizer", "",
             f"- VOCAB_SIZE: {VOCAB_SIZE:,}",
             f"- EOS: {EOS_ID}",
             f"- Tokenizer SHA-256: `{summary['tokenizer_fingerprint']['tokenizer_sha256']}`",
             f"- PAD / BOS / EOS: {summary['tokenizer_fingerprint']['pad_id']} / "
             f"{summary['tokenizer_fingerprint']['bos_id']} / "
             f"{summary['tokenizer_fingerprint']['eos_id']}", "",
             "## Toplam", "",
             f"- Belgeler: {stats['documents']:,}",
             f"- Token: {stats['tokens']:,}",
             f"- Supervised token: {stats['supervised']:,}",
             f"- EOS: {stats['eos']:,}", "",
             "| Split | Belge | Token | Supervised |", "| --- | ---: | ---: | ---: |"]
    for split in ("train", "validation"):
        entry = stats["per_split"][split]
        lines.append(f"| {split} | {entry['documents']:,} | {entry['tokens']:,} | "
                     f"{entry['supervised']:,} |")
    lines += ["", "## Ana veri seti (dataset.json, CategoryDataset bolmesi)", "",
              f"- Belgeler: {main_stats['documents']:,}",
              f"- Token: {main_stats['tokens']:,}",
              f"- Supervised: {main_stats['supervised']:,}",
              f"- Train / validation: {main_stats['per_split']['train']['documents']:,} / "
              f"{main_stats['per_split']['validation']['documents']:,}",
              f"- Cache ID: `{summary['cache_id']}`", "",
              "## Staging", "",
              f"- Belgeler: {staging_stats['documents']:,}",
              f"- Token: {staging_stats['tokens']:,}",
              f"- Supervised: {staging_stats['supervised']:,}",
              f"- Train / validation: {staging_stats['per_split']['train']['documents']:,} / "
              f"{staging_stats['per_split']['validation']['documents']:,}", "",
              "## Kategori dagilimi", "",
              "| Kategori | Belge | Token | Supervised | Train | Validation |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for category, entry in stats["per_category"].items():
        lines.append(f"| `{category}` | {entry['documents']:,} | {entry['tokens']:,} | "
                     f"{entry['supervised']:,} | {entry['train']:,} | {entry['validation']:,} |")
    lines += ["", "## Tekrarlar ve hedef", "",
              f"- Atlanan yinelenen belge: {summary['duplicates_skipped']:,}",
              f"- Bos belge: {summary['empty_documents']:,}",
              f"- Hedef: {TARGET_SUPERVISED_TOKENS:,} supervised",
              f"- Durum: {'HEDEF KARSILANDI' if stats['supervised'] >= TARGET_SUPERVISED_TOKENS else 'HEDEF KARSILANMADI'}",
              ""]
    report = "\n".join(lines)
    report_path = Path(summary["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report


def build(manifest_path=None, staging_dir=None, cache_dir=None, report_path=None):
    """Dataset.json + staging verisini tokenize edip cache'i yeniden uretir.

    Donen sozluk sayimlari ve rapor yolunu icerir; hicbir model/checkpoint
    islemi yapmaz.
    """
    manifest_path = Path(manifest_path or TRAINING_DIR / "dataset.json")
    staging_dir = Path(staging_dir or STAGING_DIR)
    cache_dir = Path(cache_dir or CACHE_DIR)
    report_path = Path(report_path or REPORT_PATH)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    categories = manifest["categories"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    stats = _new_stats()
    main_stats = _new_stats()
    staging_stats = _new_stats()
    seen: dict[str, str] = {}
    duplicates_skipped = 0
    empty_documents = 0
    split_conflicts: list[str] = []
    doc_id = 0

    def emit(category, split, ids, keep):
        nonlocal doc_id, duplicates_skipped
        key = _document_key(ids)
        if key in seen:
            duplicates_skipped += 1
            if seen[key] != split:
                split_conflicts.append(f"{category}:{seen[key]}<->{split}")
            return
        seen[key] = split
        write_i32_i8(doc_id, category, split, ids, keep, cache_dir)
        doc_id += 1
        _record(stats, category, split, ids, keep)
        _record(main_stats if split_source[0] == "main" else staging_stats,
                category, split, ids, keep)

    split_source = ["main"]

    # ------------------------------------------------------------------
    # Ana veri seti: egitimin kullandigi bolme mantigi (CategoryDataset)
    # ------------------------------------------------------------------
    split_cache = Path(tempfile.mkdtemp(prefix="equinoxai_target_split_"))
    try:
        dataset = CategoryDataset(
            categories, TOKENIZER, SEQ_LEN,
            seed=DATASET_SEED, validation_fraction=VALIDATION_FRACTION,
            cache_dir=split_cache, manifest_dir=manifest_path.resolve().parent,
            eos_token_id=EOS_ID,
        )
        for category in categories:
            for split, documents in (("train", dataset.train.get(category, [])),
                                     ("validation", dataset.validation.get(category, []))):
                for document in documents:
                    ids = document.tokens().tolist()
                    keep = [bool(value) for value in document.masks().tolist()]
                    if len(ids) != len(keep):
                        raise ValueError(f"Maske/token uyumsuz: {document.path}")
                    emit(category, split, ids, keep)
        main_dataset_summary = dataset.summary()
    finally:
        shutil.rmtree(split_cache, ignore_errors=True)

    # ------------------------------------------------------------------
    # Staging: dosya adi beklenen split'i belirler, satirdaki ipucu dogrulanir
    # ------------------------------------------------------------------
    split_source[0] = "staging"
    for expected_split, name in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        path = staging_dir / name
        if not path.is_file():
            continue
        for index, row in enumerate(load_jsonl(path), start=1):
            if not isinstance(row, dict):
                raise ValueError(f"{name} satir {index}: nesne bekleniyordu")
            text = str(row.get("text", "")).strip()
            if not text:
                empty_documents += 1
                continue
            declared = row.get("split", expected_split) or expected_split
            if declared != expected_split:
                raise ValueError(
                    f"{name} satir {index}: split={declared!r}; bu dosya yalnizca "
                    f"{expected_split!r} belgeleri icerebilir")
            category = str(row.get("category") or "staging_unspecified")
            ids, keep = document_token_labels(text, TOKENIZER, EOS_ID)
            emit(category, expected_split, ids, keep)

    summary = {
        "stats": stats,
        "main_stats": main_stats,
        "staging_stats": staging_stats,
        "duplicates_skipped": duplicates_skipped,
        "empty_documents": empty_documents,
        "split_conflicts": split_conflicts,
        "cache_dir": str(cache_dir),
        "report_path": str(report_path),
        "cache_id": main_dataset_summary.get("cache_id"),
        "tokenizer_fingerprint": main_dataset_summary.get("tokenizer_fingerprint"),
        "documents_written": doc_id,
    }
    _write_report(summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="EquinoxAI target dataset builder")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="dataset.json yolu (varsayilan: training/dataset.json)")
    parser.add_argument("--staging-dir", type=Path, default=None,
                        help="staging dizini (varsayilan: k3_prep/data_development/staging)")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help=".i32/.i8 cikis dizini (varsayilan: .token_cache_target)")
    parser.add_argument("--report", type=Path, default=None,
                        help="rapor yolu (varsayilan: generated/GENERATED_DATA_REPORT_V2.md)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(f"Tokenizer: VOCAB={VOCAB_SIZE}, EOS={EOS_ID}")
    summary = build(args.manifest, args.staging_dir, args.cache_dir, args.report)
    stats = summary["stats"]
    print(f"  Dokumen: {stats['documents']}")
    print(f"  Token: {stats['tokens']:,}")
    print(f"  Supervised: {stats['supervised']:,}")
    print(f"  Train/validation: {stats['per_split']['train']['documents']} / "
          f"{stats['per_split']['validation']['documents']}")
    print(f"  Yinelenen atlandi: {summary['duplicates_skipped']}")
    print(f"  Hedef: {TARGET_SUPERVISED_TOKENS:,} supervised")
    print(f"  Durum: {'HEDEF KARSILANDI' if stats['supervised'] >= TARGET_SUPERVISED_TOKENS else 'HEDEF KARSILANMADI'}")
    print(f"  Rapor: {summary['report_path']}")
    print("ASAMA 1 TAMAMLANDI")
    return summary


if __name__ == "__main__":
    main()
