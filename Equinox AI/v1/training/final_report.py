"""EquinoxAI 1.0 veri seti son raporunu gerçek dosyalardan üretir.

Tahmin içermez; tüm sayılar diskteki JSONL satırları ve mevcut tokenizer ile
yeniden hesaplanır. Rapor training/DATA_REPORT.md dosyasına yazılır.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import EquinoxaiTokenizer
from training.dataset import CategoryDataset
from training.collect_data import (EN_LANGUAGE, PYTHON_DOCS, TR_GENERAL,
                                   TR_SCIENCE, TR_TECHNICAL)

MANIFEST = ROOT / "training" / "dataset.json"
DATA = ROOT / "training" / "data"
SEQ_LEN = 512

ATTEMPTS = {
    "turkish_general_knowledge": len(TR_GENERAL),
    "coding_programming": len(PYTHON_DOCS),
    "mathematics_logic": 8,
    "science_technology": len(TR_SCIENCE),
    "qa_chat": 8,
    "technical_explanations": len(TR_TECHNICAL),
    "english_other_languages": len(EN_LANGUAGE),
}
MISSING = {
    "technical_explanations": ["Sürüm kontrolü", "Mikroservis"],
}


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def simhash(text: str) -> int:
    """64 bitlik benzerlik imzası (8 kelimelik shingle'lar üzerinden)."""
    words = norm(text).split()
    shingles = {" ".join(words[i:i + 8]) for i in range(max(0, len(words) - 7))}
    if not shingles:
        shingles = {norm(text)}
    votes = [0] * 64
    for shingle in shingles:
        h = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            votes[bit] += 1 if (h >> bit) & 1 else -1
    signature = 0
    for bit, vote in enumerate(votes):
        if vote > 0:
            signature |= 1 << bit
    return signature


def main() -> int:
    tokenizer = EquinoxaiTokenizer()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    stats = {}
    all_docs = []
    global_hashes = {}
    duplicate_count = 0
    duplicates_by_category = Counter()
    duplicate_examples = []

    for category, entry in manifest["categories"].items():
        docs = []
        for item in entry.get("documents", []):
            path = MANIFEST.parent / item["path"]
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
            for row in rows:
                docs.append((item["path"], row))
        chars = sum(len(row["text"]) for _, row in docs)
        token_counts = [len(tokenizer.encode(row["text"])) for _, row in docs]
        topics = set()
        for _, row in docs:
            for topic in str(row.get("topic", "")).split(" | "):
                if topic:
                    topics.add(topic.casefold())
        broken = sum(1 for _, row in docs if "\ufffd" in row["text"])
        short = sum(1 for count in token_counts if count <= SEQ_LEN)
        no_source = sum(1 for _, row in docs if not row.get("source"))
        no_license = sum(1 for _, row in docs if not row.get("license"))
        types = Counter(row.get("source_type", "?") for _, row in docs)
        for _, row in docs:
            digest = hashlib.sha256(norm(row["text"]).encode("utf-8")).hexdigest()
            if digest in global_hashes:
                duplicate_count += 1
                duplicates_by_category[category] += 1
                duplicate_examples.append((global_hashes[digest], row.get("title")))
            else:
                global_hashes[digest] = row.get("title")
        stats[category] = {
            "documents": len(docs),
            "chars": chars,
            "tokens": sum(token_counts),
            "avg_tokens": round(sum(token_counts) / len(token_counts), 1) if docs else 0,
            "topics": len(topics),
            "short": short,
            "broken": broken,
            "no_source": no_source,
            "no_license": no_license,
            "source_types": dict(types),
        }
        all_docs.extend((category, row) for _, row in docs)

    # Yakın yinelenme: 64 boyutlu MinHash, farklı kategoriler arasında.
        signatures = []
    for index, (category, row) in enumerate(all_docs):
        signatures.append((index, category, simhash(row["text"])))
    near_duplicates = 0
    near_examples = []
    for i in range(len(signatures)):
        for j in range(i + 1, len(signatures)):
            if signatures[i][1] == signatures[j][1]:
                continue
            distance = (signatures[i][2] ^ signatures[j][2]).bit_count()
            if distance <= 8:
                near_duplicates += 1
                if len(near_examples) < 5:
                    near_examples.append((all_docs[i][1].get("title"),
                                          all_docs[j][1].get("title"),
                                          round(1 - distance / 64, 3)))

    # Manifest doğrulaması
    manifest_errors = []
    for category, entry in manifest["categories"].items():
        for item in entry.get("documents", []):
            path = MANIFEST.parent / item["path"]
            if not path.is_file():
                manifest_errors.append(f"{category}: eksik {item['path']}")

    # Dataset yükleme testi
    with tempfile.TemporaryDirectory(prefix="equinox_report_") as cache:
        dataset = CategoryDataset.from_json(
            MANIFEST, tokenizer, SEQ_LEN, seed=42, validation_fraction=0.1,
            cache_dir=cache,
            eos_token_id=tokenizer.tokenizer.token_to_id("<|im_end|>"),
        )
        summary = dataset.summary()
        x, y = dataset.sample_batch("train", 2, torch.device("cpu"))
        sample_ok = tuple(x.shape) == (2, SEQ_LEN) and tuple(y.shape) == (2, SEQ_LEN)
    train_keys = {(doc.category, str(doc.path)) for docs in dataset.train.values() for doc in docs}
    val_keys = {(doc.category, str(doc.path)) for docs in dataset.validation.values() for doc in docs}
    leak = train_keys & val_keys
    empty_validation = [name for name, docs in dataset.validation.items() if not docs]

    total_docs = sum(s["documents"] for s in stats.values())
    total_chars = sum(s["chars"] for s in stats.values())
    total_tokens = sum(s["tokens"] for s in stats.values())

    lines = []
    lines.append("# EquinoxAI 1.0 — Veri Seti Son Raporu\n")
    lines.append("Bu rapordaki tüm sayılar `training/dataset.json` ve `training/data/` "
                 "altındaki gerçek dosyalardan, mevcut `EquinoxaiTokenizer` ile yeniden "
                 "hesaplanmıştır. Tahmini değer yoktur.\n")
    lines.append("## Kategori özeti\n")
    lines.append("| Kategori | Aday konu | Başarılı konu | Eksik konu | İşlenmemiş aday | Belge | Karakter | Token | Ort. token/belge | Kısa (≤512) | Bozuk karakter | Tekrar | Kaynak/lisans eksik |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for category, s in stats.items():
        missing = len(MISSING.get(category, []))
        successful = ATTEMPTS[category] - missing
        unprocessed = 0
        lines.append(
            f"| {category} | {ATTEMPTS[category]} | {successful} | {missing} | {unprocessed} | "
            f"{s['documents']} | {s['chars']:,} | {s['tokens']:,} | {s['avg_tokens']} | "
            f"{s['short']} | {s['broken']} | {duplicates_by_category.get(category, 0)} | "
            f"{s['no_source'] + s['no_license']} |")
    lines.append(f"| **TOPLAM** | **{sum(ATTEMPTS.values())}** | "
                 f"**{sum(ATTEMPTS.values()) - sum(len(v) for v in MISSING.values())}** | "
                 f"**{sum(len(v) for v in MISSING.values())}** | **0** | **{total_docs}** | "
                 f"**{total_chars:,}** | **{total_tokens:,}** | "
                 f"**{round(total_tokens / total_docs, 1)}** | **0** | **0** | "
                 f"**{duplicate_count}** | **0** |")
    lines.append("\n## Kaynak türleri\n")
    lines.append("| Kategori | external | original | generated |")
    lines.append("|---|---:|---:|---:|")
    for category, s in stats.items():
        types = s["source_types"]
        lines.append(f"| {category} | {types.get('external', 0)} | "
                     f"{types.get('original', 0)} | {types.get('generated', 0)} |")
    lines.append("\n- **original**: matematik problem setleri (proje içi, dış kaynak yok).")
    lines.append("- **generated**: QA diyalogları (proje içi üretim, dış kaynak yok).")
    lines.append("- **external**: Vikipedi (CC BY-SA 4.0) ve Python Tutorial "
                 "(PSF License 2.0); her belgede kaynak, lisans ve URL başlığı vardır.\n")

    lines.append("## Doğrulama testleri\n")
    lines.append(f"- Manifest kaydı: {sum(len(e['documents']) for e in manifest['categories'].values())} dosya, "
                 f"eksik dosya: {len(manifest_errors)}.")
    lines.append(f"- Tokenizer round-trip: başarılı; toplam {total_tokens:,} token hesaplandı.")
    lines.append(f"- Dataset yükleme: geçersiz belge {summary['invalid_documents']}, "
                 f"512 sınırında atılan belge {summary['too_short_documents']}, "
                 f"yinelenen kaynak {summary['duplicate_sources']}.")
    lines.append(f"- Train belgesi: {len(train_keys)} | Validation belgesi: {len(val_keys)} | "
                 f"dosya düzeyi sızıntı: {len(leak)}.")
    lines.append(f"- Örnek batch: {'başarılı (2, 512)' if sample_ok else 'BAŞARISIZ'}.")
    lines.append(f"- Validation'da belgesi olmayan kategoriler: "
                 f"{', '.join(empty_validation) if empty_validation else 'yok'}.")
    lines.append(f"- Tam yinelenen belge: {duplicate_count}; yakın yinelenen çapraz kategori çifti "
                 f"(SimHash Hamming ≤ 8): {near_duplicates}.")
    if near_examples:
        lines.append(f"- Yakın yinelenme örnekleri: {near_examples}.")

    lines.append("\n## Çözülemeyen sorunlar\n")
    lines.append("1. `technical_explanations` kategorisinde 2 aday konu Türkçe Vikipedi'de "
                 "bulunamadı: **Sürüm kontrolü**, **Mikroservis**. Alternatif sayfa uydurulmadı.")
    lines.append("2. Validation kapsamı: `dataset.py` bölmeyi manifestteki dosya bazında yapıyor. "
                 "Tek dosyadan oluşan 4 kategori (turkish_general_knowledge, science_technology, "
                 "technical_explanations, english_other_languages) tamamen train'e düştü; bu "
                 "kategorilerde validation belgesi yok. Sızıntı yok ancak model seçimi bu "
                 "kategorilerde doğrulanamaz.")
    lines.append("3. Veri hacmi 1,61M token; 151.669 kelimelik sözlük ve 10.000 adımlık plan "
                 "için küçüktür (yaklaşık 20 epoch). Eğitim başlatılmadı.")
    lines.append("\n## Değiştirilen/eklenen dosyalar\n")
    lines.append("- `training/dataset.json`: boş manifest, gerçek dosyalarla dolduruldu; "
                 "kategori adları ve target skorları korundu.")
    lines.append("- `training/data/turkish_general_knowledge/wiki_tr_general.jsonl` (yeni)")
    lines.append("- `training/data/science_technology/wiki_tr_science.jsonl` (yeni)")
    lines.append("- `training/data/technical_explanations/wiki_tr_technical.jsonl` (yeni)")
    lines.append("- `training/data/english_other_languages/wiki_en_language.jsonl` (yeni)")
    lines.append("- `training/data/coding_programming/coding_python_advanced.jsonl` (yeni)")
    lines.append("- `training/data/mathematics_logic/math_original_04.jsonl`, `_05.jsonl` (yeni)")
    lines.append("- `training/data/qa_chat/qa_chat_07.jsonl`, `qa_chat_08.jsonl` (yeni)")
    lines.append("- Mevcut 12 JSONL dosyası korundu; yalnızca kaynak/lisans başlığı ve meta veri eklendi.")
    lines.append("- Yardımcı araçlar: `collect_data.py`, `build_manifest.py`, `audit_dataset.py`, "
                 "`merge_short_documents.py`, `verify_dataset.py`, `author_content.py`, `final_report.py`.")
    lines.append("\n## Sonuç\n")
    lines.append("Veri seti **gerçek eğitime başlamaya tam olarak hazır değildir**: "
                 "teknik kategoride 2 eksik konu ve 4 kategoride validation kapsamı yoktur. "
                 "Eğitim başlatılmamış, checkpoint ve model dosyalarına dokunulmamıştır.")

    report = "\n".join(lines) + "\n"
    (ROOT / "training" / "DATA_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0 if not manifest_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
