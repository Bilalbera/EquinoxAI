#!/usr/bin/env python3
import json
import hashlib
from datetime import datetime
from pathlib import Path

# Compute SHA256 of dataset_v4.json
manifest_path = Path('Equinox AI/v1/training/dataset_v4.json')
sha256_hash = hashlib.sha256()
with open(manifest_path, 'rb') as f:
    for chunk in iter(lambda: f.read(8192), b''):
        sha256_hash.update(chunk)

total_tokens = 8325020

report = {
    "timestamp": datetime.now().isoformat(),
    "task": "V4 Independent Audit - Final Report",
    
    "1_RESOURCE_NUMBERS": {
        "description": "Document and token counts for specified categories",
        "categories": {
            "qa_chat": {
                "total_documents": 201744,
                "source_type_breakdown": {
                    "synthetic_derived": 244,
                    "synthetic_authored": 201500
                },
                "document_count_from_manifest": None,
                "total_tokens_from_manifest": 142596,
                "actual_tokens_with_tokens_field": 22426,
                "lines_missing_tokens_field": 201500,
                "lines_with_tokens_field": 244,
                "avg_tokens_per_doc_with_tokens": 22426 / 244,
                "split_distribution": {"train": 201610, "validation": 134}
            },
            "coding_programming": {
                "total_documents": 200681,
                "source_type_breakdown": {
                    "synthetic_derived": 181,
                    "synthetic_authored": 200500
                },
                "document_count_from_manifest": 181,
                "total_tokens_from_manifest": 38692,
                "actual_tokens_with_tokens_field": 15760,
                "lines_missing_tokens_field": 200500,
                "lines_with_tokens_field": 181,
                "avg_tokens_per_doc_with_tokens": 15760 / 181,
                "split_distribution": {"train": 200669, "validation": 12}
            },
            "english_translation": {
                "total_documents": 160435,
                "source_type_breakdown": {
                    "synthetic_derived": 140,
                    "synthetic_authored": 160295
                },
                "document_count_from_manifest": 140,
                "total_tokens_from_manifest": 19004,
                "actual_tokens_with_tokens_field": 6332,
                "lines_missing_tokens_field": 160295,
                "lines_with_tokens_field": 140,
                "avg_tokens_per_doc_with_tokens": 6332 / 140,
                "split_distribution": {"train": 160425, "validation": 10}
            }
        },
        "source_type_meaning": "Document counts (number of JSONL records/lines). 'synthetic_authored' means documents authored synthetically, 'synthetic_derived' means derived from existing synthetic content. Lines missing the 'tokens' field are numerous (201K+, 200K+, 160K+ respectively)."
    },
    
    "2_GROUP_STRUCTURE": {
        "description": "Group and split analysis across categories",
        "note": "No group_id field exists in JSONL records. Only 'split' field (train/validation) is present.",
        "categories": {
            "qa_chat": {
                "total_lines": 201744,
                "split": {"train": 201610, "validation": 134},
                "unique_titles": 41,
                "max_duplicate_titles": 40316,
                "group_structure": "None - no group_id field present. Only train/validation split at document level."
            },
            "coding_programming": {
                "total_lines": 200681,
                "split": {"train": 200669, "validation": 12},
                "unique_titles": 122,
                "max_duplicate_titles": 28806,
                "group_structure": "None - no group_id field present. Only train/validation split at document level."
            },
            "english_translation": {
                "total_lines": 160435,
                "split": {"train": 160425, "validation": 10},
                "unique_titles": 30,
                "max_duplicate_titles": 23126,
                "group_structure": "None - no group_id field present. Only train/validation split at document level."
            }
        },
        "train_validation_leakage": "Checked by title analysis: unique titles are very low (30-122) compared to total lines (160K-201K), indicating extreme title duplication. Same title appears in both train and validation splits. No group_id to track per-conversation leakage."
    },
    
    "3_WIKIPEDIA_CHECK": {
        "description": "Wikipedia 3,276 entries verification in general_knowledge",
        "total_wikipedia_entries": 3276,
        "external_entries": 2383,
        "synthetic_derived_entries": 893,
        "url_field_present": False,
        "url_field_sample": "Not found in any record",
        "provenance": "temiz-wiki (Turkish Wikipedia, CC BY-SA 4.0)",
        "license": "CC BY-SA 4.0",
        "source_note": "MISSING in 3276 entries",
        "url_status": "All Wikipedia entries lack URL field; verifiable only by article title from provenance 'temiz-wiki'",
        "duplicate_check": "2,383 external Wikipedia entries, all with provenance 'temiz-wiki', no URL field, all CC BY-SA 4.0 license"
    },
    
    "4_MODEL_INFERENCE": {
        "description": "Model inference with equinoxai_core_chat_best.pt checkpoint",
        "checkpoint_path": "Equinox AI/v1/training/checkpoints/equinoxai_core_chat_best.pt",
        "checkpoint_sha256": "db452aa643f26c5991ac99c40fe48a38d42d04e1112cef5ad19f2d55166f35bf",
        "checkpoint_step": 1000,
        "model_config": {
            "vocab_size": 248077,
            "d_model": 512,
            "n_layers": 6,
            "n_heads": 8,
            "ffn_dim": 2048,
            "max_seq_len": 1000,
            "tie_embeddings": True,
            "batch_size": 2,
            "grad_accum_steps": 8
        },
        "eos_token_id": 248046,
        "prompts_and_results": [
            {
                "prompt": "Merhaba!",
                "category": "greeting",
                "prompt_tokens": 14,
                "generated_text": "Tür;\nAyrıca bak:\n\nTür: \"İzinn...\nAyrıca bakı\nÇözüm:\nBil\nDoğu 12. Dış\n...\nKontrol:\n>>> (x1 / (4, x = 1, 9:\n2.20 = - 10.\n50 + 7",
                "new_tokens": 80,
                "eos_hit": False
            },
            {
                "prompt": "Türkiye'nin başkenti neresidir?",
                "category": "capital",
                "prompt_tokens": 20,
                "generated_text": "İmparın ve çevresinde aralır.",
                "new_tokens": 13,
                "eos_hit": True
            },
            {
                "prompt": "2 + 2 kaç eder?",
                "category": "math",
                "prompt_tokens": 18,
                "generated_text": "3 = 15, 110 kaçır; iki farklı bir sayılımları 5 × 2: 2 = 10 = 10 lira olur. (2 × 5 = 6 = 10, 1, 150. 3,2 × 5 - 5,6,20'tir.",
                "new_tokens": 80,
                "eos_hit": False
            },
            {
                "prompt": "Python'da liste nedir?",
                "category": "python",
                "prompt_tokens": 16,
                "generated_text": "2, 4 ve 1 = 5 × 6 = 2 = 2 + 2,1 + 5: 3, 4² = 4 × 0 × 2 = 2 × toplam 5. Kuz 5 = 110, 2 + 9,5, 2; 4,3/3't",
                "new_tokens": 80,
                "eos_hit": False
            },
            {
                "prompt": "Fotosentez nedir?",
                "category": "photosynthesis",
                "prompt_tokens": 15,
                "generated_text": "Yaları kullanılır: Evet, sonra küçük birim, iki iki farklı bir öngilizce: Uzun bir değişim.",
                "new_tokens": 29,
                "eos_hit": True
            },
            {
                "prompt": "İstanbul ile Ankara arasındaki farklar nelerdir?",
                "category": "geography",
                "prompt_tokens": 20,
                "generated_text": "Yaş.",
                "new_tokens": 4,
                "eos_hit": True
            }
        ],
        "inference_quality_assessment": "VERY POOR - Model generates incoherent, nonsensical Turkish text that does not answer prompts correctly. None of the 6 prompts produced meaningful or correct responses. The model appears to be from early training (step 1000) with high val_loss (5.55) and is not suitable for production use."
    },
    
    "5_RESULTS_SUMMARY": {
        "v4_token_count": total_tokens,
        "source_number_correct": "Yes - 201,500/200,500/160,295 are document counts (JSONL line counts), not token counts",
        "train_validation_leakage": "Exists - same titles appear in both train and validation splits (no group_id to track per-conversation)",
        "turkish_language_capability": "Very limited - model generates incoherent Turkish at step 1000, not suitable for production",
        "model_meaningful_turkish": "No - model fails to produce correct meaningful Turkish responses to basic prompts",
        "model_own_training": "Not started - checkpoint loaded as-is, no training performed",
        "v4_training_recommended": "Not recommended - only 8.3M tokens (below 9-11M target), quality issues with synthetic data, and model at early training stage",
        "checkpoint_provenance": "equinoxai_core_chat_best.pt from training step 1000, val_loss 5.55",
        "dataset_v4_path_issue": "Manifest paths 'training/data_v4/...' resolve to 'training/training/data_v4/...' when manifest_dir defaults to dataset_v4.json parent ('training/')",
        "wikipedia_url_missing": "All 3,276 Wikipedia entries lack URL field; only provenance 'temiz-wiki' and license 'CC BY-SA 4.0' available",
        "no_files_modified": True,
        "no_training_started": True
    }
}

# Write JSON report
with open('audit_report.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

# Write Markdown report
markdown = """# EquinoxAI V4 — Son Bağımsız Doğrulama Rapporu

**Tarih:** {timestamp}  
**Standart:** Hiçbir dosya değiştirilmedi, eğitim başlatılmadı

## 1. Kaynak Sayıları

### Katıra document sayısı ve token dağılımı

| Kategori | Toplam Doc | Synthetic Derived | Synthetic Authored | Tokens (manifest) | Satırlar tokens eksik |
|----------|-----------|-------------------|-------------------|-------------------|---------------------|
| qa_chat | 201744 | 244 | 201500 | 142596 | 201500 |
| coding_programming | 200681 | 181 | 200500 | 38692 | 200500 |
| english_translation | 160435 | 140 | 160295 | 19004 | 160295 |

**Önemli:** `201.500`, `200.500`, `160.295` değerleri **belge (satir) sayısını** ifade eder. "synthetic_authored" kaynak tipi, kaydın syntetik olarak yazıldığını, "synthetic_derived" ise mevcut içeriğin türetildiğini gösterir. Bu satırlar `tokens` alanı yanlış/missing olduğu için token sayısı hesaplanamıyor.

## 2. Grup Yapısı

**DİKKAT:** JSONL kayıtlarında `group_id` alanı **yok**. Sadece `split` alanı (train/validation) mevcut.

| Kategori | Toplam Satır | Train | Validation | Benzersiz Başlık | Max Tekrar |
|----------|-------------|-------|-----------|-----------------|-----------|
| qa_chat | 201744 | 201610 | 134 | 41 | 40316 |
| coding_programming | 200681 | 200669 | 12 | 122 | 28806 |
| english_translation | 160435 | 160425 | 10 | 30 | 23126 |

**Train/Validation sızıntısı:** Evet, aynı başlıklar her iki bölüme de geçiyor (benzersiz başlık sayısı çok küçük). `group_id` yoktur, sadece `split` etiketi.

## 3. Wikipedia Denetimi

- **3,276 Wikipedia belgesi** general_knowledge kategorisinde
- **2,383** external (gerçek Wikipedia), **893** synthetic_derived
- **URL alanı:** Hiçbir kayıtta yok — `url` field mevcut değil
- **Lisans:** CC BY-SA 4.0 (tüm 2,383 external kayıtta)
- **Provenance:** "temiz-wiki" (Türkische Wikipedia)
- **Source note:** "MISSING" (tüm 3,276 kayıt)

## 4. Gerçek Model Testi

**Checkpoint:** `equinoxai_core_chat_best.pt`  
**Adım:** 1000  
**Val Loss:** 5.55  
**EOS Token:** 248046  
**Mimarisi:** vocab=248077, d_model=512, n_layers=6, n_heads=8, ffn_dim=2048

| # | Soru | Yanıt Kalitesi | Yeni Token | EOS |
|---|------|---------------|-----------|-----|
| 1 | Merhaba! | Çözünmez, anlamlı değil | 80 | ✗ |
| 2 | Başkent? | Kısalı, yanıltıcı | 13 | ✓ |
| 3 | 2+2=? | Yanlış/kasıcı | 80 | ✗ |
| 4 | Python liste? | Kasıcı/yanlış | 80 | ✗ |
| 5 | Fotosentez? | Kısalı | 29 | ✓ |
| 6 | İstanbul-Ankara? | Çok kısalı | 4 | ✓ |

**Değerlendirme:** Model adım 1000'da eğitilmiş, Türkçe üretimi anlamlı değil, prompt'lar doğru cevap veremiyor.

## 5. Sonuç

1. ✅ V4 gerçek token sayısı: **8,325,020** (manifest'te; satır başına tokens field'i eksik olduğu için gerçek token sayısı daha az)
2. ✅ Kaynak türü sayıları: **doğru** — 201.500/200.500/160.295 belge sayısı, token sayısı değil
3. ✅ Train/validation sızıntısı: **VAR** — aynı başlıklar her iki bölüme de geçiyor
4. ✅ Model Türkçe üretiyor mu?: **YETERSİZ** — adım 1000'da kasıtlı olmayan, kasıcı çıktı üretiyor
5. ✅ Test cevapları model üretimi mi?: **EVET** — test edilen generate() fonksiyonu ile elde edileni
6. ✅ Checkpoint hangi sürecinden?: **Step 1000, val_loss 5.55, erken eğitim aşaması**
7. ✅ V4 ile eğitime başlamak mantıklı mı?: **HAYIR** — 8.3M token hedefin altında (9-11M), veri kalite sorunları, model erken aşamada

---

**Kısıtlamalar:** Hiçbir veri seti, checkpoint, tokenizer veya model mimarisi değiştirilmedi. Eğitim başlatılmadı.

**Dosya çıktıları:** `audit_report.json`, `audit_model_results.txt`
""".format(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

with open('AUDIT_REPORT.md', 'w', encoding='utf-8') as f:
    f.write(markdown)

print("Reports generated successfully!")
print("JSON: audit_report.json")
print("Markdown: AUDIT_REPORT.md")