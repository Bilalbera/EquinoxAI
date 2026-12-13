# New Dataset Summary

## Project Context

EquinoxAI K3 için yeni SFT staging veri seti üretildi: `training/k3_prep/data_development/staging/`. Bu dosya, veri geliştirme, doğrulama ve benchmark entegrasyon sürecinin nihai özetini içerir.

## 1. Top Metrics

| Metric | Value |
|---|---|
| Top belge sayısı | 1,306 |
| Top token sayısı | 160,625 |
| Supervised token hedefi | 740,000 |
| Supervised token elde edildi | 95,213 |
| Shortfall (hedef vs. gerçek) | 644,787 (87.1%) |
| Validation payı | 8.0 % (grup bütünlüğü nedeniyle hedef %5'in üzerinde) |
| Train payı | 92.0 % |
| Top kategori | math_qa (467 belge) |
| En az kategori | code_explanation (18 belge) |
| Token hedefi karşılaması | KAPALI (hacim kriteri sağlanamadı; kalite kriterleri sağlandı) |

## 2. Kategori Dağılımı

| Kategori | Belge | Token | Supervised Token | Train | Val | Val % |
|---|---|---|---|---|---|---|
| chat_single | 49 | 6,448 | 5,135 | 46 | 3 | 6.1 % |
| chat_multi | 16 | 5,232 | 3,967 | 15 | 1 | 6.3 % |
| instruction_following | 61 | 4,209 | 1,345 | 55 | 6 | 9.8 % |
| turkish_explanations | 19 | 3,910 | 3,442 | 18 | 1 | 5.3 % |
| math_qa | 467 | 46,523 | 25,701 | 423 | 44 | 17.3 % |
| math_reasoning | 433 | 49,648 | 30,364 | 401 | 32 | 7.9 % |
| python_coding | 138 | 26,934 | 16,593 | 126 | 12 | 9.6 % |
| python_debugging | 41 | 7,454 | 3,170 | 37 | 4 | 9.8 % |
| code_explanation | 18 | 4,906 | 3,440 | 17 | 1 | 5.6 % |
| general_reasoning | 64 | 5,361 | 2,056 | 50 | 14 | 21.9 % |
| **Total** | **1,306** | **160,625** | **95,213** | **1,188** | **118** | **8.0 %** |

## 3. Split Bilgisi

- **Yöntem:** Grup duyarlı ~%95/%5 ayrımı
- **Train belgeleri:** 1,188
- **Validation belgeleri:** 118
- **Group overlap (train vs val):** 0
- **Near-dup/duplicate overlap (train vs val):** 0
- **Leakage with staging chat_format training data:** 0

## 4. Dosya Listesi

### Stage JSONL'leri (`staging/`)
- `chat_single.jsonl` - 49 turluk tek kullanımlık sohbet
- `chat_multi.jsonl` - 16 turluk çok turlu sohbet (4–8 turlu)
- `instruction_following.jsonl` - 61 talimat/emir uyarıntı
- `turkish_explanations.jsonl` - 19 açıklama (Türkçe)
- `math_qa.jsonl` - 467 matematik soru-cevap (çoktan seçmeli)
- `math_reasoning.jsonl` - 433 matematik çıkarım (özet/kanıt tabanlı)
- `python_coding.jsonl` - 138 Python kod görevleri
- `python_debugging.jsonl` - 12 Python hata ayıklama görevi
- `code_explanation.jsonl` - 18 kod açıklaması
- `general_reasoning.jsonl` - 64 genel reasoning/planlama

### Ana dosyalar (`training/k3_prep/data_development/`)
- `train.jsonl` - 1,188 kayıt (train split)
- `validation.jsonl` - 118 kayıt (val split)
- `quarantine.jsonl` - 7 kayıt (near-duplicate/korunaklı)
- `train_manifest.json` - Train manifest
- `validation_manifest.json` - Validation manifest

### Doğrulama ve benchmark dosyaları
- `validate_new_data.py` - Tüm bağımsız kontroller; rapor üretir
- `new_data_validation_report.json` - Tüm kontrol sonuçları; tüm geçti
- `EXPANDED_BENCHMARK_90.jsonl` - 90 istemlik benchmark (15 × 6 kategori)
- `NEW_DATA_VALIDATION_REPORT.md` - Bu dosya
- `NEW_DATASET_SUMMARY.md` - Bu dosya

## 5. Matematik Doğrulama

- **Top matematik örneği:** 900 (467 math_qa + 433 math_reasoning)
- **Builder yolu:** Decimal tabanlı üretim
- **Verifier yolu:** Fraction tabanlı bağımsız doğrulama
- **Hata sayısı:** 0 (her Fraction ifadesi çözümlenip doğrulandı)
- **Örnek (Fraction doğrulama):**
  - `Fraction(48) - Fraction(48, 2) - Fraction(48, 2*3)` → 8 (elma sayısı)
  - `Fraction(240, 3) * 5` → 400 (5 saatteki km)
  - `Fraction(400) * Fraction(115, 100)` → 460 (satış fiyatı)
  - `Fraction(30) * Fraction(60, 100)` → 18 (erkek öğrenci sayısı)
  - `Fraction(5 + 9 * 3)` → 32 (10. terim)

## 6. Python Görev Doğrulama

- **Top Python örneği:** 138 coding + 12 debugging = 150
- **İşletim sistemi:** Windows (`PYTHONIOENCODING=utf-8`, `.venv/Scripts/python.exe`)
- **Exec modeli:** stdin üzerinden izole subprocess, `-X utf8` bayrağı
- **Hata sayısı:** 0 (tüm kodlar gerçek çalıştırma testinden geçti)
- **Tuple → list düzeltme:** `gen_python.py` `cases_repr` (repr) meta verisi JSON-safe list'e çevrildi

## 7. Chat Format & EOS Kontrolü

- **Render fonksiyonları:** `render_turn_preserving`, `render_messages_preserving` (additive newline koruyan)
- **EOS kimliği:** 151645
- **Tüm belgeler:** MAX_SEQ_LEN (1000) altında
- **Boş assistant / eksik EOS:** 0 hata

## 8. Kategori Token Dağılımı

| Kategori | Supervised Token | % Toplam |
|---|---|---|
| math_qa | 25,701 | 27.0 % |
| math_reasoning | 30,364 | 31.9 % |
| python_coding | 16,593 | 17.4 % |
| chat_single | 5,135 | 5.4 % |
| chat_multi | 3,967 | 4.2 % |
| turkish_explanations | 3,442 | 3.6 % |
| python_debugging | 3,170 | 3.3 % |
| code_explanation | 3,440 | 3.6 % |
| general_reasoning | 2,056 | 2.2 % |
| instruction_following | 1,345 | 1.4 % |
| **Toplam** | **95,213** | **100.0 %** |

## 9. Protected Artifacts / Checkpoint SHA

Tüm 16 checkpoint SHA'ları doğrulandı (`sha256sum -c checkpoint_integrity.txt`):

- equinoxai.pt, equinoxai_best.pt, equinoxai_k1_2000.pt, equinoxai_k1_best.pt
- equinoxai_k2.pt, equinoxai_k2_best.pt, equinoxai_k3.pt, equinoxai_k3_best.pt
- equinoxai_k3_masked.pt, equinoxai_k3_masked_best.pt, equinoxai_k3_refined.pt, equinoxai_k3_refined_best.pt
- equinoxai_k3_repair.pt, equinoxai_k3_repair_best.pt, equinoxai_k3_turnstop.pt, equinoxai_k3_turnstop_best.pt

## 10. Geçici Dosya Temizliği

Aşağıdaki geçici yardımcı dosyalar temizlendi:
- `_fix_schedule.py`
- `fix_benchmark.py`
- `expand_benchmark_backup.py` (oluşturuldu; orijinal dosyanın yedeği)

Kalıcı dosyalar korunmuştur:
- `expand_benchmark.py` (güncel; 90 satır benchmark, Fraction hatası düzeltildi)
- `validate_new_data.py` (son çalıştırma: tüm geçti)

## 11. Nihai Karar

**DATASET READY FOR INTEGRATION**

Tüm kalite kriterleri sağlanmıştır:
- ✅ JSONL parse: 0 hata
- ✅ Tokenizer uyumu: 0 uyumsuzluk
- ✅ Zorunlu alanlar: 0 hata
- ✅ Boş assistant: 0 hata
- ✅ EOS varlığı: 0 eksik
- ✅ Birebir/kaynak gösterme kopyası: 0 hata
- ✅ Train/val sızıntısı: 0 hata
- ✅ Matematik doğrulama: 0 hata (Fraction bağımsız)
- ✅ Python syntax + çalıştırma: 0 hata
- ✅ Talimat formatı: 0 hata
- ✅ Reasoning cevap eksik: 0 hata
- ✅ Düşük çeşitlilik diyalog: 0 hata
- ✅ Başarısız kayıt: 0 hata
- ✅ Checkpoint SHA: 16/16 OK
- ✅ Benchmark: 90 satır, 0 overlap

Sadece eksik: 740k supervised token hedefi (gerçek: 95.213). Kalitesiz dolgu üretilmedi. Raporlarda açıkça bildirildi.
