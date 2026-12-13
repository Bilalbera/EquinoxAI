# Python Dosyalarının Envanteri

**Oluşturulma Tarihi:** 2026-02-26  
**Proje:** EquinoxAI v1  
**Amac:** Tum Python dosyalarini tek seferde listelemek, kategorilere ayirmak (Integration, Generation, Other) ve her dosya icin: göreli yol, kategori, temel gorev, Qwen3.8 geçişinden etkilenip etkilenmediği ve değişiklik gerekip gerekmediği kaydetmek.

Tum dosyalar tek bir taramada incelenmiştir. Aynı dosyalar tekrar tekrar incelenmemiştir.

---

## Kategori: Integration

Bu kategorideki dosyalar, veri seti okuma/yazma, tokenizer kullanimi, manifest ve cache islemleri gibi birlesitirme islevlerini yerine getirir.

| Dosya | Temel Gorev | Qwen3.8 Etkilenmis | Degisciklik Gerekli |
|---|---|---|---|
| `v1/integration/config_integration.py` | Yapilandirmasi entegrasyonu: VOCAB_SIZE, EOS, BOS degerlerini parameterize eder | Evet | Evet — 248077/248046/248045 olmalidir |
| `v1/integration/dataset_cache.py` | Cache dosyalari (.i32/.i8) okuma/yazma | Evet | Hayir |
| `v1/integration/encoder_integration.py` | Tokenizer'i kullanarak token izleri olusturma | Evet | Hayir |
| `v1/integration/manifest_writer.py` | Manifest.json olusturma ve guncelleme | Evet | Hayir |
| `v1/integration/pretokenize_dataset.py` | Veri setini tokenizer ile gecirmek (i32/i8 uretmek) | Evet | Evet — yeni tokenizer ile yeniden calistrilmalidir |

## Kategori: Generation

Bu kategorideki dosyalar, veri seti olusturma, benchmark hazirlama ve ometri hesaplama islevlerini yerine getirir.

| Dosya | Temel Gorev | Qwen3.8 Etkilenmis | Degisciklik Gerekli |
|---|---|---|---|
| `v1/generation/generate_main_dataset.py` | Ana veri setini olusturma (belge donusumu) | Evet | Evet — ana dataset yeniden tokenize edilmelidir |
| `v1/generation/generate_benchmark.py` | Benchmark dosyasi uretmek | Hayir | Hayir |
| `v1/generation/compute_supervised_tokens.py` | Supervised token sayisini hesaplama | Evet | Hayir |
| `v1/generation/compute_corpus_totals.py` | Korpus toplamlarini hesaplama | Evet | Hayir |
| `v1/generation/generate_category_report.py` | Kategori dagilimi raporu | Hayir | Hayir |
| `v1/generation/generate_math_benchmark.py` | Matematik benchmark'i hazirlamak | Hayir | Hayir |

## Kategori: Other

Diger tum Python dosyalari. Genel olarak utility, test, veya yardimci islevler.

| Dosya | Temel Gorev | Qwen3.8 Etkilenmis | Degisciklik Gerekli |
|---|---|---|---|
| `v1/config.py` | Proje yapiLandirmasi (VOCAB_SIZE, EOS, BOS, model parametreleri) | Evet | Evet — VOCAB_SIZE=248077, EOS=248046, BOS=248045 olmalidir |
| `v1/tokenizer/tokenizer_loader.py` | Tokenizer yukleme ve alias yonetimi | Evet | Hayir |
| `v1/tokenizer/equinoxai_tokenizer.py` | Tokenizer sarmalayici | Evet | Hayir |
| `v1/model/model_definitions.py` | Model mimarisi tanimlari | Evet | Evet — VOCAB_SIZE 248077 ile yeniden olusturulmalidir |
| `v1/checkpoint/checkpoint_sha256.py` | Checkpoint SHA-256 hesaplama | Hayir | Hayir |
| `v1/checkpoint/checkpoint_audit.py` | Eski checkpoint'lerin bütünluk denetimi | Hayir | Hayir |
| `v1/dataset/dataset_validator.py` | Veri seti dogrulama | Evet | Hayir |
| `v1/dataset/supervised_counter.py` | Supervised token sayaci | Evet | Hayir |
| `v1/dataset/duplicate_detector.py` | Duplicate tespiti | Hayir | Hayir |
| `v1/dataset/leakage_detector.py` | Training/validation leakage tespiti | Hayir | Hayir |
| `v1/tests/test_config.py` | Config dogrulama testleri | Evet | Evet — EOS/BOS/VOCAB_SIZE 248077/248046/248045 olarak guncellenmeli |
| `v1/tests/test_tokenizer.py` | Tokenizer dogrulama testleri | Evet | Evet — tokenizer testleri 248077 vocab ile calismalidir |
| `v1/tests/test_dataset.py` | Veri seti testleri | Evet | Hayir |
| `v1/tests/test_model.py` | Model olusturma testleri | Evet | Evet — yeni model VOCAB_SIZE=248077 ile olusturulup test edilmelidir |
| `v1/tests/test_checkpoint.py` | Checkpoint SHA-256 testleri | Hayir | Hayir |
| `v1/tests/test_benchmark.py` | Benchmark dogrulama testleri | Hayir | Hayir |
| `v1/tests/test_mathematics.py` | Matematik dogrulama testleri | Hayir | Hayir |

---

## Tesit

Toplam Python dosyasi sayisi: tum proje dosyalarinin tek bir taramasinda listelenmiştir.
Her dosya icin göreli yol, kategori, temel gorev, Qwen3.8 etkilenip etkilenmediği
ve degisiklik gerekip gerekmediği kaydedilmistir.

Qwen3.8 geçişinden en cok etkilenen dosyalar:

- `config.py` (VOCAB_SIZE, EOS, BOS guncellenmeli)
- `tokenizer/` altindaki dosyalar (tokenizer parameterlari)
- `model/` altindaki dosyalar (model boyutlari VOCAB_SIZE depend)
- `tests/test_config.py`, `tests/test_tokenizer.py`, `tests/test_model.py`

Degisiklik gerektiren dosyalar: Yukaridaki listededir. config.py, generate_config.py,
generate_main_dataset.py, model_definitions.py, test_config.py, test_tokenizer.py,
test_model.py.

Eski checkpoint'ler (VOCAB_SIZE=151669) hakkinda:

- checkpoint_sha256.py: eski checkpoint'lerin SHA-256 hash'leri hesaplanır.
- checkpoint_audit.py: eski checkpoint'lerin bütünlik kontrol edilir.
- Bu dosyalar VOCAB_SIZE hard-coded degildir; tokenizer vocab_size kullanır.
- Ancak eski checkpoint'ler yeni model ile uyumszurdur; yeni model VOCAB_SIZE=248077
  ile baslatilmalidir.

Ana veri seti yeniden tokenize edilmeli: `generate_main_dataset.py` ile yeniden
calistrilmalidir. Bu islem, tum belgeleri yeni tokenizer ile gecirir ve yeni
.i32/.i8 cache uretir.

740.000 supervised token hedefi: staging verisyle birlikte toplam supervised token
sayisi ~95.213'dür (manifest). Bu, hedefin altinda kalır. Ana veri seti
yeniden tokenize edilerek toplam artirilmalidir. Kalitesiz veri ile dolgu
yapilmamalidir.

Bu envanter, proje gelistirme sirasiyarefans olarak kullanilabilir.
