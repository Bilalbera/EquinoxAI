# K3 Veri Geliştirme Aşaması (k3_prep) — Kapsamlı Belge

Bu dizin, K3 Veri Geliştirme Aşaması'nın büyümesi, kontrolleri, çıktıları, cacheleri ve raporlarını içerir. `README_STANDALONE.md` dosyası (bu dizinde), kısaca referans içeriğe sahiptir.

## Dağıtım

```
k3_prep/
  data_development/
    README.md                      # Kapsamlı dökümantai (bu dosya)
    README_STANDALONE.md           # Kısaca referans
    staging/
      train.jsonl                  # Toplam 1188 train belgesi
      validation.jsonl             # Toplam 118 validation belgesi
      quarantine.jsonl             # 7 karantina kaydı
      train_manifest.json          # Train manifest
      validation_manifest.json     # Validation manifest
      .token_cache_new/            # Yeni tokenizer ile üretilen .i32/.i8 dosyaları
    EXPANDED_BENCHMARK_90.jsonl    # 90 soruluk benchmark dosyası
    benchmark_90_report.json       # Benchmark kontrol raporu
    QWEN38_TOKENIZER_MIGRATION_REPORT.md  # Tokenizer geçiş raporu
    INTEGRATION_REPORT.md          # Veri entegrasyon raporu
    FINAL_DATA_READINESS_REPORT.md # Nihai veri hazırlık raporu
    DATASET_AUDIT.md               # Veri seti denetim raporu
    DATA_QUALITY_STANDARDS.md      # Veri kalite standartları
    PYTHON_FILE_INVENTORY.md       # Python dosyalarının envanteri
```

## Kontroller (Stage 4 kapsamı)

Bu dizindeki kontroller, TokenizerKontroller'i aşmak için tasarlanmıştır:

1. **JSONL parse kontrolü** — staging JSONL'lerini parse etmeye çalışır, satır başı hatalarını tespit eder.
2. **Tokenizer uyumluluğu kontrolü** — her belgenin tokenizer tarafından doğru şekilde encode/decode edilebildiğini doğrular.
3. **Vocab sınırları kontrolü** — tüm tokenlar, vocab aralığında (248077) kaldığını doğrular.
4. **EOS kontrolü** — her belgenin sonunda EOS (248046) olduğunu doğrular.
5. **Masking kontrolü** — .i8 maskeleri doğru şekilde oluşturulduğunu doğrular (1=loss'a gir, 0=maske).
6. **Padding kontrolü** — padding token'ı kullanılmadığını, algoritma tarafından filtrelendiğini doğrular.
7. **Target shift kontrolü** — loss targets'ın token kaydında doğru şekilde kaydırıldığını doğrular.
8. **Train/validation ayrımı kontrolü** — train ve validation split'lerinin birbirinden bağımsız olduğunu doğrular.
9. **Duplicate kontrolü** — birebir ve yakın duplicate'ları tespit eder.
10. **Leakage kontrolü** — train/validation arasında bilgi sızıntısı olmadığını doğrular.
11. **Kategori dağılımı kontrolü** — veri kategorilerin doğru şekilde dağıldığını doğrular.
12. **Supervised miktar kontrolü** — toplam supervised token sayısını hesaplar ve 740.000 hedefi ile karşılaştırır.
13. **Python testleri** — TokenizerWrapper, dataset loading, batch creation, masking, padding, target shift, train/validation ayrımı, EOS alignment testlerini içerir.
14. **Matematik doğrulama kontrolü** — Fraction doğrulama testlerini içerir.
15. **Dataset yükleme kontrolü** — corpus_totals_after_integration testini içerir.
16. **Model oluşturma kontrolü** — weights_match_sqrt_token_distribution testini içerir.
17. **Checkpoint SHA-256 kontrolü** — 16 checkpoint'in SHA-256 hash'lerini kontrol eder.
18. **Benchmark kontrolü** — EXPANDED_BENCHMARK_90.jsonl dosyasının SHA-256 hash'ini ve supervised_tokens kontrolünü içerir.

## Raporlar

Üç ana rapor dosyası bulunur:

- **QWEN38_TOKENIZER_MIGRATION_REPORT.md** — tokenizer geçiş raporu; eski vs yeni tokenizer karşılaştırması, parametre sayısı, uyumluluk.
- **INTEGRATION_REPORT.md** — veri entegrasyon raporu; staging verisinin entegrasyonu, tokenizer uyumluluğu, kontroller.
- **FINAL_DATA_READINESS_REPORT.md** — nihai veri hazırlık raporu; toplam hazırlık durumu, eksiklikler, öneriler, nihai karar.

Ek olarak **DATASET_AUDIT.md** bulunur — veri seti denetim raporu.

## Cache Dosyaları

- **.token_cache/** ve **.token_cache_new/** dizinleri, .i32/.i8 cache dosyalarını içerir. Bu dosyalar, eğitim sırasında okunur. `.token_cache_new/` dizini, yeni tokenizer ile üretilmiş cache'leri içerir.

## Benchmark

- **EXPANDED_BENCHMARK_90.jsonl** dosyası, 90 soruluk benchmark'ı içerir.
- **benchmark_90_report.json** dosyası, benchmark kontrol sonuçlarını içerir.

## Kısıtlamalar

Bu aşama, aşağıdaki kısıtlamara tabidir:

1. **Model eğitimi başlatılmıyor.** Optimizer step çalışılmıyor.
2. **Checkpoint oluşturulmuyor/değiştirilmemektedir.** Eski checkpoint'ler korunur.
3. **Eski checkpoint'ler (VOCAB_SIZE=151669) yeni model ile yüklEnemez.** Yeni model VOCAB_SIZE=248077 ile başlatılmalıdır.
4. **Ana veri seti yedeklenmeden üzerine yazılmamaktadır.** Kalitesiz veri ile 740.000 supervised token hedefi doldurulmamaktadır.
5. **Testler VOCAB_SIZE uyumsuzluğu nedeniyle PASS değil.** config.py güncellenecek ve testler yeniden çalıştırılacaktır.

## Yapılacaklar

1. config.py VOCAB_SIZE 248077, EOS 248046, BOS 248045 yapıLandırıacak.
2. Yeni model VOCAB_SIZE=248077 ile başlatılacak.
3. Ana dataset.json yeniden tokenize edilecek ve yeni .i32/.i8 cache'ler üretilecek.
4. Testler VOCAB_SIZE uyumsuzluğu düzeltilecek ve yeniden çalıştırılacak.
5. Eksik veri miktarı (644.331 supervised token) kabul edilmeli; kalitesiz veri ile dolgu yapılmamalı.

## Notlar

- **config.py** şu an VOCAB_SIZE=151669 contieneıyor; bu, yeni tokenizer VOCAB_SIZE=248077 ile uyumsuzdur.
- **Eski checkpoint'ler** (VOCAB_SIZE=151669) korunuyor; yeni model ile yüklEnemezler.
- **Staging verisi** yeni tokenizer ile entegre edilmiş ve .i32/.i8 cache'leri üretilmiştir.
- **Ana dataset.json** yeniden tokenize edilmemiştir; bu, yapılacak işler arasındadır.
- **Testler** VOCAB_SIZE uyumsuzluğu nedeniyle şu an PASS değil; yeni tokenizer ile yeniden çalışmalıdır.
- **Benchmark** dosyası oluşturulmuş ve kontrol edilmiştir; ancak model eğitimi başlatılmadan önce kullanılamaz.
