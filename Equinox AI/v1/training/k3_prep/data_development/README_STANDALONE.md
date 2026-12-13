# K3 Veri Geliştirme Aşaması — Kısa Referans

Bu dizin, K3 Veri Geliştirme Aşaması'nın (k3_prep) çıktılarını, kontrollerini ve raporlarını içerir.

## İçerik

| Dosya / Klasör | Açıklama |
|---|---|
| `staging/` | Staging verisi (1188 train + 118 validation belgesi, 10 kategori, 7 quarantine) |
| `staging/train.jsonl` | Toplam train seti (1188 belge) |
| `staging/validation.jsonl` | Toplam validation seti (118 belge) |
| `staging/quarantine.jsonl` | Karantina kayıtları (7) |
| `staging/train_manifest.json` | Train manifest |
| `staging/validation_manifest.json` | Validation manifest |
| `.token_cache_new/` | Yeni tokenizer ile üretilen .i32/.i8 dosyaları (staging) |
| `EXPANDED_BENCHMARK_90.jsonl` | 90 soruluk benchmark dosyası |
| `benchmark_90_report.json` | Benchmark kontrol raporu |
| `QWEN38_TOKENIZER_MIGRATION_REPORT.md` | Tokenizer geçiş raporu |
| `INTEGRATION_REPORT.md` | Veri entegrasyon raporu |
| `FINAL_DATA_READINESS_REPORT.md` | Nihai veri hazırlık raporu |
| `DATASET_AUDIT.md` | Veri seti denetim raporu |
| `DATA_QUALITY_STANDARDS.md` | Veri kalite standartları |
| `PYTHON_FILE_INVENTORY.md` | Python dosyalarının envanteri |
| `README_STANDALONE.md` | (bu dosya) — kısaca referans |

## Kontroller (Stage 4 kapsamı)

1. JSONL parse kontrolü
2. Tokenizer uyumluluğu kontrolü
3. Vocab sınırları kontrolü
4. EOS kontrolü
5. Masking kontrolü
6. Padding kontrolü
7. Target shift kontrolü
8. Train/validation ayrımı kontrolü
9. Duplicate kontrolü
10. Leakage kontrolü
11. Kategori dağılımı kontrolü
12. Supervised miktar kontrolü
13. Python testleri (TokenizerWrapper, dataset loading, batch creation, masking, padding, target shift, train/validation, EOS alignment)
14. Matematik doğrulama kontrolü (Fraction)
15. Dataset yükleme kontrolü (corpus_totals_after_integration)
16. Model oluşturma kontrolü (weights_match_sqrt_token_distribution)
17. Checkpoint SHA-256 kontrolü (16 checkpoint)
18. Benchmark kontrolü (EXPANDED_BENCHMARK_90.jsonl, benchmark_90_report.json)

## Raporlar

- `QWEN38_TOKENIZER_MIGRATION_REPORT.md`
- `INTEGRATION_REPORT.md`
- `FINAL_DATA_READINESS_REPORT.md`
- `DATASET_AUDIT.md`

## Dikey (Vertical) bölüm

Bu dizin, K3 Veri Geliştirme Aşaması'nın "Model Hazırlık → Veri Hazırlık → Test → Rapor" dikey akışını içerir.

## Kısıtlamalar

- Model eğitimi başlatılmıyor.
- Optimizer step çalıştırılmıyor.
- Checkpoint oluşturulmuyor/değiştirilmemektedir.
- Eski checkpoint'ler (VOCAB_SIZE=151669) korunuyor; yeni model ile yüklEnmemektedir.
- Ana veri seti yedeklenmeden üzerine yazılmamaktadır.
- Kalitesiz veri ile 740.000 supervised token hedefi doldurulmamaktadır.

## Notlar

- **config.py** VOCAB_SIZE=248077, EOS=248046, BOS=248045 olmalıdır (şu an 151669).
- **Model** yeni VOCAB_SIZE ile yeniden oluşturulmalıdır.
- **Ana dataset.json** yeniden tokenize edilmelidir (şu an stage_id: 8150259-151669).
- **Testler** VOCAB_SIZE uyumsuzluğu nedeniyle şu an PASS değil; yeni tokenizer ile yeniden çalışmalıdır.
