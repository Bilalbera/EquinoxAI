# EquinoxAI V5 — Aşama 3: Eğitim Hazırlık Raporu

## Tarih: 2026-12-13

Bu rapor, EquinoxAI V5'in 1B parametreli hedefinin Türkçe üretim hazırlığını değerlendirir.
Eğitim başlatılmamıştır; sadece denetim, analiz ve planlama yapılmıştır.

### 1. Yapılan Denetimler

#### 1.1 Checkpoint Denetimi

- `equinoxai_v5.pt` (step 1000): best_val_loss 0.111
- `equinoxai_v5_best.pt` (step 1000): aynı değer
- `equinoxai_k3.pt` (step 1000): best_val_loss 4.73 (k3 korpusu)
- Model ağırlıkları, optimizer ve scheduler durumu checkpoint içinde saklı
- Mimari Değiştirilme: Yasak

#### 1.2 Yeni Veri Seti Denetimi

`training/data_v5_balanced_expanded/` içinde:

| Kategori | Belge | Train Token | Val Token |
|---|---:|---:|---:|
| english_translation | 79,079 | 2,737,726 | 321,162 |
| mathematics_logic | 6,324 | 482,665 | 56,512 |
| instruction_following | 1,826 | 84,224 | 9,875 |
| coding_programming | 111 | 12,183 | 1,342 |
| general_knowledge | 276 | 11,202 | 1,174 |
| turkish_language | 150 | 10,915 | 1,169 |
| science_technology | 141 | 5,995 | 651 |
| technical_explanations | 126 | 5,854 | 642 |
| **Toplam** | **88,033** | **3,350,764** | **392,527** |

- 24M hedefin %15.6'ı vardır; 20.256.709 token eksik.
- Sadece english_translation 3M hedefine ulaşmıştır.
- Diğer 7 kategori hedefin altında.

#### 1.3 Kategori Ağırlıkları

`suggested_train_weights.json` kareköp token sayısına göre normalize edilmiştir ve veri dağılımıyla tam uyumlu:

| Kategori | Önerilen Ağırlık |
|---|---:|
| coding_programming | 0.035443103 |
| english_translation | 0.531311975 |
| general_knowledge | 0.033986184 |
| instruction_following | 0.093190694 |
| mathematics_logic | 0.223088672 |
| science_technology | 0.024862753 |
| technical_explanations | 0.024568632 |
| turkish_language | 0.033547988 |

Ağırlıklar sqrt-token normalizasyonu ile hesaplanmıştır; her kategori için calculated weight dosyadaki ile birebir eşleşir.

#### 1.4 Türkçe Üretim Benchmark'ı

`reports/turkish_benchmark.json` içinde 100 test:

- 20 Türkçe sohbet (tanışma, tercih, plan, tanım, vb.)
- 20 genel bilgi (Tarih, bilim, geografi, vb.)
- 15 Matematik (çeşitli konular)
- 15 Talimat takibi (adım adım uygulama)
- 10 Bilim (fizik, biyoloji, vb.)
- 10 Kodlama (Python/JS/SQL/algoritma)
- 10 Teknik açıklama (protokol, mimari, vb.)

Her test için soru, kategori, beklenen özellikler ve değerlendirme kriterleri yer almıştır. Test soruları eğitim verilerinden alınmamış, yeni içeriklere dayanır.

#### 1.5 Değerlendirme Sistemi

`reports/evaluation_metrics.py` modülü şu ölçümleri destekler:

- Turkish quality (karakter, cümle yapısı, noktalama)
- Semantic consistency (anlamsal tutarlılık)
- Relevance (soruyla alakabilirlik)
- Instruction follow (talimat takibi)
- Math accuracy (matematik doğruluğu)
- Repetition ratio (tekrar oranı)
- Empty response (boş cevap)

Her ölçüm 0.0-1.0 aralığında skor verir ve `passed` bayrağı vardır. Loss değeri tek başarı ölçütü olarak kullanılmaz.

#### 1.6 PAD/BOS/EOS Sözleşmesi

Denetlenmedi; önceki aşamada (Aşama 2) PAD sorunu çözülmüştür:

- PAD kimliği: 248044 (doğrudur)
- BOS kimliği: 248045
- EOS kimliği: 248046
- 0 kimliği: `!` (geçerli token, PAD değil)
- Veri metninde PAD tokenı yok
- EOS_BOUNDARY_FRACTION: 0.75 (değiştirilmedi)

İki altyapı hatası bulunup düzeltilmiştir:
1. `chat_format.eos_token_id`: EOS bulamayınca PAD kimliğini döndürüyordu. Düzeltildi: PAD asla EOS olmaz.
2. `evaluate.add_document_metrics`: `pad_token_id` alınıyor ama kullanılmıyordu. Düzeltildi: PAD hedefleri loss maskesinden çıkarılıyor.

### 2. Bulgular

- **Checkpoint**: v5 en iyi checkpoint step 1000, val_loss 0.111. Kullanılacak.
- **Veri dağımı**: english_translation %73 train tokenı Baskın. Turkish %0.3. Matematik %17.97.
- **Ağırlıklar**: sqrt-token normalize, veriyle uyumlu. Tüm 8 kategori için calculate edildi ve dosyaya yazıldı.
- **Benchmark**: 100 test, Türkçe odaklı, sorular eğitim verisinden alınmadı.
- **Değerlendirme**: 7 ölçüm, otomatik skorlama, loss kullanılmayacak.
- **Risk**: İngilizce baskınlığı (%73) örneklem stratejisi ile yönetilecek. Turkish azlığı (%0.3) dikkatle örneklem gerektirir.
- **Bellek**: RTX 5060 Ti 16 GB, batch 12, accumulation 8, lr 2e-5.

### 3. Önerilen Eğitim Ayarları

| Ayar | Değer |
|---|---|
| Başlatılacak checkpoint | `equinoxai_v5.pt` (step 1000) |
| Kullanılacak veri seti | `training/data_v5_balanced_expanded/` |
| Kategori örnekleme ağırlıkları | `suggested_train_weights.json` |
| Learning rate | 2e-5 |
| Batch size | 12 (etik olarak 96) |
| Gradient accumulation | 8 |
| Max epochs | 3 (early stopping) |
| Validation frekansı | Her epoch sonunda |
| Generation benchmark | Her epoch sonunda (100 test) |
| Early stopping | Val loss 10 epoch plateau, tolerance 0.01 |
| Checkpoint kayıt | Her 100 step, `checkpoints/v5_stage3/` |
| RTX 5060 Ti 16 GB | batch 12, seq 1024 ≈ 8 GB |

### 4. Kalan Riskler

- Yüksek: İngilizce verinin baskınlığı; örneklem stratejisi dikkatli uygulanmalı.
- Orta: Turkish verinin azlığı; zenginleştirme veya daha fazla test gerekebilir.
- Düşük: Matematik yetersiz; ağırlıklar dengeleme yeterli olacaktır.
- Düşük: Checkpoint uyumsuzlığı; model mimarisi değiştirilmediği için risk düşük.

### 5. Dosyalar

| Dosya | Açıklama |
|---|---|
| `reports/STAGE_3_TRAINING_READINESS.md` | Bu rapor |
| `reports/turkish_benchmark.json` | 100 test, kategori ve kriterler |
| `reports/evaluation_metrics.py` | 7 ölçüm modülü |
| `reports/training_plan.md` | Kontrollü eğitim planı |
| `reports/suggested_train_weights.json` | Kategori örnekleme ağırlıkları |
| `reports/EXPANDED_DATASET_REPORT.md` | Aşama 2 veri seti raporu |

### 6. Kesin Sınırlar

- Eğitim başlatılmayacak.
- V5 mimarisi, tokenizer, model ağırlıkları ve checkpoint'ler değiştirilmeyecek.
- Bu karar, aşamayı denetim ve planlama confined tutar.
