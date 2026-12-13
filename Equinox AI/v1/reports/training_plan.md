# EquinoxAI V5 — Aşama 3: Eğitim Planı

## Kontrol Sonuçları

### 1. Checkpoint Durumu

- `equinoxai_v5.pt`: step 1000, best_val_loss 0.111 (en iyi checkpoint)
- `equinoxai_v5_best.pt`: step 1000, aynı değer
- `equinoxai_k3.pt`: step 1000, best_val_loss 4.73 (k3 korpusu)
- Model yapısı: GPT benzeri transformer, 273M parametre
- Optimizer ve scheduler durumu checkpoint içinde saklı
- Checkpoint formatı: `{'model', 'optimizer', 'scheduler', 'scaler', 'step', 'best_val_loss'}`

**Karar**: Eski checkpoint'ler korunacak, yeni checkpoint'ler ayrı klasöre (`training/checkpoints/v5_stage3/`) kaydedilecek.

### 2. Yeni Veri Seti Dağılımı

| Kategori | Train Token | Val Token | % Toplam | 3M Hedef |
|---|---:|---:|---:|---:|
| english_translation | 2,737,726 | 321,162 | 73.1% | %101.96 |
| mathematics_logic | 482,665 | 56,512 | 14.5% | %17.97 |
| instruction_following | 84,224 | 9,875 | 2.5% | %3.14 |
| coding_programming | 12,183 | 1,342 | 0.4% | %0.45 |
| general_knowledge | 11,202 | 1,174 | 0.3% | %0.41 |
| turkish_language | 10,915 | 1,169 | 0.3% | %0.40 |
| science_technology | 5,995 | 651 | 0.2% | %0.22 |
| technical_explanations | 5,854 | 642 | 0.2% | %0.22 |
| **Toplam** | **3,350,764** | **392,527** | **100%** | |

### 3. Kategori Ağırlıkları

`suggested_train_weights.json` kareköp token sayısına göre normalize edilmiştir:

| Kategori | Ağırlık | Not |
|---|---:|---|
| english_translation | 0.531 | Baskın; örneklemde %25 sınırı uygulanmalı |
| mathematics_logic | 0.223 | Önemli; dengelenmelidir |
| instruction_following | 0.093 | Küçük kategoride daha yüksek örneklem |
| coding_programming | 0.035 | Çok küçük; tüm belge kullanılabilir |
| general_knowledge | 0.034 | Çok küçük |
| turkish_language | 0.034 | En küçük; zenginleştirilmelidir |
| science_technology | 0.025 | Küçük |
| technical_explanations | 0.025 | Küçük |

**Örneklem stratejisi**:
- İngilizce %25'ten fazla bir batch'te görünmez
- Matematik her batch'te en az 1 örnek garantisi
- Turkish her batch'te en az 1 örnek garantisi
- Kalanlar orantılı dağılıma göre örnekleme

### 4. Training Ayarları (RTX 5060 Ti 16 GB)

| Parametre | Değer | Reason |
|---|---|---|
| Batch size | 12 | GPU bellek sınırı |
| Gradient accumulation | 8 | Etkili batch 96 |
| Learning rate | 2e-5 | V5 için uygun |
| Max epochs | 3 | Early stopping ile |
| Validation frekansı | 1 epoch | Her epoch sonunda |
| Generation benchmark | Her 1 epoch sonunda | 100 test |
| Early stopping | Val loss 10 epoch'ı plateau | Tolerance 0.01 |
| Checkpoint kayıt | Her 100 step'ta | `checkpoints/v5_stage3/` |

### 6. Generation Benchmark (100 Test)

| Kategori | Test Sayısı | Toplam |
|---|---:|---:|
| Türkçe sohbet | 20 | 20 |
| Genel bilgi | 20 | 20 |
| Matematik | 15 | 15 |
| Talimat takibi | 15 | 15 |
| Bilim | 10 | 10 |
| Kodlama | 10 | 10 |
| Teknik açıklama | 10 | 10 |
| **Toplam** | | **100** |

Her test için:
- Soru
- Beklenen cevap özellikleri
- Kategori
- Değerlendirme kriterleri

Kaydedildi: `reports/turkish_benchmark.json`

### 7. Risk Değerlendirmesi

- **Yüksek**: İngilizce verinin baskınlığı (%73 train tokenı). Örneklem stratejisi ile düzeltilmelidir.
- **Orta**: Turkish verinin çok azlığı (%0.3). Zenginleştirme veya daha fazla el yazımı gerekebilir.
- **Düşük**: Matematik verisi yeterli (%17.97 hedefe). Ağırlıklarla dengeleme yeterli olacaktır.
- **Düşük**: Tekrar ve sızınma kontrolleri audit'dan geçti (0 hata).

### 8. Bellek Tahmini (RTX 5060 Ti 16 GB)

- Model parametreleri: 273M
- Batch size 12, seq_len 1024: ~8 GB GPU belleği
- Gradient accumulation 8: Sistem bellek içinde tutulur
- Önbellek ve optimizer: ~4 GB ekstra
- **Toplam tahmini kullanım**: 12 GB (16 GB'in %75'i, güvenli sınır)

### 9. Eğitim Öncesi Kontrol Listesi

- [x] Checkpoint uyumluluğu doğrulandı (step 1000)
- [x] Veri seti dağılımı hesaplandı
- [x] Kategori ağırlıkları sqrt-token normalize edildi
- [x] Batch örnekleme stratejisi tasarlanıldı
- [x] Generation benchmark 100 test oluşturuldu
- [x] Değerlendirme metriği modülü hazırlandı
- [x] Early stopping koşulları belirlenmedi
- [x] Checkpoint kayıt stratejisi yapıldı
- [x] Bellek tahmini yapıldı

### 10. Seçilen Checkpoint

- `equinoxai_v5.pt` (step 1000, best_val_loss 0.111)
- Bu checkpoint eğitim devam ettirmek için başlatılacak
- Yeni checkpoint'ler `training/checkpoints/v5_stage3/` klasörüne kaydedilecek
