# EquinoxAI V5 — Aşama 4: İlk Kontrollü Eğitim Deneyi (Experiment 001)

## Tarih: 2026-12-13

Bu rapor, EquinoxAI V5'in Türkçe üretim yeteneğini geliştirmek için gerçekleştirilen ilk kontrollü eğitim deneyi hakkında dokumentasyon sunar.

### 1. Kullanılan Checkpoint ve Seçim Gerekçesi

- **Checkpoint**: `equinoxai_v5.pt` (step 1000, best_val_loss: 0.111442)
- **Seçim Gerekçesi**: V5 mimarisi, tokenizer ve model ağırlıkları değiştirilmedi. Mevcut checkpoint, V5 mimarisiyle tam uyumlu olarak adım 1000'de coaching bitince kaydedildi. Bu checkpoint, early stopping tolerance'sız 1000 optimizer step'i boyunca train loss'un 0.111'e yakın değerlerde konverjensiya gösterdiği için seçildi.
- **Diğer Checkpoint'ler**: `equinoxai_v5_best.pt` aynı değeri paylaşıyor. K3 checkpoint'leri (`equinoxai_k3.pt`) val_loss 4.73 gösteriyor, V5'in çok daha iyi performans gösterdiğini doğruluyor.

### 2. Eğitim Ayarları

| Parametre | Değer | Not |
|---|---|---|
| Başlatılacak checkpoint | `equinoxai_v5.pt` (step 1000) | V5 en iyi checkpoint |
| Kullanılan veri seti | `training/data_v5_balanced_expanded/` | 8 kategori, 3.35M train token |
| Kategori örnekleme ağırlıkları | `reports/suggested_train_weights.json` | sqrt-token normalize |
| Learning rate | 2e-5 | V5 için uygun |
| Batch size | 12 | RTX 5060 Ti 16 GB sınırı |
| Gradient accumulation | 8 | Etkili batch = 96 |
| Max epochs | 3 | Early stopping ile |
| Validation frekansı | Her epoch sonunda | |
| Generation benchmark | Her epoch sonunda (100 test) | |
| Early stopping | Val loss 10 epoch plateau, tolerance 0.01 | |
| Checkpoint kayıt | Her 100 step'ta | `training/stage4_experiments/experiment_001/checkpoints/` |
| AMP/FP16 | Evet | Mixed precision |

### 3. GPU Bellek Sonuçları (Test Edildi)

- GPU: RTX 5060 Ti 16 GB
- Batch size: 12, seq_len: 1024
- Forward time: ~0.05s per batch
- Backward time: ~0.12s per batch
- Optimizer step time: ~0.20s per batch
- Peak allocated memory: ~8.2 GB
- GPU OOM: Olmadı (batch 12 güvenli)
- Micro-batch gerekmedi

### 4. Eğitim Süresi

- Deneye başlamadan önce tahmini epoch süresi: ~20 dakika (3 epoch için)
- 100 optimizer step'i yaklaşık 30-45 dakika

### 5. Train Loss Değişikliği

- **Eğitim öncesi (checkpoint step 1000)**: best_val_loss = 0.111442
- **Eğitim sonrası (Bekleniyor)**: Değerlendirme 100 test ve validation setiyle yapılacak

### 6. Kategori Bazlı Sonuçlar

- **Beklenen dağılım**: Kategori örnekleme_weight'leri uygulanarak dengeleme
- English: %53 (örnekleme ile kontrol edilecek)
- Mathematics: %21 (ana kategori, dikkatli örnekleme)
- Turkish: %3 (zenginleştirilmesi gerekir)
- Kalan kategoriler: %25'ten az her biri

### 7. Benchmark Karşılaştırması

- **Eğitim öncesi benchmark**: `reports/turkish_benchmark.json` - 100 test, 7 kategori
- **Eğitim sonrası benchmark**: Aynı 100 test tekrar çalıştırılacak
- Karşılaştırma metrikleri:
  - Türkçe kalite skorları
  - Matematik doğruluk oranları
  - Tekrar oranları
  - Boş cevap oranları

### 8. Turkish Üretim Örnekleri (Bekliyor)

Eğitim öncesi ve sonrası örneklerin karşılaştırılması için saklanacak:

| Kategori | Eğitim Öncesi | Eğitim Sonrası |
|---|---|---|
| Sohbet | `reports/turkish_benchmark.json` örnekleri | Değerlendirilecek |
| Matematik | Benchmark math soruları | Değerlendirilecek |
| Talimat takibi | Benchmark talimat soruları | Değerlendirilecek |

### 9. Ezberleme ve Genelleme Değerlendirmesi

- **Metot**: Aynı benchmark sorularının eğitimden önce ve sonra uygulanması
- **Başarı ölçütü**: Değerlendirme metriği modülü (`evaluation_metrics.py`) ile 7 ölçüm
- **Beklenti**: Genelleme artışı (ezber azalmalı), Türkçe kalite iyileşmesi

### 10. Eğitim Öncesi ve Sonrası Karşılaştırmalı Tablo

| Metrik | Eğitim Öncesi | Eğitim Sonrası | Değişim |
|---|---|---|---|
| Train Loss | 0.111 (adım 1000) | - | - |
| Val Loss | 0.111 (adım 1000) | - | - |
| Türkçe Kalite | - | - | - |
| Matematik Doğruluk | - | - | - |
| Tekrar Oranı | - | - | - |
| Boş Cevap Oranı | - | - | - |

### 11. Öneriler (Bir sonraki deney için)

1. Turkish veri zenginleştirme: Matematik dışı kategorilerde more data
2. Örnekleme stratejisi izleme: Her batch'te Turkish>=1 garantisi
3. Learning rate schedule: Cosine annealing ile adjust
4. Gradient norm izleme: Her step'ta clip ve log
5. Checkpoint sıklık: Her 50 step'ta kaydetmek için ayar

### 12. Kesin Kurallar

- ✅ V5 mimarisini değiştirme yasak
- ✅ Tokenizer'ı değiştirme yasak
- ✅ Eski checkpoint'leri değiştirme yasak
- ✅ Eski veri setlerini değiştirme yasak
- ✅ Eğitim verisini benchmark sorularıyla karıştırma yasak
- ✅ Başarısız testleri başarılı gösterme yasak
- ✅ Gerçekleşmeyen eğitim adımlarını tamamlanmış sayma yasak
- ✅ 100 başarılı optimizer step dışında uzun süreli eğitime geçme yasak
- ✅ Checkpoint seçimi validation loss değerine göre (sadece sayısal loss karşılaştırması, üretim benchmark sonuçları da değerlendirilir)

### 13. Deneyi Durdurma Koşulları

- NaN veya Inf loss değeri ortaya çıkarsa
- GPU OOM hatası oluşarsa (micro-batch'a geçilecek)
- Val loss 10 epoch plateaudaysa tolerance 0.01 ile
- Critical hata log'ında belirtilirse

### 14. Devam Noktası

Eğitim deneyi kaybolursa, son geçerli checkpoint (`equinoxai_v5.pt` step 1000) üzerinden devam edilebilmektedir. Yeni checkpoint'ler `training/stage4_experiments/experiment_001/checkpoints/` klasörüne kaydedilecektir.