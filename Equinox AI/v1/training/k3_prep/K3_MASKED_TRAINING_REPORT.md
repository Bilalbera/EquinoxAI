# EquinoxAI K3 Masked Training — Rapor

Tarih: 2026-12-01
Durum: **Eğitim tamamlandı (1000/1000 adım), gerçek GPU ölçümleriyle raporlandı.**
Eğitim, kullanıcının açık onayıyla, `K3_TRAINING_READINESS_REPORT.md` planına göre
çalıştırıldı. Başarı uydurulmadı; tüm sayılar log ve checkpoint ölçümlerinden alındı.

---

## 1. Özet

| Alan | Değer |
|---|---|
| Cihaz | NVIDIA GeForce RTX 5060 Ti, CUDA 13.4, PyTorch 2.15.0+cu134 |
| Hassasiyet | BF16 (AMP) |
| Model | 96.569.856 parametre, `MAX_SEQ_LEN=1000`, vocab 151.669 |
| Başlangıç | `equinoxai_k3_refined_best.pt` (step 100) |
| Başlangıç SHA-256 | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` (doğrulandı) |
| Adım | 1000 / 1000 |
| Süre | 1686,13 sn (~28 dk) |
| Tepe GPU belleği | 5,02 GB |
| En iyi makro validation loss | **4,7816** (step 200) |
| Son (step 1000) makro validation loss | 4,8261 |
| Yeni checkpoint'ler | `equinoxai_k3_masked.pt` (step 1000), `equinoxai_k3_masked_best.pt` (step 200) |
| Eski checkpoint'ler | **Değişmedi** (10/10 SHA-256 aynı) |

---

## 2. Başlatma öncesi düzeltmeler (gerçek, log ile kanıtlı)

Onaylanan plan uygulanırken iki gerçek engel bulundu; ikisi de düzeltildi ve
regresyon testi eklendi. İlk deneme bu nedenlerle **checkpoint yazmadan** durdu.

### 2.1 EOS uyumsuzluğu (151643 → 151645)

`training/train.py`, dataset EOS'unu
`token_to_id(" ") or token_to_id("<|endoftext|>")` ifadesiyle **151643** seçiyordu.
`chat_format`, sohbet hattı, üretim ve tüm testler ise **151645** (``)
kullanıyor. Onaylanan plan `` = 151645 diyordu.

Düzeltme: `eos_token_id=chat_eos_token_id(tokenizer)`.
Kanıt: eğitim logundaki dataset özeti yeni önbellek kimliği
(`f90e44a325fe146b`) ile üretildi; yeni checkpoint'lerin her belgesi 151645 ile
bitiyor (testler).
Regresyon: `test_k3_refinement.py::test_training_stage_uses_chat_eos`.

### 2.2 `total_steps` kullanımdan önce atanmıyordu

İlk başlatma denemesi:

```
File "training/train.py", line 542, in main
    benchmark_schedule = ... benchmark_steps(start_step, total_steps, ...)
UnboundLocalError: cannot access local variable 'total_steps'
```

`total_steps`, benchmark zamanlamasından **sonra** atanıyordu. İfade sırası
düzeltildi (`total_steps = start_step + run_steps` önce). İlk deneme eğitim
döngüsüne girmeden çöktü; hiçbir checkpoint yazılmadı (doğrulandı).
Regresyon: `test_training_benchmark_integration.py::test_total_steps_defined_before_benchmark_schedule`.

### 2.3 Başlatma komutu (fiilen çalıştırılan)

```bash
cd "Equinox AI/v1"
PYTHONIOENCODING=utf-8 python training/train.py \
  --data training/dataset.json \
  --init-from training/checkpoints/equinoxai_k3_refined_best.pt \
  --checkpoint training/checkpoints/equinoxai_k3_masked.pt \
  --steps 1000 --eval-every 100 --eval-batches 100 \
  --patience 8 --benchmark-every 100
```

Log: `training/k3_prep/k3_masked_train.log`
Benchmark JSON'ları: `training/k3_prep/refinement_benchmarks/benchmark_step0{100..900}.json`

---

## 3. Onaylanan ayarların uygulanışı

| Ayar | Plan | Uygulanan (log/checkpoint) |
|---|---|---|
| LR | 2e-4 | 2e-4 (warmup sonunda LR 0.00020000) |
| Optimizer | AdamW | AdamW, `weight_decay=0.01`, `fused=True` |
| Warmup | 100 adım | Lineer; step 1 LR 4e-6 → step 100 LR 2e-4 |
| Scheduler | Cosine | Cosine, `LR horizon: 1000` |
| Maks adım | 1000 | 1000 (`Final step: 1000`) |
| Validation | Her 100 adım | 100,200,…,1000 (10 değerlendirme) |
| Benchmark | Her 100 adım | 9 benchmark (100–900) |
| Early stopping | patience 8 | 8/8'e step 1000'de ulaştı |
| Best model | macro validation loss | `equinoxai_k3_masked_best.pt` (step 200) |
| Batch | 2 × 8 | Etkin 16 dizi/adım |
| EOS-sonu pencere | 0.50 | `EOS_BOUNDARY_FRACTION=0.50` |

Dataset (log): 7 kategori, `invalid_documents=0`, `source_count=24`,
train belgeleri 834, validation 100; qa_chat 128 train + 11 validation = 139.
EOS düzeltmesi nedeniyle yeni token önbelleği kullanıldı.

---

## 4. Eğitim metrikleri (her 100 adım)

| Adım | Train loss | Overall val loss | **Macro val loss** | Not |
|---:|---:|---:|---:|---|
| 100 | 3,0844 | 4,7518 | 4,7964 | ilk best |
| 200 | 3,4044 | **4,7324** | **4,7816** | **en iyi (best checkpoint)** |
| 300 | 3,5590 | 4,7305 | 4,7861 | iyileşme yok (1/8) |
| 400 | 2,6775 | 4,7406 | 4,8019 | 2/8 |
| 500 | 3,3576 | 4,7453 | 4,8112 | 3/8 |
| 600 | 2,4934 | 4,7441 | 4,8102 | 4/8 |
| 700 | 2,8391 | 4,7508 | 4,8232 | 5/8 |
| 800 | 3,2309 | 4,7544 | 4,8267 | 6/8 |
| 900 | 3,0456 | 4,7540 | 4,8275 | 7/8 |
| 1000 | 2,8271 | 4,7528 | 4,8261 | 8/8, maks adım |

Yorum: makro validation kaybı yalnızca ilk 200 adımda iyileşti; sonrasında
train loss düşerken validation kaybı arttı → **overfitting**. Early stopping
kriteri 1000. adımda 8/8'e ulaştı; çalışma zaten maksimum adımda bittiği için
erken durdurma ayrıca kesmedi. Best checkpoint doğru seçimle step 200'de kaldı.

### 4.1 Step 200 kategori bazlı validation (best checkpoint)

| Kategori | Loss | Perplexity | Accuracy | Token |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 4,1311 | 62,25 | 26,896% | 200.000 |
| coding_programming | 5,8340 | 341,7 | 22,096% | 200.000 |
| mathematics_logic | 4,1629 | 64,26 | 30,453% | 200.000 |
| science_technology | 4,2743 | 71,83 | 25,872% | 200.000 |
| qa_chat | 4,1741 | 64,98 | 33,156% | 145.915 |
| technical_explanations | 4,5639 | 95,96 | 25,114% | 200.000 |
| english_other_languages | 6,3310 | 561,7 | 16,644% | 200.000 |

---

## 5. Generation benchmark (her 100 adım)

| Adım | raw | sampling | meaningful | eos | digit oranı | repeat | Süre |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1/18 | 1/18 | 11 | 2 | 0,071 | 0,494 | 33,2 sn |
| 200 | 2/18 | 2/18 | 8 | 2 | 0,102 | 0,489 | 29,5 sn |
| 300 | 0/18 | 0/18 | 6 | 0 | 0,119 | 0,465 | 33,1 sn |
| 400 | 0/18 | 0/18 | 4 | 2 | 0,034 | 0,429 | 28,7 sn |
| 500 | 0/18 | 0/18 | 6 | 3 | 0,134 | 0,551 | 32,2 sn |
| 600 | 0/18 | 0/18 | 3 | 0 | 0,022 | 0,393 | 31,9 sn |
| 700 | 0/18 | 0/18 | 5 | 4 | 0,084 | 0,340 | 29,9 sn |
| 800 | 0/18 | 0/18 | 6 | 2 | 0,159 | 0,477 | 31,5 sn |
| 900 | 0/18 | 0/18 | 6 | 2 | 0,094 | 0,403 | 30,5 sn |

Yorum: benchmark başarısı bu eğitimde **düşük ve dalgalı** (en iyi 2/18).
Masked loss eğitimi görev başarısını garanti etmiyor; cevaplar hâlâ dilbilgisel
olarak bozuk. Bu, raporun en önemli sınırlamasıdır.

---

## 6. Başlangıç checkpoint'i ile gerçek karşılaştırma

Aynı sabit 100 validation penceresi, aynı dataset (seed 42), BF16, batch 2;
`category_macro_metrics(windows=100, batch_size=2)` ile ölçüldü:

| Checkpoint | Adım | Overall val loss | Macro val loss | Accuracy |
|---|---:|---:|---:|---:|
| `equinoxai_k3_refined_best.pt` (başlangıç) | 100 | 4,748123 | 4,787083 | 25,08% |
| **`equinoxai_k3_masked_best.pt`** | **200** | **4,732392** | **4,781625** | **25,43%** |
| `equinoxai_k3_masked.pt` | 1000 | 4,752799 | 4,826068 | 26,36% |

- En iyi masked checkpoint, başlangıca göre makro kaybı **0,005458** azalttı
  (~%0,11) ve overall kaybı **0,015731** azalttı. **Kazanç marjinaldir.**
- Step 1000 checkpoint'i makroda başlangıçtan **daha kötü** (4,8261); bu yüzden
  kullanılmamalı. Doğru seçim `equinoxai_k3_masked_best.pt`.
- Eğitim logundaki step 200 makro değeri (4,7816) bu ölçümle birebir aynı →
  doğrulama pencereleri deterministik ve ölçüm tutarlı.

---

## 7. Checkpoint bütünlüğü (eğitim sonrası yeniden doğrulama)

Eski 10 checkpoint'in tamamı eğitim öncesi değerlerle **aynı**; mtime'ları
Nov 28–30'da kaldı. Hiçbiri değiştirilmedi, silinmedi, üzerine yazılmadı.

| Dosya | SHA-256 | Durum |
|---|---|---|
| `equinoxai.pt` | `0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14` | Değişmedi |
| `equinoxai_best.pt` | `9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009` | Değişmedi |
| `equinoxai_k1_2000.pt` | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` | Değişmedi |
| `equinoxai_k1_best.pt` | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | Değişmedi |
| `equinoxai_k2.pt` | `646985dc26f9238f8838d0a57cccad21d0c36c29e454eb02d5212ebe3cda8ad8` | Değişmedi |
| `equinoxai_k2_best.pt` | `7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8` | Değişmedi |
| `equinoxai_k3.pt` | `573ef713c23a85d782abb9ca83aeca042922935654488023ff838b5ee1c8ef22` | Değişmedi |
| `equinoxai_k3_best.pt` | `659e4e6ecea82494ed6733358e2354630d37b0ae5c34ad4dbc2a342669f642e7` | Değişmedi |
| `equinoxai_k3_refined.pt` | `ee3c5e3a1839f440092f94696535d2c1d02c6eecf5a87563b1bff780dae5be98` | Değişmedi |
| `equinoxai_k3_refined_best.pt` | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` | Değişmedi (başlangıç) |

Yeni dosyalar:

| Dosya | Boyut (bayt) | SHA-256 | Step |
|---|---:|---|---:|
| `equinoxai_k3_masked.pt` | 1.158.957.167 | `67957b1d6e79fc6ffc02afcbe8ccf6ab2d74d05973df69c3cf9131c5cb62fcc7` | 1000 |
| `equinoxai_k3_masked_best.pt` | 1.158.958.707 | `2ac7b7cfdb431defd7cce531f682cd46720eb748a2869f1e6b3ab855c602442d` | 200 |

Checkpoint içerikleri: `macro_val_loss`, `best_macro_val_loss`, optimizer,
scheduler, scaler, RNG ve config alanları mevcut; ağırlıklar sonlu
(`all_weights_finite: true`).

---

## 8. Kod ve test durumu

Eğitim sırasında modele/veri setine/tokenizer'a dokunulmadı; yalnızca iki
başlatma hatası düzeltildi (§2). Eğitim sonrası tam paket:

```
170 passed, 1614 subtests passed in 127.84s
```

Yeni regresyon testleri:
- `test_k3_refinement.py::test_training_stage_uses_chat_eos`
- `test_training_benchmark_integration.py::test_total_steps_defined_before_benchmark_schedule`

---

## 9. Sınırlamalar ve riskler

1. **Marjinal kazanç.** Masked eğitim makro validation kaybını yalnızca ~%0,11
   iyileştirdi; bu, gürültü seviyesine yakın olabilir. Tek seed, tek koşu.
2. **Overfitting.** 200. adımdan sonra validation kötüleşti; 1000 adım bu veri
   ve LR için fazla. Gelecek koşu 200–300 adım veya daha düşük LR ile
   sınırlandırılmalı.
3. **Generation kalitesi düşük.** Benchmark 0–2/18; loss iyileşmesi görev
   başarısına yansımadı. Masked eğitim tek başına üretim kalitesini çözmedi.
4. **Karşılaştırma tek validation seti.** Tüm sayılar aynı 100 sabit pencereye
   ait; held-out başka bir setle doğrulanmadı.
5. **`equinoxai_k3_masked.pt` kullanılmamalı.** Makroda başlangıçtan kötü;
   yalnızca son durum/arşiv olarak duruyor.
6. **EOS düzeltmesi veri rejimini değiştirdi.** Önceki K3 koşuları 151643 ile
   eğitilmişti; bu koşu 151645 kullanıyor. Karşılaştırma bu farkı içeriyor.

---

## 10. Sonuç

```
K3 MASKED TRAINING: COMPLETED (1000/1000)
BEST: equinoxai_k3_masked_best.pt (step 200, macro 4.7816)
START: equinoxai_k3_refined_best.pt (macro 4.7871)
DELTA: -0.0055 macro (marginal improvement)
OLD CHECKPOINTS: 10/10 UNCHANGED
TESTS: 170 passed
```
