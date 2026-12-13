# EquinoxAI 1.0 — K2 Son Hazırlık Raporu

Tarih: 29 Kasım 2026
Kapsam: tekilleştirme, makro validation loss, LR scheduler, veri büyütme planı,
K2 eğitim planı, testler ve bütünlük kontrolü.

> **Eğitim başlatılmadı. Checkpoint oluşturulmadı/değiştirilmedi. Model
> ağırlıkları değiştirilmedi.** K2 eğitimi kullanıcı onayı bekliyor.

## 1. Kodlama veri seti tekilleştirme

### Yöntem

- Aynı kaynak URL'ye ait belgeler gruplandı (9 grup).
- `coding_python_advanced.jsonl` (yeni parçalar) **kanonik kopya** kabul edildi.
- Eski tam sayfa belgelerden yalnızca kanonik sette **birebir** bulunan
  paragraflar çıkarıldı.
- Eşleşme: yalnızca boşluk normalizasyonu, büyük/küçük harfe duyarlı,
  ≥40 karakter, `#` başlığı ve `Kaynak:` / `> Kaynak:` metadata'sı korunur.
- Yaklaşık benzerlik **kullanılmadı**; 0,90–0,99 benzerlikteki paragraflar
  (markdown backtick farkları) bilinçli olarak korundu.
- Orijinal dosyalar `training/k2_prep/backup_before_dedupe/` altına kopyalandı.
- Bütün kodlama satırlarına mevcut atamayı donduran `split` alanı eklendi:
  introduction + venv = validation; diğer 11 URL = train.

Araç: `training/dedupe_coding.py` (varsayılan kuru prova, `--apply` ile yazar).

### Sonuç

| Ölçüm | Değer |
|---|---:|
| Etkilenen URL grubu | 9 |
| Etkilenen belge | 9 |
| Kaldırılan paragraf | 437 |
| Paragraf bazında ölçülen kaldırılan token | 21.702 |
| Gerçek dataset token farkı | **24.583** |
| Kodlama öncesi token | 118.977 |
| Kodlama sonrası token | 94.394 |
| Kodlama token azalması | %20,66 |
| Belge sayısı (öncesi → sonrası) | 39 → 39 |
| Korunan benzersiz token (tüm korpus) | **1.586.946** |

Token farkının paragraf toplamından büyük olması, paragrafların tek tek
tokenize edilmesiyle birleşik metnin tokenizasyonu arasındaki sınır
etkisidir; gerçek dosya farkı 24.583'tür.

Belge bazında (öncesi → sonrası token):

| Belge | Paragraf | Token |
|---|---:|---:|
| Python'a gayri resmi giriş | 53 | 5.612 → 2.918 |
| Kontrol akışı araçları | 81 | 10.339 → 6.306 |
| Veri yapıları | 60 | 8.319 → 4.044 |
| Girdi ve çıktı | 35 | 6.044 → 3.967 |
| Hatalar ve istisnalar | 40 | 6.303 → 3.412 |
| Sınıflar | 78 | 8.855 → 5.642 |
| Standart kütüphane II | 37 | 4.296 → 2.063 |
| Sanal ortamlar ve paketler | 14 | 3.119 → 2.301 |
| Kayan noktalı aritmetik | 39 | 5.548 → 3.667 |

### İçerik bütünlüğü

- **437/437 kaldırılan paragraf kanonik metinde birebir mevcut.** Benzersiz
  içerik silinmedi.
- Başlık blokları korundu; hiçbir belge boşaltılmadı (en küçük belge 43
  paragraf).
- Kod blokları: komşu paragraf kaldırıldığında blok çıkarımı yeniden
  gruplandığı için toplam blok örneği 1.398 → 741'e düştü. Tek başına blok
  kümesinde görünmeyen 84 blok, gömülü olduğu paragrafın kanonikte birebir
  bulunmasıyla doğrulandı; **kaybolan benzersiz kod yok**.
- Kodlama bölmesi: train 34 / validation 5 belge; sızıntı 0.
- Validation URL'leri değişmedi: introduction + venv.

### Kalan tekrarlar (bilinçli)

`audit_k2.py` 2 paragraf grubu / 237 token bildiriyor:

1. **Kodlama, 79 token:** "Kontrol akışı araçları" ile bölüm 2/5 arasında
   yalnızca markdown backtick/`*` biçim farkı var; birebir olmadığı için
   silinmedi.
2. **Genel kültür, 158 token:** aynı belge içinde tekrar; kodlama kapsamı
   dışında ve bu turda dokunulmadı.

## 2. Makro validation loss

`training/evaluate.py::category_macro_metrics` sertleştirildi:

- Her kategori için ayrı loss/perplexity/accuracy/token sayısı.
- `macro_val_loss` = 7 kategori loss'unun **eşit** ortalaması.
- Kategori ağırlıkları validation'a uygulanmaz; validation doğal dağılımı
  kullanılır.
- Eksik kategori → `ValueError` (sessiz atlama yok).
- Herhangi bir kategori veya overall loss NaN/Inf → `ValueError`.
- Overall loss ayrıca raporlanır; best kriteri değildir.
- Dönen sözlüğe `categories` sayısı eklendi.

`training/train.py`:

- Best checkpoint artık `macro_val_loss` iyileşmesine göre seçiliyor.
- Checkpoint'e `macro_val_loss` ve `best_macro_val_loss` eklendi; eski
  `best_val_loss` alanı geriye uyumlu biçimde korunuyor.
- Her değerlendirmede kategori tablosu loglanıyor.
- `save_checkpoint` yeni alanları varsayılan `None` ile kabul ediyor; mevcut
  K1 checkpoint'leri okunmaya devam eder, dosyalara dokunulmadı.

## 3. Learning rate scheduler

`config.py`:

| Alan | Eski | Yeni |
|---|---:|---:|
| `SCHEDULER_TOTAL_STEPS` | 10.000 | **2.500** |
| `TRAIN_STEPS` | 10.000 | **2.500** |
| `WARMUP_STEPS` | (örtük 100) | **100** |
| `EVAL_EVERY` | (varsayılan) | **100** |
| `EARLY_STOPPING_PATIENCE` | (varsayılan) | **5** |

Doğrulanan LR eğrisi (gerçek `create_scheduler` ile 2.500 adım):

| Adım | LR |
|---:|---:|
| 0 | 3,00e-06 |
| 50 | 1,53e-04 |
| 100 | 3,00e-04 (tepe) |
| 500 | 2,80e-04 |
| 1.000 | 2,07e-04 |
| 1.500 | 1,11e-04 |
| 2.000 | 3,10e-05 |
| 2.499 | 1,29e-10 |

- Warmup sonrası monoton düşüş doğrulandı.
- Son adım < 1e-6.
- `scheduler.last_epoch` = 2.500; optimizer step ile senkron.
- K1'in 2.000. adımındaki ~2,74e-4 LR'sine karşılık yeni eğri ~3,10e-5
  (%89,7 düşüş); eski horizon 10.000'de düşüş yalnızca %8,8 idi.

## 4. Ağırlıkların yeniden hesaplanması

Tekilleştirme kodlama train token'ını 103.919 → 82.935'e düşürdüğü için
karekök-token ağırlıkları yeniden hesaplandı (toplam tam 1,0):

| Kategori | Eski | Yeni |
|---|---:|---:|
| turkish_general_knowledge | 0,226074 | 0,228860 |
| coding_programming | 0,114141 | 0,103225 |
| mathematics_logic | 0,040803 | 0,041306 |
| science_technology | 0,213006 | 0,215632 |
| qa_chat | 0,052683 | 0,053328 |
| technical_explanations | 0,140483 | 0,142215 |
| english_other_languages | 0,212810 | 0,215434 |

## 5. Korpus son durumu

- 872 belge, 22 dosya, 5.420.605 karakter.
- Toplam **1.586.946 token**: train 1.406.590 / validation 180.356 (%11,36).
- Kodlama validation: 5 belge / 11.459 token (%12,14).
- Sızıntı: 0; bozuk JSON: 0; U+FFFD: 0; mojibake: 0; boş belge: 0.
- 146 belge 1.000 token altında; aynı split içinde birleştirilerek kullanılıyor
  (mevcut davranış, hata değil).

## 6. Testler

| Kontrol | Sonuç |
|---|---|
| `test_dataset_quality.py` | **27 test OK** (25 → 27) |
| `test_k2_readiness.py` | **23 test OK** (20 → 23) |
| `test_remaining.py` | **8 test OK** |
| `verify_dataset.py` | exit 0 — "TEST BAŞARILI" |
| `audit_k2.py` | exit 0 |

Yeni testler:

- Tekilleştirme: 437 paragrafın tamamı kanonikte; benzersiz içerik ve başlıklar
  korunuyor; belge boşaltılmıyor; split 34/5 ve validation URL'leri sabit.
- Makro loss: eksik kategori `ValueError`; NaN loss `ValueError`.
- Scheduler: 2.500 adımda tepe 3e-4 @100, son LR < 1e-6, monotonluk,
  `last_epoch` senkronu.
- Checkpoint: `macro_val_loss`, `best_macro_val_loss` alanları ve eski
  alanların varlığı; kaydet/yükle round-trip.
- Mevcut testler güncellendi: korpus token toplamı 1.586.946.

Testler CPU'da ve sentetik verilerle çalıştı; gerçek eğitim başlatılmadı.

## 7. Değiştirilen dosyalar

| Dosya | Değişiklik |
|---|---|
| `config.py` | 2.500 adım horizon, warmup/eval/patience, yeni ağırlıklar |
| `training/train.py` | makro best seçimi, checkpoint alanları, `--init-from` |
| `training/evaluate.py` | katı makro hesaplama (eksik kategori/NaN/Inf) |
| `training/dedupe_coding.py` | **yeni** güvenli tekilleştirme aracı |
| `training/data/coding_programming/coding_python_01/02/03.jsonl` | 437 paragraf çıkarıldı, `split` eklendi |
| `tests/integration/test_dataset_quality.py` | +2 makro testi |
| `tests/integration/test_k2_readiness.py` | +3 test, token toplamı güncellendi |
| `training/K2_DATA_GROWTH_PLAN.md` | **yeni** veri büyütme planı |
| `training/K2_TRAINING_PLAN.md` | **yeni** K2 eğitim planı |
| `training/K2_FINAL_REPORT.md` | **yeni** bu rapor |
| `training/k2_prep/backup_before_dedupe/` | **yeni** orijinal yedekler |

Değişmeyenler: model mimarisi, tokenizer, `dataset.py`, `dataset.json`,
checkpoint dosyaları.

## 8. Checkpoint bütünlüğü

SHA-256 ve mtime'lar başlangıçla birebir aynı:

| Dosya | SHA-256 | mtime |
|---|---|---|
| `equinoxai.pt` | `0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14` | 2026-11-28 14:25:06 |
| `equinoxai_best.pt` | `9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009` | 2026-11-28 14:25:04 |
| `equinoxai_k1_2000.pt` | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` | 2026-11-28 16:26:49 |
| `equinoxai_k1_best.pt` | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | 2026-11-28 16:06:58 |

## 9. K2 eğitim yapılandırması

Ayrıntı: `training/K2_TRAINING_PLAN.md`.

- Başlangıç: `equinoxai_k1_best.pt`, **yalnızca ağırlıklar**.
- Yeni AdamW (3e-4, wd 0,01) + yeni 2.500 adımlık scheduler; K1
  optimizer/scheduler/scaler/RNG durumu taşınmaz.
- `--init-from` bu ayrımı uygular; `--resume` K2'de kullanılmaz.
- 2.500 adım × 16.000 token = 40M token (~28,4 epoch).
- 100 sabit pencere/kategori, doğal validation; best = makro loss.
- Çıktılar `equinoxai_k2.pt` / `equinoxai_k2_best.pt`; mevcut dosyalar korunur.

## 10. Veri büyütme planı

Ayrıntı: `training/K2_DATA_GROWTH_PLAN.md`. Özet boşluklar:

- JavaScript/TypeScript, async/await, pytest, dekoratör, type hint ve Türkçe
  açıklamalı uygulama örnekleri yok denecek kadar az.
- Matematik en küçük kategori (0,94%); koşullu olasılık/Bayes ve çözümlü
  problemler eksik.
- QA'da hedef `Kullanıcı:/EquinoxAI:` formatı hiç yok.
- Bilim/teknikte Türkçe özgün anlatım ve soru-cevap seyrek.

Öneri: öncelik sırasıyla +310.000 token (P0: JavaScript, test kültürü, QA
formatı). Kaynak uydurma yok; lisans/URL doğrulaması, çalıştırılabilir kod,
QA eşleşmesi ve dil ayrımı zorunlu.

## 11. K2 hazır olma değerlendirmesi

**Hazır (onay bekliyor).** Teknik engel yok:

- Veri tekilleştirildi, benzersiz içerik ve bölme korundu, yedek mevcut.
- Makro best seçimi ve checkpoint formatı uygulandı ve test edildi.
- Scheduler 2.500 adıma uyumlu; LR eğrisi doğrulandı.
- Tüm testler, `verify_dataset.py` ve `audit_k2.py` başarılı.
- Checkpoint'ler bit düzeyinde değişmedi.

Dikkat edilmesi gerekenler:

- Kodlama validation'ı küçük (5 belge); makro loss tek belgeye duyarlı olabilir.
- Erken durdurma 500 adımda tetiklenebilir; ilk değerlendirmeler izlenmeli.
- Her değerlendirme 7 kategori × 100 pencere olduğu için K1'e göre daha
  maliyetli; 5060 Ti'de BF16 ile kabul edilebilir olduğu öngörülüyor, ölçüm
  eğitim sırasında yapılmalı.
- K2 loss'ları, farklı veri hacmi nedeniyle K1 ile birebir kıyaslanmamalı.

Eğitim ancak kullanıcı onayıyla, `training/K2_TRAINING_PLAN.md`'deki komutla
başlatılmalıdır.
