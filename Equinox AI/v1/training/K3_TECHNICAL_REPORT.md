# EquinoxAI 1.0 — K3 TEKNİK RAPOR

**Tarih:** 2026-11-29
**Kapsam:** Kök neden analizi, kod düzeltmeleri, chat template, EOS, generation
**Durum:** Tamamlandı — **eğitim başlatılmadı**, yeni checkpoint üretilmedi.

Her bulgu kanıtla etiketlenmiştir: **KESİN HATA**, **MUHTEMEL SORUN**,
**İYİLEŞTİRME FIRSATI**, **KANIT YETERSİZ**.

---

## 1. Mimari ve korunanlar

| Öğe | Değer | Durum |
|---|---|---|
| Vocabulary | 151.669 | değişmedi |
| d_model / layers / heads / FFN | 512 / 6 / 8 / 2048 | değişmedi |
| Max seq len | 1000 | değişmedi |
| Dropout | 0,1 | değişmedi |
| Tied embeddings | True | değişmedi |
| Parametre | 96.569.856 | değişmedi (`test_model_parameter_count_unchanged` ✅) |
| Tokenizer | mevcut SentencePiece | değişmedi |
| Pretrained ağırlık / harici LLM | yok | yok |

Checkpoint bütünlüğü (bu oturumda `sha256` ile doğrulandı, 6 dosya, yeni `.pt` yok):

| Dosya | SHA-256 (ilk 16) |
|---|---|
| `equinoxai.pt` | `0802d28271ff01cc` |
| `equinoxai_best.pt` | `9372f04053ad4e1c` |
| `equinoxai_k1_best.pt` | `899227ead55acb92` |
| `equinoxai_k1_2000.pt` | `237366a32a95464c` |
| `equinoxai_k2.pt` | `646985dc26f9238f` |
| `equinoxai_k2_best.pt` | `7cf40a2ef50caf07` |

---

## 2. Kök neden analizi (ölçümlü)

### 2.1 Hedef dizide EOS yok — **KESİN HATA**

Ölçüm (K3 verisi eklenmeden önceki korpus): train **1.406.590 token**, **780 belge**,
EOS **780 adet** → 0,55 EOS / 1000 token.

Rastgele 400 eğitim penceresi örneklendi (seq_len = 1000):

| Ölçüt | Sonuç |
|---|---|
| Pencerenin **son** tokenı EOS olan | **%0,50** (2/400) |
| Pencere içinde en az bir EOS bulunan | %30,5 |
| Hiç EOS içermeyen | %69,5 |

Sonuç: model 1000 tokenlık pencerelerin **%99,5'inde** "cümleyi/cevabı bitir"
sinyalini hedef olarak görmedi. Generation'ın 12/12 istemde maksimum tokena kadar
gitmesi bunun doğrudan sonucudur. Bu bir sampling ayarı sorunu değildir.

**Düzeltme:** `training/dataset.py::_sample_window(..., end_at_boundary=...)` +
`CategoryDataset.sample_batch(..., eos_boundary_fraction=...)`. Pencere, belge
sonundan geriye doğru hizalanarak üretilir; böylece **hedef dizinin son tokenı
EOS olur** (shift sonrası). Oran `config.EOS_BOUNDARY_FRACTION = 0,25`.
Validation'da bu yol **kapalı** (validation dağılımı doğal kalmalı).

### 2.2 Sohbet etiketi neredeyse yok — **KESİN HATA**

| Ölçüm | Değer |
|---|---|
| `Kullanıcı:` + `EquinoxAI:` toplam geçiş | **51** |
| 1M token başına | **36** |
| Toplam belge | 780 |
| Etiket içeren belge oranı | ≈%3 |

Modelin "kullanıcı yazdı, şimdi ben cevap yazacağım" yapısını öğrenebileceği
örnek yoğunluğu yoktu. Ayrıca eğitim ve inference farklı biçimler kullanıyordu:
`chat.py` kendi istemini kuruyordu, eğitim verisi `Ad:` / `Elif:` gibi
serbest biçimler içeriyordu.

**Düzeltme:** Tek kaynak `training/chat_format.py` (`USER_PREFIX`/`ASSISTANT_PREFIX`,
`render_turns`, `build_prompt`, `encode_prompt`, `completion_is_empty`,
`eos_token_id`). `chat.py` ve testler bu modülü import eder; format artık iki
yerde tanımlı değil. Yeni veri de aynı biçimde yazıldı (bkz. veri raporu).

### 2.3 Kısa belgeler baskın — **MUHTEMEL SORUN**

135/780 belge (%17,3) 1000 token'dan kısa. Bu belgeler pack edilirken pencere
sınırları belge ortasına düşüyor; EOS hedefi kayboluyor. Etkisi 2.1 ile aynı
yönde. **Kanıt düzeyi:** oran ölçüldü, tek başına loss etkisi ayrı ayrı
ölçülmedi → kesin hata denmez.

### 2.4 Hedef hizalama ve loss maskesi — **HATA YOK**

Doğrulandı (`test_k3_chat_pipeline`):
- `y = x[1:]` kaydırması doğru; son pozisyon bir sonraki token olarak hedef alınıyor.
- Padding `ignore_index` ile loss'tan çıkarılıyor.
- EOS hedef tokenları arasında **kalıyor** (maske EOS'u silmiyor).
- `tied embeddings` doğru; `lm_head` ağırlığı embedding ile aynı.
- Gradient accumulation: loss `grad_accum`'a bölünerek birikiyor, adım sayacı doğru.

Yani "EOS loss maskesi tarafından yanlışlıkla çıkarılıyor" **hipotezi
reddedildi** — EOS zaten hedefte nadiren vardı.

### 2.5 Generation fonksiyonu — **EKSİK ÖZELLİK (iyileştirme fırsatı)**

K1/K2'deki `generate()` yalnızca temperature + top-k uyguluyordu. Top-p,
repetition penalty, no-repeat n-gram yoktu; logit sonluluk kontrolü yoktu;
EOS parametresi çağrı yerinde tutarlı geçirilmiyordu.

**Düzeltme (`model/model.py::generate`):** `top_p`, `repetition_penalty`,
`no_repeat_ngram_size`, `eos_token_id`, logit/prob sonluluk kontrolü
(`ValueError` ile erken ve açık hata), `_apply_repetition_penalty`,
`_ban_repeated_ngrams`. Eski imza korunuyor (mevcut çağrılar bozulmuyor);
eğitim modu `try/finally` ile geri yükleniyor.

### 2.6 "60 token üretiyor" gözlemi — **KANIT YETERSİZ**

Eski raporlardaki 60 token, çağrı yerindeki `max_new_tokens` varsayılanıyla
açıklanabilir; ayrı bir üretim hatası bulunmadı. Asıl sorun 2.1'dir: model
durmak için hiçbir sinyal öğrenmedi. Yeni ölçümde (96 token bütçe) 18 istemin
17'si K1'de, 18'i K2'de bütçeyi tüketti (bkz. benchmark raporu).

### 2.7 Sampling eğitim sorununu gizliyor — **DOĞRULANDI (risk)**

K2 + top-p 0,9 + repetition penalty 1,15 + no-repeat-3 ile:
tekrar oranı **%19,5 → %0**, sayı yığını **%44,5 → %17,8**, ama EOS **0/18**,
geçen test **0/18 → 4/18**. Yani sampling metni temizliyor, **cevap üretmiyor**.
Bu yüzden K3 planında sampling varsayılan olarak muhafazakâr tutulmuştur.

---

## 3. Yapılan kod değişiklikleri

| Dosya | Değişiklik | Gerekçe |
|---|---|---|
| `training/chat_format.py` | **yeni** — tek kaynak sohbet biçimi | 2.2 |
| `training/dataset.py` | `_sample_window(end_at_boundary)`, `sample_batch(eos_boundary_fraction)`, `train_boundary_windows` sayacı; validation'da kapalı | 2.1 |
| `config.py` | `EOS_BOUNDARY_FRACTION = 0.25`; `TRAIN_CATEGORY_WEIGHTS` yeniden hesaplandı (qa_chat 0,0533 → 0,0573) | 2.1 / veri büyümesi |
| `training/train.py` | `get_batch` boundary oranını config'ten geçiriyor | 2.1 |
| `model/model.py` | `generate()`: top-p, repetition penalty, no-repeat n-gram, sonluluk kontrolü | 2.5 |
| `chat.py` | `chat_format` kullanımı, `--top-p`, `--repetition-penalty`, `--no-repeat-ngram`, boş yanıt uyarısı, banner | 2.2 / 2.5 |
| `training/dataset.json` | 2 yeni QA kaynağı | veri |
| `tests/integration/test_k3_chat_pipeline.py` | **yeni**, 33 test | doğrulama |
| `tests/generation/test_conversation_benchmark.py` | **yeni**, 18 gruplu benchmark | ölçüm |

Davranış değişikliği olmayan, yalnızca yeni veriye uyum için güncellenen test
beklentileri: `test_k2_readiness` (belge/token toplamları, qa sayıları),
`test_dataset_quality` (`_sample_window` casusu `**kwargs` alır — imza
bilinçli olarak değişti). **Hiçbir test zayıflatılmadı, atlanmadı.**

---

## 4. Chat template ve bağlam

`chat_format.build_prompt`:
1. Geçmiş turlar `Kullanıcı: … \n EquinoxAI: … \n` olarak yazılır.
2. Son kullanıcı mesajı eklenir ve `EquinoxAI: ` ile cevap başlangıcı verilir.
3. `MAX_SEQ_LEN - max_new_tokens - 4` bütçesi aşılırsa **en eski turlar**
   atılır; etiketler asla yarım bırakılmaz (`test_prompt_truncation_*` ✅).
4. Boş üretim `completion_is_empty` ile yakalanır, sessiz boş cevap dönmez.

Eğitim ve inference **aynı** fonksiyonları kullanır; ikinci bir format tanımı yok.

---

## 5. Test sonuçları (bu oturumda gerçekten çalıştırıldı)

| Paket | Sonuç |
|---|---|
| `tests/integration/test_k3_chat_pipeline.py` | **33/33 OK** |
| `tests/integration/test_dataset_quality.py` | **27/27 OK** |
| `tests/integration/test_k2_readiness.py` | **23/23 OK** |
| `tests/integration/test_remaining.py` | **11/11 OK** |
| `tests/integration/test_evaluate_stage.py` | **6/6 OK** — iki `KeyError` hatası (dışarıdan beklenen `EQUINOXAI_SYNTH_*` fixture'ları) giderildi; ayrıntı: `K3_FINAL_READINESS_REPORT.md` §1–2 |

Kapsanan başlıklar: sohbet biçimi, veri kalitesi, boundary örnekleme, shift
hizalaması, loss maskesi, EOS ID, top-p/repetition/ngram, EOS ile durma, NaN/Inf
reddi, CPU fallback, checkpoint yükleme (strict), manifest entegrasyonu, sızıntı.

**Eğitim yapılmadı, optimizer adımı çalıştırılmadı, checkpoint yazılmadı.**

---

## 6. Generation testleri — ölçülen davranış

18 gruplu benchmark (96 token, T=0,7, top-k 40), ayrıntı benchmark raporunda:

| Model | Geçen | Ort. token | Bütçeyi tüketen | EOS | Tekrar | Sayı yığını |
|---|---|---|---|---|---|---|
| K1 best | **3/18** | 94,6 | 17/18 | 1/18 | %15,0 | %36,5 |
| K2 best | **0/18** | 96,0 | 18/18 | 0/18 | %19,5 | %44,5 |
| K2 best + sampling | **4/18** | 96,0 | 18/18 | 0/18 | %0,0 | %17,8 |

Tipik K2 çıktısı ("Türkiye'nin başkenti neresidir?"):
`"130.10.1200201201.11.1-1782013132820023422220010025 yılında 20014 ve 2040126 = …"`
— konuya yakın sözcükler, ama cevap yok, sayı/URL yığını var, EOS yok.

Bu, veri ve EOS düzeltmelerinin **neden gerekli** olduğunun en açık kanıtıdır.

---

## 7. Kalan riskler

1. **Boundary örnekleme oranı 0,25 keyfi değil ama ayarlanmadı.** %25 pencere
   sonu EOS, %75 normal akış. EOS öğrenilmezse 0,50'ye çıkarmak ilk kolay
   müdahale olmalı — K3 sonrası ölçümle karar verilmeli.
2. **Sohbet verisi hâlâ küçük** (korpusun %0,26'sı). Tek aşamada davranış
   oturmayabilir.
3. **96M parametre + 1,41M train token** → kapasite/veri dengesi zayıf.
   K3 iyileşmeyi ölçecek, "akıcı sohbet" garantisi vermez.
4. **Repetition penalty Türkçeyi bozabilir.** 1,15 üzeri denenmedi; K3'te
   varsayılan 1,0–1,10 aralığında tutulmalı, 1,3+ yalnızca acil durumda.
5. **Benchmark otomatik ölçütleri katı** (anahtar sözcük/uzunluk tabanlı).
   K3'ün kısmi iyileşmesi puana yansımayabilir; insan değerlendirmesi şart.
