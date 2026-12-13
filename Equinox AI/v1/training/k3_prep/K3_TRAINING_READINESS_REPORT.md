# EquinoxAI K3 — Training Readiness Report (P1 structural masking)

Tarih: 2026-12-01
Kapsam: P1 loss maskelemesinin yapısal (span tabanlı) hale getirilmesi, gerçek
tokenizer testleri, tam test paketi, checkpoint bütünlüğü ve K3 eğitim planı.
**Eğitim başlatılmadı; GPU eğitimi, optimizer adımı ve checkpoint yazımı yok.**

---

## 1. Özet

Önceki P1 yaklaşımı (`encode("Kullanıcı")[0]` ile rol tokenı bulma, aynı token
ID'sinin geçtiği her yeri maskeleme, `Kaynak:`/`Lisans:`/`URL:` kelimelerini
global token ID eşleşmesiyle loss dışı bırakma) tamamen kaldırıldı. Yerine
mesaj yapısına dayanan, karakter offset → token offset eşlemesi kullanan span
tabanlı maskeleme geldi.

Sonuçlar:

| Kontrol | Sonuç |
|---|---|
| Rol tespiti `encode()[0]` ile mi? | **Hayır** — kaldırıldı |
| Global token-ID metadata maskelemesi | **Kaldırıldı** |
| Chat dışı causal-LM loss | **Değişmedi** (wiki/Python/matematik/bilim tamamen loss içinde) |
| Tam test paketi | **168 passed, 1614 subtests passed** (131,90 s) |
| P0-1 / P0-2 regresyonu | **Korunuyor** (ilgili testler geçti) |
| Checkpoint SHA-256 | **10/10 değişmedi** |
| Eğitim başlatıldı mı? | **Hayır** |

---

## 2. Kod düzeltmesi

### 2.1 `training/chat_format.py`

Yeni/yeniden yazılan bölüm: “YAPISAL SOHBET AYRIŞTIRMASI VE LOSS MASKELEME”.

- `ChatFormatError(ValueError)` — ayrıştırılamayan sohbet için açık hata.
- `ChatTurn(role, body, start, end)` — turun rolü, gövdesi ve **karakter
  aralığı** (etiket dahil; satır sonu hariç).
- `_line_turn(line)` — yalnızca `Kullanıcı:` / `EquinoxAI:` etiketiyle
  başlayan satırı tur sayar.
- `is_chat_text(text)` — ilk dolu satır rol etiketiyle başlıyorsa sohbet.
- `parse_chat_turns(text)` — turları sırayla çıkarır; devam satırları (kod
  blokları) gövdeye katılır; roller `user, assistant, user, …` dönüşümlü
  olmalıdır; boş gövde kabul edilir; ihlalde `ChatFormatError`.
- `chat_token_labels(text, tokenizer, eos_token_id)` — `(ids, keep)` üretir:
  1. `parse_chat_turns` ile tur aralıkları bulunur.
  2. Korunacak karakterler `bytearray` ile işaretlenir: her **assistant**
     turunun tamamı (etiket + gövde), turdan önceki satır sonu ve turu bitiren
     satır sonu.
  3. `tokenizer.tokenizer.encode(text)` çağrılır; `Encoding.offsets` ile her
     tokenın kapladığı karakter aralığı alınır.
  4. `keep[i] = aralık boş değil ve aralığın tamamı korunuyor`. Sınırı aşan
     token **güvenli tarafta maskelenir**.
  5. EOS (`<|im_end|>`, 151645) yoksa sona eklenir ve `keep=True`.
- `document_token_labels(text, tokenizer, eos_token_id)` — sohbet metninde
  yapısal maskeleme; düz metinde `keep = [True] * n` (normal causal-LM);
  sohbet gibi görünüp ayrıştırılamayan metinde `ChatFormatError`.

Kaldırılanlar: `_compute_valid_mask`, `USER_TOKEN_ID`, `EQUINOXAI_TOKEN_ID`,
`METADATA_TOKEN_IDS`, `EOS_TOKEN_ID` global token-ID yaklaşımı ve
`encode(...)[0]` tabanlı rol keşfi.

### 2.2 `training/dataset.py`

- `MASKING_SCHEMA_VERSION = "p1-structural-v1"` önbellek kimliğine eklendi;
  eski maskesiz token önbelleği yeniden kullanılmıyor.
- `TokenDocument.mask_path` + `masks()` — belge başına `.i8` maske dosyası.
- `_encode_document` artık `document_token_labels` kullanıyor; maske/token
  sayısı uyuşmazsa `DatasetConfigurationError`. Ayrıştırılamayan sohbet
  sessizce düz metne düşmüyor; belge reddediliyor (`invalid_documents`).
- `_write_one(..., keep)` hem `.i32` tokenları hem `.i8` maskeyi atomik yazar.
- `_sample_window(..., with_mask=True)` pencereyle birlikte maskeyi de
  dilimler (kısa belgelerin birleştirilmesi dahil).
- `sample_batch` (uyumluluk için `(x, y)`) ve yeni `sample_batch_masked`
  (`(x, y, valid_mask)`); `valid_mask = mask[1:]`, `y = tokens[1:]` ile
  birebir hizalı.
- `validation_windows(..., with_mask=True)` ve `validation_batches(...)` —
  eğitimdekiyle aynı kurallar, aynı kaydırma.

### 2.3 `training/train.py`

- Global rol/metadata token ID'leri ve `_compute_valid_mask` silindi.
- `training_batch` → `sample_batch_masked`; eğitim döngüsü
  `target = y.masked_fill(~valid_mask.bool(), -100)` ve
  `cross_entropy(..., ignore_index=-100)` kullanıyor.
- `evaluate()` maskeyi dataset'ten alıyor (`validation_batches`, yoksa
  `sample_batch_masked`).
- **Tamamen maskeli batch güvenliği:** eğitimde ve doğrulamada
  `valid_mask.any()` False ise o mikro-batch atlanıyor; doğrulamada hiç
  denetimli token kalmazsa sessiz NaN yerine açık `ValueError` yükseliyor.

### 2.4 `training/evaluate.py`

- `_compute_valid_mask_for_eval` silindi; `validation_metrics` maskeli
  `batch_metrics` kullanıyor, tamamen maskeli pencereyi atlıyor.
- `add_document_metrics` sohbet metninde `chat_token_labels`, düz metinde
  tümüyle kept maske kullanıyor.
- `batch_metrics` içindeki `int((pred == target) & valid_target).sum().item()`
  hatası giderildi (hesap `batch_metrics`'e devredildi); padding/geçersiz
  konumlar `-100` ile loss ve doğruluk dışında.

### 2.5 Maskeleme kuralları (özet)

| Bölge | Loss | Gerekçe |
|---|---|---|
| Kullanıcı etiketi + gövdesi | **Dışı** | Model soruyu üretmeyi öğrenmemeli |
| Assistant etiketi (`EquinoxAI:`) | **İçinde** | Eğitim biçimi cevabı etiketle birlikte öğretiyor (K1/K2/K3 formatı) |
| Assistant gövdesi | **İçinde** | Asıl öğrenme hedefi |
| Turlar arası satır sonları | **İçinde** (assistant bölgesi) | Yapısal ayırıcı; kullanıcı içeriği taşımaz |
| EOS (`<|im_end|>`) | **İçinde** | Cevabı bitirmeyi öğrenmek için |
| Sohbet dışı tüm metin | **İçinde** | Normal causal-LM korunur |
| Padding | **Dışı** | `ignore_index=-100` |

---

## 3. Gerçek tokenizer testleri

Dosya: `tests/integration/test_p1_masking.py` (18 test, 25 subtest).
Her test gerçek `EquinoxaiTokenizer` kullanır; token ID'leri, karşılıkları,
rolleri, karakter aralıkları, `valid_mask` ve loss davranışı doğrulanır.
Eğitim/checkpoint yazımı yoktur.

| # | Senaryo | Test | Doğrulanan |
|---|---|---|---|
| 1 | Tek tur | `test_single_turn_user_masked_assistant_kept` | Kullanıcı tokenları 0, assistant tokenları 1, EOS 1 |
| 2 | Çok tur | `test_multi_turn_every_user_body_masked` | 6 tur; her kullanıcı gövdesi maskeli, her assistant turu kept |
| 3 | Boş kullanıcı | `test_empty_user_body_is_accepted_and_masked` | Boş gövde kabul, assistant kept |
| 4 | Boş assistant | `test_empty_assistant_body_is_accepted_and_prefix_kept` | `EquinoxAI:` etiketi kept, EOS kept |
| 5 | Kullanıcı gövdesinde “EquinoxAI” | `test_equinoxai_word_in_user_body_is_masked` | Kelime maskeli; assistant'taki geçiş kept |
| 6 | Assistant gövdesinde “Kullanıcı” | `test_kullanici_word_in_assistant_body_is_kept` | Kelime kept |
| 7 | Wiki/düz metin | `test_wiki_style_plain_text_fully_kept` | Tüm tokenlar kept |
| 8 | İki kelime (sohbet değil) | `test_plain_text_word_pair_not_treated_as_chat` | “Kullanıcı ve EquinoxAI” düz metin sayılır, tümü kept |
| 9 | `Kaynak:`/`Lisans:`/`URL:` | `test_metadata_words_in_plain_text_are_kept` | Global metadata maskelemesi yok |
| 10 | Python + matematik | `test_python_and_math_documents_fully_kept` | İkisi de tamamen kept |
| 11 | EOS korunması | `test_eos_is_appended_once_and_kept` | Tek EOS, son eleman, kept |
| 12 | Padding | `test_padding_positions_are_excluded_from_loss` | Padding `-100`; loss yalnız gerçek tokenlardan |
| 13 | Input-target shift | `test_window_mask_is_shifted_with_targets` | `x[:,1:] == y[:,:-1]`, `mask == keep[1:]`, `.i8` dosyası birebir |
| 14 | Tamamen maskeli batch | `test_fully_masked_batch_returns_zero_without_nan` | `(0.0, 0, 0)`, NaN yok |
| 15 | Train/validation tutarlılığı | `test_train_and_validation_masks_are_identical_for_same_text` | Aynı metin → aynı maske; validation batch hizalı |
| 16 | Ayrıştırılamayan sohbet reddi | `test_unparseable_chat_is_rejected_not_treated_as_plain_text` | `ChatFormatError`; düz metne düşmez |
| 17 | Dataset reddi | `test_unparseable_chat_document_is_rejected_by_dataset` | `invalid_documents=1`, sağlam belge korunur |
| 18 | Gerçek `dataset.json` | `test_manifest_chat_masks_keep_answer_tokens` | Sohbet belgelerinde hem 0 hem 1; son token EOS ve kept |

Ek doğrulama (rapor öncesi, gerçek tokenizer): `Kullanıcı` = `[42, 41120, 85554]`,
`EquinoxAI` = `[24509, 3313, 14673, 40]`, EOS = 151645, vocab = 151669.

Not: `tests/integration/test_k3_refinement.py::test_causal_shift_is_single_token`
`_sample_window`'ı taklit eden bir sahte fonksiyon kullanıyordu; P1'de bu iç
fonksiyon maske de döndürdüğü için sahte fonksiyon `with_mask` parametresine
uygun `(window, ones)` çifti döndürecek şekilde güncellendi. Testin shift
iddiaları aynen korundu (gevşetilmedi).

---

## 4. Tam test paketi

```
cd "Equinox AI/v1"
PYTHONIOENCODING=utf-8 python -m pytest tests -q
```

Sonuç:

```
168 passed, 1614 subtests passed in 131.90s (0:02:11)
EXIT=0
```

Önceki P1 paketinde `test_dataset_quality.py::test_category_macro_metrics`
içindeki `int(tensor).sum()` hatası bu değişiklikte giderildi; paket artık
tamamen yeşil.

---

## 5. P0-1 / P0-2 regresyonu

| Kontrol | Test | Durum |
|---|---|---|
| P0-1: istem `EquinoxAI:` ile biter, boşluk tokenı (220) yok | `test_prompt_ends_with_assistant_prefix`, `test_prompt_last_token_is_not_bare_space`, `test_every_line_uses_chat_format` | Geçti |
| P0-1: eğitim ve çıkarım aynı token öneki | `test_prompt_ids_are_prefix_of_training_ids` | Geçti |
| P0-1: checkpoint katı yükleme sözleşmesi | `CheckpointLoading` | Geçti |
| P0-2: tüm qa_chat kayıtları sohbet biçiminde ve split korunmuş | `QaChatCorpus.*` (139 kayıt) | Geçti |
| P0-2: karantinadaki kayıt alınmamış | `test_quarantined_record_is_not_ingested` | Geçti |
| P0-2: train/validation grup sızıntısı yok | `test_no_group_leak_between_splits`, `test_no_text_overlap_between_splits` | Geçti |
| P0-2: her belge EOS ile biter | `test_every_document_ends_with_eos` | Geçti |
| Sızıntı: validation başlıkları train'de yok | `test_no_validation_topic_leak` | Geçti |
| Sabit checkpoint SHA-256'ları | `test_training_benchmark_integration.py` (`FROZEN_CHECKPOINTS`) | Geçti |

---

## 6. Checkpoint bütünlüğü (SHA-256)

Bu oturumda yeniden hesaplandı; önceki raporlardaki değerlerle **birebir aynı**.
Checkpoint dosyalarına yazılmadı/silinmedi/yeniden adlandırılmadı.

| Dosya | Boyut (bayt) | SHA-256 | Önceki değer |
|---|---:|---|---|
| `equinoxai.pt` | 1.158.949.863 | `0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14` | Aynı (`0802d282…`) |
| `equinoxai_best.pt` | 1.158.951.403 | `9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009` | Aynı (`9372f040…`) |
| `equinoxai_k1_2000.pt` | 1.158.952.327 | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` | Aynı |
| `equinoxai_k1_best.pt` | 1.158.952.391 | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | Aynı |
| `equinoxai_k2.pt` | 1.158.954.947 | `646985dc26f9238f8838d0a57cccad21d0c36c29e454eb02d5212ebe3cda8ad8` | Aynı |
| `equinoxai_k2_best.pt` | 1.158.956.551 | `7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8` | Aynı |
| `equinoxai_k3.pt` | 1.158.955.011 | `573ef713c23a85d782abb9ca83aeca042922935654488023ff838b5ee1c8ef22` | Aynı |
| `equinoxai_k3_best.pt` | 1.158.956.487 | `659e4e6ecea82494ed6733358e2354630d37b0ae5c34ad4dbc2a342669f642e7` | Aynı |
| `equinoxai_k3_refined.pt` | 1.158.957.475 | `ee3c5e3a1839f440092f94696535d2c1d02c6eecf5a87563b1bff780dae5be98` | Aynı (`ee3c5e3a…`) |
| `equinoxai_k3_refined_best.pt` | 1.158.959.015 | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` | Aynı (`5293be5f…`) |

---

## 7. K3 eğitim planı (onay sonrası)

### 7.1 Başlangıç checkpoint'i

| Alan | Değer |
|---|---|
| Dosya | `training/checkpoints/equinoxai_k3_refined_best.pt` |
| SHA-256 | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` |
| Neden | En ileri aşama; maske düzeltmesi öncesi en iyi makro validation kaybı |
| Yükleme | `--init-from` ile ağırlıklar; optimizer/scheduler **sıfırdan** (yeni maske rejimi) |

### 7.2 Hiperparametreler (config.py ile uyumlu)

| Parametre | Değer |
|---|---|
| Learning rate | `2e-4` (`LEARNING_RATE`) |
| Warmup | `100` adım, lineer (`WARMUP_STEPS`) |
| Optimizer | `AdamW`, `weight_decay=0.01`, `fused` (CUDA'da) |
| Scheduler | Cosine annealing `SCHEDULER_TOTAL_STEPS` ufkuna kadar |
| Grad clip | `1.0` |
| Batch | `BATCH_SIZE=2` × `GRAD_ACCUM_STEPS=8` = etkin 16 |
| Maks adım | `FIRST_STAGE_STEPS=1000` |
| Validation sıklığı | Her `EVAL_EVERY=100` adım, `EVAL_BATCHES=100` pencere |
| Erken durdurma | `EARLY_STOPPING_PATIENCE=8` değerlendirme |
| En iyi model metriği | **Makro validation loss** (`macro_val_loss`, kategori eşit ağırlıklı) |
| Kaydetme | `SAVE_EVERY=500` + en iyi model + erken durmada son durum |
| Benchmark | Her `BENCHMARK_EVERY=100` adımda bellekte generation benchmark (checkpoint yazmaz) |
| EOS-sonu pencere oranı | `EOS_BOUNDARY_FRACTION=0.50` (yalnız eğitim) |
| Kategori ağırlıkları | `TRAIN_CATEGORY_WEIGHTS` (sqrt-token dağılımı) |

### 7.3 Çalıştırma komutu (onaydan sonra)

```bash
cd "Equinox AI/v1"
PYTHONIOENCODING=utf-8 python training/train.py \
  --data training/dataset.json \
  --init-from training/checkpoints/equinoxai_k3_refined_best.pt \
  --checkpoint training/checkpoints/equinoxai_k3_masked.pt \
  --steps 1000 --eval-every 100 --eval-batches 100 \
  --patience 8 --benchmark-every 100
```

### 7.4 Checkpoint adları — üzerine yazma yok

- En son durum: `training/checkpoints/equinoxai_k3_masked.pt`
- En iyi makro: `training/checkpoints/equinoxai_k3_masked_best.pt`
- Mevcut 10 checkpoint salt okunur; hiçbiri silinmez/değiştirilmez.
- Eğitim sonunda yeni iki dosyanın SHA-256'sı raporlanır.

### 7.5 İzlenecek metrikler

- Adım başına train loss (`LOG_EVERY=10`).
- Her 100 adımda: overall loss, perplexity, accuracy, token sayısı,
  kategori bazlı loss ve **macro_val_loss**.
- Her 100 adımda generation benchmark: `passed/total`, `eos_hits`,
  `avg_digits`, `avg_repeat`, tepe bellek.
- `stage_history.jsonl` ve aşama özeti (train/val loss, LR, tokens/sn).

### 7.6 Eğitim öncesi son kontrol listesi

1. `python -m pytest tests -q` → 168 passed (bu raporda doğrulandı).
2. `equinoxai_k3_refined_best.pt` SHA-256 = `5293be5f…` (doğrulandı).
3. İlk batch'te `valid_mask` hem 0 hem 1 içeriyor (test 18).
4. Sohbet belgelerinde son token EOS ve `mask=1` (test 18).
5. Düz metin belgelerinde `mask` tamamen 1 (test 7–10).

---

## 8. Kalan riskler

1. **Assistant etiketi loss içinde.** Cevap `EquinoxAI:` etiketiyle
   öğrenildiği için etiket korunuyor. Bu, modelin kullanıcı metninde geçen
   “EquinoxAI:” dizisinden sonra cevap üretmeye eğilimini bir miktar
   sürdürebilir; ancak etiket kullanıcı turunda maskeli olduğundan asıl risk
   düşük. Alternatif (etiketi de maskelemek) K1/K2/K3 biçimiyle uyumsuz olurdu.
2. **Sınır tokenları.** Bir token iki bölgeye birden denk gelirse güvenli
   tarafta maskeleniyor; bu, assistant cevabının ilk tokenında çok küçük bir
   bilgi kaybı yaratabilir (pratikte gözlenmedi; test 1–2).
3. **Önbellek.** `MASKING_SCHEMA_VERSION` sayesinde eski maskesiz önbellek
   kullanılmıyor; yine de eski önbellek dizinleri diskte kalabilir (zararsız).
4. **Kısa belge birleştirme.** Kısa sohbet belgeleri aynı split içinde
   birleştirildiğinde pencere iki belgeyi kapsayabilir; maske belge bazlı
   doğru olduğundan loss etkilenmez.
5. **Tamamen maskeli pencere.** EOS her zaman kept olduğu için normalde
   oluşmaz; yine de eğitim/doğrulama kodu bu durumu atlayacak şekilde
   korumalı. Doğrulamada hiç denetimli token kalmazsa açık hata verir.
6. **Benchmark maliyeti.** Her 100 adımda generation benchmark eğitim
   süresini artırır; `--no-benchmark` ile kapatılabilir.

---

## 9. Karar

Kod düzeltmesi tamamlandı, gerçek tokenizer ile 18 yeni test ve tüm mevcut
paket (168 test, 1614 subtest) geçti, P0-1/P0-2 korunuyor, checkpoint'lerin
SHA-256 değerleri değişmedi. Eğitim başlatılmadı; onay bekleniyor.

```
P1 STATUS: READY FOR TRAINING APPROVAL
```
