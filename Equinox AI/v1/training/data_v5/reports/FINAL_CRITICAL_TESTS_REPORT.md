# V5 — İki Kritik Eğitim Testinin Çözümü

**Tarih:** 8 Aralık 2026
**Kapsam:** `test_train_batch_contract`, `test_fully_masked_batch_is_safe`
**Durum:** Her iki test PASS. Eğitim başlatılmadı, checkpoint/model/tokenizer/V1-V4 verisi değiştirilmedi.

---

## 1. Sonuç Özeti

| Test | Önce | Sonra |
|---|---|---|
| `test_train_batch_contract` | FAIL — `ValueError: Unknown category weight keys` | **PASS** |
| `test_fully_masked_batch_is_safe` | FAIL — aynı `ValueError` | **PASS** |
| `test_training_loop_skips_empty_batches_before_optimizer` (yeni regresyon testi) | — | **PASS** |
| `test_default_manifest_matches_category_weights` (yeni regresyon testi) | — | **PASS** |

**Kök neden (her iki test için aynı):** Test fixture'ı V1'in 7 eski kategori adını
(`english_other_languages`, `turkish_general_knowledge`) üretiyordu; `train.py`
ise `training_batch()` içinde V5'in 8 ağırlığını (`english_translation`,
`general_knowledge`, `instruction_following`) geçiriyor. `dataset._sample_core`
bilinmeyen ağırlık anahtarını **tasarım gereği** reddediyor. Yani hata üretim
kodunun maskeleme/şekil mantığında değil, fixture'ın V5 öncesi kalmasındaydı.

Bu inceleme sırasında ayrıca **gerçek bir üretim hatası** bulundu ve düzeltildi:
`train.py` varsayılan `--data` yolu hâlâ 7 kategorili `training/dataset.json` idi.
Bu haliyle gerçek eğitim, ilk batch'te aynı hatayla çökerdi.

---

## 2. `test_train_batch_contract` — gerçek hata

### 2.1 Terminal çıktısı (düzeltme öncesi)

```
tests/integration/test_release_gate.py::BatchContract::test_train_batch_contract FAILED

    def test_train_batch_contract(self):
>       x, y, mask = training_batch(self.ds, 2, torch.device("cpu"))
tests\integration\test_release_gate.py:273:

training\train.py:202: in training_batch
    return dataset.sample_batch_masked(
training\dataset.py:876: in sample_batch_masked
    batch, mask_batch = self._sample_core(split, batch_size, device, category_weights, ...)

category_weights = {'qa_chat': 0.161671726, 'general_knowledge': 0.139226429,
                    'mathematics_logic': 0.113692367, 'coding_programming': 0.139675289, ...}
pin_memory = True, eos_boundary_fraction = 0.75

    unknown = set(category_weights) - set(pools)
    if unknown:
>       raise ValueError(f"Unknown category weight keys: {sorted(unknown)}")
E   ValueError: Unknown category weight keys:
E   ['english_translation', 'general_knowledge', 'instruction_following']

training\dataset.py:811: ValueError
```

### 2.2 Başarısız assertion

Assertion'a hiç ulaşılmadı; `training_batch()` çağrısı `dataset.py:811`'de
`ValueError` fırlattı. Yani `assert_batch()` içindeki şekil/dtype/shift/PAD/mask
kontrolleri **çalışmadı** — bu yüzden önceki sonuç "sözleşme bozuk" gibi
görünüyordu, oysa sözleşme kodu hiç yürütülmemişti.

### 2.3 Fixture ve dataset yapısı

`test_release_gate.py::make_categories()` 7 kategori döndürüyordu:

```
qa_chat, english_other_languages, coding_programming, mathematics_logic,
turkish_general_knowledge, science_technology, technical_explanations
```

Her belge benzersiz `url` taşıyor (grup bazlı split), 8 uzun + 1 kısa belge var.
`shared_dataset()` bunu geçici dizinde kuruyor; gerçek V5 dosyalarına dokunmuyor.

`training_batch(dataset, 2, cpu)` → `dataset.sample_batch_masked("train", ...,
category_weights=CATEGORY_WEIGHTS, eos_boundary_fraction=0.75)`.

`CATEGORY_WEIGHTS = getattr(config, "TRAIN_CATEGORY_WEIGHTS", None)` → 8 V5 anahtarı.

### 2.4 Hata test beklentisinden mi, üretim kodundan mı?

**Test beklentisinden/fixture'dan.** Kanıt:

1. Gerçek V5 manifesti `training/dataset_v5.json` tam olarak şu 8 kategoriyi taşır:
   `qa_chat, general_knowledge, mathematics_logic, coding_programming,
   science_technology, instruction_following, english_translation,
   technical_explanations` — `config.TRAIN_CATEGORY_WEIGHTS` ile birebir aynı.
2. Gerçek V5 metinleriyle yapılan doğrulama (aşağıda §4) hatasız batch üretti.
3. Hata, ağırlık sözlüğü ile fixture kategori kümesinin kesişiminden doğuyor;
   `dataset.py`'nin reddi doğru ve istenen davranış (sessiz yanlış örnekleme
   yerine açık hata).

**Üretim kodu hatası (ayrı bulgu):** `train.py:408` varsayılan `--data`
`training/dataset.json` idi. Bu manifest 7 V1 kategorisi taşır; V5 ağırlıklarıyla
ilk batch'te aynı `ValueError` oluşurdu. Düzeltildi.

---

## 3. `test_fully_masked_batch_is_safe` — gerçek hata

### 3.1 Terminal çıktısı (düzeltme öncesi)

```
    def test_fully_masked_batch_is_safe(self):
        logits = torch.zeros(1, 4, config.VOCAB_SIZE)
        targets = torch.zeros(1, 4, dtype=torch.long)
        mask = torch.zeros(1, 4, dtype=torch.bool)
        self.assertEqual(evaluate.batch_metrics(logits, targets, valid_mask=mask),
                         (0.0, 0, 0))
        # train.py'nin koruma kosulu: tamamen maskeli mikro-batch atlanir.
>       _, _, real_mask = training_batch(self.ds, 1, torch.device("cpu"))
tests\integration\test_release_gate.py:335:

training\train.py:202: in training_batch
    return dataset.sample_batch_masked(
...
E   ValueError: Unknown category weight keys:
E   ['english_translation', 'general_knowledge', 'instruction_following']
```

### 3.2 Hangi assertion'a ulaşıldı?

- İlk assertion (`evaluate.batch_metrics` tamamen False maskede `(0.0, 0, 0)`)
  **geçti** — NaN/Inf yok.
- İkinci bölümdeki `training_batch()` çağrısı ağırlık doğrulamasında patladı.
  Yani testin güvenlik kontrolü değil, kurulum adımı başarısızdı.

### 3.3 Değerlendirme

Hata yine fixture'ın V1 kategori adlarından kaynaklanıyor. Tamamen maskeli batch
davranışı (`batch_metrics`, `evaluate` atlama, `train.py` döngü koruması) doğru
çalışıyor; aşağıda hem kodla hem yeni regresyon testiyle kanıtlandı.

---

## 4. `training_batch` sözleşmesinin doğrulanması

### 4.1 Sentetik test fixture'ı (güncellendi)

`make_categories()` artık V5'in **8 gerçek kategori adını** kullanıyor; her
kategoride 8 uzun + 1 kısa belge, benzersiz `url` grubu, sohbet + düz metin +
kod + matematik karışımı korunuyor. Böylece `training_batch()` gerçek V5 ağırlık
profilini fixture üzerinde uyguluyor.

### 4.2 Gerçek V5 verisiyle doğrulama

Her kategorinin gerçek `training/data_v5/<kategori>.jsonl` dosyasından ilk 40
belge alınarak geçici bir `CategoryDataset` kuruldu (V5 dosyaları okundu,
değiştirilmedi, yeniden üretilmedi):

```
categories: ['qa_chat', 'general_knowledge', 'mathematics_logic', 'coding_programming',
             'science_technology', 'instruction_following', 'english_translation',
             'technical_explanations']
train docs:      her kategoride 36
validation docs: her kategoride 4
missing validation: []
train batch 1: OK | mask true 69/128
train batch 2: OK | mask true 95/128
train batch 3: OK | mask true 56/128
validation batch 1: OK | mask true 81/128
validation batch 2: OK | mask true 49/128
validation batch 3: OK | mask true 58/128
```

Her batch için doğrulananlar:

| Kontrol | Sonuç |
|---|---|
| `x.shape == (2, 64)`, `y.shape == (2, 64)`, `mask.shape == (2, 64)` | PASS |
| `x.dtype == y.dtype == torch.int64` | PASS |
| `mask.dtype == torch.bool` | PASS |
| Causal shift: `torch.equal(y[:, :-1], x[:, 1:])` | PASS |
| Token aralığı `0 <= id < VOCAB_SIZE (248077)` | PASS |
| PAD (248044) input veya target'ta yok | PASS |
| `mask.any()` — en az bir supervised hedef | PASS |
| EOS (248046) hedef konumunda maskeli değil | PASS (test_eos_target_is_never_masked) |
| Assistant gövdesi supervised, rol etiketi + kullanıcı turu maskeli | PASS (test_assistant_body_supervised_role_tags_masked) |

### 4.3 Ağırlıklı örnekleme (gerçek V5, 4.006 train sequence)

```
qa_chat                  expected 0.1617 observed 0.1638 delta 0.0021
general_knowledge        expected 0.1392 observed 0.1313 delta 0.0079
mathematics_logic        expected 0.1137 observed 0.1126 delta 0.0011
coding_programming       expected 0.1397 observed 0.1453 delta 0.0056
science_technology       expected 0.1140 observed 0.1091 delta 0.0049
instruction_following    expected 0.1137 observed 0.1128 delta 0.0009
english_translation      expected 0.0784 observed 0.0801 delta 0.0017
technical_explanations   expected 0.1395 observed 0.1450 delta 0.0055
```

Tüm sapmalar < 0.008 (kabul eşiği 0.03).

### 4.4 CUDA / CPU tutarlılığı

`torch.cuda.is_available() == True` olan bu makinede:

```
cuda train batch: OK | mask true 76/128
cuda validation batch: OK | mask true 81/128
CUDA and CPU batch contracts are consistent
```

Aynı şekil, dtype, shift, PAD yokluğu ve maske kontrolleri CUDA'da da geçti;
tensörler `cuda` cihazında. Cihaz farkı yalnızca `pin_memory` yolunu etkiliyor,
sözleşmeyi değiştirmiyor.

---

## 5. Tamamen maskeli batch güvenliği

### 5.1 Loss tarafı

`evaluate.batch_metrics` tamamen False maskede `count == 0` görüp erken dönüyor:

```python
valid = target != ignore_index
count = int(valid.sum().item())
if count == 0:
    return 0.0, 0, 0
```

`F.cross_entropy` hiç çağrılmıyor → NaN/Inf yok. `validation_metrics` de
`tokens == 0` olan pencereyi katkı eklemeden atlıyor; `train.evaluate` ise
`if not bool(valid_mask.any()): continue` ile batch'i atlıyor (train.py:269).

### 5.2 Eğitim döngüsü: optimizer / scheduler / global step

`train.py` ana döngüsü (satır 580–613):

```python
for _ in range(args.grad_accum):
    x, y, valid_mask = training_batch(dataset, args.batch_size, device)
    if not bool(valid_mask.any()):      # 582 — tamamen maskeli mikro-batch
        continue                        # gradyan yok, adımı kirletme
    ...
if not losses:                          # 597 — hiç geçerli mikro-batch yoksa
    continue                            # optimizer/scheduler/step ilerlemez
...
scaler.step(optimizer)                  # 608
updated = optimizer_step_succeeded(...)
if updated:
    scheduler.step()                    # 612
    step += 1                           # 613
```

Yani boş batch durumunda `zero_grad` dışında hiçbir mutasyon yok; `step`
değişmiyor, LR takvimi ilerlemiyor, checkpoint/validation tetiklenmiyor.
Geçerli batch'ler normal akışta aynen çalışıyor (release gate'teki
`test_masked_loss_matches_evaluate_path` ve `test_validation_metrics_are_finite_and_deterministic`
PASS).

Bu davranış, kaynak koda bağlı kalması için yeni bir yapısal testle kilitlendi:
`test_training_loop_skips_empty_batches_before_optimizer` (AST ile `while`
gövdesinde `if not losses: continue` korumasının `unscale_`/`step`/`update` ve
`step += 1` ifadelerinden **önce** geldiğini doğrular).

---

## 6. Yapılan düzeltmeler

1. **`tests/integration/test_release_gate.py::make_categories()`**
   V1 adları (`turkish_general_knowledge`, `english_other_languages`) yerine
   V5'in 8 gerçek kategori adı. Belge türleri, kısa/uzun belge kapsamı ve
   benzersiz `url` grupları korundu.

2. **`training/train.py:408` — varsayılan manifest**
   `training/dataset.json` (7 V1 kategorisi) → `training/dataset_v5.json`
   (8 V5 kategorisi). Bu olmadan `python training/train.py` ilk batch'te
   `Unknown category weight keys` ile çökerdi.

3. **Yeni regresyon testleri** (mevcut güvenlik kontrolleri zayıflatılmadı,
   hiçbir test skip/silme yapılmadı):
   - `test_training_loop_skips_empty_batches_before_optimizer`
   - `test_default_manifest_matches_category_weights` — varsayılan manifestin
     kategori kümesi ile `config.TRAIN_CATEGORY_WEIGHTS` kümesinin eşitliğini
     ve `train.py`'nin V5 manifestini referansladığını doğrular.

---

## 7. Yeniden test sonuçları (gerçek terminal çıktısı)

### 7.1 İki kritik test + yeni döngü testi

```
tests/integration/test_release_gate.py::BatchContract::test_train_batch_contract PASSED
tests/integration/test_release_gate.py::BatchContract::test_fully_masked_batch_is_safe PASSED
tests/integration/test_release_gate.py::BatchContract::test_training_loop_skips_empty_batches_before_optimizer PASSED
============================== 3 passed in 3.14s ==============================
```

### 7.2 Tam release gate

```
1 failed, 26 passed in 37.89s
FAILED tests/integration/test_release_gate.py::CheckpointIntegrity::test_checkpoint_set_has_no_extra_or_missing_files
```

Tek başarısızlık, diskte baseline'da olmayan 15 adet eski deneysel checkpoint
(`equinoxai_v2_*.pt`, `equinoxai_core_chat*.pt`, `equinoxai_k3_chat_*.pt`,
`rescue_v2_step200.pt`) bulunması. Checkpoint silinmediği/düzenlenmediği için
bu test kapsam dışı ve eğitim güvenliğiyle ilgili değil (SHA-256 bütünlük testi
`test_checkpoint_hashes_match_release_baseline` PASS).

### 7.3 Loss masking / EOS / chat pipeline / K2-K3

```
8 failed, 105 passed, 1764 subtests passed in 103.80s
```

Kalan 8: `test_corpus_totals_after_integration`, `test_dataset_uses_qa_rows_once`,
`test_no_text_overlap_between_splits`, `test_new_chat_files_are_ingested_with_correct_split`,
`test_proposal_is_consistent_and_normalized`,
`test_weights_sum_to_one_and_cover_categories`,
`test_training_sampling_follows_weights`, `test_validation_windows_are_fixed`.

### 7.4 Eğitim döngüsü / checkpoint / evaluate / cache / hedef veri

```
78 passed, 10 subtests passed in 53.21s
29 passed, 6 subtests passed in 19.26s   (train.py değişikliği sonrası tekrar)
```

---

## 8. Kalan 9 başarısızlığın sınıflandırması

Hepsi **eğitim güvenliği dışı**; V1/V2 dönemi korpus beklentilerine bağlı.

| Test | Sınıf | Kanıt |
|---|---|---|
| `test_corpus_totals_after_integration` | LEGACY_ONLY | `training/dataset.json` üzerinden 934 belge / 1.488.926 token bekliyor (V1+K3 sayıları). V5: 253.002 belge / 9.031.924 token. |
| `test_dataset_uses_qa_rows_once` | LEGACY_ONLY | Aynı V1 manifesti + K3 QA satır sayıları. |
| `test_no_text_overlap_between_splits` | LEGACY_ONLY | `training/data/**` V1/K3 dosyalarını tarıyor. |
| `test_new_chat_files_are_ingested_with_correct_split` | LEGACY_ONLY | K3 sohbet dosyalarının V1 manifestindeki split'i. |
| `test_proposal_is_consistent_and_normalized` | LEGACY_ONLY | `dataset.json` üzerinden V1 kategori adlarıyla ağırlık önerisi üretiyor. |
| `test_checkpoint_set_has_no_extra_or_missing_files` | LEGACY_ONLY | Baseline envanteri; diskte 15 eski checkpoint fazla. Dosyalar korunuyor. |
| `test_weights_sum_to_one_and_cover_categories` | LEGACY_ONLY (SHARED değil) | `set(config.TRAIN_CATEGORY_WEIGHTS) == set(self.dataset.train)`; `self.dataset` V1 manifesti (7 kategori). Ağırlıkların toplamı ayrı testte PASS. |
| `test_training_sampling_follows_weights` | LEGACY_ONLY (SHARED değil) | Aynı V1 dataset nesnesine V5 ağırlıkları geçiliyor → `Unknown category weight keys`. Gerçek V5 örneklemesi §4.3'te doğrulandı. |
| `test_validation_windows_are_fixed` | LEGACY_ONLY (SHARED değil) | Aynı V1 dataset + V5 ağırlık çağrısı. Sabit pencere davranışı release gate'te PASS. |

Bu testler `setUpClass` içinde `training/dataset.json`'ı yüklüyor; V5 manifestine
taşınmaları ayrı bir test-alignment işidir ve V1/V2/V3/V4 verisine dokunmadan
yapılmalıdır. **Hiçbiri eğitim döngüsünü, maskelemeyi veya batch sözleşmesini
doğrulamıyor.**

---

## 9. Sınırlar / yapılmayanlar

- Gerçek eğitim başlatılmadı; `optimizer.step()`/backward/checkpoint yazımı yok.
- Checkpoint, model ağırlığı, tokenizer, mimari değiştirilmedi.
- V1/V2/V3/V4 verisine ve V5 veri setine yazılmadı; V5 yeniden üretilmedi.
- Gerçek V5 doğrulaması, 253.002 belgenin tamamı yerine her kategoriden 40
  gerçek belge ile yapıldı (şekil/sözleşme/ağırlık davranışı için yeterli,
  tam manifest yükleme süresi nedeniyle tercih edilmedi). Tam manifest
  kategorileri ve token toplamları `training/data_v5/reports/` raporlarıyla
  uyumlu; manifest kategori kümesi yeni testle kilitlendi.
- Pytest koşuları CPU üzerinde; CUDA batch sözleşmesi ayrıca bu makinede
  (`torch.cuda.is_available() == True`) doğrulandı. Gerçek model forward'ın
  CUDA/BF16 testi release gate'te skip edilmedi ve PASS verdi.

---

## 10. Son Karar

**DECISION A — TRAINING INFRASTRUCTURE READY**

Gerekçe:

1. İki kritik test de PASS (`test_train_batch_contract`, `test_fully_masked_batch_is_safe`).
2. Batch sözleşmesi gerçek V5 verisinde ve CUDA'da doğrulandı.
3. Tamamen maskeli batch güvenliği loss, değerlendirme ve eğitim döngüsü
   seviyesinde doğrulandı; optimizer/scheduler/global step ilerlemiyor.
4. Kalan 9 başarısızlık yalnızca V1/V2 korpus beklentileri ve checkpoint
   envanteriyle ilgili; eğitim güvenliğini etkilemiyor.
5. V5 varsayılan manifesti ile ağırlıklar artık aynı 8 kategoriyi kullanıyor;
   eğitim başlangıçta çökmüyor.
