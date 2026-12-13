# V5 — 1.000 Adımlık Eğitim ve Checkpoint Devam Sistemi Doğrulaması

**Tarih:** 8 Aralık 2026
**Kapsam:** Gerçek `train.main()` döngüsü, 3 × 1.000 başarılı optimizer step, checkpoint devam sistemi
**Sonuç:** 13/13 yeni sentetik test PASS → **DECISION A — 1000-STEP TRAINING SYSTEM READY**
**Güvenlik:** Gerçek eğitim başlatılmadı; gerçek veri, gerçek checkpoint, V5 veri seti, tokenizer ve model mimarisi kullanılmadı/değiştirilmedi.

---

## 1. Yöntem

Testler **gerçek `training/train.py::main()`** fonksiyonunu çalıştırır. Yalnızca
şu bağımlılıklar geçici olarak sentetik nesnelerle değiştirilir (test sonunda
aynen geri yüklenir):

| Bileşen | Sentetik karşılık |
|---|---|
| `EquinoxAI` | `TinyLM` — `Embedding(64,16) + Linear(16,64)`, ~2K parametre, CPU |
| `EquinoxaiTokenizer` | 64 kelimelik stub |
| `CategoryDataset` | Rastgele `(batch, 8)` token + tümü True maske üreten fake dataset |
| `category_macro_metrics` | Sabit, sonlu metrik döndüren stub |
| `torch` (yalnızca train modülünde) | Cihazı CPU'ya yönlendiren proxy |
| `stage_eval` | No-op modül |

`torch.device` **global olarak monkeypatch edilmedi** (bu, torch internals'ında
`isinstance(device, torch.device)` hatası veriyordu); bunun yerine yalnızca
`train` modülünün gördüğü `torch` nesnesi proxy'lendi. Böylece gerçek torch
davranışı bozulmadan `device = cpu` yolu izlenir.

Her oturum kendi geçici dizininde çalışır (`TEST_HOME/sessions_*`,
`interrupt_*`, `overflow_*` vb.). Komut satırı gerçek CLI'dır:

```
python training/train.py --data <tmp>/manifest.json --checkpoint <tmp>/equinoxai.pt \
    --steps 1000 --batch-size 1 --grad-accum 1 --eval-every 1000 --eval-batches 1 \
    --no-benchmark --scheduler-total 3000
# devam:
python training/train.py ... --continue
```

---

## 2. Yapılan düzeltme

**`training/train.py`:** Devam oturumu için istenen `--continue` bayrağı yoktu,
yalnızca `--resume` vardı. Aynı davranışa bağlanan takma ad eklendi:

```python
parser.add_argument("--resume", "--continue", dest="resume", action="store_true",
                    help="Son checkpoint'ten devam et (--continue takma adı)")
```

`--resume` davranışı değişmedi; mevcut CLI uyumluluğu korundu.

---

## 3. 1.000 başarılı optimizer step kuralı — doğrulama

Kod yolu (`train.py`):

```python
while step < total_steps:                       # total = start_step + run_steps
    ...
    updated = optimizer_step_succeeded(scaler, scale_before)
    if updated:
        scheduler.step()
        step += 1                               # yalnızca gerçek güncellemede
    else:
        consecutive_overflows += 1
    optimizer.zero_grad(set_to_none=True)
    if not updated:
        continue
```

Üç gerçek `main()` oturumu:

```
session 1: 2.05s | checkpoint step 1000 | scheduler 1000 | Step 1/1000 ...
session 2: 0.90s | checkpoint step 2000 | scheduler 2000 | Step 1001/2000 ...
session 3: 0.88s | checkpoint step 3000 | scheduler 3000 | Step 2001/3000 ...
```

- İlk oturum 0 → 1000, ikinci 1000 → 2000, üçüncü 2000 → 3000 tamamladı.
- Her oturumda `completed_optimizer_steps: 1000`, `start_step` ve `end_step`
  değerleri checkpoint ile tutarlı.
- Devam oturumları 1'den değil, önceki `step + 1`'den başladı; model ağırlıkları
  üç oturum boyunca değişti (sıfırdan başlatma yok).

---

## 4. Checkpoint state doğrulaması

`save_checkpoint` çıktısında bulunan alanlar (test ile doğrulandı):

| Alan | Doğrulama |
|---|---|
| `model` | Tüm ağırlıklar; taze modele yüklendi, birebir eşit |
| `optimizer` | AdamW state; geri yüklendi, param başına `step` değerleri global step'e eşit |
| `scheduler` | `LambdaLR` state; `last_epoch` = global step |
| `scaler` | Etkin GradScaler'da `state_dict` kaydedilir/geri yüklenir (CPU'da `None`) |
| `step` / `optimizer_step` | İkisi de başarılı adım sayısına eşit |
| `scheduler_total_steps` | LR horizon'u checkpoint'te saklanır, devamda kullanılır |
| `rng` | `python`, `torch`, `dataset_train`, `dataset_validation` durumları |
| `config` | `vocab_size`, `d_model`, `n_layers`, `n_heads`, `ffn_dim`, `max_seq_len`, `dropout`, `tie_embeddings`, `batch_size`, `grad_accum_steps` |
| `best_val_loss`, `last_val_loss`, `macro_val_loss`, `best_macro_val_loss`, `bad_evals` | Erken durdurma/en iyi model durumu |

**Epoch/veri konumu:** Eğitim adım bazlıdır (epoch kavramı yok). Veri konumu,
dataset'in train/validation RNG durumları ve global step ile tam olarak temsil
edilir; devam aynı örnekleme akışından sürer.

**Scheduler horizon notu:** Varsayılan `SCHEDULER_TOTAL_STEPS = 1000`'dir.
1.000'in ötesine devam ederken horizon `--scheduler-total` ile (veya checkpoint'te
kayıtlı değerle) yükseltilmelidir; aksi hâlde cosine eğrisi 1.000'de sıfıra iner.
Checkpoint horizon'u sakladığı için `--scheduler-total` verilmeyen devamda da
kayıtlı değer kullanılır (test: `LR horizon: 3000`).

---

## 5. GradScaler atlanan adım testi

### 5.1 Gerçek karar fonksiyonu

`optimizer_step_succeeded` üç durumda doğrulandı:

| Senaryo | Beklenen | Sonuç |
|---|---|---|
| Scaler kapalı | `True` | PASS |
| Etkin, ölçek aynı (1024 → 1024) | `True` | PASS |
| Etkin, ölçek düştü (1024 → 512, overflow) | `False` | PASS |

### 5.2 Döngü muhasebesi

Gerçek `main()` koşusunda `optimizer_step_succeeded` her 3. çağrıda `False`
dönecek şekilde sarıldı (overflow simülasyonu), 100 başarılı adım hedeflendi:

- Deneme sayısı **> 100** (atlanan adımlar hedefe sayılmadı).
- Checkpoint `step` = **100**, `scheduler.last_epoch` = **100**.
- Özet: `completed_optimizer_steps: 100`, `end_step: 100`.

### 5.3 Gerçek GradScaler state

`torch.cuda.is_available()` olan bu makinede gerçek
`torch.amp.GradScaler("cuda", enabled=True)` state'i kaydedilip geri yüklendi;
`state_dict` birebir eşit. CUDA yoksa bu test `skipUnless` ile atlanır.

> Sınırlama: CPU'da GradScaler kapalı olduğu için gerçek AMP overflow
> üretilemez. Overflow, gerçek karar fonksiyonunun (`optimizer_step_succeeded`)
> döndürdüğü değer üzerinden simüle edildi; bu nedenle simülasyonda optimizer
> parametreleri yine güncellenir, yalnızca **global step / scheduler** muhasebesi
> doğrulanır. Gerçek overflow'da `scaler.step(optimizer)` optimizer'ı tamamen atlar.

---

## 6. Kesinti, devam ve hata davranışı

| Test | Sonuç |
|---|---|
| 620. denemede yapay çökme → son güvenli checkpoint (500) korunur | PASS |
| Çökme sonrası `--continue --steps 500` → `Step 501/1000`, final step 1000 | PASS |
| Başarısız oturumda `TRAINING FINISHED` yazılmaz | PASS |
| `save_checkpoint` hata verirse oturum başarı bildirmez, checkpoint oluşmaz | PASS |
| Başarısız atomik yazma sonrası `.tmp` veya hedef dosya kalmaz | PASS |
| Başarılı atomik yazma sonrası `.tmp` kalmaz | PASS |

`save_checkpoint` geçici dosyaya yazıp `fsync` + `os.replace` kullanır; yazma
sırasında hata oluşursa istisna yukarı taşınır ve `main()` başarı özetine
ulaşamaz.

---

## 7. Çalıştırılan testler ve gerçek terminal çıktıları

```
$ py -3 -m pytest tests/integration/test_1000_step_continuation.py -v --no-header

tests/integration/test_1000_step_continuation.py::ThreeSessionContinuation::test_global_step_equals_successful_optimizer_steps PASSED
tests/integration/test_1000_step_continuation.py::ThreeSessionContinuation::test_three_sessions_complete_1000_successful_steps_each PASSED
tests/integration/test_1000_step_continuation.py::CheckpointState::test_checkpoint_contains_all_training_state PASSED
tests/integration/test_1000_step_continuation.py::CheckpointState::test_scheduler_horizon_is_restored_from_checkpoint PASSED
tests/integration/test_1000_step_continuation.py::ScalerState::test_gradscaler_state_is_saved_and_restored PASSED
tests/integration/test_1000_step_continuation.py::ScalerState::test_real_cuda_gradscaler_state_round_trip PASSED
tests/integration/test_1000_step_continuation.py::OverflowDetection::test_overflow_detection_helper PASSED
tests/integration/test_1000_step_continuation.py::OverflowDetection::test_skipped_optimizer_steps_do_not_advance_global_step PASSED
tests/integration/test_1000_step_continuation.py::InterruptionAndFailure::test_atomic_save_leaves_no_partial_or_temporary_file PASSED
tests/integration/test_1000_step_continuation.py::InterruptionAndFailure::test_checkpoint_failure_never_reports_success PASSED
tests/integration/test_1000_step_continuation.py::InterruptionAndFailure::test_interrupted_session_resumes_from_last_safe_checkpoint PASSED
tests/integration/test_1000_step_continuation.py::ContinueCli::test_continue_alias_is_recognized_without_starting_training PASSED
tests/integration/test_1000_step_continuation.py::ContinueCli::test_help_lists_continue_alias PASSED

============================= 13 passed in 11.72s ==============================
```

İlgili mevcut testler (regresyon):

```
$ py -3 -m pytest tests/integration/test_remaining.py \
      tests/integration/test_training_benchmark_integration.py \
      tests/integration/test_release_gate.py tests/integration/test_target_dataset.py -q
1 failed, 61 passed, 6 subtests passed in 77.88s
FAILED ...test_checkpoint_set_has_no_extra_or_missing_files
```

Tek hata, diskte baseline dışında duran 15 eski deneysel checkpoint'in
envanter farkıdır (dosyalar korunuyor; `test_checkpoint_hashes_match_release_baseline`
PASS). Eğitim/checkpoint güvenliğiyle ilgili değildir.

```
$ py -3 -m pytest tests/integration/test_p1_masking.py tests/integration/test_k2_readiness.py \
      tests/integration/test_k3_chat_pipeline.py tests/integration/test_k3_warning_resolution.py \
      tests/integration/test_evaluate_stage.py tests/integration/test_cache_identity.py \
      tests/integration/test_dataset_quality.py -q
8 failed, 148 passed, 1768 subtests passed in 133.16s
```

8 hata, `training/dataset.json` (V1/V2 manifesti) üzerinden eski kategori
adlarını/korpus toplamlarını bekleyen LEGACY testlerdir; bu görevde değişen
dosyalarla ilgisi yoktur ve eğitim güvenliğini etkilemez.

---

## 8. Test listesi ve sonuçları

| # | Test | Sonuç |
|---|---|---|
| 1 | Üç oturum 0→1000→2000→3000, her biri 1000 başarılı adım | PASS |
| 2 | Devam oturumları 1001/2001'den başlar, sıfırdan başlamaz | PASS |
| 3 | `global_step` = başarılı optimizer adımı = scheduler `last_epoch` | PASS |
| 4 | Checkpoint tüm state'i saklar (model/optimizer/scheduler/scaler/step/rng/config) | PASS |
| 5 | Geri yükleme sonrası ağırlıklar, optimizer state ve scheduler birebir | PASS |
| 6 | Scheduler horizon checkpoint'ten geri yüklenir | PASS |
| 7 | GradScaler state kaydı/geri yüklemesi (fake + gerçek CUDA) | PASS |
| 8 | Overflow karar fonksiyonu (kapalı/aynı/düşen ölçek) | PASS |
| 9 | Atlanan optimizer adımı global step'i artırmaz | PASS |
| 10 | Kesintide son güvenli checkpoint korunur | PASS |
| 11 | Kesinti sonrası `--continue` 501'den devam eder | PASS |
| 12 | Checkpoint yazma hatası başarı mesajı üretmez | PASS |
| 13 | Atomik kaydetme: kısmi/geçici dosya kalmaz | PASS |
| 14 | `--continue` CLI takma adı tanınır, eğitim başlatmaz | PASS |

---

## 9. Sınırlar

- 1.000 adımlık oturumlar **küçük sentetik model** ile CPU'da çalıştırıldı;
  gerçek 145,9M parametreli model veya gerçek V5 verisi kullanılmadı.
- GradScaler overflow senaryosu, gerçek AMP overflow yerine karar fonksiyonu
  üzerinden simüle edildi (CPU'da scaler kapalı).
- Gerçek checkpoint dosyalarına, `training/checkpoints/` içeriğine, V5 veri
  setine, tokenizer'a ve model mimarisine dokunulmadı.
- Gerçek eğitim hiçbir koşulda başlatılmadı.

---

## 10. Son Karar

**DECISION A — 1000-STEP TRAINING SYSTEM READY**

- 3 × 1.000 başarılı optimizer adımı gerçek `main()` döngüsünde tamamlandı.
- `global_step` yalnızca başarılı güncellemede arttı; atlanan adımlar hedefe
  sayılmadı.
- Checkpoint tüm eğitim durumunu saklıyor ve `--continue` ile doğru yerden
  devam ediyor.
- Yazma hatası ve kesinti senaryolarında başarı mesajı üretilmiyor; son güvenli
  checkpoint'ten devam ediliyor.
