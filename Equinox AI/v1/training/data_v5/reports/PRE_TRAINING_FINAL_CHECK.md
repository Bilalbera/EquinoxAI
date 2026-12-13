# V5 — İlk Gerçek Eğitim Öncesi Son Kontrol

**Tarih:** 8 Aralık 2026
**Kapsam:** Eğitim başlatmadan önce tüm başlangıç koşullarının doğrulanması
**Sonuç:** **PASS — READY TO START FIRST 1000 STEPS**
**Güvenlik:** Gerçek eğitim başlatılmadı; hiçbir optimizer adımı atılmadı. Gerçek checkpoint, V5 verisi, tokenizer ve model mimarisi değiştirilmedi.

---

## 1. Kontrol listesi

| # | Kontrol | Sonuç |
|---|---|---|
| 1 | Varsayılan manifest `training/dataset_v5.json` | PASS |
| 2 | 8 V5 kategorisi = eğitim ağırlıkları | PASS |
| 3 | Model parametre sayısı 145.930.752 | PASS |
| 4 | Tokenizer vocab 248.077, PAD/BOS/EOS kimlikleri | PASS |
| 5 | CUDA ve BF16 kullanılabilir | PASS |
| 6 | VRAM RTX 5060 Ti 16 GB'da güvenli | PASS (≈7,5 GB / 15,9 GB) |
| 7 | Checkpoint başlangıç stratejisi; eski/uyumsuz yükleme | PASS (düzeltme yapıldı) |
| 8 | Optimizer / scheduler / GradScaler ilk kurulumu | PASS |
| 9 | Scheduler horizon 10.000 adımda doğru | PASS |
| 10 | `--continue` son checkpoint'ten devam | PASS |

---

## 2. Manifest ve kategori ağırlıkları

`train.py` varsayılanı (satır 408):

```python
parser.add_argument("--data", default=str(ROOT / "training" / "dataset_v5.json"))
```

Gerçek çıktı:

```
manifest categories 8 ['coding_programming', 'english_translation', 'general_knowledge',
                       'instruction_following', 'mathematics_logic', 'qa_chat',
                       'science_technology', 'technical_explanations']
weights categories  8 [aynı 8 kategori]
manifest == weights: True
weights sum: 1.0
tokens: 9031924 | docs: 253002
```

`ManifestContract::test_default_manifest_matches_category_weights` bu eşitliği ve
varsayılan manifesti kilitler.

---

## 3. Model ve tokenizer

```
parameters 145930752 | expected 145930752 | match True
tied embeddings True
```

| Alan | Değer |
|---|---|
| `VOCAB_SIZE` | 248077 |
| Tokenizer vocab | 248077 (eşleşiyor) |
| PAD `<|endoftext|>` | 248044 |
| BOS `<|im_start|>` | 248045 |
| EOS `<|im_end|>` | 248046 |
| `chat_format.eos_token_id` | 248046 |

PAD/BOS/EOS birbirinden farklı; eğitim maskesi EOS'u hedef olarak koruyor
(önceki doğrulamalarda `test_eos_target_is_never_masked` PASS).

---

## 4. Donanım, CUDA ve BF16

```
torch 2.15.0+cu134 | cuda build 13.4
cuda available True
bf16 supported True
gpu NVIDIA GeForce RTX 5060 Ti
vram total GB 15.9 | cc 12.0 | sm 36
```

Eğitim kodu CUDA yoksa çalışmayı reddediyor (`RuntimeError`, CPU'ya sessiz düşüş
yok). Bu makinede CUDA hazır.

---

## 5. VRAM ölçümü (gerçek model, gerçek batch/seq)

Yöntem: gerçek `EquinoxAI` (145,9M) CUDA'ya alındı; `BATCH_SIZE=2`,
`MAX_SEQ_LEN=1000`, `GRADIENT_CHECKPOINTING=True`, BF16 autocast ile **forward +
backward** çalıştırıldı. **Optimizer adımı atılmadı**, checkpoint yazılmadı.

```
logits dtype torch.bfloat16 | batch 2 | seq 1000
loss 12.5275 | finite True
peak allocated GB 6.359
peak reserved GB 6.467
static estimate: params 0.544 GB | AdamW m+v 1.087 GB
projected training total GB 7.446
headroom on 16 GB GB 8.446
```

- Ölçülen tepe (ağırlıklar + gradyanlar + aktivasyonlar + CUDA bağlamı): **6,47 GB**.
- AdamW birinci/ikinci momentleri (adım atmadan ayrılmadığı için tahmini):
  **+1,09 GB** → **≈7,45 GB**.
- 15,9 GB'lik kartta **≈8,4 GB** güvenli boşluk kalıyor.
- Gradient accumulation 8 mikro-batch'i sırayla işlediği için tepe belleği
  artırmaz; 10.000 adım da aynı adım başına belleği kullanır.

**Sonuç: RTX 5060 Ti 16 GB üzerinde güvenli.**

> Not: Ölçüm tek başına bu süreçte yapıldı; masaüstü/başka süreçlerin kullanımı
> hesaba katılmadı. Fragmantasyon payı 8,4 GB boşluğun içinde rahatça kalır.

---

## 6. Checkpoint başlangıç stratejisi — bulunan sorun ve düzeltme

### 6.1 Bulgu

Varsayılan `--checkpoint` yolu `training/checkpoints/equinoxai.pt` idi ve **bu
dosya zaten mevcut**: 1.158.949.863 bayt, `step=1000`, **`vocab_size=151669`**
(eski tokenizer), K2 baseline'ı (SHA-256 `0802d282…`).

- Bu hâliyle `python training/train.py` **açılamazdı**: "Checkpoint already
  exists … refusing to overwrite it."
- `--continue` bu dosyayı yüklemeye çalışır ve `_checkpoint_mismatches` ile
  reddedilirdi:

```
saved vocab 151669 | current 248077
mismatches: {'vocab_size': (151669, 248077)}
```

Yani **sessiz/yanlış yükleme yok** (koruma doğru çalışıyor), ancak varsayılan
komut bloke olurdu. Ayrıca uyumsuzluk kontrolü dataset yüklendikten sonra
yapıldığı için boşa tokenizasyon maliyeti oluşurdu.

### 6.2 Düzeltme

`train.py` varsayılan checkpoint yolu V5'e özel hale getirildi:

```python
parser.add_argument("--checkpoint", default=str(ROOT / "training" / "checkpoints" / "equinoxai_v5.pt"))
```

- `equinoxai_v5.pt` ve `equinoxai_v5_best.pt` **henüz yok** → ilk oturum temiz
  başlar.
- Eski `equinoxai.pt` / `equinoxai_best.pt` dosyalarına **dokunulmadı**; SHA-256
  değerleri baseline ile birebir:

```
training/checkpoints/equinoxai.pt
  actual   0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14
  expected 0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14  match True
training/checkpoints/equinoxai_best.pt
  actual   9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009
  expected 9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009  match True
```

- `--init-from training/checkpoints/equinoxai.pt` reddedilir (vocab uyuşmazlığı).
- `--resume/--continue` yalnızca belirtilen/V5 checkpoint'ini yükler.
- Var olan bir checkpoint'in üzerine yazma hâlâ reddediliyor
  (`Checkpoint already exists`).
- Yeni regresyon testi: `test_default_checkpoint_is_v5_specific`.

---

## 7. İlk oturumda optimizer / scheduler / GradScaler

Kod yolu: `AdamW(..., lr=8e-5, weight_decay=0.01, fused=True)` (CUDA),
`create_scheduler(optimizer, scheduler_total_steps, warmup_steps=100)`,
`GradScaler("cuda", enabled=amp_enabled and not use_bf16)`.

Gerçek çıktı:

```
fused AdamW on CUDA: OK | groups 1 | lr 8e-05 | wd 0.01
adam states before first step: 0
bf16: True | GradScaler enabled: False
```

Scheduler davranışı (gerçek `create_scheduler`, horizon 10.000):

```
first LR at step 0: 8.000000000000001e-07   (8e-5 / 100 warmup)
LR after warmup:    8e-05
lr at 1000/10000:   7.837971894457991e-05   (tepenin %98'i)
```

- AdamW durumu ilk adıma kadar boş (lazy) — beklenen.
- BF16 desteklendiği için GradScaler kapalı; FP16'ya düşülürse otomatik etkinleşir.
- Overflow nedeniyle atlanan adımın global step'i artırmadığı ve scheduler'ı
  ilerletmediği önceki turda gerçek `main()` üzerinden doğrulandı.

---

## 8. Scheduler horizon — 10.000 adım hedefi

`config.SCHEDULER_TOTAL_STEPS` varsayılanı **1000**'dir. 10.000 adımlık hedef
için ilk oturumda **`--scheduler-total 10000` zorunludur**; değer checkpoint'e
yazılır ve sonraki `--continue` oturumları bayrak verilmese bile checkpoint'teki
10.000 horizon'unu kullanır.

Yeni test (`test_ten_thousand_step_horizon_is_used_and_restored`, gerçek
`main()`):

```
Oturum 1: --steps 1000 --scheduler-total 10000
  → "LR horizon: 10000", checkpoint scheduler_total_steps=10000,
    step 1000'de LR > 0.9 × 8e-5
Oturum 2: --continue --steps 1000   (bayrak yok)
  → "LR horizon: 10000", step 2000, LR > 0.8 × 8e-5
```

Horizon 1000 kalsaydı 1000. adımda LR sıfıra iner ve sonraki 9 oturum boşa
giderdi. **Bu nedenle başlangıç komutunda `--scheduler-total 10000` şarttır.**

Önceki kayıtlı 1000 adımlık oturum (training/stage_reports/train_history.jsonl):
0,83 sn/adım, 19.334 token/sn → 1000 adım ≈ 14 dakika; 10.000 adım ≈ 2,3 saat
(kaba tahmin, aynı GPU).

---

## 9. `--continue` davranışı

Önceki turda gerçek `main()` ile doğrulandı (13/13 test):

- `--continue` = `--resume` takma adı; checkpoint yoksa açık hata verir.
- 1000 → 2000 → 3000 oturumları doğru yerden devam etti; model sıfırdan başlamadı.
- Kesintide son güvenli checkpoint'ten (500) devam edildi.
- Kaydetme hatasında başarı mesajı üretilmedi.

---

## 10. Çalıştırılan testler (gerçek terminal çıktısı)

```
$ py -3 -m pytest tests/integration/test_1000_step_continuation.py \
      tests/integration/test_release_gate.py::ManifestContract -v --no-header

16 items: 16 passed in 13.83s

...ThreeSessionContinuation::test_ten_thousand_step_horizon_is_used_and_restored PASSED
...ThreeSessionContinuation::test_three_sessions_complete_1000_successful_steps_each PASSED
...CheckpointState::test_checkpoint_contains_all_training_state PASSED
...CheckpointState::test_scheduler_horizon_is_restored_from_checkpoint PASSED
...ScalerState::test_gradscaler_state_is_saved_and_restored PASSED
...ScalerState::test_real_cuda_gradscaler_state_round_trip PASSED
...OverflowDetection::test_overflow_detection_helper PASSED
...OverflowDetection::test_skipped_optimizer_steps_do_not_advance_global_step PASSED
...InterruptionAndFailure::test_atomic_save_leaves_no_partial_or_temporary_file PASSED
...InterruptionAndFailure::test_checkpoint_failure_never_reports_success PASSED
...InterruptionAndFailure::test_interrupted_session_resumes_from_last_safe_checkpoint PASSED
...ContinueCli::test_continue_alias_is_recognized_without_starting_training PASSED
...ContinueCli::test_help_lists_continue_alias PASSED
...ManifestContract::test_default_checkpoint_is_v5_specific PASSED
...ManifestContract::test_default_manifest_matches_category_weights PASSED
```

Önceki tur regresyon durumu (değişmedi): `test_remaining`,
`test_training_benchmark_integration`, `test_release_gate`, `test_target_dataset`
→ 61 passed, 1 bilinen envanter hatası; maskeleme/K2/K3/evaluate/cache/veri
kalitesi → 148 passed, 8 bilinen V1/V2 legacy hatası.

---

## 11. Bu turda değişen dosyalar

1. `training/train.py` — varsayılan checkpoint yolu `equinoxai_v5.pt` yapıldı
   (eski baseline'a işaret etmiyor).
2. `tests/integration/test_release_gate.py` — `test_default_checkpoint_is_v5_specific`.
3. `tests/integration/test_1000_step_continuation.py` —
   `test_ten_thousand_step_horizon_is_used_and_restored`.

Gerçek checkpoint, V5 verisi, tokenizer, model mimarisi ve config değerleri
değiştirilmedi.

---

## 12. İlk 1000 adım için komutlar

```bash
# 1) İlk oturum — 0 → 1000 başarılı optimizer step, 10.000 adımlık LR horizon'u
python training/train.py --steps 1000 --scheduler-total 10000

# 2) Sonraki her oturum — kaldığı yerden 1000 adım daha
python training/train.py --continue --steps 1000
```

- Checkpoint: `training/checkpoints/equinoxai_v5.pt` (+ `equinoxai_v5_best.pt`).
- `--scheduler-total 10000` yalnızca ilk oturumda verilir; checkpoint'te saklanır.
- Horizon'u sonradan değiştirmek gerekirse `--scheduler-total` her oturumda
  verilebilir.

---

## 13. Son Karar

**PASS — READY TO START FIRST 1000 STEPS**

Gerekçe:

1. Varsayılan manifest V5 ve 8 kategori ağırlıklarla birebir; toplam ağırlık 1,0.
2. Model tam 145.930.752 parametre; tokenizer 248.077 ve PAD/BOS/EOS doğru.
3. CUDA + BF16 hazır; gerçek batch/seq ile tepe VRAM ≈7,45 GB, 16 GB'da güvenli.
4. Checkpoint başlangıcı net: V5'e özel yeni yol, eski baseline dokunulmadan
   korunuyor ve uyumsuz checkpoint yüklenmesi engelleniyor.
5. İlk oturumda optimizer/scheduler/GradScaler doğru kuruluyor.
6. 10.000 adımlık horizon ilk oturumda kurulup sonraki oturumlarda korunuyor.
7. `--continue` doğrulandı; kesinti ve kaydetme hatası senaryoları güvenli.
