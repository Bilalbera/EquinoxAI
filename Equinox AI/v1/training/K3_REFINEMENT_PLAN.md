# EquinoxAI 1.0 K3 — Konuşma Yeteneği Geliştirme (Refinement) PLANI

**Tarih:** 2026-11-29
**Durum:** Hazırlık ve doğrulama tamamlandı. **Eğitim BAŞLATILMADI.**
**Amaç:** K4 değil — mevcut K3 ağırlıklarını koruyarak (`equinoxai_k3_best.pt`)
EOS ile bitirme, talimat izleme ve anlamlı cevap davranışlarını iyileştirmek.

---

## 1. K3'ün ölçülmüş mevcut sorunları

Kaynak: `k3_prep/benchmarks/k3_best_default.json`, `k3_best_sampling.json`,
`k3_prep/eval_holdout_k3_best.log`.

| Ölçüm | K3 best (step 200) | Hedef | Durum |
|---|---|---|---|
| Macro validation loss | 4,797043 | ≤ 4,8156 | iyi |
| 18 gruplu benchmark (ham) | **1/18** | ≥ 8/18 | kötü |
| EOS ile biten cevap | **0/18** | ≥ 9/18 | kötü |
| Ortalama üretilen token | 96,0 / 96 | — | bütçe tüketiliyor (18/18) |
| Rakam yığını oranı | %26,2 (sampling %12,1) | ≤ %20 | kötü |
| 4-gram tekrar | %11,6 (sampling %0,0) | ≤ %10 | sınırda |
| Boş cevap | 0/18 | 0 | iyi |
| Held-out overall loss | 4,559569 | ≤ 4,5596 | referans |

Yorum: model **dil modeli** olarak iyileşiyor (loss düşüyor) ancak **konuşma
davranışı** kazanmıyor. Tek ortak nokta: cevabı bitirme sinyalinin zayıflığı.

---

## 2. EOS düzeltmesinin teknik gerekçesi ve doğrulaması

### 2.1 Neden EOS?

Causal LM'de yalnızca hedef dizide (shift sonrası `y`) görünen tokenlar
öğrenilir. Model "cevap bitti" davranışını ancak EOS hedefin **son** elemanı
olduğunda öğrenebilir. Rastgele pencerelerde bu olasılık çok düşüktü.

### 2.2 Doğrulamalar (ölçülmüş — `training/k3_prep/eos_measure.py`)

| Kontrol | Sonuç |
|---|---|
| EOS token id | `<\|im_end\|>` = **151645** (chat_format aynı id'yi seçiyor) |
| Yedek token | `<\|endoftext\|>` = 151643 (kullanılmıyor) |
| `decode([151645])` | `''` (özel token; üretimde metne sızmıyor) |
| Belgelerin sonu EOS mu? | train **835/835**, validation **100/100**, qa_chat **129/129** (%100) |
| EOS hedef dizide mi? | Evet: belge sonu EOS, shift sonrası `y`'nin son elemanı |
| Boundary sampling gerçekten seçiyor mu? | Evet: `boundary_fraction=1.0` → 32/32 pencere EOS ile bitiyor (test) |
| Shift doğru mu? | Evet: `y[:, :-1] == x[:, 1:]`, `y` sonu pencere sonu (test) |
| EOS loss'a dahil mi? | Evet: `y` üzerinden `cross_entropy`, `IGNORE_INDEX=-100` yalnızca maskede |
| Eğitim ve inference biçimi aynı mı? | Evet: tek kaynak `training/chat_format.py`; 5 eğitim belgesi birebir round-trip (test) |
| Validation'da boundary kapalı mı? | Evet: `train_boundary_windows == 0` (test) |

### 2.3 Oran değişimi: 0,25 → 0,50 (uygulandı)

1000 pencere üzerinde ölçüm (`config.EOS_BOUNDARY_FRACTION`):

| Oran | Son tokenı EOS olan pencere | En az bir EOS içeren pencere | Boundary sayacı |
|---|---|---|---|
| 0,00 | 1/1000 (%0,1) | 111/1000 (%11,1) | 0 |
| 0,25 | 246/1000 (%24,6) | 335/1000 (%33,5) | 244 |
| **0,50** | **475/1000 (%47,5)** | **541/1000 (%54,1)** | 475 |

**Kategori dağılımı bozulmuyor** (1000 örnek, hedef ağırlıklara karşı):

| Kategori | Ağırlık | 0,00 | 0,25 | 0,50 |
|---|---|---|---|---|
| turkish_general_knowledge | 22,79 | 22,8 | 21,4 | 21,6 |
| coding_programming | 10,28 | 9,5 | 9,4 | 9,1 |
| mathematics_logic | 4,11 | 4,3 | 4,3 | 5,0 |
| science_technology | 21,47 | 22,2 | 22,5 | 23,9 |
| qa_chat | 5,73 | 5,8 | 6,7 | 6,0 |
| technical_explanations | 14,16 | 14,4 | 14,3 | 13,8 |
| english_other_languages | 21,45 | 21,0 | 21,4 | 20,6 |

Sapmalar ±1,5 puan içinde (1000 örnekle beklenecek örnekleme gürültüsü);
sistematik kayma yok. **%47,5 < %50** farkı örnekleme gürültüsüdür (n=1000,
σ≈1,6 puan), kod hatası değil: boundary seçilen her pencere `combined[-needed:]`
ile belge sonuna hizalanıyor.

---

## 3. Bağımsız (held-out) değerlendirme manifesti

### 3.1 Yapı

`training/k3_prep/eval_holdout.json` — `training/evaluate.py`'nin beklediği biçim:

```json
{"categories": {
  "<kategori>": {
    "documents": [{"text": "..."}, {"text": "..."}],
    "target_score_percent": 95,
    "source": "k3_prep/eval_holdout_raw.json (bu oturumda yazıldı)"
  }
}}
```

- 7 kategori × 2 belge = **14 belge / 2.023 token** (evaluate.py ölçtü).
- İçerik bu oturumda **özgün** yazıldı; eğitim korpusundan alınmadı.
- `qa_chat` belgeleri eğitimdeki sohbet biçiminde (`Kullanıcı:` / `EquinoxAI:`).
- Eğitim manifesti (`dataset.json`) ve validation split'i **değiştirilmedi**.

### 3.2 Sızıntı denetimi (ölçülmüş — `training/k3_prep/build_eval_holdout.py`)

Eğitim korpusu: **935 belge / 755.982 adet 8-gram** (tüm `.jsonl` kaynakları).

| Kategori | 8-gram sızıntısı | En uzun ortak kelime dizisi | Tam eşleşme |
|---|---|---|---|
| turkish_general_knowledge (2) | %0,00 | 3 / 4 | yok |
| coding_programming (2) | %0,00 | 3 / 3 | yok |
| mathematics_logic (2) | %0,00 | 3 / **7** | yok |
| science_technology (2) | %0,00 | 3 / 2 | yok |
| qa_chat (2) | %0,00 | 3 / 5 | yok |
| technical_explanations (2) | %0,00 | 3 / 3 | yok |
| english_other_languages (2) | %0,00 | 5 / 4 | yok |

Eşikler: 8-gram payı ≤ %10, ortak dizi < 8 kelime, tam eşleşme yok → **temiz**.
En uzun ortak dizi 7 kelime (matematik belgesinde "rakamları toplamı ... 9'a
bölünür" gibi genel bir ifade); 8-gram düzeyinde hiç örtüşme yok.

### 3.3 Aynı held-out veriyle K1/K2/K3 temel çizgisi

`training/evaluate.py --data training/k3_prep/eval_holdout.json`:

| Model | Overall loss | Perplexity | Next-token acc | Log |
|---|---|---|---|---|
| K1 best | 4,670795 | 106,783 | %24,07 | `k3_prep/eval_holdout_k1_best.log` |
| K2 best | 4,616984 | 101,188 | %25,06 | `k3_prep/eval_holdout_k2_best.log` |
| **K3 best** | **4,559569** | **95,5423** | %25,66 | `k3_prep/eval_holdout_k3_best.log` |

Kategori bazında K3 her kategoride K1'den iyi; K2'ye göre 6/7 kategoride iyi,
`english_other_languages` neredeyse eşit (7,492986 vs 7,488865). Refinement
sonrası karşılaştırma bu dosyayla yapılacak.

---

## 4. Eğitim ayarları ve mevcut kodla karşılaştırma

| Ayar | İstenen | Kodda şu an | Uyum |
|---|---|---|---|
| Başlangıç checkpoint'i | `equinoxai_k3_best.pt` | `--init-from` ile verilecek | ✅ |
| Yalnızca ağırlıklar | evet | `--init-from` optimizer/scheduler/scaler/RNG taşımıyor | ✅ |
| Maksimum adım | 1000 | `--steps 1000` | ✅ |
| Learning rate | 2e-4 | `LEARNING_RATE = 2e-4` | ✅ |
| Batch size | 2 | `BATCH_SIZE = 2` | ✅ |
| Gradient accumulation | 8 | `GRAD_ACCUM_STEPS = 8` | ✅ |
| Sequence length | 1000 | `MAX_SEQ_LEN = 1000` | ✅ |
| Warmup | **100** | `WARMUP_STEPS = 100` | ✅ (onayla uygulandı) |
| Scheduler horizon | **1000** | `SCHEDULER_TOTAL_STEPS = 1000`, `FIRST_STAGE_STEPS = 1000` | ✅ (onayla uygulandı) |
| Evaluation interval | 100 | `EVAL_EVERY = 100` | ✅ |
| Early stopping patience | 8 | `EARLY_STOPPING_PATIENCE = 8` | ✅ |
| BF16 | destekleniyorsa | CUDA'da BF16 (destek doğrulandı) | ✅ |
| Gradient checkpointing | mevcut | `GRADIENT_CHECKPOINTING = True` | ✅ |
| EOS boundary | 0,50 | `EOS_BOUNDARY_FRACTION = 0.50` | ✅ (bu oturumda uygulandı) |
| Ara benchmark | her 100 adımda | `BENCHMARK_EVERY = 100`, `training/in_memory_benchmark.py` | ✅ (onayla uygulandı) |

### 4.1 Scheduler eğrisi (uygulandı)

Uygulanan değerler (`config.py`):

```python
WARMUP_STEPS = 100
SCHEDULER_TOTAL_STEPS = 1000
TRAIN_STEPS = 1000
FIRST_STAGE_STEPS = 1000
```

`train.py` bu dört değeri de `config`'ten okur (`WARMUP_STEPS`,
`SCHEDULER_TOTAL_STEPS`, `FIRST_STAGE_STEPS`); `SCHEDULER_TOTAL_STEPS ==
TRAIN_STEPS` değişmezi korunur ve `tests/integration/test_training_benchmark_integration.py`
bunu doğrular.

Eğri (LR = 2e-4):

| Adım | LR |
|---|---|
| 1 | 2,0e-6 |
| 50 | 1,0e-4 |
| 100 | 2,0e-4 (tepe) |
| 250 | 1,867765e-4 |
| 550 | 1,003491e-4 |
| 750 | 3,598903e-5 |
| 900 | 6,150698e-6 |
| 1000 | 6,092342e-10 |

Horizon 2000 olsaydı 1000. adımda LR 3,4e-5'te kalırdı; yeni eğri bütçe
sonunda gerçekten sıfıra iner.

### 4.2 Bellek içi benchmark (uygulandı, checkpoint yok)

Her `BENCHMARK_EVERY = 100` adımda **eğitilmekte olan model nesnesi** üzerinde
18 istemlik benchmark çalışır (`training/in_memory_benchmark.py`). Hiçbir
snapshot `.pt` dosyası yazılmaz; yalnızca
`training/k3_prep/refinement_benchmarks/benchmark_stepNNNN.json` yazılır.

Her değerlendirmede **iki kod çözme** çalışır ve ayrı ayrı kaydedilir:

* `raw` — argmax (top-k 1), ham üretim;
* `sampling` — T=0,7, top-k 40 (seçim politikasının kullandığı birincil ölçüm).

Aynı 18 istem, seed 1234, 96 token. Her varyant için `passed`, `meaningful`,
`eos_hits`, `avg_digits`, `avg_repeat`, `empty`, `ran_to_max` ve `results[]`
(ham yanıt metinleri) yazılır. `benchmark` bloğu süreyi, varyant başına süreyi,
ortalama adım süresine oranı ve CUDA bellek öncesi/sonrası/tepesini içerir.

Korunan durum: model train/eval modu (tüm alt modüller), Python/torch/CUDA/
NumPy RNG, gradyanlar (`None` kalır), optimizer/scheduler/scaler. Benchmark
`torch.inference_mode` içinde çalışır; CUDA sayaçları yalnızca okunur,
`reset_peak_memory_stats` çağrılmaz.

### 4.3 Ölçülen maliyet (2 adımlık kuru çalıştırma, RTX 4060 Ti 16 GB sınıfı)

| Ölçüm | Değer |
|---|---|
| Optimizer adımı (saf eğitim) | ~2,45 s |
| Bir benchmark değerlendirmesi (18 istem × 2 varyant) | ~34 s (raw 17,1 s + sampling 16,9 s) |
| 1000 adımda benchmark (10 değerlendirme) | ~5,7 dk |
| Benchmark'ın ek CUDA tepe belleği (eğitim sırasında) | **0,000 GB** (tepe 5,03 GB → 5,03 GB) |
| Benchmark'ın tek başına ek tepe belleği | +0,178 GB (0,363 → 0,541 GB) |

Yani süre maliyeti ~%14, bellek maliyeti pratikte sıfır; en uzun benchmark
(eğitim sırasında) eğitimin kendi tepe noktasının altında kalır.

---

## 5. Checkpoint koruma stratejisi

- **Hiçbir mevcut checkpoint'e yazılmaz.** Eğitim çıktısı:
  - `training/checkpoints/equinoxai_k3_refined.pt` (en son)
  - `training/checkpoints/equinoxai_k3_refined_best.pt` (macro'ya göre en iyi)
- K3/K2/K1 dosyaları salt okunur kalır; mevcut SHA-256 (bu oturumda yeniden
  hesaplandı, değişmedi):

| Dosya | SHA-256 (ilk 16) |
|---|---|
| `equinoxai_k1_best.pt` | `899227ead55acb92` |
| `equinoxai_k2_best.pt` | `7cf40a2ef50caf07` |
| `equinoxai_k3.pt` | `573ef713c23a85d7` |
| `equinoxai_k3_best.pt` | `659e4e6ecea82494` (tam: `659e4e6e…42e7`) |

- K3 best içeriği doğrulandı: `step=200`, `config.vocab_size=151669`,
  `n_layers=6`, 96.569.856 parametre, tüm ağırlıklar sonlu (finite), `strict=True`
  yükleme başarılı, dosya 1.158.956.487 bayt.
- Geri dönüş: refinement sonucu kötüyse `equinoxai_k3_best.pt` yerinde durur.

---

## 6. Checkpoint seçim politikası (önceden tanımlı, tekrarlanabilir)

Betik: `training/k3_prep/select_refined_checkpoint.py`
(smoke test: `selection_smoke.json` — K3 best'i K2 best'e tercih etti).

**Kabul kapısı:** `macro ≤ 4,797043 + 0,05 = 4,847043`. Kapıyı geçemeyen aday
seçilemez (validation'ı bozup benchmark'ı özelleştiren adaylar elenir).

**Sıralama (sözlüksel, elle müdahale yok):**

1. benchmark geçen test sayısı ↓ (yüksek iyi)
2. EOS ile biten cevap sayısı ↓ (yüksek iyi)
3. rakam yığını oranı ↑ (düşük iyi)
4. 4-gram tekrar oranı ↑ (düşük iyi)
5. macro validation loss ↑ (düşük iyi)
6. adım ↑ (erken olan tercih)

Benchmark ayarları sabit: 18 istem, 96 token, T=0,7, top-k 40, seed 1234.
Aynı istem seti her adayda aynı sırayla çalışır.

### 6.1 Aşırı optimizasyon riski (açıkça raporlanır)

- Seçim ölçütü ile nihai kabul ölçütü **aynı 18 istemdir** → seçim yanlılığı
  (benchmark'a aşırı uyum) olasıdır. Bu yüzden:
  - Karar **tek başına benchmark'a bırakılmaz**; macro kapısı zorunlu,
  - Held-out loss (`eval_holdout.json`) her turda ayrıca raporlanır,
  - Nihai kabulde 3 seed ortalaması ve insan okuması önerilir,
  - Benchmark seti genişletilmedikçe (18 → 40+ istem) seçim güvenilirliği
    sınırlıdır; bu bilinen bir kısıttır.

---

## 7. Generation başarı ölçütleri (refinement kabulü)

| Ölçüt | Eşik | Neden |
|---|---|---|
| Benchmark (ham) | ≥ 8/18 | davranışın genişliği |
| EOS ile biten | ≥ 9/18 | cevabı bitirme |
| Rakam yığını | ≤ %20 | anlamsız sayı üretimi |
| 4-gram tekrar | ≤ %10 | döngü |
| Boş cevap | 0 | — |
| Macro validation loss | ≤ 4,847043 | dil modeli kalitesi korunmalı |
| Held-out overall loss | ≤ 4,559569 | bağımsız veride gerileme yok |

Sampling sonuçları (top-p 0,9 / rep 1,15 / ngram 3) **ayrı** raporlanır ve
ham sonuçların yerine geçmez. Benchmark validation loss'un yerine geçmez;
ikisi birlikte değerlendirilir.

---

## 8. Testler

Yeni: `tests/integration/test_k3_refinement.py` — **16 test**, hepsi geçiyor.

| Konu | Test |
|---|---|
| EOS id ve eğitim tokenı | `test_eos_token_id_is_training_token` |
| EOS belge sonunda mı | `test_documents_end_with_eos_when_configured`, `..._without_eos_config_...` |
| EOS sampling | `test_boundary_fraction_one_...`, `..._half_hits_configured_rate` |
| Dağılım bozulmuyor | `test_boundary_does_not_skew_category_mix` |
| Validation'da kapalı | `test_validation_never_uses_boundary_sampling` |
| Causal shift / loss | `test_causal_shift_is_single_token` |
| Chat format | `test_prompt_equals_training_render_plus_prefix`, `test_training_chat_documents_round_trip` |
| Held-out sızıntı | `test_holdout_has_no_verbatim_overlap`, `..._matches_training_categories`, `..._reads_with_evaluate` |
| Checkpoint yükleme | `test_k3_best_metadata_and_weights` (SHA + step + 96.569.856 parametre) |
| Seçim politikası | `test_policy_prefers_benchmark_then_eos`, `test_macro_gate_rejects_regression` |

Tüm paketler (bu oturumda çalıştırıldı):

| Paket | Sonuç |
|---|---|
| `test_k3_refinement` | 16/16 OK |
| `test_k3_chat_pipeline` | 33/33 OK |
| `test_dataset_quality` | 27/27 OK |
| `test_k2_readiness` | 23/23 OK |
| `test_remaining` | 11/11 OK |
| `test_evaluate_stage` | 6/6 OK |
| **Toplam** | **116/116 OK** |
| `training/verify_dataset.py` | TEST BAŞARILI |

CUDA/BF16: RTX 5060 Ti, capability 12.0, 15,9 GiB, `is_bf16_supported()` **True**,
BF16 autocast forward sonlu. Resume/optimizer başlangıcı: `--init-from` yolunun
optimizer/scheduler/scaler/RNG yüklemediği kod düzeyinde doğrulandı (K3
eğitiminde de bu yol kullanıldı; log: "optimizer, scheduler, scaler and RNG are
reset for the new stage").

---

## 9. Riskler

1. **1000 adım yeterli olmayabilir.** K3'te 1000 adımda EOS öğrenilmedi;
   0,50 oranı sinyali iki katına çıkarıyor ama garanti değil.
2. **Sohbet verisi hâlâ korpusun %0,26'sı.** Boundary oranı artırmak, aynı
   belgeleri daha sık son-token olarak sunar; ezber riskini bir miktar artırır.
3. **Macro ile davranış ayrışması.** K3'te macro en iyi olduğu adım (200)
   konuşma açısından en iyi değildi. Bu yüzden kapı + sözlüksel sıralama
   kullanılıyor; yine de tek ölçüt güvenilmez.
4. **Benchmark'a aşırı uyum** (§6.1): 18 istem, tek seed.
5. **100 adım çözünürlüğü altyapıda yok** (§4.2) — onaylanmadan protokol eksik.
6. **Warmup/horizon uyuşmazlığı** (§4.1) — düzeltilmezse LR son adımda sıfıra
   inmez, sonuçlar planlanan reçeteden sapar.
7. **Disk:** 100 adımlık snapshot'lar ~11,6 GB ek alan ister.
8. Eğitim sırasında süreç kesilirse `--resume` kullanılır; RNG birebir
   tekrarlanabilirlik garanti edilmez (K3'te yaşandı).

---

## 10. Çalıştırılacak komutlar (ÇALIŞTIRILMADI — onay bekliyor)

Önce §4.1'deki üç config satırı uygulanmalı (warmup 100, horizon 1000).

```bash
cd "Equinox AI/v1"

# 1) Refinement eğitimi (yalnızca ağırlıklar; optimizer sıfırdan)
../.venv/Scripts/python.exe training/train.py \
  --init-from training/checkpoints/equinoxai_k3_best.pt \
  --steps 1000 \
  --checkpoint training/checkpoints/equinoxai_k3_refined.pt \
  --eval-every 100 --eval-batches 100 --patience 8

# 2) Held-out değerlendirme (K1/K2/K3 ile aynı manifest)
../.venv/Scripts/python.exe training/evaluate.py \
  --data training/k3_prep/eval_holdout.json \
  --checkpoint training/checkpoints/equinoxai_k3_refined_best.pt

# 3) 18 gruplu benchmark — ham ve sampling ayrı
../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
  --checkpoint training/checkpoints/equinoxai_k3_refined_best.pt \
  --label refined --save training/k3_prep/benchmarks/refined_raw.json

../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
  --checkpoint training/checkpoints/equinoxai_k3_refined_best.pt \
  --label refined-sampling --top-p 0.9 --repetition-penalty 1.15 \
  --no-repeat-ngram 3 --save training/k3_prep/benchmarks/refined_sampling.json

# 4) Checkpoint seçimi (politika §6)
../.venv/Scripts/python.exe training/k3_prep/select_refined_checkpoint.py \
  --candidates training/checkpoints/equinoxai_k3_refined.pt \
               training/checkpoints/equinoxai_k3_refined_best.pt \
  --save training/k3_prep/selection.json
```

---

## 11. Sonuç

- İki gerçek düzeltme yapıldı: `EOS_BOUNDARY_FRACTION` 0,25 → **0,50** (ölçümle
  doğrulandı, dağılım bozulmuyor) ve `config.py` yorumları güncellendi.
- Bağımsız held-out manifest üretildi, sızıntı denetimi temiz, K1/K2/K3
  karşılaştırma tabanı ölçüldü.
- Seçim politikası + betiği hazır ve smoke test edildi.
- 16 yeni test eklendi; toplam **116/116 test geçiyor**.
- **Eğitim başlatılmadı; hiçbir checkpoint oluşturulmadı veya değiştirilmedi.**

Açık onay bekleyen iki karar: (a) warmup 100 / horizon 1000 düzenlemesi,
(b) her 100 adımda benchmark için snapshot kaydı (§4.2 seçenek 1).
