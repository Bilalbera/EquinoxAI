# EquinoxAI 1.0 — K3 SON EĞİTİM ÖNCESİ DENETİM RAPORU

**Tarih:** 2026-11-29
**Kapsam:** `test_evaluate_stage` hatalarının kök nedeni, K3 pipeline son doğrulaması
**Durum:** Denetim tamamlandı. **Eğitim BAŞLATILMADI.** Checkpoint'ler değişmedi.

---

## 1. İki test hatasının gerçek nedeni

### 1.1 Hata

```
KeyError: 'EQUINOXAI_SYNTH_CHECKPOINT'     (test_checkpoint_load_and_rejections)
KeyError: 'EQUINOXAI_SYNTH_MANIFEST'       (test_cli_metrics_empty_data_and_bad_args)
```

### 1.2 Kök neden: **test ortamı** (üretim kodu değil)

Depoda bu beş değişkenin **tüm geçişleri** tarandı:

```
EQUINOXAI_SYNTH_CHECKPOINT
EQUINOXAI_BAD_CHECKPOINT
EQUINOXAI_MISMATCH_CHECKPOINT
EQUINOXAI_SYNTH_MANIFEST
EQUINOXAI_EMPTY_MANIFEST
```

Sonuç: **yalnızca `tests/integration/test_evaluate_stage.py` içinde** geçiyorlar.
`training/evaluate.py`, `train.py`, `dataset.py` veya başka hiçbir üretim
modülünde bu değişkenler okunmuyor. Yani:

| Soru | Yanıt |
|---|---|
| Testler neden bu değişkenlere ihtiyaç duyuyor? | Sentetik fixture'ları (geçerli küçük checkpoint, reddedilmesi gereken 2 checkpoint, veri manifesti, boş manifest) dışarıdan hazır bekliyorlar |
| Test ortamı neden sağlamıyor? | Depoda bu fixture'ları **üreten hiçbir betik/conftest/CI adımı yok**. `conftest.py`, `pytest.ini`, `Makefile`, CI YAML — hiçbiri mevcut değil (`glob` ile doğrulandı: 0 dosya) |
| Tasarım doğru muydu? | **Kısmen.** "Sentetik checkpoint" fikri doğru, ama fixture üretimi testin kendi içinde olmalıydı. Test, var olmayan bir dış kuruluma bağımlıydı → tek başına çalıştırılamıyordu |
| Sorun nerede? | **Test kodunda/ortamında.** Üretim kodunda hata yok |

Not: Testin "sentetik" checkpoint'ı küçük bir model olamaz, çünkü
`evaluate.load_model_checkpoint` modeli `config` boyutlarıyla **tam** kurar
(vocab 151.669) ve `strict=True` yükler. Bu yüzden geçerli fixture, rastgele
ağırlıklı gerçek boyutlu bir `EquinoxAI` olmak zorunda. Bu tasarım kısıtı
korundu; gerçek checkpoint dosyalarına dokunulmadı.

---

## 2. Yapılan değişiklikler

### 2.1 `tests/integration/test_evaluate_stage.py`

`setUpModule()` / `tearDownModule()` eklendi. Fixture'lar testin **kendi geçici
dizininde** üretiliyor (`tempfile.mkdtemp(prefix="eval_stage_", dir=TEST_HOME)`):

| Fixture | Üretim | Amaç |
|---|---|---|
| `synth_checkpoint.pt` | Rastgele başlatılmış `EquinoxAI` + doğru `config` bloğu | Geçerli checkpoint yüklemesi |
| `bad_checkpoint.pt` | `{"model": {"dummy.weight": …}}` | Ağırlık uyumsuzluğu → `ValueError` |
| `mismatch_checkpoint.pt` | Doğru `config`'in `vocab_size` değeri 2× | Config uyuşmazlığı → `ValueError` |
| `synth_manifest.json` | `categories.qa_chat.documents` = 2 metin | CLI metrik çıktısı (exit 0) |
| `empty_manifest.json` | `categories.qa_chat.documents` = `[]` | Kullanılabilir token yok → sıfır dışı çıkış |

- Değişkenler `os.environ`'a bu değerlerle yazılıyor → test **ortamdan bağımsız**.
- `tearDownModule` değişkenleri siler ve geçici dizini (`~387 MB`) temizler.
- **Test beklentileri düşürülmedi**: aynı 6 test, aynı iddialar, aynı hata
  sınıfları (`ValueError` × 2, exit 0, exit 2, sıfır dışı çıkış). Hiçbir test
  atlanmadı veya `skip` edilmedi.
- Gerçek checkpoint'lere **yazılmadı**; yalnızca okundu.

### 2.2 `config.py` — K3 aşama değerleri uygulandı

K3 planındaki değerler artık gerçekten kodda (bkz. §5). Bu değişiklik eğitim
başlatmaz; yalnızca planı çalıştırılabilir hâle getirir. K2 aşamasının
değerleri `K3_TRAINING_PLAN.md`'de tarihsel kayıt olarak duruyor.

### 2.3 `tests/integration/test_k2_readiness.py` — aşama bağımsız scheduler testi

`test_scheduler_matches_2500_step_horizon` adı ve `assertEqual(…, 2500)` sabiti
K3 bütçesini (2000) yanlış yere düşürüyordu. Test **zayıflatılmadı**, aşama
bağımsız hâle getirildi ve iki değişmez eklendi:

```python
SCHEDULER_TOTAL_STEPS == TRAIN_STEPS == FIRST_STAGE_STEPS
WARMUP_STEPS < SCHEDULER_TOTAL_STEPS
```

LR eğrisi kontrolleri aynen korundu (peak = LR, warmup sonunda LR'a ulaşma,
monoton azalma, son LR < 1e-6, `last_epoch == horizon`). Bu, K3 planının
uyardığı "horizon ≠ bütçe" hatasını da otomatik yakalar.

---

## 3. Test sonuçları: önce / sonra

| Paket | Önce | Sonra |
|---|---|---|
| `test_k3_chat_pipeline.py` | 33/33 OK | **33/33 OK** |
| `test_dataset_quality.py` | 27/27 OK | **27/27 OK** |
| `test_k2_readiness.py` | 23/23 OK | **23/23 OK** (scheduler testi güncellendi) |
| `test_remaining.py` | 11/11 OK | **11/11 OK** |
| `test_evaluate_stage.py` | **4/6** (2 ERROR: `KeyError`) | **6/6 OK** (16,5 s) |
| **Toplam** | 98/100 | **100/100** |
| `training/verify_dataset.py` | TEST BAŞARILI | **TEST BAŞARILI** |
| Geçici fixture artığı | — | **0** (temizlik doğrulandı) |

`test_evaluate_stage` iki kez üst üste çalıştırıldı; her seferinde yeni geçici
dizin oluşturup temizledi (idempotent).

---

## 4. CUDA ve BF16 durumu

| Kontrol | Sonuç |
|---|---|
| PyTorch | 2.11.0+cu128 (CUDA 12.8 derlemesi) |
| `cuda.is_available()` | **True** |
| GPU | NVIDIA GeForce RTX 5060 Ti, capability **12.0**, **15,9 GiB** |
| `torch.cuda.is_bf16_supported()` | **True** |
| BF16 matmul (512×512) | Sonlu (finite), dtype `torch.bfloat16` |
| BF16 autocast forward (EquinoxAI, 8 token) | Çıktı `(1, 8, 151669)`, **sonlu**, tepe alloc **0,52 GiB** |
| CPU fallback | Mevcut (`device="cpu"` yolları testlerde kullanılıyor) |

**Yalnızca forward çalıştırıldı — optimizer adımı, backward veya eğitim döngüsü
yok.** VRAM ölçümü boş model + 8 token içindir; gerçek eğitim belleği bu ölçüm
değildir (K3 planındaki 8–10 GB tahmini ayrı bir analitik hesaptır).

---

## 5. K3 eğitim ayarlarının kodda doğrulanması

Okunan yer: `config.py` (modül sabitleri) + `train.py` (import sırasında okunan
efektif değerler).

| Ayar | Plan | Kodda (doğrulandı) |
|---|---|---|
| Başlangıç checkpoint'i | `equinoxai_k2_best.pt` | Dosya mevcut (1.158.956.551 bayt) |
| Başlangıç yöntemi | yalnızca ağırlıklar | `--init-from` (optimizer/scheduler/scaler/RNG taşınmaz) |
| Optimizer | sıfırdan | `--init-from` yolu optimizer kurmuyor; `--resume` değil |
| Train steps | 2000 | `FIRST_STAGE_STEPS = 2000` + `TRAIN_STEPS = 2000` |
| Learning rate | 2e-4 | `LEARNING_RATE = 2e-4` (`train.LEARNING_RATE = 0.0002`) |
| Warmup | 200 | `WARMUP_STEPS = 200` (`train.WARMUP_STEPS = 200`) |
| Scheduler total steps | 2000 | `SCHEDULER_TOTAL_STEPS = 2000` (`train.… = 2000`) |
| Batch size | 2 | `BATCH_SIZE = 2` |
| Gradient accumulation | 8 | `GRAD_ACCUM_STEPS = 8` → etkin 16 dizi / 16.000 token adım |
| Sequence length | 1000 | `MAX_SEQ_LEN = 1000` |
| Evaluation interval | 100 | `EVAL_EVERY = 100` |
| Evaluation batches | 100 | `EVAL_BATCHES = 100` (sabit 100 pencere) |
| Early stopping patience | 8 | `EARLY_STOPPING_PATIENCE = 8` |
| BF16 | destekleniyorsa etkin | `evaluate.py`/`train.py`: CUDA'da `bfloat16`, desteklenmiyorsa `float16`; destek **doğrulandı** |
| Gradient checkpointing | planla uyumlu | `GRADIENT_CHECKPOINTING = True` |
| EOS boundary | 0,25 | `EOS_BOUNDARY_FRACTION = 0.25` |

`--init-from` ile `scheduler_total_steps` **config'ten** okunur (kod: `state is
None → SCHEDULER_TOTAL_STEPS`). Config 2000 olduğu için cosine LR 2000. adımda
gerçekten sıfıra iner; önceki 2500 değeriyle bu bozulacaktı.

`train.py --help` → exit 0. Yeni checkpoint **yok** (`equinoxai_k3*.pt` araması
boş döndü), yani yanlışlıkla eğitim/çıktı üretilmedi.

---

## 6. Checkpoint bütünlüğü (SHA-256)

| Dosya | Önceki (beklenen) | Şimdi (hesaplanan) | Durum |
|---|---|---|---|
| `equinoxai_k1_best.pt` | `899227ea…` | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | **Değişmedi** |
| `equinoxai_k2_best.pt` | `7cf40a2e…` | `7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8` | **Değişmedi** |
| `equinoxai_k1_2000.pt` | `237366a3…` | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` | Değişmedi |
| `equinoxai_k2.pt` | `646985dc…` | `646985dc26f9238f8838d0a57cccad21d0c36c29e454eb02d5212ebe3cda8ad8` | Değişmedi |
| `.pt` dosya sayısı | 6 | **6** | Yeni checkpoint yok |

---

## 7. Benchmark altyapısı

`tests/generation/test_conversation_benchmark.py` yeniden çalıştırıldı
(`equinoxai_k2_best.pt`, aynı seed ve ayarlar):

```
=== K2-verify: 0/18 otomatik test geçti ===
```

Bu, kayıtlı K2 temel çizgisiyle **birebir aynı** (`0/18`), yani altyapı
deterministik ve çalışır durumda. Sonuç: `training/k3_prep/benchmarks/k2_best_verify.json`.
K3 için aynı komut `--checkpoint training/checkpoints/equinoxai_k3_best.pt
--label K3` ile çalıştırılacak.

---

## 8. K3 eğitim komutu (ÇALIŞTIRILMADI — onay bekliyor)

```bash
cd "Equinox AI/v1"

../.venv/Scripts/python.exe training/train.py \
  --init-from training/checkpoints/equinoxai_k2_best.pt \
  --steps 2000 \
  --checkpoint training/checkpoints/equinoxai_k3.pt \
  --eval-every 100 \
  --eval-batches 100 \
  --patience 8
```

Yollar doğrulandı: `--init-from` dosyası mevcut, çıktı adı `equinoxai_k3.pt`
(henüz yok), çalışma dizini `Equinox AI/v1`. Config'te ek düzenleme
**gerekmiyor** (tüm değerler uygulandı).

Eğitim sonrası:

```bash
../.venv/Scripts/python.exe training/evaluate.py --data training/dataset.json \
  --checkpoint training/checkpoints/equinoxai_k3_best.pt

../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
  --checkpoint training/checkpoints/equinoxai_k3_best.pt --label K3 \
  --save training/k3_prep/benchmarks/k3_best_default.json
```

---

## 9. Hâlâ mevcut riskler

1. **EOS öğrenimi belirsiz.** Boundary oranı 0,25; modelin 1000 tokenlık
   pencerelerin %25'inde bitirme sinyali görmesi yeterli olmayabilir. İlk
   müdahale: 0,50 (tek değişken).
2. **Sohbet verisi korpusun %0,26'sı** (3.599 / 1.410.189 token). Tek aşamada
   davranış oturmayabilir; 100–200 diyalog eklemek en yüksek getirili ikinci adım.
3. **Ezber riski:** 2000 adım ≈ 22,7 epoch. Early stopping (patience 8) gerçek
   koruma; beklenen durma 800–1400.
4. **Bellek/süre tahminleri ölçülmedi** (8–10 GB, 40–70 dk). İlk 100 adımın
   logundan doğrulanmalı; OOM olursa ilk düşürülecek değer `BATCH_SIZE` değil,
   eval sıklığı/ihtiyacı yeniden değerlendirilmeli.
5. **Validation oynaklığı:** coding/mathematics pencereleri küçük; macro ±0,05
   oynayabilir. Karar macro + benchmark birlikte verilmeli.
6. **Benchmark 18 istem / tek seed** — varyans ±1 puan. K3 karşılaştırmasında
   3 seed ortalaması önerilir.
7. **Config artık K3 aşamasını tarif ediyor.** K2'yi yeniden üretmek isteyen
   biri eski değerleri (LR 3e-4, horizon 2500, patience 5) geri almalı; bu
   raporda ve `K3_TRAINING_PLAN.md`'de kayıtlı.

---

## 10. Nihai karar

**K3 EĞİTİME HAZIR.** Kritik testlerin tamamı (100/100) başarılı,
`test_evaluate_stage` hatalarının kök nedeni test ortamıydı ve giderildi,
checkpoint'lerin SHA-256 değerleri değişmedi, K3 ayarları kodda doğrulandı,
CUDA + BF16 çalışıyor, benchmark altyapısı deterministik.

Kalan riskler (§9) eğitimin **başarısını** etkileyebilir; **başlatılabilirliğini**
etkilemiyor. Eğitim, açık onay alınmadan başlatılmayacak.

---

## 11. EĞİTİM SONRASI SONUÇLAR (onay sonrası çalıştırıldı)

> §10 **eğitim öncesi** hazırlık kararıdır. Bu bölüm, onaydan sonra çalıştırılan
> gerçek eğitimin ölçülmüş sonuçlarını ekler ve kabul kararını verir.

### 11.1 Çalıştırma günlüğü

| Olay | Ayrıntı |
|---|---|
| Başlangıç | `--init-from equinoxai_k2_best.pt`, LR 2e-4, warmup 200, horizon 2000 |
| Kesinti | İlk süreç, adım 650'de **harici olarak** sonlandırıldı (traceback yok; süreç ve GPU kullanımı kesildi) |
| Devam | `--resume` ile `equinoxai_k3.pt` (step 500; optimizer/scheduler/scaler/RNG dahil) yüklendi, `--steps 1500` → toplam 2000 |
| Durma | **Early stopping, step 1000** (8 değerlendirme boyunca macro iyileşmedi) |
| Süre | 698,99 s (devam aşaması) |
| Tepe VRAM | **5,03 GB** (planda 8–10 GB tahmin edilmişti — tahmin yüksekti) |
| Çıktı | `equinoxai_k3.pt` (step 1000), `equinoxai_k3_best.pt` (**step 200**) |

Kesinti nedeniyle 500→650 adımları yeniden çalıştı; RNG durumu checkpoint'te
tutulduğu için örnekleme sırası büyük ölçüde aynı kaldı, fakat bu aralık
birebir tekrarlanabilirlik **kanıtlanmadı**.

### 11.2 Validation (macro)

| Adım | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Macro | 4,8010 | **4,7970** | 4,8128 | 4,8008 | 4,8105 | 4,8375 | 4,8364 | 4,8480 | 4,8535 | — |

K2 best tabanı: **4,815603**. En iyi K3 (step 200) = **4,797043** → **−0,01856**.
Ancak step 300'den sonra macro **kötüleşti** (4,85'e kadar), yani LR yüksek
kaldığı sürece model genel kaybı iyileştirirken kategori dengesini bozdu.

### 11.3 18 gruplu sohbet benchmark'ı (`equinoxai_k3_best.pt`, step 200)

| Ayar | Geçen | Ort. token | EOS ile biten | Tekrar | Rakam oranı |
|---|---|---|---|---|---|
| Varsayılan (T=0,7, top-k 40) | **1/18** | 96,0 | **0/18** | %11,6 | %26,2 |
| top-p 0,9 + rep 1,15 + ngram 3 | **3/18** | 96,0 | **0/18** | %0,0 | %12,1 |

Karşılaştırma: K2 best **0/18** (K2+sampling 4/18), K1 **3/18**.

### 11.4 Eşik tablosu (K3 planındaki kabul ölçütleri)

| Ölçüt | Hedef | Ölçülen | Sonuç |
|---|---|---|---|
| Macro validation | ≤ 4,8156 | 4,7970 | **GEÇTİ** |
| Benchmark | ≥ 8/18 | 1/18 (sampling 3/18) | **KALDI** |
| EOS ile biten | ≥ 9/18 | **0/18** | **KALDI** |
| Rakam oranı | ≤ %20 | %26,2 (sampling %12,1) | **KALDI** (ham) |
| Tekrar | ≤ %10 | %11,6 (sampling %0,0) | **KALDI** (ham) |

5 ölçütün **1'i** geçti. Bütün üretimler 96 tokenlık bütçeyi tüketti; model hiç
EOS üretmedi — `EOS_BOUNDARY_FRACTION=0,25` **davranışa yansımadı**.

### 11.5 Yorum

- K3 **loss tarafında** gerçek ve ölçülmüş bir iyileşme sağladı (−0,019 macro) ve
  tekrar/rakam oranını K2'ye göre belirgin düşürdü (19,5→11,6; 44,5→26,2).
- Buna karşın **sohbet davranışı** hedeflenen yere gelmedi: EOS hiç öğrenilmedi,
  yanıtlar hâlâ bütçe sonuna kadar sürüyor, benchmark 1/18.
- En olası nedenler: (a) yalnızca 1000 adım (planlanan 2000'in yarısı) ve early
  stopping'in 200. adımdaki checkpoint'i seçmesi; (b) EOS'un 1000 tokenlık
  pencerelerin yalnızca %25'inde görülmesi; (c) sohbet verisinin korpusun
  %0,26'sı olması.
- Seçim ölçütü (macro) ile hedef davranış (sohbet) **ayrıştı**: macro en iyi
  olduğu nokta, sohbet açısından da en iyi nokta değil. Sonraki turda checkpoint
  seçimi macro + benchmark bileşik ölçütle yapılmalı.

### 11.6 Sonraki adım önerisi (uygulanmadı)

1. Tek değişken: `EOS_BOUNDARY_FRACTION = 0,50`, aynı diğer ayarlarla 1000 adım.
2. Sohbet verisini 55 → 150+ diyaloga çıkar (EOS yoğunluğu doğal artar).
3. Değerlendirme: macro + benchmark birlikte, 3 seed ortalaması.

### 11.7 Bütünlük (eğitim sonrası)

| Dosya | SHA-256 (ilk 16) | Boyut |
|---|---|---|
| `equinoxai_k1_best.pt` | `899227ead55acb92` | 1.158.952.391 |
| `equinoxai_k2_best.pt` | `7cf40a2ef50caf07` | 1.158.956.551 |
| `equinoxai_k3.pt` | `573ef713c23a85d7` | 1.158.955.011 |
| `equinoxai_k3_best.pt` | `659e4e6ecea82494` | 1.158.956.487 |

K1/K2 SHA'ları **değişmedi**. Checkpoint sayısı 6 → 8 (yalnızca K3 çıktıları).
Testler eğitim sonrası tekrar çalıştırıldı: **100/100 OK**.

### 11.8 Nihai karar (eğitim sonrası)

**K3 EĞİTİME HAZIR** ifadesi §10'da eğitim **öncesi** durum içindi ve geçerliliğini
koruyor. Eğitim sonrası model kabulü için: **K3 MODELİ KABUL ÖLÇÜTLERİNİ KARŞILAMIYOR**
(benchmark 1/18, EOS 0/18). Ham ölçümler:
`training/k3_prep/benchmarks/k3_best_default.json`, `k3_best_sampling.json`;
loglar: `training/k3_prep/k3_train.log`, `k3_train_resume.log`.
