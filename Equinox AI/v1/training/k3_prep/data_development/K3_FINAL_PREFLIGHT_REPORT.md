# EquinoxAI K3 — Eğitim Öncesi Son Preflight Raporu

**Tarih:** 2026-12-04
**Kapsam:** `training/dataset_k3.json` oluşturma ve gerçek loader/cache/model altyapısıyla son doğrulama
**Sonuç:** **PASS — eğitim başlatılabilir; ancak bu raporda eğitim başlatılmadı.**
**FAIL:** 0 · **WARNING:** 2 · **PASS:** 16

> Eğitim, backward, optimizer adımı, ağırlık güncellemesi veya checkpoint kaydı yapılmadı. K1/K2/K3 checkpoint'leri, `training/dataset.json`, config ve kaynak veri dosyaları değiştirilmedi.

---

## 1. Yönetici Özeti

| Kontrol | Sonuç |
|---|---|
| Yeni manifest | **PASS** — `training/dataset_k3.json`, 1.094 belge |
| Toplam / train / validation | **PASS** — 1.094 / 978 / 116 |
| K3 train / validation | **PASS** — 144 / 16 |
| Validation → train sızıntısı | **PASS** — 0 |
| Gerçek `CategoryDataset` yüklemesi | **PASS** — 1.094 belge, 0 invalid |
| Kategori dağılımı | **PASS** — 7 kategori, beklenen dağılım |
| Assistant masking / EOS | **PASS** — 160/160 K3 belgesi doğru |
| Cache kimliği | **PASS** — `1ea5ad6e8cb6ce7b`, `token-cache-v3` |
| Cache determinizmi | **PASS** — aynı kaynak + tokenizer = aynı kimlik |
| İçerik değişimine duyarlılık | **PASS** — değişen kaynak = değişen kimlik |
| Eski cache koruması | **PASS** — 9.173 dosya / 48.861.017 bayt aynı |
| Checkpoint adı çakışması | **PASS** — 8 yeni adın tamamı boş |
| K2 checkpoint SHA bütünlüğü | **PASS** — önce/sonra aynı |
| CUDA/BF16 forward + loss | **PASS** — finite, 5.291,4 MB peak |
| Model ağırlığı değişmezliği | **PASS** — hash aynı, gradyan yok |
| Eğitim planı / `train.py` uyumu | **PASS** — `--init-from` yalnızca ağırlık yükler |
| Kalıcı K3 cache | **WARNING** — preflight geçici kökte; ilk eğitimde oluşacak |
| Kısa belgeler | **WARNING** — 371 kısa belge; sampler birleştiriyor, veri kaybı yok |

---

## 2. Manifest

### 2.1 Oluşturulan dosya

`training/dataset_k3.json`

- Kaynak: `training/dataset.json` (değiştirilmedi)
- Eklenen iki kaynak yalnızca `qa_chat` altında:
  - `k3_prep/data_development/k3_generated/k3_split/train.jsonl` → `split: "train"`, `document_count: 144`
  - `k3_prep/data_development/k3_generated/k3_split/validation.jsonl` → `split: "validation"`, `document_count: 16`
- K3 satırlarındaki `id` ve `split_group` değerleri değiştirilmedi; kaynak dosyalara yazılmadı.
- Yinelenen path yok; `qa_chat` 11 → 13 kaynak girişi.
- Manifest SHA-256: `60e47fef20f93b24a2dc66cd32138f98178c64b09c97bd24f4642eaa5a7fcd39`

### 2.2 Sayımlar

| Kategori | Belge | Train | Validation |
|---|---:|---:|---:|
| turkish_general_knowledge | 202 | 182 | 20 |
| coding_programming | 39 | 34 | 5 |
| mathematics_logic | 20 | 18 | 2 |
| science_technology | 184 | 162 | 22 |
| qa_chat | 299 | 272 | 27 |
| technical_explanations | 92 | 77 | 15 |
| english_other_languages | 258 | 233 | 25 |
| **Toplam** | **1.094** | **978** | **116** |

`qa_chat` 299 = mevcut 139 belge + K3 split 144 + 16. K3 split'in 160 belgesi toplamın %14,6'sı; yeni K3 belgeleri `qa_chat` içinde.

### 2.3 Yinelenen belge kontrolü

| Kontrol | Sonuç |
|---|---|
| Toplam kaynak belge | 1.094 |
| Aynı metin SHA-256 | **0** |
| Aynı `id` | **0** |
| K3 split metninin mevcut belgelerle çakışması | **0** |
| K3 split `id`'sinin mevcut belgelerle çakışması | **0** |
| `duplicate_sources` (loader) | **0** |

**PASS.** K3 split belgeleri mevcut 934 belgeyle yinelenmiyor.

---

## 3. Dataset Loader Doğrulaması

Gerçek `CategoryDataset.from_json` ile `training/dataset_k3.json` yüklendi:

- `seed=42`, `validation_fraction=0.1`, `seq_len=1000`, `eos_token_id=248046`
- Sonuç: **1.094 belge**, `invalid_documents=0`, `categories_without_validation=[]`
- `source_count=26`, `duplicate_sources=0`
- Train token: **1.340.070**
- Validation token: **170.706**
- Toplam: **1.510.776**

### 3.1 K3 üyeliği ve sızıntı

| Kontrol | Sonuç |
|---|---:|
| K3 train belgesi train havuzunda | **144 / 144** |
| K3 validation belgesi validation havuzunda | **16 / 16** |
| K3 validation grubu train havuzunda | **0** |
| K3 train grubu validation havuzunda | **0** |
| K3 train → validation sızıntısı | **0** |
| K3 validation → train sızıntısı | **0** |

K3 grupları `split_group:qa_chat:<id>` biçiminde korundu; `cluster`/grup bütünlüğü bozulmadı.

### 3.2 Batch örnekleme

QA ağırlığı `1.0` ile 200 train batch'i (400 sekans) üretildi:

| Ölçüm | Sonuç |
|---|---:|
| K3 train grubunun seçilmesi | **754** |
| K3 validation grubunun train batch'inde seçilmesi | **0** |
| Batch şekli | `[2, 1000]` |
| Maskeli hedef | 1.526 true / 474 false |

100 validation batch'i (200 sekans):

| Ölçüm | Sonuç |
|---|---:|
| K3 validation grubunun seçilmesi | **292** |
| K3 train grubunun validation batch'inde seçilmesi | **0** |

**PASS.** K3 train belgeleri eğitim batch'lerine giriyor; K3 validation belgeleri eğitim batch'lerine girmiyor.

---

## 4. Assistant Masking ve EOS

160 K3 belgesinin tamamı `document_token_labels` ile üretildi:

| Kontrol | Sonuç |
|---|---:|
| İncelenen belge | **160** |
| Toplam token | **21.850** |
| Supervised token | **16.959** |
| Maskelenen token | **4.891** |
| Son token = EOS (`248046`) | **160 / 160** |
| Son mask = true | **160 / 160** |
| Hem supervised hem masked içeren belge | **160 / 160** |
| `x` / `y` / mask şekli | `[2,1000]` / `[2,1000]` / `[2,1000]` |
| Boundary penceresinde son `y` = EOS | **2 / 2**, mask true |

**PASS.** Assistant gövdesi loss'a giriyor, kullanıcı turları maskeleniyor; son EOS hedefi doğru. Kısa belgeler (`too_short_documents=371`) kaybolmuyor; sampler aynı split içinde birleştiriyor.

---

## 5. Tokenizer ve Cache

### 5.1 Tokenizer fingerprint

| Alan | Değer |
|---|---|
| Tokenizer SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| Vocab | 248.077 |
| PAD / BOS / EOS | 248044 / 248045 / 248046 |
| Cache EOS | 248046 |
| Fingerprint sürümü | `tokenizer-fingerprint-v1` |

**PASS.** Checkpoint config (`vocab_size=248077`) ile uyumlu.

### 5.2 Cache kimliği

| Alan | Değer |
|---|---|
| Cache sürümü | `token-cache-v3` |
| Cache ID | **`1ea5ad6e8cb6ce7b`** |
| Kaynak dosya sayısı | 26 |
| Kaynak birleşik SHA-256 | `5b235530286214df8104aaffed9fa274194abf4928b96c349b03a0f0b1b91d4c` |
| İlk metadata | `missing` (yeni cache) |
| İkinci yükleme | `reused`, aynı ID |
| Aynı manifest + tokenizer yeniden hesaplandı | **aynı ID** |
| Sentetik kaynak içeriği değişti | **ID değişti** (`6cb2b22dd7ab372a` → `a8029e82e91c696c`) |

**PASS.** Kimlik; tokenizer fingerprint'i, kaynak dosya SHA-256'larını, kategori tanımını, seq_len/EOS/seed/validation oranını ve maskeleme şemasını içeriyor.

> Önceki plandaki `c1b231511d94fc4c` değeri absolute path'li simülasyona aitti. `dataset_k3.json` göreli path kullandığı için gerçek kimlik **`1ea5ad6e8cb6ce7b`** oldu. Bu, planın öngördüğü path'e duyarlılık davranışıdır; hata değildir.

### 5.3 Eski cache koruması

| Cache | Önce | Sonra |
|---|---|---|
| `training/.token_cache` | 9.173 dosya / 48.861.017 bayt | **aynı** |
| `training/.token_cache_new` | yok | **yok** |

Preflight cache'i sistem geçici klasöründe ayrı kökte oluşturuldu ve **temizlendi**. Eski K1/K2 cache'lerine yazılmadı, silinmedi.

---

## 6. Eğitim Planı Kesinleştirme

`K3_TRAINING_PLAN.md` incelendi; aşamalar ve hiperparametreler aşağıdaki gibidir:

| Aşama | Adım | LR | Warmup | Cosine horizon | Başlangıç |
|---|---:|---:|---:|---:|---|
| A | 200 | 3e-5 | 20 | 200 | K2 best |
| B | 200 | 2e-5 | 10 | 200 | A best |
| C | 200 | 1e-5 | 10 | 200 | B best |
| **Toplam** | **600** | — | — | — | — |

Sabitler:

- Batch size **2**
- Gradient accumulation **8** (efektif 16 sekans / 16.000 token)
- Sequence length **1000**
- BF16 autocast; GradScaler kapalı
- Gradient clipping **1.0**
- Her **50** adımda validation
- Her aşama sonunda tam validation + 18 generation promptu
- `--no-benchmark` (eğitim içi generation kapalı; aşama sonunda harici)
- Aşama başına `--patience 3` (3 değerlendirme = 150 adım)

### 6.1 `train.py` uyumu

`training/train.py` incelendi:

- `--init-from` yalnızca `init_state["model"]` yükler.
- Yeni AdamW ve cosine scheduler oluşturulur; `start_step=0`, optimizer/scheduler/scaler/RNG taşınmaz.
- `_checkpoint_mismatches` mimari uyumsuzluğunda sessiz yüklemeyi reddeder.
- `--checkpoint` var olan dosyayı ezmez; `Checkpoint already exists` hatası verir.
- `--steps`, `--lr`, `--warmup`, `--scheduler-total`, `--eval-every`, `--eval-batches`, `--patience`, `--no-benchmark` CLI'da mevcut.

**PASS.** Aşama B/C ağırlıkları önceki aşamadan devam eder; optimizer ve scheduler sıfırlanır. **Eğitim kodu değişikliği gerekmiyor.**

---

## 7. Checkpoint Güvenliği

### 7.1 Yeni adlar

| Ad | Durum |
|---|---|
| `equinoxai_k3_chat_a.pt` | **boş** |
| `equinoxai_k3_chat_a_best.pt` | **boş** |
| `equinoxai_k3_chat_b.pt` | **boş** |
| `equinoxai_k3_chat_b_best.pt` | **boş** |
| `equinoxai_k3_chat_c.pt` | **boş** |
| `equinoxai_k3_chat_c_best.pt` | **boş** |
| `equinoxai_k3_chat_final_best.pt` | **boş** |
| `equinoxai_k3_chat_final_latest.pt` | **boş** |

Mevcut K3 denemeleri korunuyor: `equinoxai_k3.pt`, `equinoxai_k3_best.pt`, `k3_masked*`, `k3_refined*`, `k3_repair*`, `k3_turnstop*`. Bunların hiçbiri okunmadı, yazılmadı veya silinmedi.

### 7.2 K2 bütünlüğü

| Kontrol | Sonuç |
|---|---|
| K2 best SHA-256 (önce) | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| K2 best SHA-256 (sonra) | **aynı** |
| Step | 200 |
| `best_macro_val_loss` | 5,944766 |
| State dict toplamı | 272.946.176 (tied embedding iki kez) |
| Gerçek model parametresi | **145.930.752** |
| Strict yükleme | Başarılı |

**PASS.** K2 checkpoint'i değişmedi; yeni adlarla çakışma yok.

---

## 8. CUDA / BF16 Forward ve Ağırlık Değişmezliği

K2 best CPU'da yüklendi, CUDA'ya taşındı, `model.eval()` altında tek forward yapıldı. **Backward yok; optimizer yok.**

| Ölçüm | Sonuç |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| CUDA / BF16 | True / True |
| Girdi | `[2, 1000]` |
| Logits | `[2, 1000, 248077]`, `torch.bfloat16` |
| Maskeli loss | **5,293389** |
| Loss finite | **True** |
| Supervised hedef | 1.183 |
| Forward süresi | 1,357 s |
| Peak GPU memory | **5.291,4 MB** |
| Parametre gradyanı | **0** |
| Model training mode | **False** |
| Ağırlık hash'i (önce) | `2f8bc3931087cc8fff884fa2d35f5f662705760b59b3f9a18ad76765c5f82ab7` |
| Ağırlık hash'i (sonra) | **aynı** |

**PASS.** Bu yalnızca altyapı smoke testidir; loss değeri model kalitesi veya K3 başarısı olarak yorumlanmamalıdır.

---

## 9. Test Matrisi

| Test | Durum | Kanıt |
|---|---|---|
| Manifest sayımı | **PASS** | 1.094 / 978 / 116 |
| Kategori dağılımı | **PASS** | 7 kategori, tablo 2.2 |
| Split sızıntısı | **PASS** | K3 validation→train 0 |
| Dataset loader | **PASS** | 1.094 belge, invalid 0 |
| K3 train batch üyeliği | **PASS** | 754 seçim / 400 sekans |
| K3 validation train'e sızmıyor | **PASS** | 0 seçim |
| Cache identity determinizmi | **PASS** | aynı ID, `reused` |
| Cache içerik duyarlılığı | **PASS** | ID değişti |
| Eski cache koruması | **PASS** | 9.173 dosya / 48.861.017 bayt |
| Assistant masking | **PASS** | 16.959 supervised / 4.891 masked |
| EOS hedefi | **PASS** | 160/160 son token EOS |
| Boundary EOS | **PASS** | 2/2 |
| CUDA/BF16 forward | **PASS** | finite loss, bf16 logits |
| Model ağırlığı değişmezliği | **PASS** | hash aynı, 0 grad |
| K2 checkpoint SHA | **PASS** | önce/sonra aynı |
| Yeni checkpoint adları | **PASS** | 8/8 boş |
| Eğitim planı / train.py | **PASS** | `--init-from` weight-only |

**Not:** Bu turda 183/183 genel test paketi yeniden çalıştırılmadı; yukarıdaki hedefli preflight kontrolleri çalıştırıldı. Genel paket önceki temizlik turunda 183/183 PASS idi.

---

## 10. WARNING'ler

### WARNING 1 — Kalıcı K3 cache henüz oluşturulmadı

Preflight, "yalnızca `dataset_k3.json` ve rapor oluşturulabilir" kısıtı nedeniyle cache'i sistem geçici klasöründe oluşturup temizledi. Eğitimde kullanılacak kalıcı kök:

```
training/.token_cache_k3
```

İlk aşama bu kökte **`1ea5ad6e8cb6ce7b`** kimliğini oluşturacak. Cache kurulumu ~8–10 s sürdü; eğitim başlangıcında bir kez tekrarlanacak. Eski cache'lere dokunulmayacak.

### WARNING 2 — 371 kısa belge

`too_short_documents=371`; bunlar `seq_len=1000`'den kısa belgeler. Dataset sampler aynı split içindeki belgeleri birleştirerek pencere üretiyor; belge kaybı veya sızıntı yok. K3'ün 160 belgesinin tamamı yüklendi ve maskeleri doğru.

---

## 11. Sonuç

**K3 eğitimi için manifest ve altyapı preflight'ı PASS.**

- `training/dataset_k3.json` hazır; 1.094 belge, 978 train / 116 validation.
- K3 144 train / 16 validation; validation→train sızıntısı 0.
- Gerçek loader 1.094 belgeyi yükledi; K3 train batch'lerde, K3 validation yalnızca validation'da.
- Cache kimliği `1ea5ad6e8cb6ce7b`; deterministik ve içerik değişimine duyarlı.
- K2 best strict yüklendi; BF16 forward finite; ağırlıklar ve checkpoint SHA'sı değişmedi.
- Yeni checkpoint adlarının tamamı boş; eski K3/K1/K2 dosyaları korunuyor.
- Plan 3 × 200 adım, 3e-5 → 2e-5 → 1e-5, batch 2 / accum 8 / seq 1000, BF16, clip 1.0 ile `train.py` tarafından destekleniyor.

**Eğitim başlatılmadı.** Bir sonraki adım, ayrı onayla Aşama A komutunu çalıştırmaktır.
