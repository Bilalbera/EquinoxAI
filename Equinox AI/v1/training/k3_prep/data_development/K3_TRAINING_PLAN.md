# EquinoxAI K3 — Eğitim Planı ve Son Hazırlık

**Tarih:** 2026-12-04
**Kapsam:** K3 eğitimi öncesi plan, baseline ölçümü ve hazırlık denetimi
**Durum:** **PLAN HAZIR — EĞİTİM BAŞLATILMADI.** Optimizer adımı çalıştırılmadı, ağırlık değiştirilmedi, checkpoint yazılmadı, veri/config değiştirilmedi.

> Bu belge bir uygulama değil, onay bekleyen eğitim planıdır. Bu oturumda yalnızca salt-okunur yükleme, değerlendirme ve geçici cache simülasyonu yapıldı.

---

## 1. Yönetici Özeti

K1 (1.000 adım, sıfırdan) ve K2 (200 adım, K1 best'ten devam) validation kaybını düşürdü; ancak generation başarısı K1 4/18, K2 3/18'de kaldı. K3'ün veri katkısı küçüktür (mevcut 1.478.622 supervised tokena karşı +16.959, ~%1,15) ve ağırlıklı olarak `qa_chat` içindedir. Bu nedenle K3 için tek seferlik uzun bir koşu yerine **200 adımlık üç aşama (toplam 600)** ve her aşamada mutlak validation + generation kapısı öneriliyor.

**Kritik hazırlık bulgusu:** Mevcut `training/dataset.json` K3 split dosyalarını **içermiyor**. `train.py` yalnızca `--data` manifestindeki kaynakları okur. Eğitimden önce, `dataset.json` değiştirilmeden yeni bir `dataset_k3.json` oluşturulmalı ve iki split dosyası `qa_chat` altına eklenmelidir. Bu yapılmadan K3 verisi eğitime **girmez**.

---

## 2. Önceki Eğitimlerin Karşılaştırması

### 2.1 K1 / K2 özeti

| Metrik | K1 (sıfırdan) | K2 (K1 best'ten devam) | K3 baseline (K2 best, birleşik val) |
|---|---:|---:|---:|
| Optimizer step | 1.000 | 200 | — |
| LR / warmup | 8e-5 / 100 | 4e-5 / 20 | — |
| Cosine horizon | 1.000 | 200 | — |
| Süre | 2.121,57 s (35 dk 22 s) | 440,95 s (7 dk 21 s) | — |
| Ortalama adım | 2,10 s | 2,20 s | — |
| Tokens/s | 7.615,7 | 7.257,0 | — |
| Overall validation loss | 6,18214 | 6,03144 | **6,02686** |
| Macro validation loss | 6,08916 | 5,94477 | **5,95396** |
| Overall perplexity | 484,03 | 416,31 | **414,41** |
| Token accuracy | %15,944 (yeniden ölçüm) | %16,911 | **%16,867** |
| 5 istem generation | 0/5 | 0/5 | 0/5 (tarihsel) |
| 18 istem benchmark | 4/18 | 3/18 | **3/18** |
| EOS ilk-token (Türkçe başkent) | %8,09 (1. sıra) | %7,32 (1. sıra) | %7,89 (1. sıra; BF16 harness) |
| Peak GPU | 8,00 GB | 8,00 GB | — |
| NaN/Inf | Yok | Yok | Yok |

K3 baseline, **K3 birleşik validation setinde** (116 belge; 16'sı yeni K3 validation) 100 pencere/kategori, batch 2, BF16 ve maskeli protokolle ölçüldü. K2'nin tarihsel 6,03144/5,94477 değerleri 100 belgelik eski validation setine aittir; 16 yeni validation belgesi nedeniyle küçük fark normaldir. K3 kararlarında **6,02686 / 5,95396** referans alınmalıdır.

### 2.2 Kategori bazında K3 baseline (K2 best)

| Kategori | Loss | Perplexity | Token accuracy | Token |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 5,8426 | 344,69 | %16,757 | 200.000 |
| coding_programming | 6,2713 | 529,14 | %17,985 | 200.000 |
| mathematics_logic | 4,5073 | 90,68 | %25,693 | 200.000 |
| science_technology | 6,0063 | 405,97 | %15,721 | 200.000 |
| qa_chat | 5,8245 | 338,48 | %19,602 | 135.891 |
| technical_explanations | 6,2583 | 522,35 | %15,273 | 200.000 |
| english_other_languages | 6,9674 | 1.061,48 | %12,303 | 200.000 |
| **Overall** | **6,0269** | **414,41** | **%16,867** | **189.272** |
| **Macro** | **5,9540** | **385,28** | — | — |

### 2.3 Generation baseline (18 resmi istem)

Aynı harness, aynı prompt biçimi, 60 token, T=0,8, top-k 40, seed 1234:

| Ölçüt | K2 best |
|---|---:|
| Otomatik test | **3/18** (turkish_quality, repetition, completion) |
| Anlamlı (boş değil, finite, yankı yok) | 18/18 |
| EOS ile biten | 15/18 |
| Ortalama token | 28,7 |
| Ortalama 4-gram tekrarı | 0,018 |
| Bütçeyi tüketen | 3 |
| Ortalama süre / istem | 0,229 s |

**Yorum:** Validation kaybı K1→K2'de iyileşti, generation 4/18→3/18'e düştü. Loss iyileşmesi tek başına sohbet yeteneği sayılmamalıdır. K3 için birincil hedef yalnızca loss değil; EOS/ilk-token davranışı, boş cevap oranı ve 18 istem geçişidir.

### 2.4 EOS ilk-token baseline (5 sabit istem, BF16)

| İstem | EOS olasılığı | EOS rank | İlk token |
|---|---:|---:|---|
| Türkiye'nin başkenti | %7,89 | 1 | EOS |
| Suyun formülü | %10,87 | 1 | EOS |
| 12 × 8 | %0,96 | 7 | boşluk |
| Python print | %8,18 | 1 | EOS |
| JavaScript console.log | %4,35 | 1 | EOS |

Türkçe/sohbet ve kod sorularında EOS hâlâ 1. sırada. K3'te bu davranışın rank 1'den uzaklaşması, cevabın boş kalmaması koşuluyla hedeflenmeli. (Tarihsel K2 audit'i fp32 ve farklı prompt setiyle ölçtüğü için birebir aynı değildir; K3'te bu harness sabit tutulmalıdır.)

---

## 3. K3 Veri Kaynakları

### 3.1 Kaynaklar ve birleşik hacim

| Kaynak | Belge | Token | Supervised | Not |
|---|---:|---:|---:|---|
| Mevcut ana veri seti | 934 | 1.488.926 | 1.478.622 | `training/dataset.json` |
| K3 `k3_split/train.jsonl` | 144 | 19.668 | — | Yeni, yalnızca train |
| K3 `k3_split/validation.jsonl` | 16 | 2.182 | — | Yeni, yalnızca validation |
| **Birleşik** | **1.094** | **1.510.776** | **1.495.581** | 978 train / 116 validation |

Birleşik train: **978 belge / 1.340.070 token**. Birleşik validation: **116 belge / 170.706 token**. `qa_chat`: **272 train / 27 validation** belge, 43.251 train token. Diğer altı kategori değişmedi.

K3'ün getirdiği yeni supervised token **16.959**; toplam supervised'ın ~%1,13'ü. Assistant-supervised toplamı 14.543 → **30.779** (%0,98 → %2,058). Bu, sohbet davranışında ölçülebilir ama sınırlı bir iyileşme beklenmesi gerektiği anlamına gelir.

### 3.2 Eğitim manifesti — zorunlu ön adım

Mevcut `dataset.json` **değiştirilmemeli**; ayrı bir `training/dataset_k3.json` oluşturulmalıdır:

```
training/dataset.json kopyası
  + qa_chat.documents:
      {"path": "k3_prep/data_development/k3_generated/k3_split/train.jsonl",
       "source": "K3 split train"}
      {"path": "k3_prep/data_development/k3_generated/k3_split/validation.jsonl",
       "source": "K3 split validation"}
```

Bu manifest oluşturulmadan `train.py --data training/dataset.json` çalıştırılırsa **K3 verisi kullanılmaz**. Manifest oluşturma ve doğrulama, bu planın onayından sonraki ayrı bir veri hazırlığı adımıdır; bu oturumda yapılmadı.

### 3.3 Validation sızıntısı doğrulaması

Geçici cache ile birleşik veri yüklendi:

- Train grubu ile validation grubu kesişimi: **0**.
- K3 train 144 belge: **144/144 train** havuzunda.
- K3 validation 16 belge: **16/16 validation** havuzunda; train havuzunda **0**.
- `invalid_documents = 0`; `categories_without_validation = []`.

`train.py` eğitim batch'ini yalnızca `dataset.sample_batch_masked("train", ...)` ile üretir. Validation yalnızca `category_macro_metrics` değerlendirmesinde, `model.eval()` altında ve **backward/optimizer.step olmadan** kullanılır. K3 validation belgeleri gradient eğitimine girmez.

### 3.4 Cache

- Sürüm: **`token-cache-v3`**.
- Kimlik; kategori tanımı, `seq_len`, EOS, seed, validation oranı, maskeleme şeması, tokenizer parmak izi ve **kaynak dosyaların yol + boyut + SHA-256** bilgisini içerir.
- Simülasyonda birleşik cache kimliği: **`c1b231511d94fc4c`** (absolute path'li manifest ile). Manifest göreli yol kullanırsa kimlik değişir; preflight'ta gerçek kimlik kaydedilmelidir.
- Önerilen yeni cache kökü: `training/.token_cache_k3`. Eski `training/.token_cache` (9.173 dosya) ve diğer cache'ler okunmaz, silinmez, değiştirilmez.
- İlk aşamada cache bir kez kurulur; sonraki aşamalar aynı cache'i `reused` olarak kullanır.

---

## 4. Başlangıç Checkpoint'i

**Öneri:** `training/checkpoints/equinoxai_k2_v2_best.pt` — yalnızca model ağırlıkları.

| Kontrol | Sonuç |
|---|---|
| Dosya | `training/checkpoints/equinoxai_k2_v2_best.pt` |
| SHA-256 | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| Step | 200 (`optimizer_step` = 200) |
| Parametre | **145.930.752** |
| Config | vocab 248077, d_model 512, 6 katman, 8 head, ffn 2048, max_seq_len 1000, dropout 0,1, tied embedding, batch 2, grad_accum 8 |
| Tokenizer SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| PAD / BOS / EOS | 248044 / 248045 / 248046 |
| Strict yükleme | `load_state_dict(..., strict=True)` **başarılı** |
| Ağırlıklar finite | **Evet** |
| `best_val_loss` / `best_macro_val_loss` | 6,031441 / 5,944767 |

Checkpoint'te optimizer, scheduler ve scaler state'i **vardır**; ancak `train.py --init-from` yalnızca `model` state dict'ini yükler. Yeni AdamW, yeni cosine scheduler, yeni scaler ve step sayacı **0**'dan başlar. K2 checkpoint'i yalnızca okunur; değiştirilmez.

### 4.1 Mevcut K3 checkpoint envanteri (korunacak)

`training/checkpoints/` altında önceki K3 denemelerinden kalan dosyalar vardır: `equinoxai_k3.pt`, `equinoxai_k3_best.pt` (1,1 GB), `k3_masked*`, `k3_refined*`, `k3_repair*`, `k3_turnstop*`. Bunlar bu planın başlangıç checkpoint'i **değildir** ve hiçbiri okunmaz, üzerine yazılmaz, silinmez. Özellikle mevcut **`equinoxai_k3_best.pt` final hedef değildir**; yeni koşunun final adı `equinoxai_k3_chat_final_best.pt` olacaktır. Preflight'ta tüm `equinoxai_k3*.pt` envanteri alınmalı ve yeni adların boş olduğu doğrulanmalıdır.

---

## 5. Hiperparametre Önerileri

| Parametre | Öneri | Gerekçe |
|---|---|---|
| Optimizer | AdamW (fused), `weight_decay=0.01` | K1/K2 ile aynı; fused CUDA'da hızlı |
| Learning rate | A: **3e-5**, B: **2e-5**, C: **1e-5** | K1 8e-5 sıfırdan; K2 4e-5 devamda loss'u düşürdü. K3 mevcut K2 davranışını korumak için daha düşük başlar, aşamalarla azalır |
| Warmup | A: 20, B: 10, C: 10 step | 200 adımın %10 / %5'i; K2'nin 20/200 oranıyla uyumlu |
| Scheduler | Cosine, her aşama kendi horizon'u (200) | Son adımda LR = 0; aşama sonu net değerlendirme |
| Toplam optimizer step | **600** (3 × 200); opsiyonel uzatma 800 | K1 1.000, K2 200; 600 ≈ K1'in %60'ı, K2'nin 3 katı. Kontrollü ve geri alınabilir |
| Batch size | 2 | K1/K2 ile aynı; 8 GB peak |
| Gradient accumulation | 8 | Efektif 16 sekans / 16.000 token per step |
| Sequence length | 1.000 | Değişmiyor |
| Precision | BF16 autocast; GradScaler kapalı | RTX 5060 Ti BF16 destekli; K1/K2'de kararlı |
| Gradient clipping | 1.0 | K1/K2 ile aynı; non-finite normda eğitim durur |
| Validation sıklığı | Her **50** adımda; 100 pencere/kategori, batch 2 | 200 adımlık aşamada 4 ölçüm; sapmayı erken yakalar. K1/K2 kıyası için 100'ün katları ayrıca raporlanır |
| Checkpoint sıklığı | Her validation iyileşmesinde `*_best`; aşama sonunda `latest` | 200 adımlık aşamada `SAVE_EVERY=500` ara kayıt üretmez; best + stage-end latest yeterli. Config değiştirilmez |
| Early stopping | `--patience 3` (3 değerlendirme = 150 adım) + mutlak aşama kapıları | K2'de 200 adımda iyileşme sürüyordu; 150 adım sabır makul |
| EOS boundary | 0.75 (config) | K1/K2 ile aynı; EOS bitiş örnekleme oranı |
| Kategori ağırlıkları | Güncel `config.TRAIN_CATEGORY_WEIGHTS` (toplam 1,0; qa 0,075106) | K3 144/16 split tokenlarına göre güncellendi |
| Eğitim içi benchmark | **Kapalı** (`--no-benchmark`) | Her 100 adımda 18 istem ek süre; aşama sonunda harici çalıştırılacak |

**Neden 600 adım?** K2 200 adımda validation'ı iyileştirdi ancak generation'ı iyileştirmedi. K1 1.000 adımda hâlâ underfit ve generation 4/18. 600 adım, K2'nin kanıtlanmış kısa-aşama yaklaşımını üç kez uygular; her aşama ayrı geri alınabilir. 800 üstü, yeni bir plan ve veri artışı olmadan önerilmez.

---

## 6. Aşamalı Eğitim Takvimi

### Aşama 0 — Preflight (eğitim yok)

1. `training/dataset_k3.json` oluştur (yukarıdaki iki split dosyası, `qa_chat` altında).
2. Birleşik yüklemeyi doğrula: 1.094 belge, **978 train / 116 validation**, qa 272/27, 0 sızıntı, geçersiz belge 0.
3. Cache'i `training/.token_cache_k3` altında kur; gerçek `cache_id` ve `token-cache-v3` metadata'sını kaydet.
4. K2 best SHA, tokenizer SHA, strict yükleme ve 183/183 testleri yeniden doğrula.
5. `_k2_k3_baseline.json` ve `_k2_baseline_generation.json` baseline'larını sabitle.
6. Boş disk ≥ 12 GB, GPU boşta, checkpoint yolları mevcut değil.

### Aşama A — 200 adım

| Alan | Değer |
|---|---|
| Başlangıç | K2 best (yalnızca ağırlık) |
| LR / warmup / horizon | 3e-5 / 20 / 200 |
| Checkpoint | `training/checkpoints/equinoxai_k3_chat_a.pt`, `..._chat_a_best.pt` |
| Değerlendirme | Her 50 adım; aşama sonunda tam validation + 18 istem |
| Log | `training/k3_prep/k3_training/stageA.log` |

Örnek komut ( **çalıştırılmayacak**, yalnızca plan):

```bash
python training/train.py \
  --data training/dataset_k3.json \
  --cache-dir training/.token_cache_k3 \
  --checkpoint training/checkpoints/equinoxai_k3_chat_a.pt \
  --init-from training/checkpoints/equinoxai_k2_v2_best.pt \
  --steps 200 --lr 3e-5 --warmup 20 --scheduler-total 200 \
  --eval-every 50 --eval-batches 100 --patience 3 --no-benchmark
```

### Aşama B — 200 adım

Yalnızca A kapısı geçilirse:

- Başlangıç: `equinoxai_k3_chat_a_best.pt` (yalnızca ağırlık; optimizer yeni).
- LR / warmup / horizon: **2e-5 / 10 / 200**.
- Checkpoint: `equinoxai_k3_chat_b.pt`, `..._chat_b_best.pt`.
- Aynı değerlendirme protokolü.

### Aşama C — 200 adım

Yalnızca B kapısı geçilirse:

- Başlangıç: `equinoxai_k3_chat_b_best.pt`.
- LR / warmup / horizon: **1e-5 / 10 / 200**.
- Checkpoint: `equinoxai_k3_chat_c.pt`, `..._chat_c_best.pt`.
- Aynı protokol; toplam 600 adım.

### Opsiyonel Aşama D — 200 adım (yalnızca yeni onayla)

C'de mutlak macro hâlâ iyileşiyor, generation düşmüyor ve EOS davranışı bozulmuyorsa 5e-6 ile 200 adım daha. **Üst sınır 800 adım**; otomatik uzatma yok.

### Aşama kapıları

| Kapı | Geçme koşulu | Durma / geri dönüş |
|---|---|---|
| A | Macro < **5,9340** (baseline −0,02) ve overall < 6,0269; 18 istem ≥ **3/18**, anlamlı 18/18 | Kalmazsa dur; K2 best'e dön |
| B | Macro < A best − **0,02**; 18 istem ≥ A (hedef ≥4/18); hiçbir kategori A'ya göre +0,10'dan fazla bozulmamış | Kalmazsa B'yi reddet; A best'te kal |
| C | Macro < B best − **0,01**; 18 istem ≥ B; EOS rank-1 oranı artmamış | Kalmazsa C'yi reddet; B best'te kal |
| Genel | Generation < 3/18, anlamlı < 18/18, boş/yankı artışı veya EOS rank-1 5/5 | Loss iyileşse bile o aşamayı kabul etme |

> Not: `train.py` her aşamada `best_macro_loss`'u `inf`'ten başlatır. Bu nedenle aşama içi "best", önceki aşamadan daha iyi olduğu anlamına gelmez. Kapılar **mutlak** baseline'a göre uygulanmalıdır.

---

## 7. Değerlendirme Protokolü

### 7.1 Sabit validation

- Birleşik 116 belgelik validation; 100 sabit pencere/kategori, batch 2, BF16, maskeli (`p1-structural-v1`).
- Overall loss, macro loss (7 kategori eşit), kategori loss, perplexity (`exp(loss)`), token accuracy, supervised token sayısı.
- Aynı pencereler her aşamada; seed 42; eğitim RNG'sinden bağımsız.
- K1/K2 tarihsel sayıları eski 100 belgelik sette; K3 için **K2 best birleşik baseline** (6,02686 / 5,95396) referanstır.

### 7.2 EOS / ilk-token davranışı

- 5 sabit istem (başkent, su, matematik, Python, JavaScript) için ilk üretim pozisyonunda EOS olasılığı ve rank'ı.
- Hedef: Türkçe/sohbet ve kod istemlerinde EOS rank 1 oranını **5/5'ten en fazla 2/5'e** indirmek; cevap boş kalmayacak.
- Greedy ilk token'in EOS olup olmadığı ayrıca kaydedilir; boş greedy çıktı başarı sayılmaz.

### 7.3 18 resmi generation promptu

Aynı harness: eğitim biçimli `Kullanıcı:` / `EquinoxAI:` promptu, 60 token, T=0,8, top-k 40, seed 1234, EOS ile durma.

Kapsam (18): günlük sohbet, Türkçe kalite, bağlam, genel bilgi, matematik, mantık, Python, JavaScript, HTML/CSS, bilim, talimat, özet, çeviri, kısa cevap, uzun açıklama, bilmediğini söyleme, tekrar, EOS/tamamlama.

Baseline: **3/18**, anlamlı 18/18, EOS 15/18, ortalama 28,7 token, tekrar 0,018.

### 7.4 Başarı tanımı

Bir aşama ancak şu üçü birlikte sağlanırsa "kabul":
1. Macro validation loss mutlak olarak iyileşmiş.
2. 18 istem geçişi baseline'ın altına düşmemiş; hedef A/B/C sonunda **≥4/18**, nihai hedef **≥5/18**.
3. EOS/boş cevap davranışı bozulmamış; anlamlı 18/18 korunmuş.

**Loss tek başına başarı değildir.** K2 bunun kanıtıdır: loss −%2,4, generation 4/18 → 3/18.

---

## 8. Beklenen Süre ve Kaynak Tahmini

| Kalem | Tahmin |
|---|---|
| Adım süresi | 2,1–2,2 s (K1/K2 ölçümü) |
| 200 adım | 420–440 s (7–7,3 dk) |
| Validation (4 × 100 pencere × 7 kategori + overall) | ~1–2 dk/aşama |
| Aşama sonu 18 istem + tam değerlendirme | ~1 dk/aşama |
| **Aşama toplamı** | **~9–10 dk** |
| **600 adım toplam** | **~27–30 dk** (+ ilk cache kurulumu 2–4 dk) |
| Opsiyonel 800 adım | ~36–40 dk |
| GPU peak | ~8 GB / 16 GB |
| Disk | 6 checkpoint × ~1,75 GB ≈ **10,5 GB** + cache/Loglar |

K1 gerçek süresi 35,4 dk (1.000 adım), K2 7,4 dk (200 adım); tahminler bu ölçümlerle uyumludur. İlk cache kurulumu ve manifest tokenizasyonu tek seferliktir.

---

## 9. Riskler

| # | Risk | Etki | Önlem |
|---|---|---|---|
| 1 | **`dataset.json` K3 split'lerini içermiyor** | K3 verisi sessizce eğitime girmez | Ayrı `dataset_k3.json`; preflight'ta 978/116 ve cache içeriği doğrulanmadan eğitim başlamamalı |
| 2 | K3 katkısı küçük (+%1,15 supervised) | Beklenen kalite artışı sınırlı | Başarıyı loss + generation + EOS ile ölç; abartılı beklenti kurma |
| 3 | Overfitting / K2 davranışını unutma | Validation düşerken generation bozulabilir | 200'lük aşamalar, düşük LR, mutlak kapılar, erken durma |
| 4 | Loss–generation ayrışması | "İyi loss, kötü sohbet" | Generation kapısı zorunlu; loss tek başına kabul değil |
| 5 | EOS dominance | Boş/greedy EOS cevapları | İlk-token EOS izleme; rank-1 5/5 ise aşamayı reddet |
| 6 | qa_chat hâlâ küçük (43.251 train token) | Sohbet kazanımı sınırlı | K3 sonrası daha fazla assistant verisi; bu planda veri uydurma yok |
| 7 | Cache kimliği path'e duyarlı | Manifest yolu değişince yeni cache | Manifesti bir kez sabitle; preflight'ta gerçek `cache_id` kaydet |
| 8 | Değerlendirme belleği | `category_macro_metrics` no_grad sarmalı değil | Ayrı süreçte değerlendir; GPU'da başka iş çalıştırma; gerekirse değerlendirmeyi `inference_mode` ile sarmak ayrı iyileştirme |
| 9 | Checkpoint disk alanı | 1,75 GB × 6 | Preflight'ta ≥12 GB boş alan; başarısız aşamaları silme, arşivle |
| 10 | Aşama içi `best_macro` sıfırlanması | Kötü aşama "best" görünebilir | Kapılar mutlak baseline'a göre; checkpoint'i otomatik terfi ettirme |
| 11 | Eski K3 checkpoint'leriyle isim çakışması | Yanlış modeli ezme / karıştırma | Yeni `equinoxai_k3_chat_*` adları; preflight envanteri; mevcut `equinoxai_k3_best.pt` korunur |

---

## 10. Geri Dönüş Stratejisi

1. **K2 best dokunulmaz:** `equinoxai_k2_v2_best.pt` hiçbir aşamada üzerine yazılmaz; SHA'sı eğitim öncesi/sonrası doğrulanır.
2. **Ayrı isimler:** her aşama `equinoxai_k3_chat_a/b/c.pt` + `_best`; K1/K2 adlarıyla çakışma yok.
3. **Best / latest ayrı:** `*_best` validation iyileşmesinde, `latest` aşama sonunda yazılır. Onaylanan aşama best'i, tüm kapılar geçince `equinoxai_k3_chat_final_best.pt` olarak **kopyalanır**; son aşamanın latest'i `equinoxai_k3_chat_c.pt` olarak kalır (istenirse `equinoxai_k3_chat_final_latest.pt` kopyası alınır). Mevcut `equinoxai_k3_best.pt` dahil hiçbir eski K3 dosyası ezilmez.
4. **NaN/Inf:** `train.py` non-finite loss veya grad normda `FloatingPointError` ile durur; son `best` korunur. Süreç çıkış kodu ve log kontrol edilir.
5. **Validation bozulması:** macro, önceki onaylı aşamaya göre 2 ardışık değerlendirmede +0,05'ten fazla kötüleşirse veya overall >6,10 olursa dur.
6. **Generation bozulması:** 18 istem <3/18, anlamlı <18/18, yankı/boş artışı veya EOS rank-1 5/5 ise loss iyileşse bile aşamayı reddet.
7. **Geri dönüş:** son onaylı aşama best'inden devam et; başarısız aşama checkpoint'lerini silme, `rejected/` altına taşı. Gerekirse K2 best'e dön.
8. **Aşamalar arası state:** yalnızca model ağırlıkları taşınır; optimizer/scheduler/scaler/RNG sıfırlanır (K2'de doğrulandı).

---

## 11. Eğitime Başlamadan Önce Gereken Kontroller

- [ ] `training/dataset_k3.json` oluşturuldu; `dataset.json` değişmedi.
- [ ] Birleşik yükleme: **1.094 belge, 978 train / 116 validation, qa 272/27**, 0 sızıntı, 0 geçersiz belge.
- [ ] K3 train 144/144 train; K3 validation 16/16 validation, 0 train.
- [ ] `token-cache-v3` ve yeni `cache_id` kaydedildi; eski cache'lere dokunulmadı.
- [ ] K2 best SHA `6255c79a…8f505bb0`; strict yükleme; tokenizer SHA `2495c99f…b498f8e`.
- [ ] 183/183 test PASS (son temizlik sonrası).
- [ ] K2 baseline dosyaları mevcut: `_k2_k3_baseline.json`, `_k2_baseline_generation.json`.
- [ ] GPU boşta, CUDA/BF16 açık, ≥12 GB boş disk.
- [ ] Mevcut tüm `equinoxai_k3*.pt` envanteri alındı; `equinoxai_k3_best.pt` dahil eski K3 dosyaları korunacak.
- [ ] `equinoxai_k3_chat_a.pt`, `..._chat_a_best.pt` ve `equinoxai_k3_chat_final_best.pt` yok (train.py var olan checkpoint'i ezmez).
- [ ] Log/checkpoint klasörleri ayrı: `training/k3_prep/k3_training/`.
- [ ] Aşama kapıları ve geri dönüş sorumlusu net.
- [ ] Eğitim komutu onayı ayrıca alındı.

---

## 12. Bu Oturumda Yapılanlar / Yapılmayanlar

**Yapıldı (salt okunur analiz):**
- K1/K2 raporları, inference/signal auditleri, K3 üretim/entegrasyon/temizlik raporları incelendi.
- K2 best checkpoint strict yükleme, config, parametre, finite ve SHA doğrulaması yapıldı.
- Birleşik K3 veri simülasyonu (geçici cache) ve validation sızıntı kontrolü yapıldı.
- K2 best için birleşik validation baseline'ı ve 18 istem generation baseline'ı üretildi.
- Bu plan ve baseline JSON'ları yazıldı.

**Yapılmadı:**
- Eğitim başlatılmadı; optimizer adımı/backward/ağırlık güncellemesi yok.
- Checkpoint oluşturulmadı/değiştirilmedi; K1/K2 korundu.
- `dataset.json`, mevcut JSONL'ler, K3 split dosyaları, tokenizer ve model mimarisi değiştirilmedi.
- `config.py` değiştirilmedi.
- Eski cache'ler silinmedi/değiştirilmedi.

**Üretilen analiz dosyaları:**
- `training/k3_prep/data_development/_k2_k3_baseline.json`
- `training/k3_prep/data_development/_k2_baseline_generation.json`
- `training/k3_prep/data_development/K3_TRAINING_PLAN.md`

---

## 13. Sonuç

K3 eğitimi için veri, checkpoint ve değerlendirme altyapısı büyük ölçüde hazırdır; ancak **tek kritik eksik**, K3 split dosyalarını içeren ayrı eğitim manifestidir. Manifest oluşturulup 978/116 ve 0 sızıntı doğrulanmadan eğitim başlatılmamalıdır.

Öneri: **200 + 200 + 200 adımlık üç aşama**, 3e-5 → 2e-5 → 1e-5 cosine, aynı batch/seq/BF16, her 50 adımda validation, aşama sonunda 18 istem generation. Toplam ~27–30 dakika. Her aşama mutlak macro loss, generation ve EOS kapılarından geçmeden bir sonrakine otomatik geçilmemelidir. Loss iyileşmesi tek başına başarı sayılmamalıdır.
