# EquinoxAI 1.0 — K3 EĞİTİM PLANI

**Tarih:** 2026-11-29
**Durum:** Plan hazır — **EĞİTİM BAŞLATILMADI**, yeni checkpoint üretilmedi.
Çalıştırma için kullanıcıdan açık onay bekleniyor.

---

## 1. Başlangıç noktası

| Öğe | Seçim | Gerekçe |
|---|---|---|
| Checkpoint | `training/checkpoints/equinoxai_k2_best.pt` | K2'nin en iyi macro validation'ı (4,815603 / overall 4,810883; step 100) |
| Yükleme yöntemi | **`--init-from`** (yalnızca ağırlıklar) | Optimizer/scheduler/scaler/RNG taşınmaz; K2'nin 600 adımlık optimizer geçmişi yeni LR planını zehirlemez |
| `--resume` | **kullanılmaz** | Aynı aşamanın devamı değil; yeni LR/warmup/horizon gerekir |
| K1/K2 checkpoint'leri | salt okunur | SHA'lar doğrulandı, üzerine yazılmayacak |

`train.py` davranışı (koddan doğrulandı): `--init-from` verildiğinde `state`
yoktur → `scheduler_total_steps = config.SCHEDULER_TOTAL_STEPS`. Bu yüzden
**horizon'un 2000 olması için config değeri de 2000 olmalı**; aksi hâlde (2500
kalırsa) LR 2000. adımda sıfıra değil ≈%20'ye iner ve cosine planı bozulur.

---

## 2. Eğitim öncesi uygulanacak config değişikliği

Bu değişiklik **uygulandı** (2026-11-29 son denetim; doğrulama:
`K3_FINAL_READINESS_REPORT.md` §5). Uygulanan değerler:

```python
# config.py
LEARNING_RATE = 2e-4          # 3e-4 -> 2e-4
FIRST_STAGE_STEPS = 2000
RESUME_STAGE_STEPS = 200
SCHEDULER_TOTAL_STEPS = 2000  # cosine horizon = planlanan adım
TRAIN_STEPS = 2000
WARMUP_STEPS = 200            # 100 -> 200 (toplam adımın %10'u)
EVAL_EVERY = 100
EARLY_STOPPING_PATIENCE = 8   # 5 -> 8 (validation oynaklığı)
EOS_BOUNDARY_FRACTION = 0.25  # değişmez
```

Ağırlıklar (`TRAIN_CATEGORY_WEIGHTS`) bu oturumda zaten güncellendi (qa_chat
0,057268). K3 için ek kural: hiçbir kategori doğal karekök-token payının
**2 katını** geçmez. Mevcut tablo bu kuralı sağlıyor (en büyük sapma qa_chat
0,0573 → 2× sınır 0,1146), yani ek müdahale gerekmiyor.

---

## 3. Mimari (değişmiyor)

| Parametre | Değer |
|---|---|
| Vocabulary | 151.669 |
| d_model | 512 |
| Layers / Heads | 6 / 8 |
| FFN | 2048 |
| Max seq len | 1000 |
| Dropout | 0,1 |
| Tied embeddings | True |
| Toplam parametre | 96.569.856 |
| Precision | BF16 autocast (RTX 5060 Ti) + fp32 master ağırlıklar |
| Gradient checkpointing | Açık |

---

## 4. Eğitim bütçesi: 2000 adım neden?

**Token matematiği**
- Etkin batch: `BATCH_SIZE 2 × GRAD_ACCUM 8 = 16` dizi × 1000 token = **16.000 token/adım**
- Train korpusu: **1.410.195 token**
- 1 epoch = 1.410.195 / 16.000 ≈ **88 adım**
- 2000 adım ≈ **32,0M token ≈ 22,7 epoch**
- K2 600 adımda durdu ≈ 9,6M token ≈ 6,8 epoch

**Değerlendirme**
- 2000 adım bu korpus için **üst sınırdır, hedef değil**. 22 epoch'luk geçiş,
  96M parametreli bir modelde ezber riskini artırır.
- Bu yüzden bütçe **early stopping ile sınırlandırılır**: her 100 adımda macro
  validation, `patience = 8` (800 adım iyileşme yoksa dur). Beklenen gerçek
  durma noktası **800–1400 adım** aralığı.
- 2000'i baştan kısmak yerine üst sınır bırakmanın nedeni: yeni sohbet verisi ve
  EOS-boundary örnekleme loss eğrisini değiştiriyor; nerede doyacağı ölçülmeden
  bilinmiyor. Ucuz olan (eval) sık, pahalı olan (adım) sınırlı tutuluyor.

**10.000 / 100.000 adım önerilmez:** 110+ epoch, bu veri hacminde anlamsız;
ölçülebilir bir gerekçesi yok.

---

## 5. Learning rate stratejisi

| Öğe | Değer | Gerekçe |
|---|---|---|
| Peak LR | **2e-4** | K2 3e-4 ile 600. adımda early stop etti; devam eğitiminde daha küçük adım 

| Warmup | **200 adım** | Toplamın %10'u; K2'de 100 adım peak'e çıkmak için kısaydı ve ilk 100 adımda loss oynaktı |
| Scheduler | **Cosine decay → 0** (2000. adımda) | K2 ile aynı aile; horizon = gerçek bütçe olduğu için son adımlarda LR gerçekten sıfıra iner |
| Weight decay | 0,01 | değişmiyor |
| Grad clip | 1,0 | değişmiyor |
| Optimizer | AdamW, **sıfırdan** | `--init-from` optimizer durumunu taşımaz |

BF16 + LR 2e-4 kombinasyonu NaN üretmediği K2'de görüldü; yine de `train.py`
NaN/Inf loss'ta adımı atlar ve raporlar (mevcut davranış).

---

## 6. Batch / bellek / süre

| Öğe | Değer |
|---|---|
| Micro batch | 2 × 1000 token |
| Gradient accumulation | 8 → etkin 16 dizi |
| Etkin token/adım | 16.000 |
| Validation | 100 sabit pencere × 1000 token, her 100 adımda |

**GPU belleği (analitik tahmin, bu oturumda ölçülmedi):**
- Ağırlık + gradyan + AdamW (m1, m2), fp32: 4 × 386 MB ≈ **1,55 GB**
- LM head logits (8000 pozisyon × 151.669 × 4 B) ≈ **4,85 GB**
- Aktivasyonlar (gradient checkpointing açık, BF16): ≈ 1–2 GB
- **Beklenen tepe: 8–10 GB / 16 GB.** K2 aynı ayarlarla bu kartta eğitildi.

**Süre (tahmin, ölçülmedi):** adım başına ≈1,2–2,0 s → 2000 adım ≈
**40–70 dakika**; eval maliyetiyle üst sınıra yakın. Gerçek süre ilk 100 adımın
logundan okunup raporlanmalıdır.

---

## 7. İzlenecek metrikler

| Metrik | Kaynak | Rol |
|---|---|---|
| `macro_val_loss` | 7 kategori ortalaması | **Birincil** erken durdurma ölçütü |
| `overall_val_loss` | token-ağırlıklı | İkincil; büyük kategorilerin ezilmediğini gösterir |
| Kategori bazlı loss | `stage_eval` | coding/mathematics validation güvenilirliği |
| Sohbet benchmark'ı (18 grup) | `tests/generation/test_conversation_benchmark.py` | **Asıl başarı ölçütü** |
| EOS oranı | benchmark `eos_hits` | Cevabı bitirme |
| Tekrar / sayı yığını oranı | benchmark `repeat`, `digits` | Kalite |

Validation loss tek başına başarı sayılmaz — K2 bunun kanıtı: 4,8156 macro ile
benchmark'ta 0/18.

Kategori güvenilirliği notu: `coding_programming` ve `mathematics_logic`
validation pencereleri küçük (100 pencere 7 kategoriye bölünüyor); bu iki
kategorinin loss'u ±0,15 oynayabilir. Karar **macro + benchmark birlikte**
verilmeli, tek kategori loss'una göre değil.

---

## 8. Başarı kriterleri (ölçülebilir)

K3, ancak aşağıdakilerin **hepsi** sağlanırsa başarılı sayılır:

1. `macro_val_loss` ≤ **4,8156** (K2 best) — kötüleşme yok.
2. Benchmark otomatik geçen test ≥ **8/18** (K2: 0/18, K1: 3/18).
3. EOS ile durma ≥ **9/18** istemde (K1: 1/18, K2: 0/18).
4. Sayı yığını oranı ≤ **%20** (K2: %44,5).
5. 4-gram tekrar oranı ≤ **%10** (K2: %19,5).
6. Günlük sohbet + bağlam + talimat gruplarının **en az ikisinde** PASS.
7. Boş yanıt **0**, NaN/Inf **0**, çökme **0**.

Kısmi başarı (örn. 6/18) başarısızlık olarak raporlanır; eşik sonradan
düşürülmez.

---

## 9. Eğitim komutu (ÇALIŞTIRILMAYACAK — onay bekliyor)

```bash
cd "Equinox AI/v1"

# 0) Onaydan sonra config.py'de §2'deki değerleri uygula.
# 1) Eğitim (yaklaşık 40-70 dk, RTX 5060 Ti 16 GB):
../.venv/Scripts/python.exe training/train.py \
  --init-from training/checkpoints/equinoxai_k2_best.pt \
  --steps 2000 \
  --checkpoint training/checkpoints/equinoxai_k3.pt \
  --eval-every 100 \
  --eval-batches 100 \
  --patience 8
```

Üretilecek dosyalar: `training/checkpoints/equinoxai_k3.pt` (son) ve
`equinoxai_k3_best.pt` (en iyi macro). **Mevcut hiçbir checkpoint'e yazmaz.**

Eğitim sonrası değerlendirme:

```bash
../.venv/Scripts/python.exe training/evaluate.py --data training/dataset.json \
  --checkpoint training/checkpoints/equinoxai_k3_best.pt

../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
  --checkpoint training/checkpoints/equinoxai_k3_best.pt --label K3 \
  --save training/k3_prep/benchmarks/k3_best_default.json
```

---

## 10. Geri dönüş planı

- K3 kötü çıkarsa: `equinoxai_k2_best.pt` yerinde duruyor (SHA `7cf40a2e…`),
  hiçbir şey bozulmaz.
- EOS öğrenilmezse sıradaki müdahale: `EOS_BOUNDARY_FRACTION` 0,25 → 0,50
  (tek değişken, ölçülebilir).
- Aşırı ezber (train loss ↓, macro ↑) görülürse: adım 1200'de kes, dropout
  0,1 → 0,15 dene (mimari değişmez).
- Veri eklenmesi (100–200 diyalog) en yüksek getirili ikinci adım; tek başına
  LR değişimiyle sohbet davranışı oturmaz.

---

## 11. Onay gerektirenler

1. `config.py` K3 değerlerinin uygulanması (§2).
2. `training/train.py` çalıştırılması (GPU, ~1 saat).
3. Yeni checkpoint üretimi.

Bunlardan hiçbiri bu oturumda yapılmadı.
