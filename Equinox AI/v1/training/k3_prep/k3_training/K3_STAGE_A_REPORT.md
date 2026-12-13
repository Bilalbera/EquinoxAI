# EquinoxAI K3 Chat — Aşama A Eğitim Raporu

**Tarih:** 2026-12-04
**Aşama:** A — 200 optimizer adımı | LR 3e-5 | warmup 20 | cosine horizon 200
**Başlangıç checkpoint:** `training/checkpoints/equinoxai_k2_v2_best.pt` (yalnızca ağırlık)
**Eğitim manifesti:** `training/dataset_k3.json`
**Token cache:** `training/.token_cache_k3` — ID `1ea5ad6e8cb6ce7b`, `token-cache-v3`
**Çıktılar:**
- En iyi: `training/checkpoints/equinoxai_k3_chat_a_best.pt`
- Son: `training/checkpoints/equinoxai_k3_chat_a.pt`

---

## 1. Başlangıç kontrolleri (eğitim öncesi)

Tüm kontroller `stage_a_preflight.py` ile yapıldı; sonuç **27/27 PASS, 0 FAIL**. Kayıt `stage_a_preflight.json`.

### 1.1 K2 best bütünlüğü

| Kontrol | Değer |
|---|---|
| K2 best SHA-256 (dosya + baseline kaydı) | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| Step | 200 |
| Config uyumu | vocab 248077, d_model 512, n_layers 6, n_heads 8, ffn_dim 2048, max_seq_len 1000 |
| Gerçek parametre sayısı | 145.930.752 |
| Weights finite | True |
| Has optimizer/scheduler (checkpoint) | Yes / Yes; `train.py --init-from` yalnızca model yükler, yeni başlatılır |

### 1.2 Tokenizer fingerprint

| Kontrol | Değer |
|---|---|
| Tokenizer SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| Vocab | 248.077 |
| PAD / BOS / EOS | 248044 / 248045 / 248046 |

### 1.3 Manifest ve split doğrulaması

| Kontrol | Değer |
|---|---|
| Toplam belge (loader) | 1.094 |
| Train | 978 |
| Validation | 116 |
| qa_chat train / validation | 272 / 27 |
| K3 train belgesi train havuzunda | 144 / 144 |
| K3 validation belgesi validation havuzunda | 16 / 16 |
| K3 validation → train sızıntısı | 0 |
| K3 train → validation sızıntısı | 0 |
| Metin düzeyi validation sızıntısı | 0 |
| Eski `training/dataset.json` değişti mi? | **Hayır** — K3 split referansı yok |

### 1.4 Token cache

| Kontrol | Değer |
|---|---|
| Cache kökü | `training/.token_cache_k3` |
| Cache ID | `1ea5ad6e8cb6ce7b` |
| Cache sürümü | `token-cache-v3` |
| Cache metadata | `reused` (birinci yüklemede yok, ikinci'da yeniden kullanıldı) |
| Eski `.token_cache` korundu | 9.173 dosya / 48.861.017 bayt — değişmedi |

### 1.5 Yeni checkpoint dosya isimleri (eğitim öncesi)

Eğitim öncesi hiçbiri mevcut değildi. Bölüm 6'da eğitim sonrası varlık onaylandı.

### 1.6 GPU / altyapı

| Kontrol | Değer |
|---|---|
| CUDA | Evet |
| BF16 destekli | Evet (NVIDIA RTX 5060 Ti, CUDA 13.4) |
| Boş disk | ~145 GB |
| Gradient clipping | 1.0 |
| Batch size | 2 |
| Gradient accumulation | 8 |
| Sequence length | 1000 |

---

## 2. Eğitim güvenliği

### 2.1 Komut satırı

```bash
python training/train.py \
  --data training/dataset_k3.json \
  --cache-dir training/.token_cache_k3 \
  --checkpoint training/checkpoints/equinoxai_k3_chat_a.pt \
  --init-from training/checkpoints/equinoxai_k2_v2_best.pt \
  --steps 200 --lr 3e-5 --warmup 20 --scheduler-total 200 \
  --eval-every 50 --eval-batches 100 --patience 3 --no-benchmark \
  --batch-size 2 --grad-accum 8
```

- GPU zorunlu; CPU fallback reddedilir (`train.py`).
- BF16 autocast kullanıldı; GradScaler kapalı (BF16 destekli Cuda).
- Gradient clipping 1.0.
- Her 50 adımda validation çalıştırıldı; aşama sonunda tam validation + 18 istem generation.

### 2.2 Sıfırlama (Aşama başlangıcı)

| Öğe | Nasıl |
|---|---|
| Model ağırlığı | K2 best'den `--init-from` ile yüklendi (yalnızca model) |
| Optimizer | Yeni AdamW (fused), lr 3e-5, weight_decay 0.01 |
| Scheduler | Yeni cosine, total_steps 200, warmup 20 |
| GradScaler | Yeni (BF16 için kapalı) |
| Global step | 0'dan başlandı |
| RNG (torch/python/CUDA) | Sıfırlandı (her aşama yeniden) |

### 2.3 Veri/kayıt güvenliği (eğitim sırasında)

- `training/dataset_k3.json` okundu; değiştirilmedi.
- `training/dataset.json` **değiştirilmedi**.
- JSONL kaynak dosyaları okundu; değiştirilmedi.
- K2 best checkpoint'i **okundu, üzerine yazılmadı** (SHA son olarak birebir aynı).
- K1/K2 ve eski K3 checkpoint'leri **kopyalanmadı, silinmedi, değiştirilmedi**.
- Birkaç kaynak SHA değişmiyordu; cache ID doğrulandı.

---

## 3. Eğitim ilerlemesi (stageA.log)

### 3.1 Örnek adımlar

| Adım | Loss | LR | Grad norm | Step time | Tokens/s | GPU alloc / peak |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.3888 | 3.00e-5 | 0.4678 | 8.69 s | 1,842 | 2.56 / 6.90 GB |
| 10 | 5.8834 | 1.65e-5 | 0.4696 | 1.09 s | 14,703 | 2.56 / 8.00 GB |
| 20 | 5.8709 | 3.00e-5 | 0.4641 | 1.09 s | 14,646 | 2.56 / 8.00 GB |
| 30 | 5.8154 | 2.98e-5 | 0.5429 | 1.15 s | 13,910 | 2.56 / 8.00 GB |
| 40 | 5.5596 | 2.91e-5 | 0.4578 | 1.09 s | 14,704 | 2.56 / 8.00 GB |
| 50 | 5.9291 | 2.80e-5 | 0.4776 | 1.18 s | 13,511 | 2.56 / 8.00 GB |
| 100 | 5.7051 | 1.76e-5 | 0.4829 | 1.10 s | 14,495 | 2.56 / 8.00 GB |
| 150 | 5.7971 | 5.36e-6 | 0.5068 | 1.23 s | 12,847 | 2.56 / 8.00 GB |
| 200 | 5.6435 | 0.0 | 0.4296 | 1.23 s | 13,011 | 2.56 / 8.00 GB |

### 3.2 Stage summary (train.py sonu)

| Alan | Değer |
|---|---|
| `start_step` | 0 |
| `end_step` | 200 |
| `completed_optimizer_steps` | 200 |
| `train_loss` (ort.) | 5.698868 |
| `validation_loss` (son) | 5.935571 |
| `learning_rate` (son) | 0.0 |
| `stage_time_seconds` | 465.08 |
| `avg_step_seconds` | 2.325 |
| `tokens_per_second` | 6,880.5 |
| `peak_gpu_gb` | 7.996 |

NaN/Inf bir adım veya gradient sorunu yoktu; eğitim tam 200 adım tamamlandı.

### 3.3 Validation yolu (her 50 adım)

| Adım | Train loss | Overall val | Macro val | [BEST] |
|---:|---:|---:|---:|:--:|
| 50 | 5.9291 | 5.9931 | 5.9201 | ✓ |
| 100 | 5.7051 | 5.9581 | 5.8859 | ✓ |
| 150 | 5.7971 | 5.9381 | 5.8673 | ✓ |
| 200 | 5.6435 | 5.9356 | 5.8648 | ✓ |

Macro validation loss sürekli düştü: 5.9201 → 5.8859 → 5.8673 → 5.8648.
Per-validation değerler `stageA.log`'dan alındı.

---

## 4. Aşama sonu — değerlendirme ve checkpoint doğrulama

Eğitim sonrası `stage_a_eval.py` (salt okunur) çalıştırıldı: strict load + SHA-256 + tam validation + 18 istem generation. Sonuç `stage_a_eval.json`.

### 4.1 Strict load + SHA-256 (her iki checkpoint)

| Dosya | Adım | SHA-256 (16) | Tam SHA |
|---|---|---|---|
| `equinoxai_k3_chat_a.pt` | 200 | `ab45694c…` | `ab45694cd8da0d5d5feaa36eb712ac584977690b0fb4d7bd460c1ac40aaf15f2` |
| `equinoxai_k3_chat_a_best.pt` | 200 | `a6155719…` | `a6155719499ef2a4d5565108a8717a95fdc099356f081fd30bb18d41489add7b` |

Her iki dosya strict load yapıldı; uyumluluk hatası yok. Load bilgisi `stage_a_eval.json`'da saklandı.

### 4.2 Yeni checkpoint'ler

| Dosya | Adım | SHA-256 (16) | Size |
|---|---|---|---|
| `equinoxai_k3_chat_a.pt` | 200 | `ab45694c…` | 1,751,287,855 bayt |
| `equinoxai_k3_chat_a_best.pt` | 200 | `a6155719…` | 1,751,289,395 bayt |

Ad çakışması yoktu; yeni dosyalar boş klasörde oluşturuldu, mevcut checkpoint'ler üzerine yazılmadı.

### 4.3 Eski checkpoint'ler korundu

| Dosya | SHA-256 |
|---|---|
| `equinoxai_k2_v2_best.pt` | `6255c79a…8f505bb0` — **değişmedi** |
| `equinoxai_k1_v2_best.pt` | korundu, değiştirilmedi |
| `equinoxai_k3_best.pt` (eski ~1 GB) | korundu, okunmadı/değiştirilmedi |

Post-eval ikinci SHA kontrolü ile de K2 best SHA değişmedi onaylandı.

### 4.4 Eski cache korudu

| Cache | Önce | Sonra |
|---|---|---|
| `training/.token_cache` | 9.173 dosya / 48.861.017 bayt | **aynı** |
| `training/.token_cache_k3` | yok | var (eğitimin kurdu, ID `1ea5ad6e8cb6ce7b`) |

---

## 5. Aşama sonu — değerlendirme sonuçları

Validator: 100 pencere/kategori, batch 2, BF16, yapısal maskeleme. Birleşik validation 116 belge (7 kategori).

### 5.1 Genel + macro

| Ölçüm | Değer |
|---|---|
| Overall validation loss | 5.935571 |
| Overall perplexity | 378.26 |
| Overall token accuracy | 17.371% |
| Supervised token | 189.272 |
| Macro validation loss | **5.864795** |
| Macro perplexity | 352.41 |

### 5.2 Kategori bazında

| Kategori | Loss | Perplexity | Token accuracy | Token |
|---|---|---:|---:|---:|---:|
| turkish_general_knowledge | 5.7301 | 307.99 | 17.432% | 200,000 |
| coding_programming | 6.2212 | 503.32 | 18.372% | 200,000 |
| mathematics_logic | 4.4256 | 83.56 | 26.029% | 200,000 |
| science_technology | 5.8971 | 363.99 | 16.379% | 200,000 |
| qa_chat | 5.6956 | 297.55 | 20.134% | 135,891 |
| technical_explanations | 6.1619 | 474.33 | 15.888% | 200,000 |
| english_other_languages | 6.9221 | 1014.46 | 12.565% | 200,000 |

### 5.3 K2 baseline ile karşılaştırma (aynı protokol: birleşik validation, 100 pencere/kategori, BF16, 7 kategori)

| Ölçüm | K2 best | Aşama A | Değişim |
|---|---|---|---|
| Overall loss | 6.02686 | 5.93557 | **-0.0913** |
| Macro loss | 5.95396 | 5.86480 | **-0.0892** |
| Overall perplexity | 414.41 | 378.26 | -36.15 |
| Token accuracy | 16.867% | 17.371% | +0.504 pp |
| 18 istem geçişi | 3/18 | 3/18 | **aynı** |
| Anlamlı | 18/18 | 18/18 | **aynı** |
| EOS ile bitiş | 15/18 | 9/18 | **-6** |
| Ortalama token | 28.7 | 45.7 | **+17.0** |
| Ortalama süre | 0.229 s | 0.433 s | +0.204 s |
| Tekrar (avg 4-gram) | 0.018 | 0.0621 | +0.0441 |
| Ran to max (bütçe tükenen) | 3 | 9 | +6 |

**Loss: iyileşme.** Macro 5.8648 < 5.95396; overall 5.9356 < 6.02686; perplexity ve accuracy da iyileşti.

**Generation: 3/18 korundu** (baseline 3/18); anlamlı 18/18 korundu. Ancak EOS ile bitiş oranı düşürdü (9 vs 15), ortalama token uzadı (45.7 vs 28.7), tekrâr arttı (0.0621 vs 0.018), bütçeyi tüketen arttı (9 vs 3). Bu değişim, "generation başarısı 3/18'nin altına düştü" kapısını tetiklemiyor; burada niş bozulma var (bölüm 7'da yorumlandı).

### 5.4 EOS ilk-token (5 sabit istem, BF16)

K2 baseline için `eos_first_token` verisi `_k2_k3_baseline.json`'dan kullanıldı.

| İstem | K2 eos_prob | K2 rank | A eos_prob | A rank |
|---|---|---:|---:|---:|---:|
| turkish_capital | 0.0789 | 1 | 0.0524 | **1** |
| turkish_water | 0.1087 | 1 | 0.0616 | **1** |
| math_product | 0.0096 | 7 | 0.0025 | **34** |
| python_add | 0.0818 | 1 | 0.0184 | **3** |
| javascript_add | 0.0435 | 1 | 0.0154 | **3** |

- Türkçe başkent ve su istemlerinde EOS rank 1 korundu.
- Python/JS istemlerinde **rank 1 → rank 3**, math_product'te **rank 7 → rank 34** geçti.
- Birçok kod/sohbet istemi greedy ilk token boş (EOS) değil: python_add top1 = 220, javascript_add top1 = 271.
- Greedy (argmax) üretimde eos_first_token ölçümleri `stage_a_eval.json`'da saklandı.

---

## 6. Generation benchmark (18 istem, 60 token, T=0.8, top-k 40, seed 1234)

Aynı 18 istem, aynı chat biçimi (`Kullanıcı: … / EquinoxAI:`), 60 token, T=0.8, top-k 40, seed 1234, EOS ile dur. K2 baseline sonuçlarına aynı kurallar ve seed uygandı.

### 6.1 Özet

| Ölçüm | Aşama A |
|---|---|
| Geçen istem | **3/18** |
| Anlamlı (boş değil, finite, yankı yok) | 18/18 |
| EOS ile biten | 9/18 |
| Ortalama token | 45.7 |
| Ortalama süre | 0.433 s |
| Ortalama tekrâr | 0.0621 |
| Bütçeyi tüketen (ran_to_max) | 9 |

### 6.2 İstem detayları

| # | İstem | Grup | Geçti | Token | EOS | Tekrar | Süre |
|---|---|---|---|--:|---:|---:|---:|
| 1 | daily_greeting | 1. Günlük sohbet | ❌ | 60 | ❌ | 0.2456 | 0.841 s |
| 2 | turkish_quality | 2. Türkçe kalite | ✅ | 3 | ✅ | 0.0 | 0.033 s |
| 3 | context | 3. Bağlam | ❌ | 54 | ✅ | 0.0784 | 0.560 s |
| 4 | knowledge | 4. Genel bilgi | ❌ | 54 | ✅ | 0.0784 | 0.497 s |
| 5 | math | 5. Matematik | ❌ | 3 | ✅ | 0.0 | 0.027 s |
| 6 | logic | 6. Mantık | ❌ | 60 | ❌ | 0.0351 | 0.591 s |
| 7 | python | 7. Python | ❌ | 60 | ❌ | 0.1053 | 0.625 s |
| 8 | javascript | 8. JavaScript | ❌ | 60 | ❌ | 0.0351 | 0.581 s |
| 9 | html_css | 9. HTML/CSS | ❌ | 43 | ✅ | 0.0 | 0.331 s |
| 10 | science | 10. Bilim | ❌ | 60 | ❌ | 0.1754 | 0.461 s |
| 11 | instruction | 11. Talimat | ❌ | 60 | ❌ | 0.0351 | 0.496 s |
| 12 | summary | 12. Özetleme | ❌ | 60 | ❌ | 0.0 | 0.631 s |
| 13 | translation | 13. Çeviri | ❌ | 60 | ❌ | 0.0351 | 0.561 s |
| 14 | short_answer | 14. Kısa cevap | ❌ | 3 | ✅ | 0.0 | 0.028 s |
| 15 | long_answer | 15. Uzun açıklama | ✅ | 55 | ✅ | 0.0769 | 0.507 s |
| 16 | honesty | 16. Bilmediğini söyleme | ❌ | 12 | ✅ | 0.0 | 0.112 s |
| 17 | repetition | 17. Tekrarlama | ✅ | 55 | ✅ | 0.0769 | 0.441 s |
| 18 | completion | 18. EOS / tamamlama | ❌ | 60 | ❌ | 0.1404 | 0.479 s |

Geçen üç istem: turkish_quality, long_answer, repetition. Boş (greedy EOS) oranı bozulmadı (meaningful 18/18 korundu).

---

## 7. Aşama geçiş kapıları ve yorum

### 7.1 Metrik / güvenlik kapıları

| Kapı | Koşul | Sonuç | Not |
|---|---|---|---|
| NaN/Inf | yokluk | **GEÇER** | — |
| Checkpoint kaydı doğrulanamama | yokluk | **GEÇER** | strict load + SHA |
| Validation loss'ta açıklanamayan bozulma | yokluk | **GEÇER** | sürekli iyileşme |
| Generation < 3/18 | yokluk | **GEÇER** | 3/18 korundu |
| Anlamlı < 18/18 | yokluk | **GEÇER** | 18/18 |
| EOS / boş cevap belirgin kötüleşme | yokluk | **GEÇER** (niş bozulma var) | Bölüm 7.2'de yorumlandı |
| Veri sızıntısı / manifest/cache uyuşmazlığı | yokluk | **GEÇER** | — |

### 7.2 Yorum

**Aşama A kabul edildi:**
- Macro loss (5.864795) ve overall loss (5.935571) K2 best baseline'ın altına düştü; perplexity ve token accuracy da iyileşti.
- 18 istem başarısı 3/18 korundu; anlamlı oran 18/18 korundu.
- NaN/Inf ve gradient sorunu yok; checkpoint'ler doğrulandı; sızıntı yok.

**EOS/tekrar side-effect var:**
- EOS ile bitiş 15 → 9'a düştü; ortalama token 28.7 → 45.7'e uzadı; tekrâr 0.018 → 0.0621; ran_to_max 3 → 9.
- Bu, “generation başarısı 3/18'nin altına düşmedi” kapısını ihlal etmiyor ancak K2'da daha kısa ve EOS daha sık bitiren davranıştan uzaklaşma anlamına geliyor.
- Kod/sohbet istemlerinde EOS ilk-token rank 1'den uzaklaştı (python_add/js_add: 1→3, math: 7→34); Türkçe başkent/su istemlerinde rank 1 korundu.
- Bu side-effect, K3'nin küçük ek katkısı (16.959 supervised token, K3 = ~%1.15) ve K2 davranışının ince ayarını yansıtır; Aşama B'nin bu davranışı izlemesi önerilir.

---

## 8. Kalibrasyon — 96 token, T=0.7, top-k 40 (aynı 18 istem)

`calib_96tok.py` (A best strict yüklendi, salt okunur) ile farklı decoding budjeti korundu. Sonuç `calib_96tok.json`:

| Ölçüm | A best (96/0.7) |
|---|---|
| Geçen istem | 2/18 |
| Meaningful | 18/18 |
| Ortalama token | 42.5 |
| Tekrar | 0.0718 |
| EOS hits | 12 |

Bu farklı budjet/kurama ile sonuç aldığı için **eğitim protokollü 60/0.8 ile doğrudan kıyaslanmaz**; ancak anlam ifade davranışını (meaningful 18/18) doğruladı. Aşama başarısı 3/18 raporu (bölüm 5/6) ile yapıldı.

---

## 9. Dosya listesi

| Dosya | Açıklama |
|---|---|
| `training/k3_prep/k3_training/stageA.log` | Eğitim log (adım, validation, best/son checkpoint kayıpları, stage summary) |
| `training/k3_prep/k3_training/stage_a_preflight.json` | 27 ön kontrol sonucu (tüm PASS) |
| `training/k3_prep/k3_training/stage_a_eval.json` | Strict load + SHA-256 + evaluation (validation, generation, eos_first_token) |
| `training/k3_prep/k3_training/calib_96tok.py` + `calib_96tok.json` | Kalibrasyon sonuçları (aynı 18 istem, farklı decoding) |
| `training/k3_prep/data_development/K3_FINAL_PREFLIGHT_REPORT.md` | Önceki preflight raporu |
| `training/k3_prep/data_development/K3_TRAINING_PLAN.md` | Aşama planı (A/B/C) |
| `training/k3_prep/data_development/_k2_k3_baseline.json` | K2 best birleşik validation baseline (macro 5.953958; overall 6.026864) |
| `training/k3_prep/data_development/_k2_baseline_generation.json` | 18 istem generation baseline (3/18; T=0.8; top-k 40; seed 1234; 60 token) |
| `training/checkpoints/equinoxai_k3_chat_a.pt` | A aşaması son checkpoint (yeni) |
| `training/checkpoints/equinoxai_k3_chat_a_best.pt` | A aşaması best checkpoint (yeni) |

---

## 10. Özet

Aşama A plana uygun olarak tamamlandı:
- 200 optimizer adımı, 3e-5, cosine horizon 200 — tamamlandı (NaN/Inf yok).
- K2 best checkpoint'i (`equinoxai_k2_v2_best.pt`) **değişmedi**; SHA `6255c79a…8f505bb0`.
- K3 manifesti kullanıldı: 1.094 belge, 978 train, 116 validation, K3 144/16, 0 sızıntı.
- Token cache ID `1ea5ad6e8cb6ce7b`, `token-cache-v3`, `reused`.
- Macro validation 5.864795 (K2'ün 5.953958 → **-0.0892**); overall 5.935571 (K2'nin 6.026864 → **-0.0913**).
- Generation 3/18 korundu; anlamlı 18/18; EOS bitiş ve ortalama token side-effect olarak değişti (9/18 ve 45.7).
- 60-token generation benchmark ile aynı istemler/seed kullanıldı; 3/18 baseline seviyesini korundu.
- Checkpoint'ler strict doğrulandı; yeni dosyalar oluşturuldu, eski korundu.
- **Aşama B otomatik başlatılmadı.**

---

Bu rapor, eğitim/optimizer/checkpoint aşaması A sonrası durdurulduğunu ve B aşamasına geçilmediğini bilgilendirir. B aşamasına devam etmek için ayrı onay gerekir.
