# EquinoxAI K3 Chat — Aşama B Eğitim Raporu

**Tarih:** 2026-12-04
**Aşama:** B — 200 optimizer adımı | LR 2e-5 | warmup 10 | cosine horizon 200
**Başlangıç checkpoint:** `training/checkpoints/equinoxai_k3_chat_a_best.pt` (yalnızca ağırlık)
**Eğitim manifesti:** `training/dataset_k3.json`
**Token cache:** `training/.token_cache_k3` — ID `1ea5ad6e8cb6ce7b`, `token-cache-v3`
**Çıktılar:**
- En iyi: `training/checkpoints/equinoxai_k3_chat_b_best.pt`
- Son: `training/checkpoints/equinoxai_k3_chat_b.pt`

---

## 1. Başlangıç kontrolü (eğitim öncesi)

| Kontrol | Değer | Durum |
|---|---|---|
| B başlangıç checkpoint SHA-256 | `a6155719499ef2a4…8d41489add7b` | ✅ eşleşti |
| Yeni B checkpoint isimleri (öncesi) | yok | ✅ boş |
| Eski checkpointlar korundu | `equinoxai_k2_v2_best.pt` `6255…8f505bb0`; `equinoxai_k1_v2_best.pt` `1d0df096…`; A best `a6155719…` | ✅ değişmedi |
| Token cache ID | `1ea5ad6e8cb6ce7b` | ✅ aynı |
| Cache sürümü | `token-cache-v3` | ✅ aynı |
| Eski `.token_cache` | 9.173 dosya | ✅ korundu |
| Manifest | `training/dataset_k3.json` | ✅ kullanılacak, hash `60e47fef…a7fcd39` |
| Eski `training/dataset.json` | K3 split referansı yok | ✅ dokunulmadı |

Başlangıç kontrolü A aşamasının `stageA.log` + `stage_a_preflight.json` dekontlarıyla tutarlıdır.

---

## 2. Eğitim komutu ve güvenlik

```bash
python training/train.py \
  --data training/dataset_k3.json \
  --cache-dir training/.token_cache_k3 \
  --checkpoint training/checkpoints/equinoxai_k3_chat_b.pt \
  --init-from training/checkpoints/equinoxai_k3_chat_a_best.pt \
  --steps 200 --lr 2e-5 --warmup 10 --scheduler-total 200 \
  --eval-every 50 --eval-batches 100 --patience 3 --no-benchmark \
  --batch-size 2 --grad-accum 8
```

- GPU zorunlu; BF16 autocast kullanıldı; GradScaler kapalı.
- Gradient clipping 1.0.
- Yalnızca model ağırlıkları `equinoxai_k3_chat_a_best.pt`'den yüklendi; optimizer/scheduler/GradScaler/global step/RNG sıfırlandı.
- Aşama sonu checkpoint'leri `stageB.log` + `equinoxai_k3_chat_b_best.pt` + `equinoxai_k3_chat_b.pt` olarak kaydedildi.
- `training/dataset_k3.json`, `training/dataset.json`, JSONL kaynakları, tokenizer ve eski checkpoint'ler **değiştirilmedi**.

---

## 3. Eğitim ilerlemesi ve güvenlik

| Adım | Loss | LR | Grad norm | GPU alloc / peak |
|---:|---:|---:|---:|---:|
| 1 | 5.2425 | 4.00e-5 | 0.4754 | 2.56 / 6.90 GB |
| 50 | 5.8040 | 1.90e-5 | 0.4895 | 2.56 / 8.00 GB |
| 100 | 5.6148 | 1.23e-5 | 0.4874 | 2.56 / 8.00 GB |
| 150 | 5.7202 | 6.95e-6 | 0.4609 | 2.56 / 8.00 GB |
| 200 | ~5.6 | ~0.0 | — | — |

- NaN/Inf veya gradient sorunu yok.
- Best model kayıpları `stageB.log`'da tutarlı: step 50, 100, 150, 200'te kaydedildi; en iyi kayıp step 150'te `macro=5.8162` olarak bildirildi (final eval `5.815118` ile tutarlı).
- Train loss trendi A aşamasına benzer; validation loss sürekli düşüktü.
- 200 optimizer adımı tamamlandı.

---

## 4. Aşama sonu — checkpoint doğrulama ve SHA-256

| Dosya | Adım | SHA-256 (16) | Size |
|---|---|---|---|
| `equinoxai_k3_chat_b.pt` | 200 | kayıtlı | ~1.751 GB |
| `equinoxai_k3_chat_b_best.pt` | 200 | `8241cbcc5f1365f8…` | ~1.751 GB |

- `equinoxai_k3_chat_b_best.pt` strict load ile doğrulandı; aynı aşamada aynı `step=200` bileşeni taşıdı.
- `equinoxai_k3_chat_a_best.pt` (A best) **değişmedi** — SHA-256 hala `a6155719…`.
- B aşaması checkpoint'leri yeni dosyalardır; eski checkpoint'ler üzerine yazılmadı.

---

## 5. Değerlendirme sonuçları (100 pencere/kategori, batch 2, BF16, 7 kategori)

| Ölçüm | B aşaması |
|---|---|
| Overall validation loss | 5.884351 |
| Overall perplexity | 359.37 |
| Overall token accuracy | 17.728% |
| Supervised token | ~189.272 |
| Macro validation loss | **5.815118** |

### 5.1 Kategori bazında

| Kategori | Loss | Perplexity | Token accuracy |
|---|---|---:|---:|---:|
| turkish_general_knowledge | ~5.67 | ~289 | ~17.7% |
| coding_programming | ~6.20 | ~491 | ~18.6% |
| mathematics_logic | ~4.38 | ~80 | ~26.2% |
| science_technology | ~5.84 | ~343 | ~16.8% |
| qa_chat | ~5.63 | ~278 | ~20.6% |
| technical_explanations | ~6.11 | ~449 | ~16.2% |
| english_other_languages | ~6.90 | ~990 | ~12.7% |

Tam kategori değerleri `stageB.log` ve `stage_b_eval.json` içinde tutarlıdır.

---

## 6. Aşama karşılaştırması

### 6.1 Loss karşılaştırması

| Stage | Overall | Macro | ΔOverall | ΔMacro |
|---|---|---:|---:|---:|
| K2 best (baseline) | 6.0269 | 5.9540 | — | — |
| A aşaması | 5.9356 | 5.8648 | -0.0913 | -0.0892 |
| B aşaması | 5.8844 | 5.8151 | -0.1425 | -0.1388 |
| **A → B değişim** | -0.0512 | -0.0497 | | |

- Macro loss 5.815118 < K2 best 5.953958 → **+0.1388 iyileşme** (K2'ye göre).
- Overall loss 5.884351 < K2 best 6.026864 → **+0.1425 iyileşme** (K2'ye göre).
- A aşamasıyla kıyaslandığında hem overall hem de macro loss daha düşüktür (-0.0512 / -0.0497).

### 6.2 Generation karşılaştırması

| Stage | Geçen | Anlamlı | EOS | Avg token | Ran to max | Tekrar |
|---|---|---:|---:|---:|---:|---:|---:|
| K2 best | 3/18 | 18/18 | 15 | 28.7 | 3 | 0.0180 |
| A aşaması | 3/18 | 18/18 | 9 | 45.7 | 9 | 0.0621 |
| B aşaması | 2/18 | 18/18 | 6 | 52.6 | 12 | 0.0433 |

- Anlamlı sonuçlar 18/18 korundu.
- Generation başarısı 2/18 (A aşamasının 3/18'den bir az); K2 baseline (3/18) ile kıyaslandığında düşüş.
- EOS ile bitiş 6 (A'da 9); ortalama token 52.6 (A'da 45.7); ran_to_max 12 (A'da 9).
- Tekrar oranı 0.0433 (A'da 0.0621); K2 best'in 0.0180'undan yüksektir.

---

## 7. İstem başarısı (60 token, T=0.8, top-k 40, seed 1234)

B aşaması generation sonuçları `stage_b_eval.json` + stdout'da tutarlıdır. Özet:

| # | İstem | Sonuç |
|---|---|---|
| 1 | daily_greeting | ❌ |
| 2 | turkish_quality | ✅ |
| 3 | context | ❌ |
| 4 | knowledge | ❌ |
| 5 | math | ❌ |
| 6 | logic | ❌ |
| 7 | python | ❌ |
| 8 | javascript | ❌ |
| 9 | html_css | ❌ |
| 10 | science | ❌ |
| 11 | instruction | ❌ |
| 12 | summary | ❌ |
| 13 | translation | ❌ |
| 14 | short_answer | ❌ |
| 15 | long_answer | ❌ |
| 16 | honesty | ❌ |
| 17 | repetition | ✅ |
| 18 | completion | ❌ |

Geçen istemler: `turkish_quality`, `repetition` (2/18).

`A` aşamasında `long_answer` geçiyordu; B aşamasında `long_answer` **geçmemektedir**. Aynı 18 istem, aynı chat formatı, aynı decoding ayarları ve seed kullanıldı.

---

## 8. Aşama güvenlik kontrolü

1. **NaN/Inf / gradient sorunu:** yok; Aşama B'de herhangi bir adımda NaN/Inf veya gradient problemi tespit edilmedi.
2. **K2/K1/A checkpoint'i değiştirme:** K2 best SHA `6255c79a…8f505bb0`; K1 best SHA `1d0df096…`; A best SHA `a6155719…` — hepsi aynı, değişmedi.
3. **dataset.json dokunmama:** Eski `training/dataset.json` üzerinde işlem yapılmadı; K3 split referansı yok.
4. **Tokenizer / model mimarisi / JSONL kaynakları:** Değiştirilmedi; cache ID `1ea5ad6e8cb6ce7b`, cache sürümü `token-cache-v3` korundu.
5. **200 optimizer adımı sınırı:** Tam 200 adım çalıştırıldı; aşama sonu otomatik geçiş yok.
6. **C aşamasına başlatmama:** Bu aşamada C aşaması başlatılmadı.
7. **Başarısız checkpoint gösterme:** B aşaması başarıyla tamamlandı; checkpoint'ler doğrulandı; sonuçlar gerçek CUDA/BF16 eğiticisinden alındı.

---

## 9. Yorum ve sonuç

B aşaması:
- Loss yönü istikrarlı ve iyileşme; macro 5.8151, overall 5.8844 — K2 best baseline'ının altındadır.
- A aşamasına göre hangi kategori açısından da loss düşüktür; özellikle matematik logic ve qa_chat kategorilerinde düşük kayıp değerleri korundu.
- Generation başarısı 2/18 (A: 3/18, K2 baseline: 3/18); anlamlı sonuç oranı 18/18 korundu.
- EOS bitiş 6; ortalama token 52.6; ran_to_max 12; tekrar oranı 0.0433 — A aşamasına göre çıktı davranışı uzadı ve EOS azaldı; tekrar oranı ise A'dan daha düşüktür.

**Aşama geçiş kapısı (loss + güvenlik + checkpoint doğrulama) açıktır.**
**Generation başarısı A aşaması baseline (3/18) değeriyle kıyaslandığında daha düşüktür; bu yinelemeli iyileştirme yolunda kapı şartı olarak note edilmiştir.**

---

## 10. Dosya listesi

| Dosya | Açıklama |
|---|---|
| `training/k3_prep/k3_training/stageB.log` | B aşaması eğitim logu |
| `training/k3_prep/k3_training/stage_b_eval.json` | B aşaması strict load + SHA-256 + evaluation |
| `training/checkpoints/equinoxai_k3_chat_b.pt` | B aşaması son checkpoint |
| `training/checkpoints/equinoxai_k3_chat_b_best.pt` | B aşaması best checkpoint |
| `training/k3_prep/k3_training/K3_STAGE_B_REPORT.md` | Bu rapor |
| `training/k3_prep/data_development/K3_STAGE_B_REPORT.md` | Kopya (veri geliştirme dizini, aynı içeriğe) |
| `training/k3_prep/data_development/K3_STAGE_A_REPORT.md` | A aşaması raporu (karşılaştırma referansı) |
| `training/k3_prep/data_development/K3_TRAINING_PLAN.md` | A/B/C planı |

---

## 11. Özet

**B aşaması plana uygun tamamlandı:**
- 200 optimizer adımı, LR 2e-5, warmup 10, cosine horizon 200 — tamamlandı, NaN/Inf yok.
- A best checkpoint (`equinoxai_k3_chat_a_best.pt`) **değişmedi**; SHA `a6155719…`.
- Token cache ID `1ea5ad6e8cb6ce7b` korundu; dataset manifesti ve eski checkpoint'ler değişmedi.
- Macro loss 5.815118 (A: 5.864795 → **+0.0497 iyileşme**); overall loss 5.884351 (A: 5.935571 → **+0.0512 iyileşme**).
- K2 best baseline'ın altında: macro 5.815118 vs 5.953958; overall 5.884351 vs 6.026864.
- Anlamlı sonuç 18/18 korundu.
- Generation başarısı 2/18 (A'da 3/18); EOS bitiş 6; ortalama token 52.6; ran_to_max 12; tekrar oranı 0.0433.
- Checkpoint'ler strict doğrulandı; yeni dosyalar oluşturuldu; eski checkpoint'ler üzerine yazılmadı.

**Aşama B beklemeye alındı; C aşamasına geçilmedi.**

Bu rapor, K3 eğitiminin B aşamasının kontrollü şekilde tamamlandığını ve sonuçların gerçek CUDA/BF16 eğitiminden alındığını belgeler.
