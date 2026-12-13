# EquinoxAI 1.0 — K2 Kontrollü Devam Eğitimi Raporu

**Tarih:** 3 Aralık 2026
**Koşu:** K2, K1 best ağırlıklarından devam, 200 optimizer step
**Durum:** **200 / 200 optimizer step tamamlandı** (erken durma yok)

> K2 sonrası yeni bir eğitim (K3) başlatılmadı.

---

## 1. Başlangıç checkpoint doğrulaması

| Kontrol | Sonuç |
| --- | --- |
| Dosya | `training/checkpoints/equinoxai_k1_v2_best.pt` |
| **SHA-256 (tam)** | `1d0df096fad4ed303b7a90950af234bc6bd26ffed3fe682d7ad678dc5357c0d7` |
| Step | **1000** (`optimizer_step` = 1000) |
| Config | vocab 248077, d_model 512, 6 katman, 8 head, ffn 2048, max_seq_len 1000, dropout 0.1, tied embedding, batch 2, grad_accum 8 |
| Parametre sayısı (checkpoint) | **145.930.752** |
| Tüm ağırlıklar finite | Evet |
| `state_dict` anahtar/şekil uyumu | Taze `EquinoxAI()` ile birebir |
| Tokenizer SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| Cache ID / versiyon | `ce9e20d4a7547238` / `token-cache-v2` |
| Masking şeması | `p1-structural-v1` |
| Cache içeriği | 934 belge — **834 train / 100 validation** |
| Cache metadata durumu | `reused` (K1'in ürettiği cache yeniden kullanıldı, 0 dosya atıldı) |

Doğrulama geçmeden hiçbir eğitim adımı atılmadı; tüm kontroller eğitim
başlamadan önce yapıldı.

---

## 2. Ağırlık aktarımı

- Yalnızca `model` state dict yüklendi (`--init-from`).
- Optimizer, scheduler, GradScaler ve RNG **yüklenmedi**; step sayacı 0'dan başladı
  (K1'deki 1000'den devam ettirilmedi).
- Yeni `AdamW` (fused) ve yeni cosine scheduler oluşturuldu.
- K1 best checkpoint'i **yalnızca okundu**; eğitim sonrası SHA-256'sı hâlâ
  `1d0df096…5357c0d7` (değişmedi).
- Başka hiçbir checkpoint'ten ağırlık alınmadı.

---

## 3. Kullanılan eğitim ayarları

| Ayar | Değer |
| --- | --- |
| Optimizer step | **200** |
| Başlangıç LR | **4e-5** |
| Warmup | **20** step |
| Scheduler | Cosine, horizon **200** (son adımda LR = 0) |
| Weight decay | 0.01 |
| Batch size | 2 |
| Gradient accumulation | 8 (efektif 16 sekans) |
| MAX_SEQ_LEN | 1.000 |
| Gradient checkpointing | Açık |
| Gradient clipping | 1.0 |
| Precision | BF16 (RTX 5060 Ti, CUDA 13.4) |
| Masking | `p1-structural-v1` |
| EOS boundary fraction | 0.75 |
| Veri seti | 934 belgeli doğrulanmış ana manifest |
| Cache | `training/k3_prep/data_development/.token_cache_target_v2/ce9e20d4a7547238` |
| Değerlendirme | Her 100 adımda, 100 sabit pencere, batch 2 |
| Yeni checkpoint'ler | `equinoxai_k2_v2.pt`, `equinoxai_k2_v2_best.pt` |

Not: `training/checkpoints/equinoxai_k2.pt` ve `equinoxai_k2_best.pt` önceden
mevcut olduğu için **üzerine yazılmadı**; benzersiz `_v2` adları kullanıldı.
`train.py` CLI'sinde gerekli tüm seçenekler zaten vardı (`--init-from`, `--lr`,
`--warmup`, `--scheduler-total`, `--steps`, `--cache-dir`); yeni argüman
eklenmedi.

---

## 4. Eğitim ilerlemesi

| Metrik | Değer |
| --- | --- |
| Tamamlanan optimizer step | **200 / 200** |
| Süre | **440,95 s** (7 dk 21 s) |
| Ortalama adım süresi (eval dahil) | 2,20 s |
| Saf adım süresi | 1,42 – 2,26 s |
| Ortalama tokens/s | **7.257,0** |
| Anlık tokens/s | 10.330 – 11.247 |
| Peak GPU belleği | 8,00 GB |
| NaN / Inf loss | Yok |
| NaN / Inf gradient normu | Yok |
| AMP overflow | Yok |

### Train loss

| Step | Train loss | LR | Grad norm |
| ---: | ---: | ---: | ---: |
| 1 | 5,6355 | 4,00e-6 | 0,4473 |
| 20 | 6,1293 | 4,00e-5 | 0,4557 |
| 50 | 5,9093 | 3,73e-5 | 0,5143 |
| 100 | 5,9354 | 2,35e-5 | 0,4905 |
| 150 | 5,8253 | 7,14e-6 | 0,4786 |
| 200 | 5,8555 | 0,0 | 0,4545 |

Aşama ortalama train loss: **5,8393** (K1 son aşama ortalaması 7,0709 idi; ancak
K1 ortalaması rastgele modelden başlayan tüm eğriyi kapsar, doğrudan
karşılaştırılabilir değildir). K1'in son loglanan train loss'u 5,8186; K2'nin
son loglanan değeri 5,8555 — aynı gürültü bandında.

---

## 5. Validation sonuçları

### Eğitim içi değerlendirme (masked, 100 sabit pencere, batch 2)

| Step | Train loss | Overall val loss | Macro val loss |
| ---: | ---: | ---: | ---: |
| 0 (K1 best) | — | 6,18214 | 6,08916 |
| 100 | 5,9354 | 6,06602 | 5,97813 |
| 200 | 5,8555 | **6,03144** | **5,94477** |

### Kategori bazında (step 200) ve K1'e göre değişim

| Kategori | K1 loss | K2 loss | Δ | K2 ppl | K2 acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| turkish_general_knowledge | 6,0151 | 5,8426 | −0,1725 | 344,7 | %16,756 |
| coding_programming | 6,3684 | 6,2713 | −0,0971 | 529,1 | %17,985 |
| mathematics_logic | 4,6398 | 4,5073 | −0,1325 | 90,7 | %25,693 |
| science_technology | 6,1909 | 6,0063 | −0,1846 | 406,0 | %15,721 |
| qa_chat | 5,9434 | 5,7601 | −0,1833 | 317,4 | %20,437 |
| technical_explanations | 6,4307 | 6,2583 | −0,1724 | 522,3 | %15,273 |
| english_other_languages | 7,0358 | 6,9674 | −0,0684 | 1.061,5 | %12,303 |

**Yedi kategorinin tamamı iyileşti.** En büyük kazanç science_technology ve
qa_chat, en küçük kazanç english_other_languages.

EOS davranışı: EOS (248.046) maskede `keep=True` olduğundan hem eğitim hem
validation kaybına girer; validation pencereleri eğitimdeki kaydırma/maskeleme
kurallarıyla aynıdır. Ayrı bir "EOS isabet oranı" metriği bu koşuda da
üretilmedi; generation'daki EOS üretimi Bölüm 7'de raporlanmıştır.

---

## 6. K1 / K2 karşılaştırması (aynı doğrulama protokolü)

Her iki checkpoint de aynı manifest, aynı cache, aynı 100 sabit pencere,
batch 2 ve BF16 ile yeniden ölçüldü:

| Metrik | K1 best (step 1000) | K2 best (step 200) | Değişim |
| --- | ---: | ---: | ---: |
| Overall validation loss | 6,18214 | **6,03144** | −0,15070 (−%2,44) |
| Macro validation loss | 6,08916 | **5,94477** | −0,14440 (−%2,37) |
| Overall perplexity | 484,03 | **416,31** | −67,72 |
| Overall token accuracy | %15,944 | **%16,911** | +0,967 puan |
| Değerlendirilen supervised token | 188.329 | 188.329 | aynı |

Yeniden ölçüm, eğitim loglarındaki değerlerle **birebir** aynı çıktı
(K1 6,182141 / 6,089164; K2 6,031441 / 5,944767), yani karşılaştırma aynı
protokole dayanıyor.

---

## 7. Generation benchmark karşılaştırması

Aynı 5 istem, aynı decoding (60 token, T=0,8, top-k 40, seed 1234), aynı
tokenizer ve `stage_eval` istem metinleri:

| İstem | K1 | K2 |
| --- | --- | --- |
| turkish_capital | `Kı.` (EOS 1) | `Kısa bir, 5000)\nİngilizce:2: 3'ya'nin son sonu…` (EOS 1) |
| turkish_water | `Kı.` (EOS 1) | `Kısa, diğer en büyük bir bir bir işli veritabanı y2: …` (EOS 0) |
| math_product | `21, 50, 1. 72012: 3'ya = 450 + …` | `21, 50, 1. 70) = 183'ya = 450 + …` |
| python_add | `001.\nÇözüm:\n1-72012:\n\nProblem 201950 + …` | `001, 50, 1.\n70)\n2: 3, 91950 + 10…` |
| javascript_add | `0012 tarihinde Wayback Machine sitesinde arşivlendi…` | `001, 50, 1.\n70)\n2: 3, 91950 + 10…` |

| Özet | K1 | K2 |
| --- | ---: | ---: |
| Beklenen cevabı içeren istem | 0 / 5 | 0 / 5 |
| Üretimde EOS üreten istem | 2 / 5 | 1 / 5 |
| Toplam üretilen EOS tokenı | 2 | 1 |

**Yorum:** Doğrulama kaybı ve perplexity anlamlı biçimde iyileşti, ancak üretim
hâlâ tutarlı değil (aritmetik ve sohbet istemlerinde anlamsız parçalar). Bu,
generation başarısının validation loss'tan bağımsız olduğunun açık örneğidir;
K2 generation'ı K1'den belirgin biçimde daha iyi değil ve 0/5'te kaldı.
Kötü generation sonucu otomatik yeni eğitim başlatılmadı.

---

## 8. Checkpoint'ler ve güvenlik

| Dosya | Boyut | Step | SHA-256 |
| --- | ---: | ---: | --- |
| `training/checkpoints/equinoxai_k2_v2.pt` | 1.670,16 MB | 200 | `3cd45e1693875c8645f6e1c9870f34537551cb9f8c67b65ceef8740196d81a22` |
| `training/checkpoints/equinoxai_k2_v2_best.pt` | 1.670,16 MB | 200 | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |

- Her ikisinde `macro_val_loss = best_macro_val_loss = 5,94477`,
  `config` alanı mevcut mimariyle uyumlu, tüm ağırlıklar finite.
- Best checkpoint seçimi mevcut **makro validation loss** metriğiyle yapıldı;
  her iki değerlendirmede de iyileşme olduğu için best = son adım (200).
- **18 eski checkpoint + K1 v2 + K1 v2_best SHA-256 değişmedi** (karşılaştırma:
  0 fark). K1 checkpoint'leri silinmedi, üzerine yazılmadı.
- `equinoxai_k2.pt` / `equinoxai_k2_best.pt` (eski koşular) korunuyor.
- Gerçek veri seti, tokenizer dosyaları ve model mimarisi değiştirilmedi.
- K1 optimizer state'i kullanılmadı; K3 otomatik başlatılmadı.

Post-training: GPU belleği serbest (ölçüm sırasında 3.141 MiB, boşta ~3.059 MiB);
K2 best checkpoint CUDA'da yüklenip değerlendirildi (188.329 supervised token).

---

## 9. Hatalar ve uyarılar

| # | Konu | Etki |
| --- | --- | --- |
| 1 | `torch.cuda.utilization()` NVML değeri dönmüyor → loglarda `GPU util: ?%` | Bilgi; K1'de olduğu gibi harici ölçüm gerekir |
| 2 | Eğitim içi bellek benchmark'ı kapatıldı (`--no-benchmark`) | Üretim testi eğitim sonrası ayrı çalıştırıldı |
| 3 | Generation 0/5 (K1 de 0/5) | Beklenen; kısa bütçeli devam, model henüz sohbet kalitesinde değil |
| 4 | Train loss tek adımda 5,64 → 6,13 (step 20) yükseldi | LR warmup tepe noktası; sonrasında 5,82–5,94 bandına oturdu |
| 5 | `stage_eval`/karşılaştırma ayrı bir tokenizasyon yapmıyor; cache `reused` | Ek maliyet yok, eski cache'lere dokunulmadı |

Kritik hata, NaN/Inf, geçersiz gradient veya veri hatası **gözlenmedi**.

---

## 10. Sonuç

- İstenen **200/200 optimizer step** tamamlandı; erken durma yok.
- K1 best ağırlıklarından, yeni optimizer/scheduler ile kontrollü devam yapıldı.
- Validation: overall **6,0314** (K1 6,1821), macro **5,9448** (K1 6,0892),
  ppl **416,31** (K1 484,03), accuracy **%16,91** (K1 %15,94) — yedi kategorinin
  tamamı iyileşti.
- Generation hâlâ 0/5; validation iyileşmesi üretim kalitesine yansımadı.

**Karar: K2 kontrollü devam eğitimi teknik olarak tamamlandı ve doğrulandı;
model kalitesi henüz sohbet için yeterli değil.** Yeni eğitim başlatılmadı;
devam komutu bekleniyor.

---

## Ek: Yeniden üretim komutu

```bash
cd "Equinox AI/v1"
python training/train.py \
  --data training/dataset.json \
  --cache-dir training/k3_prep/data_development/.token_cache_target_v2 \
  --checkpoint training/checkpoints/equinoxai_k2_v2.pt \
  --init-from training/checkpoints/equinoxai_k1_v2_best.pt \
  --steps 200 --lr 4e-5 --warmup 20 --scheduler-total 200 --no-benchmark
```

Log: `training/k3_prep/data_development/k2_training.log`
Aşama özeti: `training/stage_reports/train_history.jsonl`
