# EquinoxAI 1.0 — K1 İlk Gerçek Eğitim Raporu

**Tarih:** 3 Aralık 2026
**Koşu:** K1, sıfırdan (rastgele başlatılmış ağırlıklar), 1.000 optimizer step
**Durum:** **1.000 / 1.000 optimizer step tamamlandı** (erken durma tetiklenmedi)

> Bu rapor gerçek bir eğitim koşusunun ölçümlerini içerir. Eğitim tek seferde
> çalıştırıldı, ardından ikinci bir eğitim başlatılmadı.

---

## 1. Başlangıç model durumu

| Alan | Değer |
| --- | --- |
| Başlatma | `EquinoxAI(gradient_checkpointing=True)`, `config.py` varsayılan ağırlık ilklendirmesi (N(0, 0.02)) |
| Önceki checkpoint yüklemesi | **Yok** — `--resume` ve `--init-from` kullanılmadı |
| Optimizer state | **Yok** — yeni `AdamW` (fused), önceki koşulardan state taşınmadı |
| Parametre sayısı (ölçülen) | **145.930.752** |
| VOCAB_SIZE / D_MODEL / N_LAYERS / N_HEADS / FFN_DIM / MAX_SEQ_LEN | 248.077 / 512 / 6 / 8 / 2.048 / 1.000 |
| TIE_EMBEDDINGS | True (`lm_head.weight is embedding.weight`) |
| Checkpoint adları | `training/checkpoints/equinoxai_k1_v2.pt`, `equinoxai_k1_v2_best.pt` (ikisi de önceden yoktu; `equinoxai_k1_best.pt` ve `equinoxai_k1_2000.pt` korunmuştur) |

Doğrulama: `python -c "sum(p.numel() ...)"` → **145.930.752** (beklenen değerle birebir).

---

## 2. Tokenizer

| Alan | Değer |
| --- | --- |
| Dosya SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| Fingerprint şeması | `tokenizer-fingerprint-v1`, `sha256_source="file"` |
| Vocabulary | 248.077 |
| PAD `<|endoftext|>` | 248.044 |
| BOS `<|im_start|>` | 248.045 |
| EOS `<|im_end|>` | 248.046 |
| Eğitimde kullanılan EOS (`cache_eos_id`) | 248.046 |

Tokenizer guard'ı (`get_vocab_size() != VOCAB_SIZE` → hata) geçti; eğitim gerçek
tokenizer ile başladı.

---

## 3. Cache ve veri seti

**Kullanılan cache kökü:** `training/k3_prep/data_development/.token_cache_target_v2`
**Oluşan cache dizini:** `.../ .token_cache_target_v2/ce9e20d4a7547238`
**Cache ID:** `ce9e20d4a7547238` (v2 raporuyla aynı)

Eğitim logundan doğrulananlar:

| Kontrol | Sonuç |
| --- | --- |
| `cache_version` | `token-cache-v2` |
| `masking_schema_version` | `p1-structural-v1` |
| `cache_metadata_status` | `missing` → bu kimlikle ilk kez üretildi (eski cache yeniden kullanılmadı) |
| `stale_cache_files_discarded` | 0 |
| Tokenizer parmak izi (metadata) | `2495c99f…8f8e`, PAD/BOS/EOS 248044/248045/248046 |
| Belge sayısı | **934** (`.i32` = `.i8` = 934) |
| Train / validation belge | **834 / 100** |
| Toplam token | **1.488.926** |
| Supervised token | **1.478.622** |
| Maskeli (loss dışı) token | 10.304 |
| EOS (248046) sayısı | 1.271 |
| Token ID aralığı | 0 – 248.046 |
| Maske değerleri | yalnızca {0, 1} |
| Geçersiz belge | 0 |
| `seq_len`'den kısa (birleştirilen) belge | 211 |

Kategori dağılımı (train/validation belge): turkish_general_knowledge 182/20,
coding_programming 34/5, mathematics_logic 18/2, science_technology 162/22,
qa_chat 128/11, technical_explanations 77/15, english_other_languages 233/25.

Eski cache'ler (`.token_cache` 7 alt dizin, `.token_cache_target` 4.906 alt dizin,
v2 flat dosyaları) okunmadı, değiştirilmedi veya silinmedi. Not: `CategoryDataset`
`<cache_dir>/<cache_id>/` yerleşimi kullandığı için v2 flat dosyaları doğrudan
okunmaz; manifest bu alt dizinde bir kez yeniden tokenize edildi (sayımlar
yukarıdaki gibi birebir çıktı).

---

## 4. Hiperparametreler

| Parametre | Değer |
| --- | --- |
| Optimizer | AdamW (fused), `lr=8e-5`, `weight_decay=0.01` |
| Scheduler | Warmup 100 + cosine, horizon 1.000 (son adımda LR = 0) |
| Batch | `BATCH_SIZE=2` × `GRAD_ACCUM_STEPS=8` (efektif 16 sekans) |
| MAX_SEQ_LEN | 1.000 |
| Gradient checkpointing | Açık |
| Gradient clipping | 1.0 |
| Masking | `p1-structural-v1` (yapısal; kullanıcı turları loss dışı) |
| EOS boundary fraction | 0.75 |
| Dropout | 0.1 |
| Kategori örnekleme | `config.TRAIN_CATEGORY_WEIGHTS` (karekök-token, toplam 1.0) |
| Değerlendirme | Her 100 adımda, 100 sabit validation penceresi |
| Toplam step | **1.000** (`--steps 1000`) |

Hiperparametreler gerekçesiz değiştirilmedi; yalnızca izleme alanları (gradient
normu, tokens/s, GPU kullanımı) ve sonsuz gradient kontrolü `train.py`'ye eklendi.

Ek CLI: `--cache-dir`, `--no-benchmark` (eğitim içi bellek benchmark'ı kapatıldı;
üretim testi eğitim sonunda ayrıca çalıştırıldı).

---

## 5. Donanım ve hassasiyet

| Alan | Değer |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Ti (16.311 MiB) |
| CUDA | 13.4 (torch 2.15.0+cu134), capability (12, 0) |
| Python | 3.14.10 |
| Mixed precision | **BF16** (`torch.cuda.is_bf16_supported() == True`), GradScaler devre dışı |
| GPU kullanımı (harici `nvidia-smi`, 150 örnek / 5 s) | min %29, **ortalama %94,6**, maks %99 |
| GPU belleği (nvidia-smi, eğitim sırasında) | en yüksek 13.897 MiB |
| GPU belleği (torch peak allocated) | **8,00 GB** |
| Eğitim sırasında tahsis edilen (allocated) | 2,56 GB |

`torch.cuda.utilization()` bu ortamda NVML sorgusunu tamamlayamadığı için adım
loglarındaki `GPU util` alanı `?` olarak yazıldı; kullanım yukarıdaki harici
`nvidia-smi` örneklemesinden ölçüldü.

---

## 6. Eğitim ilerlemesi

| Metrik | Değer |
| --- | --- |
| Tamamlanan optimizer step | **1.000 / 1.000** |
| Toplam süre | **2.121,57 s** (35 dk 22 s); aşama süresi 2.100,91 s |
| Ortalama adım süresi (değerlendirmeler dahil) | **2,10 s** |
| Saf adım süresi (log) | 1,34 – 1,68 s |
| Ortalama tokens/s (aşama) | **7.615,7** |
| Anlık tokens/s (log) | 9.500 – 12.200 |
| Peak GPU | 8,00 GB |
| NaN / Inf loss | **Yok** |
| NaN / Inf gradient normu | **Yok** |
| AMP overflow / atlanan adım | **Yok** (BF16, scaler kapalı) |
| Erken durma | Tetiklenmedi |

Adım logları her 10 adımda bir yazıldı (101 `Step` satırı: 1, 10, …, 1000).

### Train / validation loss eğrisi

| Step | Train loss | Overall val loss | Macro val loss | LR | Grad norm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12,4955 | — | — | 1,6e-6 | 1,0909 |
| 100 | 9,1791 | 9,1120 | 9,0903 | 8,00e-5 | 1,0911 |
| 200 | 7,6960 | 7,7354 | 7,6725 | 7,76e-5 | 0,4823 |
| 300 | 7,1977 | 7,2554 | 7,1602 | 7,06e-5 | 0,4838 |
| 400 | 6,5704 | 6,9119 | 6,8058 | 6,00e-5 | 0,4404 |
| 500 | 6,6470 | 6,6195 | 6,5098 | 4,70e-5 | 0,5022 |
| 600 | 6,2448 | 6,4078 | 6,3063 | 3,31e-5 | 0,4381 |
| 700 | 5,9050 | 6,2753 | 6,1769 | 2,00e-5 | 0,5788 |
| 800 | 6,0429 | 6,2116 | 6,1173 | 9,36e-6 | 0,4432 |
| 900 | 5,8689 | 6,1859 | 6,0927 | 2,41e-6 | 0,4564 |
| 1000 | 5,8186 | **6,1821** | **6,0892** | 0,0 | 0,4343 |

Aynı veriler `training/stage_reports/train_history.jsonl` ve
`training/k3_prep/data_development/k1_training.log` içinde saklıdır.
Karşılaştırma: eğitim öncesi rastgele model loss'u `ln(248077) ≈ 12,42`;
100. adımda 9,1'e, 1.000. adımda 6,18'e indi.

---

## 7. 1.000. adım tam validation sonucu

Best-checkpoint metriği: **makro kategori validation loss** (projede doğrulanmış
seçim metriği; her kategori eşit ağırlık).

| Metrik | Değer |
| --- | --- |
| Overall validation loss | **6,18214** |
| Macro validation loss | **6,08916** |
| Perplexity (overall) | **484,03** |
| Perplexity (macro) | 441,05 |
| Overall token accuracy | %16,51 (belge bazlı, `stage_0001000.json`) |
| Değerlendirilen supervised token | 1.330.543 (7 kategori × 100 pencere) |
| En iyi checkpoint adımı | **1.000** (her değerlendirmede iyileşme) |

### Kategori bazında (step 1000, 100 pencere/kategori)

| Kategori | Loss | Perplexity | Accuracy | Token |
| --- | ---: | ---: | ---: | ---: |
| turkish_general_knowledge | 6,0151 | 409,6 | %15,984 | 200.000 |
| coding_programming | 6,3684 | 583,1 | %17,322 | 200.000 |
| mathematics_logic | 4,6398 | 103,5 | %24,291 | 200.000 |
| science_technology | 6,1909 | 488,3 | %14,518 | 200.000 |
| qa_chat | 5,9434 | 381,2 | %18,890 | 130.543 |
| technical_explanations | 6,4307 | 620,6 | %14,263 | 200.000 |
| english_other_languages | 7,0358 | 1.137,0 | %11,848 | 200.000 |

EOS davranışı: Değerlendirme pencereleri eğitimdeki maskeleme/kaydırma ile aynı
kuralları kullanır; EOS (248.046) maskede `keep=True` olduğu için loss'a girer.
Ham validation kaybı EOS tokenlarını da kapsar; ayrı bir "EOS isabet oranı"
metriği bu koşuda üretilmedi.

Bağımsız ikinci değerlendirme (`stage_eval`, maskesiz belge bazlı, 20 pencere):
overall loss **6,13007**, ppl **459,47**, accuracy **%16,505**, 20.000 token.
Fark, farklı pencere/örnekleme ve maskesiz hedeflerden kaynaklanır; headline
metrik yukarıdaki masked 100-pencere sonucudur.

---

## 8. Checkpoint'ler

| Dosya | Boyut | Step | SHA-256 |
| --- | ---: | ---: | --- |
| `training/checkpoints/equinoxai_k1_v2.pt` | 1.670,16 MB | 1000 | `3d138ca01064d327f2554e0a323c41bec19272271a9da663b85afa51a0f6e237` |
| `training/checkpoints/equinoxai_k1_v2_best.pt` | 1.670,16 MB | 1000 | `1d0df096fad4ed303b7a90950af234bc6bd26ffed3fe682d7ad678dc5357c0d7` |

Her ikisi de model + optimizer + scheduler + RNG + config içerir; `config`
alanı vocab 248077, d_model 512, 6 katman, 8 head, ffn 2048, max_seq_len 1000,
batch 2, grad_accum 8 olarak doğrulandı. `best_val_loss = 6,18214`,
`best_macro_val_loss = 6,08916`. Tüm ağırlıklar finite (`all_weights_finite: true`).

Ara kayıt: step 500'de `equinoxai_k1_v2.pt` yazıldı, 1.000'de üzerine yazıldı
(aynı koşunun kendi checkpoint'i; eski checkpoint'lere dokunulmadı).

### Eski checkpoint bütünlüğü

Eğitim öncesi 18 `.pt` dosyasının SHA-256'sı alındı; eğitim sonrası tekrar
hesaplandı:

- **18 / 18 değişmedi** (`changed: []`).
- `tests/integration/checkpoint_hashes.json` referansıyla da eğitim öncesi
  karşılaştırma: 0 uyuşmazlık.
- Eski checkpoint'ler yüklenmedi, dönüştürülmedi, silinmedi, üzerine yazılmadı.

---

## 9. Eğitim sonrası doğrulamalar

| Kontrol | Sonuç |
| --- | --- |
| GPU belleği serbest bırakıldı mı | **Evet** — süreç sonrası `nvidia-smi` 2.699–2.846 MiB (eğitim öncesi boşta 3.059 MiB); torch allocated 0,018 GB |
| Best checkpoint CUDA'da yüklenebiliyor mu | **Evet** — `load_model_checkpoint(..., cuda)`, 0,55 GB allocated |
| CUDA forward | `logits (1, 18, 248077)`, tümü finite |
| Kısa generation (24 token, T=0,8, top-k 40) | `" Örneğin, İstanbul, ılıman."` |

---

## 10. Generation benchmark (eğitim metriklerinden ayrı)

`stage_eval` ile best checkpoint üzerinde 5 istem, 60 token, T=0,8, top-k 40,
seed 1234:

| İstem | Sonuç | Üretim (kısaltılmış) |
| --- | --- | --- |
| turkish_capital | BAŞARISIZ | `Kı.` |
| turkish_water | BAŞARISIZ | `Kı.` |
| math_product | BAŞARISIZ | `21, 50, 1. 72012: 3'ya = 450 + 10436). 20 = 1.0: …` |
| python_add | BAŞARISIZ | `001.\nÇözüm:\n1-72012:\n\nProblem 201950 + 10436). …` |
| javascript_add | BAŞARISIZ | `0012 tarihinde Wayback Machine sitesinde arşivlendi.126000191950 + 10436). …` |

**Özet: 0 / 5 geçti** (sözdizimi kontrolleri de başarısız). 10-gram ezberleme
göstergesi: 0 / 18 üretilen n-gram korpusta bulundu (overlap 0,0).

Yorum: 1.000 adım / ~2,1 M token gören 145,9M parametreli model hâlâ
ppl ≈ 484 seviyesinde; akıcı, soruya uygun yanıt üretmesi beklenmiyor. "Wayback
Machine … arşivlendi" parçaları korpustaki web metni kalıplarının erken
taklididir ve modelin henüz anlamlı üretim yapmadığını doğrular. Bu sonuç
eğitimin çalışmadığı anlamına gelmez; kayıp eğrisi ve validation iyileşmesi
tutarlıdır.

---

## 11. Hatalar ve uyarılar

| # | Konu | Etki |
| --- | --- | --- |
| 1 | `torch.cuda.utilization()` NVML sorgusu dönmedi → loglarda `GPU util: ?%` | Bilgi; kullanım harici `nvidia-smi` ile ölçüldü (ort. %94,6) |
| 2 | Eğitim içi bellek benchmark'ı `--no-benchmark` ile kapatıldı | Üretim testi eğitim sonunda ayrı çalıştırıldı; kayıp yok |
| 3 | Generation 0/5 | Beklenen; model güçlü değil (ppl 484) |
| 4 | `stage_eval` ikinci kez tokenize etti (`.token_cache` tabanı) | Ek süre; eski cache'lere dokunulmadı |
| 5 | `211` belge `seq_len`'den kısa → eğitimde birleştirildi | Tasarım gereği; padding yok |
| 6 | `stage_eval` doğrulaması maskesiz (mevcut script davranışı) | Overall 6,1301 vs masked 6,1821; ikisi de raporlandı |
| 7 | Konsol çıktısında Türkçe karakterler bozuk görünüyor | Yalnızca terminal kod sayfası; tokenizer `encode/decode` doğrulandı, veri/checkpoint etkilenmedi |

Kritik hata, NaN/Inf, geçersiz gradient veya veri hatası **gözlenmedi**.

---

## 12. Sonuç

- İstenen **1.000 optimizer step'in tamamı** gerçekleşti; erken durma yok.
- Sıfırdan, yeni tokenizer ve doğrulanmış v2 cache ile eğitildi; eski
  checkpoint/optimizer state kullanılmadı.
- Eski 18 checkpoint byte-identical kaldı.
- En iyi model **step 1000**: macro validation loss **6,0892**, overall **6,1821**,
  ppl **484,03**.
- Üretim kalitesi henüz yetersiz (0/5); bu, kısa bütçeli ilk koşu için beklenen
  sonuçtur.

**Karar: K1 eğitimi teknik olarak tamamlandı ve doğrulandı; model kalitesi
açısından henüz kullanılabilir bir sohbet modeli değildir.** İkinci aşama
kullanıcı komutuyla başlatılmalıdır.

---

## Ek: Yeniden üretim komutu

```bash
cd "Equinox AI/v1"
python training/train.py \
  --data training/dataset.json \
  --cache-dir training/k3_prep/data_development/.token_cache_target_v2 \
  --checkpoint training/checkpoints/equinoxai_k1_v2.pt \
  --steps 1000 --no-benchmark
```

Log: `training/k3_prep/data_development/k1_training.log`
Aşama özeti: `training/stage_reports/train_history.jsonl`
Aşama değerlendirmesi: `training/stage_reports/stage_0001000.json` / `.md`
