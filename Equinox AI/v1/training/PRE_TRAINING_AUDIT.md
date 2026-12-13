# EquinoxAI 1.0 — Eğitim Öncesi Son Teknik Denetim

Tarih: 28 Kasım 2026
Kapsam: veri seti, tokenizer, model, eğitim/değerlendirme altyapısı, donanım.
**Gerçek eğitim başlatılmadı, checkpoint oluşturulmadı, model/tokenizer dosyaları değiştirilmedi.**

## 1. Denetlenen dosyalar

- `config.py`
- `tokenizer/tokenizer.py`, `tokenizer/tokenizer.json`, `tokenizer/test_tokenizer.py`
- `model/model.py`
- `training/dataset.json`, `training/data/**/*.jsonl`, `training/dataset.py`
- `training/train.py`, `training/evaluate.py`
- `training/verify_dataset.py`, `training/build_manifest.py`
- `tests/integration/test_remaining.py`
- `main.py`, `generate.py` (davranış değiştirilmedi)
- `model/model-00001-of-00008.safetensors` (0 bayt; eğitimde kullanılmıyor)

## 2. Veri setinin son durumu

Gerçek dosyalardan yeniden sayıldı:

| Ölçü | Değer |
|---|---:|
| Kategori | 7 |
| JSONL dosyası | 21 |
| Belge | 827 |
| Manifest token (EOS hariç) | 1.607.458 |
| Kullanılabilir belge (>512) | 820 |
| Dataset token (EOS dahil) | 1.605.645 |
| Kısa belge (≤512) | 7 (2.633 token) |
| Train / validation belge | 734 / 86 |
| Validation token payı | %10,71 |
| Tam yinelenen belge | 0 |
| Yakın tekrar (64-perm MinHash ≥0,80) | 0 |
| Bozuk JSON / UTF-8 / U+FFFD | 0 |
| Kaynak grubu sızıntısı | 0 |

**823 → 827 açıklaması:** 4 çapraz konulu belge 8 parçaya ayrıldı (+4 dosya).
Parçalardan 7’si ≤512 token olduğu için mevcut filtre onları eğitim dışında
bırakıyor; kullanılabilir belge 823 → 820 oldu. Metinlerin tamamı diskte ve
manifestte. Başka belge eklenmedi/çoğaltılmadı.

| Kategori | Belge | Ort. token | Train belge | Val belge | Train token | Val token | Kısa |
|---|---:|---:|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 202 | 2.263 | 180 | 20 | 407.086 | 49.742 | 2 |
| coding_programming | 39 | 3.050 | 34 | 5 | 103.919 | 15.058 | 0 |
| mathematics_logic | 20 | 749 | 18 | 2 | 13.280 | 1.713 | 0 |
| science_technology | 184 | 2.235 | 164 | 19 | 368.136 | 42.932 | 1 |
| qa_chat | 32 | 659 | 29 | 3 | 18.891 | 2.222 | 0 |
| technical_explanations | 92 | 2.000 | 76 | 12 | 161.104 | 21.282 | 4 |
| english_other_languages | 258 | 1.550 | 233 | 25 | 361.241 | 39.039 | 0 |
| **Toplam** | **827** | **1.944** | **734** | **86** | **1.433.657** | **171.988** | **7** |

Token sütunları dataset tokenidir (EOS dahil). 734+86 = 820 kullanılabilir belge.

## 3. Validation dağılımı ve algoritma

`training/dataset.py`:

- Grup anahtarı: **URL → topic → title → dosya yolu**. URL `casefold()` edilir;
  171 ham URL’nin 171’i benzersiz kanonik URL’ye karşılık gelir (percent-encoding,
  `www.`, sondaki `/` farkı yok).
- Aynı URL’den gelen parçalar tek grupta; `sources` alanındaki ikincil URL’ler
  gruplamayı bölmez (birincil `url` kullanılır).
- Bu denetimde `topic`/`title` anahtarından dosya yolu çıkarıldı; böylece aynı
  konunun farklı dosyalardaki parçaları ileride ayrı gruba düşmez. Mevcut veride
  böyle bir çift olmadığı için split **değişmedi**.
- Seed: `random.Random(f"{seed}:{category}:split")`; iki bağımsız yükleme aynı
  sonucu verdi.
- Hedef validation payı token bazında %10; grup bütünlüğü öncelikli, hedefi aşan
  son grup geri alınır. Tek gruplu kategori yapay bölünmez.
- 7 kategorinin tamamında train ve validation var; validation oranı
  %10,44–12,66 aralığında (grup granülerliği).
- Kısa belgeler split istatistiklerine dahil değil (820 = 734+86).

## 4. Tokenizer uyumluluğu

- Vocabulary: **151.669**; `config.VOCAB_SIZE` ve model embedding ile birebir.
- Özel tokenlar: `<|im_end|>` = **151.645**, `<|endoftext|>` = 151.643,
  `<|im_start|>` = 151.644. **`<pad>` ve `<bos>` yok.**
- Türkçe karakter, Python kodu ve `!@#<>&` round-trip: **birebir**.
- Dataset her belgeye `<|im_end|>` EOS ekliyor; son token testi geçti.
- Sorun: `evaluate.py` pad kimliği olarak `<|endoftext|>` (151.643)
  kullanıyor; veri seti EOS’u 151.645. Gerçek padding olmadığı için pratikte
  etkisiz, ancak anlamlı bir `<|endoftext|>` hedefi yanlışlıkla maskelenebilir.
  Bu bir uyumsuzluk olarak kaydedildi, tokenizer değiştirilmedi.

## 5. Model mimarisi ve parametre sayısı

- `vocab_size=151669`, `d_model=512`, `n_layers=6`, `n_heads=8`, `ffn_dim=2048`,
  `max_seq_len=512`, `dropout=0.1`, tied embeddings **True**.
- Gerçek parametre: `sum(p.numel() for p in model.parameters())` =
  **96.569.856** (beklenen ile birebir).
- Bileşenler: token embedding + sinusoidal positional encoding, 6 blok,
  pre-LN, causal SDPA (`is_causal=True`), GELU FFN, residual, final LayerNorm,
  tied LM head.
- Forward: `(2, 512) → (2, 512, 151669)`, tüm değerler sonlu.
- Backward: sonlu loss ve sonlu gradyan; grad norm 1,09 (clip öncesi).
- Causal mask: `eval()` modunda gelecekteki token değiştiğinde önceki logitler
  **birebir aynı**; train modundaki fark dropout’tan kaynaklanıyor.
- Gradient checkpointing açık/kapalı forward+backward: ikisi de sonlu.
- 513 token ve sözlük dışı ID doğru `ValueError` veriyor.
- `main.py`: exit 0, 96,57M parametre, vocab uyumlu.

## 6. GPU ve bellek sonuçları

Donanım gerçek:

- **NVIDIA GeForce RTX 5060 Ti, 16.311 MiB, sürücü 621.40, compute capability 12.0**
- **AMD Ryzen 7 5700X**, **31,9 GB RAM** (beklentiyle uyumlu)
- Python **3.14.10**

Yazılım:

- Kurulu PyTorch: **2.15.0+cpu**, `torch.version.cuda = None`,
  `torch.cuda.is_available() = False`.
- Bu nedenle **CUDA, BF16, FP16 AMP, GradScaler, GPU bellek ölçümü
  çalıştırılamadı.** GPU donanımı var; PyTorch CUDA derlemesi yok.
- CPU üzerinde BF16 autocast forward/backward sonlu (temsilî değil).
- CPU micro-batch (1×512, gradient checkpointing): **1,7–2,8 sn**;
  16 micro-batch ≈ 27–45 sn/adım → 10.000 adım ≈ **75–125 saat (3–5 gün)**.
- Bellek tahmini (ölçüm değil): fp32 ağırlık 386 MB + gradyan 386 MB +
  AdamW m/v 773 MB ≈ 1,55 GB; 512 seq, batch 1 aktivasyonlarıyla 16 GB’a
  sığması beklenir. **Ölçülmedi.**

## 7. Training altyapısı (`training/train.py`)

- `BATCH_SIZE=1`, `GRAD_ACCUM_STEPS=16`, `MAX_SEQ_LEN=512`,
  `TRAIN_STEPS=10000`; config’ten okunuyor.
- Gradient accumulation: 16 × (loss/16) backward, tek optimizer adımı.
  Sentetik eşdeğerlik testi **birebir (maxdiff 0)**.
- Optimizer AdamW (`fused=True` yalnız CUDA), LR 3e-4, WD 0,01, clip 1,0.
- Scheduler: 100 adım warmup + cosine; `scheduler.step()` yalnız başarılı
  optimizer adımında çağrılıyor; global step de yalnız o zaman artıyor.
- AMP: CUDA’da BF16 varsa scaler kapalı; değilse FP16 + GradScaler.
  Overflow’da optimizer atlanıyor, step/scheduler ilerlemiyor, aynı adım
  yeniden deneniyor; 100 ardışık overflow’da hata veriyor.
  Gerçek CUDA overflow testi yapılamadı; yardımcı fonksiyon stub ile doğrulandı
  (ölçek azalınca `False`).
- Checkpoint: `.tmp` → `fsync` → `os.replace`; hata enjeksiyonunda eski dosya
  bozulmadı, `.tmp` kalmadı.
- Kaydedilenler: model, optimizer, scheduler, scaler, step, best_val_loss,
  bad_evals, model config.
- **Resume eksikleri:** RNG durumları (Python/Torch/CUDA ve dataset
  `train_rng`) kaydedilmiyor; resume sonrası örnekleme birebir aynı değil.
  Ayrıca `total_steps = start_step + args.steps` olduğu için resume, LR
  eğrisini yeni toplam üzerinden yeniden ölçekliyor (varsayılanla 5.000’den
  devam 15.000 toplam varsayar). Mevcut resume testi optimizer/scheduler/step
  uyumunu doğruluyor, RNG’yi kapsamıyor.
- Validation: `train.evaluate` artık her değerlendirmede validation RNG’sini
  sabit başlangıca alıyor; aynı 20 pencere kullanılıyor. Önceden her eval
  farklı pencere görüyordu.
- `evaluate` 20 batch (batch 1) = ~10.240 token; yedi kategori **tek tek
  raporlanmıyor**, yalnız toplam loss var.
- Early stopping patience 5; iyileşmede `_best`, durunca son checkpoint.

## 8. Evaluate altyapısı (`training/evaluate.py`)

- `model.eval()` + `torch.inference_mode()`; kategori bazında loss, perplexity,
  next-token accuracy ve token sayısı basıyor.
- Sonlu olmayan loss’u reddediyor; boş hedefte hata veriyor; modelin eğitim
  modunu geri yüklüyor.
- Padding maskesi var; ancak `pad_token_id` olarak `<|endoftext|>` kullanılıyor
  (gerçek pad token yok, veri seti EOS’u `<|im_end|>`).
- `--data` olarak `training/dataset.json` **bilinçli olarak reddediliyor**;
  ayrı held-out manifest istiyor. Repoda böyle ayrı bir validation manifesti
  yok. Bu nedenle `evaluate.py` şu an yalnız harici held-out veriyle çalışır.
- Validation loss tek başına modelin tüm yeteneklerini ölçmez; hedef yüzdeleri
  referans amaçlıdır (kod da bunu yazdırıyor).

## 9. Eğitim planı değerlendirmesi

- 1 × 16 × 512 = **8.192 token/adım**; 10.000 adım = **81.920.000 token**.
- 1.605.645 dataset tokenına göre **≈51,0 korpus geçişi** (1.607.458’e göre
  ≈50,9). Dataset rastgele pencere örneklediği için klasik epoch değildir.
- 1,6M token, 96,57M parametre için **küçük**; 51 geçişte ezberleme riski
  yüksek. Validation kaybı düşerken üretim kalitesinin düşmesi izlenmeli.
- 100 adımda bir validation (100 değerlendirme) sıklık olarak makul; 20 pencere
  küçük ama artık deterministik. Erken durdurma sinyali hâlâ gürültülü.
- LR 3e-4 + %1 warmup + cosine, 96M model için makul başlangıç; ampirik ayar
  yapılmadı. Etkin batch 16; LR’nin buna göre ayarlanması önerilir.
- Ayarlar **değiştirilmedi**.

## 10. Çalıştırılan testler ve çıkış kodları

| Test | Sonuç |
|---|---|
| `training/verify_dataset.py` | **exit 0** (7 kısa belge uyarısı) |
| `verify_dataset.py --network` | **exit 0**, 18/18 URL HTTP 200 |
| `tests/integration/test_remaining.py` | **8/8 OK, exit 0** |
| `tokenizer/test_tokenizer.py` | **exit 0** |
| JSON / UTF-8 / U+FFFD | 827/827 geçerli |
| Manifest / dosya sayımı | 21 dosya, 827 belge, 0 eksik/fazla |
| Deterministik split | geçti |
| Kaynak grubu sızıntısı | 0 |
| Validation determinizmi | geçti (yeni regresyon testi) |
| Model forward | geçti, `(2,512,151669)`, sonlu |
| Model backward | geçti, sonlu gradyan |
| Causal mask | geçti |
| Gradient checkpointing | geçti |
| Gradient accumulation | geçti (maxdiff 0) |
| Boş validation | doğru `ValueError` |
| Legacy JSONL / `files` şeması | geçti |
| Checkpoint atomik kayıt | geçti (hata enjeksiyonu) |
| Resume (opt/sched/step) | geçti; RNG kapsam dışı |
| CLI (`train --help`, `evaluate --help`) | exit 0 |
| Geçersiz CLI argümanı | exit 2 |
| `main.py` | exit 0 |
| **CUDA** | **BAŞARISIZ — CUDA kullanılamıyor (CPU build)** |
| **BF16 / FP16 AMP / GradScaler** | **ÇALIŞTIRILAMADI — CUDA yok** |
| **GPU bellek ölçümü** | **ÇALIŞTIRILAMADI — CUDA yok** |

## 11. Yapılan gerçek düzeltmeler

1. `training/train.py` — `evaluate()` her çağrıda `validation_rng`’yi
   `seed + 1` ile başlatıyor; validation artık aynı pencereleri kullanıyor ve
   best-checkpoint karşılaştırması deterministik. Eğitim RNG’si etkilenmiyor.
2. `training/dataset.py` — `topic`/`title` grup anahtarından dosya yolu
   çıkarıldı (`topic:{category}:...`, `title:{category}:...`). Aynı konunun
   farklı dosyalara dağılması artık sızıntı üretmez; mevcut split değişmedi.
3. `tests/integration/test_remaining.py` — validation determinizmi regresyon
   testi eklendi.
4. `training/PRE_TRAINING_AUDIT.md` — bu rapor.

Veri seti, model, tokenizer, `config.py`, checkpoint ve eğitim ayarları
değiştirilmedi. Gerçek eğitim/checkpoint üretilmedi.

## 12. Kalan sorunlar

1. **Kritik ortam:** `.venv` içindeki PyTorch CPU-only; RTX 5060 Ti
   kullanılamıyor. CUDA’lı bir PyTorch derlemesi (Blackwell/sm_120 için
   cu128+) kurulmalı.
2. Resume RNG durumlarını kaydetmiyor; birebir tekrarlanabilir resume yok.
3. Resume’da `--steps` “ek adım” gibi davranıyor ve LR eğrisi yeni toplam
   üzerinden yeniden ölçekleniyor.
4. `evaluate.py` padding için `<|endoftext|>` kullanıyor; gerçek pad yok,
   EOS `<|im_end|>`.
5. `train.evaluate` kategori bazında metrik üretmiyor; yalnız toplam loss.
6. Ayrı held-out validation manifesti yok; `evaluate.py` eğitim manifestini
   reddediyor.
7. 7 kısa belge eğitim dışı; 2 teknik konu (Sürüm kontrolü, Mikroservis) eksik.
8. `model/model-00001-of-00008.safetensors` 0 bayt; ön-eğitimli ağırlık
   başlangıcı olarak kullanılamaz (eğitim sıfırdan başlıyor).
9. FP16’da aşırı ölçek düşüşünde `get_scale()` karşılaştırması zayıflayabilir;
   bu donanımda BF16 kullanılacağı için birincil risk değil.

## 13. Eğitim öncesi riskler

- **CUDA yoksa 10.000 adım CPU’da 3–5 gün sürer** ve pratik değildir.
- Veri hacmi küçük; 51 geçişte ezberleme ve genelleme kaybı.
- Validation örneklemi 20 pencere; matematik (2) ve QA (3) belge sayısı az.
- Kategori bazlı validation izlenmediği için hangi alanın bozulduğu görülemez.
- Resume sonrası örnekleme ve LR sürekliliği garanti değil.
- 16 GB VRAM tahmini yeterli; **ölçülmedi**. Gradient checkpointing açık.

## 14. Nihai teknik karar

# NOT READY

Gerekçe: veri seti ve kod tarafı büyük ölçüde doğrulandı (827 belge, 0 sızıntı,
deterministik split, 96.569.856 parametre, forward/backward/checkpoint
testleri geçti), ancak **kurulu PyTorch CUDA’yı desteklemiyor** ve eğitim
sessizce CPU’ya düşüyor. Beklenen RTX 5060 Ti 16 GB kullanılamadığı için
10.000 adımlık eğitim teknik olarak başlatılabilir olsa da pratik değildir;
CUDA/BF16/AMP/bellek doğrulamaları yapılamamıştır.

**NOT READY → READY WITH WARNINGS geçiş koşulu:** `.venv` içine sm_120 uyumlu
CUDA PyTorch kurulup `torch.cuda.is_available()`, BF16, AMP ve bellek testleri
geçtikten sonra eğitim başlatılabilir. Kalan uyarılar: 7 kısa belge, 2 eksik
konu, 51 geçişlik küçük korpus, sınırlı validation örneklemi, resume RNG ve
kategori bazlı validation eksikliği.
