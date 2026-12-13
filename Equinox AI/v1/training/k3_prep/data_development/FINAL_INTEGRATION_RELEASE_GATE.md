# EquinoxAI — Final Pre-Training Integration & Release Gate

**Tarih:** 3 Aralık 2026
**Kapsam:** Tokenizer → cache → dataset loader → masking → batch → model forward/loss → evaluation → checkpoint güvenliği zincirinin tamamının sentetik ve kontrollü entegrasyon testi.
**Karar:** **PASS — READY FOR FIRST TRAINING RUN**

> Bu aşamada gerçek eğitim başlatılmadı, optimizer adımı atılmadı, backpropagation
> çalıştırılmadı, hiçbir checkpoint yüklenmedi/yazılmadı, gerçek veri seti ve
> tokenizer değiştirilmedi. Tüm sentetik veriler geçici dizinlerde üretildi.

---

## 1. Model mimarisi ve parametre sayısı

`config.py` değerleri ve `model/model.py` üzerinden gerçek model örneği ile
yeniden hesaplandı (`EquinoxAI()`, rastgele başlatma, checkpoint yok):

| Parametre | Değer |
| --- | ---: |
| VOCAB_SIZE | 248,077 |
| D_MODEL | 512 |
| N_LAYERS | 6 |
| N_HEADS | 8 |
| FFN_DIM | 2,048 |
| MAX_SEQ_LEN | 1,000 |
| TIE_EMBEDDINGS | True |

**Ölçülen toplam parametre: 145,930,752** — beklenen değerle birebir aynı.

Bileşenler:

| Bileşen | Parametre |
| --- | ---: |
| Token embedding (lm_head ile paylaşımlı) | 127,015,424 |
| Transformer blokları (6 × 3,152,384) | 18,914,304 |
| Final LayerNorm | 1,024 |
| **Toplam** | **145,930,752** |

`lm_head.weight is embedding.weight` doğrulandı; bağlı (tied) ağırlık tek kez
sayılıyor.

---

## 2. Tokenizer doğrulaması

| Alan | Değer |
| --- | --- |
| Tokenizer dosyası SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| Vocabulary | 248,077 |
| PAD `<|endoftext|>` | 248,044 |
| BOS `<|im_start|>` | 248,045 |
| EOS `<|im_end|>` | 248,046 |
| Fingerprint şeması | `tokenizer-fingerprint-v1` |

Tokenizer'ın kendi `file_sha256()` çıktısı, dosyanın bağımsız SHA-256'sı ve
cache metadata'sındaki `tokenizer_fingerprint.tokenizer_sha256` üçü de aynı.
EOS, modelin eğitimde kullandığı `chat_eos_token_id` ile aynı (248,046).

---

## 3. Cache bağlantısı (en kritik kontrol)

### 3.1 İki cache dizini

| Dizin | Durum |
| --- | --- |
| `training/.token_cache` | Eski cache tabanı, 7 eski `cache_id` alt dizini — **dokunulmadı** |
| `training/k3_prep/data_development/.token_cache_target` | Eski flat çıktı, 4,906 eski `cache_id` alt dizini — **dokunulmadı** |
| `training/k3_prep/data_development/.token_cache_target_v2` | Yeni fingerprint'li flat çıktı: 2,240 × `.i32` + 2,240 × `.i8`, 7.9 MB — **dokunulmadı** |

### 3.2 Yeni cache kimliği ve içerik doğrulaması

Gerçek `training/dataset.json` manifesti için yeni kimlik algoritması
(tokenizer fingerprint + `token-cache-v2` + `p1-structural-v1`) yeniden
hesaplandı:

- **Cache ID:** `ce9e20d4a7547238` → `GENERATED_DATA_REPORT_V2.md` ile aynı.
- Manifestin yeni loader ile geçici dizinde yeniden üretimi **raporla birebir**
  aynı sonucu verdi:

| Metrik | Rapor | Yeniden üretim |
| --- | ---: | ---: |
| Belge | 934 | 934 |
| Token | 1,488,926 | 1,488,926 |
| Supervised | 1,478,622 | 1,478,622 |
| Train / validation | 834 / 100 | 834 / 100 |
| EOS (ana set) | — | 1,271 |
| Geçersiz belge | 0 | 0 |

`cache_metadata.json` yazıldı ve `cache_id`, `cache_version`,
`masking_schema_version`, `tokenizer_fingerprint`, `identity` alanları
doğrulandı.

### 3.3 Güvenlik kontrolleri

- **Eski cache yeni cache olarak kabul edilmiyor:** Yeni `ce9e20d4a7547238`
  kimliği, `.token_cache` içindeki 7 eski kimlikte ve `.token_cache_target`
  içindeki 4,906 eski kimlikte **yok**. Fingerprint'siz eski kimlik algoritması
  farklı ID üretiyor; test bunu ayrıca doğruluyor.
- **Metadata eksik/uyumsuzsa güvenli yeniden oluşturma:** Yalnızca o cache
  kökündeki `.i32/.i8/.tmp` dosyaları atılıyor; başka cache dizinlerine
  dokunulmuyor. Durum `missing` / `mismatch` olarak raporlanıyor.
- **Tokenizer değişirse yeni ID:** SHA-256 değişimi cache ID'yi değiştiriyor;
  aynı tokenizer + aynı ayarlar deterministik olarak aynı ID'yi veriyor.
- **Cache yüklenemediğinde:** Bozuk metadata JSON'u güvenli biçimde yeniden
  oluşturmaya düşüyor; yazma hatası sessizce yutulmuyor (açık hata).
- **V2 flat içerik bütünlüğü:** Her `.i32` için `.i8` var; boyut oranı 4:1;
  token ID'ler 0–248,046 aralığında; maske değerleri yalnızca {0, 1}.

### 3.4 Önemli yerleşim notu

`build_target_dataset.py` çıktısı **flat** (dosyalar doğrudan dizinde),
`CategoryDataset` ise `<cache_dir>/<cache_id>/` yerleşimini kullanıyor. Bu
nedenle:

- `--cache-dir .../.token_cache_target_v2` verildiğinde loader, flat dosyaları
  doğrudan okumaz; aynı dizin altında `ce9e20d4a7547238/` alt dizinini oluşturur
  ve manifesti bir kez yeniden tokenize eder (ölçülen: 934 belge,
  1,488,926 token, 1,478,622 supervised).
- Flat v2 dosyaları **silinmez ve değiştirilmez**; ayrı bir artefakt olarak
  kalır.
- Bu davranış cache biçimini değiştirmeden mevcut mimariyi korur; eski cache'in
  yanlışlıkla kullanılması hiçbir koşulda mümkün değildir.

---

## 4. CLI değişikliği

`training/train.py`'ye açık cache taban dizini eklendi:

```text
--cache-dir PATH   (varsayılan: <data dizini>/.token_cache)
```

Örnek tercih edilen kullanım:

```bash
python training/train.py --cache-dir training/k3_prep/data_development/.token_cache_target_v2
```

Varsayılan davranış değiştirilmedi. `evaluate.py` cache kullanmıyor (belge bazlı
değerlendirme), bu nedenle oraya argüman eklenmedi.

---

## 5. Sentetik dataset entegrasyon testi

Gerçek tokenizer, gerçek `CategoryDataset`, gerçek cache mekanizması; yalnızca
geçici dizin. 7 gerçek kategori adı (`config.TRAIN_CATEGORY_WEIGHTS` ile uyumlu),
63 belge:

| Kategori | Train belge | Validation belge | Train token | Validation token |
| --- | ---: | ---: | ---: | ---: |
| `qa_chat` | 8 | 1 | 762 | 106 |
| `english_other_languages` | 8 | 1 | 831 | 118 |
| `coding_programming` | 8 | 1 | 894 | 127 |
| `mathematics_logic` | 8 | 1 | 1,339 | 190 |
| `turkish_general_knowledge` | 8 | 1 | 759 | 106 |
| `science_technology` | 7 | 2 | 833 | 125 |
| `technical_explanations` | 8 | 1 | 893 | 127 |

Kapsanan senaryolar: Türkçe sohbet, İngilizce metin, Python kodu, matematik,
çok turlu sohbet, EOS ile biten assistant cevabı, `seq_len`'den uzun belgeler,
`seq_len`'den kısa belgeler, structural masking, train/validation ayrımı.
Sentetik cache ID: `85cc77a50b916975` (farklı manifest → farklı ID, beklenen).

---

## 6. Train batch sonuçları

`train.py → training_batch` (gerçek kod yolu, gerçek kategori ağırlıkları):

| Kontrol | Sonuç |
| --- | --- |
| Input shape | `(2, 64)` |
| Target shape | `(2, 64)` |
| Mask shape | `(2, 64)` |
| Input/target dtype | `torch.int64` |
| Mask dtype | `torch.bool` |
| Token ID aralığı | 6 – 248,046 (< 248,077) |
| Shift alignment | `y[:, :-1] == x[:, 1:]` ✅ |
| Padding | Yok; PAD hedef olarak görünmüyor |
| Supervised hedef | 93 / 128 |
| Device | CPU (batch üretimi); GPU testi ayrı |

---

## 7. Validation batch sonuçları

`dataset.validation_batches` (sabit pencereler, eğitim RNG'sinden bağımsız):

| Kontrol | Sonuç |
| --- | --- |
| Input / target / mask | `(2, 64)` / `(2, 64)` / `(2, 64)` |
| dtype | `int64` / `int64` / `bool` |
| Token aralığı | 0 – 248,046 |
| Shift alignment | ✅ |
| Supervised hedef | 65 / 128 |
| Train ↔ validation sızıntısı | Token dizisi kümeleri kesişmiyor ✅ |
| Determinizm | Aynı pencerelerde aynı loss (6 ondalık) ✅ |

---

## 8. Masking doğrulaması

Sentetik çok turlu sohbet belgesi (`Kullanıcı` / `EquinoxAI`, 2 assistant turu):

- Toplam token: 83, supervised: 39, EOS: 2 (her assistant turundan sonra bir tane).
- Assistant **gövdesi** tamamen supervised.
- `EquinoxAI:` rol etiketi ve kullanıcı turunun tamamı loss dışı.
- Token yalnızca kapladığı karakter aralığının **tamamı** korunan bölgedeyse
  supervised; sınırı aşan token güvenli tarafta maskeleniyor.
- **EOS hedefi asla maskelenmiyor.** `eos_boundary_fraction=1.0` ile üretilen
  pencerelerde `y[:, -1] == 248046` ve `mask[:, -1] == True` (2/2).
- **Tamamen maskeli batch:** `evaluate.batch_metrics` `(0.0, 0, 0)` döndürüyor
  (geçersiz NaN loss üretilmiyor); `train.py` mikro-batch'i `valid_mask.any()`
  kontrolüyle atlıyor.
- Train ve evaluation aynı maskeyi kullanıyor: `x = tokens[:-1]`,
  `y = tokens[1:]`, `mask = keep[1:]`.

---

## 9. CUDA ve BF16

| Alan | Değer |
| --- | --- |
| CUDA | Kullanılabilir |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Compute capability | (12, 0) |
| PyTorch | 2.15.0+cu134 |
| Python | 3.14.10 |
| BF16 desteği | True |

CUDA üzerinde `torch.autocast(dtype=torch.bfloat16)` ile forward + masked loss:

- Logits: `(2, 8, 248,077)`, dtype `torch.bfloat16`, tamamı finite.
- Loss: finite (ölçülen 12.45).
- Backpropagation/optimizer step çalıştırılmadı.

---

## 10. Forward pass ve loss (CPU)

- Gerçek `EquinoxAI` sınıfı, rastgele başlatılmış geçici örnek.
- Logits: `(2, 8, 248,077)`, tamamı finite.
- Maskeli loss: `12.546456`; `evaluate.batch_metrics` ortalaması `12.546456`
  (birebir aynı yol) — train/eval loss tutarlılığı doğrulandı.
- Rastgele başlatılmış model için beklenen aralık `ln(248,077) ≈ 12.42`;
  gözlenen değerler bununla uyumlu.
- NaN/Inf yok. Tamamen maskeli batch için geçersiz loss üretilmiyor.

---

## 11. Evaluation entegrasyonu

Gerçek `evaluate.py` fonksiyonları sentetik veri üzerinde:

| Metrik | Sonuç |
| --- | ---: |
| Validation loss | 12.516335 |
| Perplexity | 272,756.58 |
| Accuracy | %0.00 (rastgele model, beklenen) |
| Supervised token | 376 |
| Pencere | 4 |

Makro değerlendirme (7 kategori, her biri 2 pencere):

| Kategori | Loss | Perplexity | Accuracy | Token |
| --- | ---: | ---: | ---: | ---: |
| `qa_chat` | 12.5465 | 2.811e+05 | %0.00 | 65 |
| `english_other_languages` | 12.6380 | 3.080e+05 | %0.00 | 128 |
| `coding_programming` | 12.5330 | 2.774e+05 | %0.00 | 128 |
| `mathematics_logic` | 12.3480 | 2.305e+05 | %0.00 | 128 |
| `turkish_general_knowledge` | 12.5465 | 2.811e+05 | %0.00 | 65 |
| `science_technology` | 12.6380 | 3.080e+05 | %0.00 | 128 |
| `technical_explanations` | 12.5405 | 2.794e+05 | %0.00 | 128 |
| **Makro** | **12.541479** | **279,701.68** | — | 770 |

- Tüm değerler finite.
- İki ardışık çağrı aynı loss'u veriyor (sabit pencereler).
- Batch'ler arası birleştirme doğru: toplam loss / toplam supervised token.
- Tamamen maskeli pencere `tokens == 0` ile güvenli biçimde atlanıyor.
- `safe_perplexity`: negatif ve NaN girdilerde açık `ValueError`.
- Belge bazlı `add_document_metrics`: sohbet ve düz metin için finite loss,
  pozitif token sayısı.

---

## 12. Integration test sonuçları

Komut:

```bash
cd "Equinox AI/v1" && python -m pytest tests/integration -q
```

| Paket | Sonuç |
| --- | --- |
| Önceki testler | 202 passed, 1,614 subtests passed |
| Yeni release-gate testleri | 25 passed |
| **Toplam** | **227 passed, 1,614 subtests passed** (163 s) |

Yeni `tests/integration/test_release_gate.py` kapsamı:

- Yeni cache ile başarılı yükleme + metadata/fingerprint doğrulaması
- Eski/flat cache ile güvenli uyumsuzluk (silinmiyor, yeniden kullanılmıyor)
- Tokenizer fingerprint değişikliğinde yeni cache ID
- Sentetik train batch ve validation batch sözleşmesi
- EOS hedefinin maskelenmemesi, assistant gövdesinin supervised olması
- Tamamen maskeli batch güvenliği
- Parametre sayısı ve config doğrulaması
- CPU forward, CUDA + BF16 forward, maskeli loss
- Evaluation loss/perplexity/accuracy/makro entegrasyonu
- 18 checkpoint SHA-256 bütünlüğü
- `train.py --cache-dir` varlığı

Hiçbir test beklentisi "PASS göstermek" için değiştirilmedi; testler gerçek
davranışı doğruluyor.

---

## 13. Checkpoint hash karşılaştırması

İşlem öncesi ve sonrası 18 dosyanın SHA-256 değerleri karşılaştırıldı:

```text
training/checkpoints/*.pt          16 dosya
training/k3_prep/*probe*.pt         2 dosya
```

**Sonuç: 18/18 hash değişmedi.** Baseline
`tests/integration/checkpoint_hashes.json` içinde tutuluyor ve test tarafından
doğrulanıyor. Hiçbir checkpoint yüklenmedi, kaydedilmedi, dönüştürülmedi veya
silinmedi.

Gerçek veri bütünlüğü:

- `training/dataset.json` SHA-256: `ce020fdc568faf142620f784c1d666c020c77b07b54a239a73de1e8c44d28069` (değişmedi).
- `training/data/**` ve `.token_cache_target*` dizinleri değiştirilmedi.

---

## 14. Değiştirilen dosyalar

| Dosya | Değişiklik |
| --- | --- |
| `training/train.py` | `--cache-dir` argümanı ve `cache_dir` seçimi (2 satır) |
| `tests/integration/test_release_gate.py` | Yeni: 25 entegrasyon/release-gate testi |
| `tests/integration/checkpoint_hashes.json` | Yeni: 18 checkpoint SHA-256 baseline |
| `training/k3_prep/data_development/FINAL_INTEGRATION_RELEASE_GATE.md` | Bu rapor |

Değişmeyenler: `config.py`, `model/model.py`, `tokenizer/tokenizer.py`,
`training/dataset.py`, `training/chat_format.py`, `training/evaluate.py`,
`training/dataset.json`, `training/data/**`, tüm checkpoint'ler.

---

## 15. Kalan sorunlar ve notlar

1. **V2 flat cache yerleşimi:** Yukarıdaki 3.4 maddesi. Flat v2 çıktısı loader
   tarafından doğrudan tüketilmiyor; ilk gerçek çalıştırmada aynı taban altında
   `ce9e20d4a7547238/` oluşturulacak. Bu bir hata değil, mevcut cache
   mimarisinin korunmasının sonucu; eski cache'lerle karışma riski yok.
2. **Eski checkpoint'ler:** 151,669 kelimeli eski checkpoint'ler yeni 248,077
   kelimeli mimariyle uyumsuz; `_checkpoint_mismatches` bunları sessizce
   yüklemeyi reddediyor. Bu kapı kapsamı dışında ve beklenen durum.
3. **Gerçek eğitim:** Bu aşamada başlatılmadı. İlk gerçek adım için yeni model
   ağırlıkları rastgele başlatılmalı veya uyumlu bir başlangıç checkpoint'i
   açıkça sağlanmalı.
4. **`evaluate.py` cache kullanmıyor:** Belge bazlı değerlendirme yaptığı için
   `--cache-dir` gerekmiyor; doğrulandı.

---

## 16. Final karar

Tüm kritik kontroller geçti:

- ✅ Model 145,930,752 parametre, config ile birebir.
- ✅ Tokenizer 248,077 vocabulary, PAD/BOS/EOS doğru, SHA-256 doğrulandı.
- ✅ Yeni fingerprint'li cache gerçek manifestle aynı ID ve aynı token/supervised
  toplamlarını üretiyor.
- ✅ Eski cache'ler yeni cache olarak kabul edilmiyor ve dokunulmuyor.
- ✅ Sentetik train/validation batch sözleşmesi, masking ve EOS davranışı doğru.
- ✅ Forward, CUDA, BF16 ve maskeli loss finite.
- ✅ Evaluation loss/perplexity/accuracy/makro tutarlı.
- ✅ 227 test + 1,614 subtest geçti; 18 checkpoint hash'i değişmedi.

**PASS — READY FOR FIRST TRAINING RUN**
