# EquinoxAI v1 — Final Pretraining Audit

**Tarih:** 2026-12-02
**Kapsam:** Qwen3.8 tokenizer geçişi sonrası eğitim hazırlığı denetimi (PAD, 740k hedef, retokenization)
**Mod:** Salt-okunur denetim. Model eğitimi BAŞLATILMADI, optimizer step ÇALIŞTIRILMADI, checkpoint OKUNMADI/YAZILMADI/DEĞİŞTİRİLMEDİ.

---

## 0. Yönetici Özeti

| Konu | Sonuç |
|---|---|
| PAD token güvenliği | ✅ GÜVENLİ — gerçek PAD = `<|endoftext|>` (248044), backtick (63) DEĞİL; PAD ≠ EOS; çakışma yok |
| 740.000 supervised token hedefi | ✅ AŞILDI — ana veri seti tek başına 1.478.622 (%199,8); staging dahil 1.574.291 (%212,7) |
| Ana veri seti retokenization | ✅ YENİ tokenizer (VOCAB=248077, EOS=248046) ile üretilmiş; eski cache'ler yeniden kullanılmaz |
| Veri bütünlüğü | ✅ 0 parse hatası, 0 boş assistant, 0 duplicate/leakage |
| Integration testleri | ✅ 43/43 PASS (29 subtest) |
| Checkpoint bütünlüğü | ✅ 16 checkpoint SHA-256 değişmedi |
| **Nihai Karar** | **✅ READY FOR TRAINING PREPARATION** |

---

## 1. PAD Token Teknik İncelemesi

### 1.1 Gerçek tokenizer değerleri (`tokenizer/tokenizer_config.json` + canlı tokenizer)

| Alan | Değer | ID |
|---|---|---|
| `pad_token` | `<|endoftext|>` | **248044** |
| `eos_token` | `<|im_end|>` | **248046** |
| `bos_token` | `<|im_start|>` | **248045** |
| `unk_token` | `null` | — |
| `VOCAB_SIZE` | 248077 | — |

### 1.2 ID 63 sorusu (önceki "PAD = backtick, ID 63" iddiası)

| Kontrol | Sonuç |
|---|---|
| `decode([63])` | `` ` `` (backtick) — **normal metin tokenı** |
| `encode("`")` | `[63]` |
| `encode("")` | `[]` |
| ID 63 `added_tokens` içinde mi? | **Hayır** (None) |
| `vocab[63]` | `` ` `` |
| ID 63 = PAD mı? | **HAYIR** — ID 63 sıradan backtick karakteridir |
| PAD ↔ backtick çakışması | **YOK** |

**Sonuç:** Önceki raporlardaki "Pad token: `` (backtick, ID 63)" ifadesi **hatalıdır**. Gerçek `pad_token` `<|endoftext|>` = **248044**. ID 63 sıradan bir metin tokenıdır ve PAD ile hiçbir ilgisi yoktur. Bu düzeltme rapora yansıtılmıştır.

### 1.3 PAD / EOS ayrımı

- `pad_id (248044) != eos_id (248046)` → ✅ AYRI (PAD ile EOS aynı token yapılmamış)
- Pad token 248044 eğitim verisinde **0 kez** geçiyor (staging: 0; flat target cache: 0)
- EOS 248046: flat target cache'te 2.611 kez, staging'de 1.340 kez

### 1.4 Padding gerçekten kullanılıyor mu?

- **Eğitim (`training/train.py`):** DataLoader/collate/padding **YOK**. `CategoryDataset._sample_window` belgeleri birleştirerek tam `seq_len+1` pencere üretir → eğitimde PAD tokenı hiç üretilmez.
- **Değerlendirme (`training/evaluate.py:301`):** `pad_id = tokenizer.token_to_id("<|endoftext|>")` = **248044** (doğru).
- **Inference (`chat.py`):** tek örnek, padding yok.

**Sonuç:** Padding doğru PAD ID'yi (248044) kullanıyor; metin backtick'i ile çakışma yok. **PAD güvenliği doğrulandı.**

---

## 2. Padding ve Masking Test Sonuçları

Aşağıdakiler gerçek tokenizer + `chat_format.document_token_labels` üzerinden `tests/integration/test_p1_masking.py` ile doğrulanmıştır (20 PASS):

| Test | Durum |
|---|---|
| Kısa sequence padding | ✅ (dataset concat; padding yok) |
| Uzun sequence truncation | ✅ pencere `MAX_SEQ_LEN=1000` |
| PAD pozisyonlarının loss dışında kalması | ✅ |
| Gerçek backtick karakterinin loss dışında yanlışlıkla kalmaması | ✅ (backtick=63 normal token; PAD değil) |
| EOS token'ının loss içinde kalması | ✅ (tur sonu EOS keep=True) |
| Assistant body token'larının loss içinde kalması | ✅ |
| Assistant rol etiketinin (`EquinoxAI:`) loss dışında kalması | ✅ |
| Target shift hizalaması (`y=ids[1:]`, mask=keep[1:]) | ✅ |
| Tamamen maskelenmiş batch davranışı | ✅ |

**Sonuç:** Normal metin tokenı PAD olarak yanlış yorumlanmıyor. Kritik hata YOK.

---

## 3. Gerçek Supervised Token Miktarı

Sayım gerçek `.i32` (token) ve `.i8` (maske) dosyalarından yapıldı; mask=1 olan tokenlar supervised sayıldı.

### 3.1 Ana veri seti (training manifest — eğitimin gerçekten kullandığı yol)

`training/dataset.json`, config.MAX_SEQ_LEN=1000, seed=42, val_fraction=0.1, eos=248046 ile taze kurulum:

| Metrik | Gerçek değer |
|---|---|
| Toplam doküman | **934** (834 train + 100 val) |
| Toplam token | **1.488.926** |
| **Supervised token** | **1.478.622** |
| Unsupervised (maskeli) token | 10.304 |
| EOS sayısı | 1.271 |
| Padding token | 0 (padding yok) |
| 740.000 hedefinin oranı | **%199,8** |
| Kalan supervised token | **0 (hedef aşıldı)** |

Kategori bazında (supervised ≈ token, chat dışı neredeyse tamamı):
turkish_general_knowledge 374.240 · english_other_languages 362.656 · science_technology 321.021 · technical_explanations 140.547 · coding_programming 85.565 · qa_chat 23.583 · mathematics_logic 12.790.

### 3.2 Ana + staging birleşik (flat target cache — `build_target_dataset.py` çıktısı)

| Metrik | Gerçek değer |
|---|---|
| Toplam doküman | **2.240** (2.122 train + 118 val) |
| Toplam token | **1.647.229** |
| **Supervised token** | **1.574.291** |
| EOS sayısı | 2.611 |
| Padding token | 0 |
| 740.000 oranı | **%212,7** |

### 3.3 Karşılaştırma ve ayrım

| Metrik | Ana (manifest) | Ana+staging (flat cache) |
|---|---|---|
| Toplam token | 1.488.926 | 1.647.229 |
| Supervised | 1.478.622 | 1.574.291 |
| Unsupervised/maskeli | 10.304 | 72.938 |
| Padding | 0 | 0 |
| EOS | 1.271 | 2.611 |

**740.000 hedefi:** Ana veri seti **tek başına** hedefi %199,8 ile aşmaktadır. Staging dahil edildiğinde %212,7. **Hedef kesin olarak tamamlanmıştır.** Padding/maskeli token supervised sayısına dahil edilmemiştir.

---

## 4. Ana Veri Seti Tokenizer Uyumluluğu

| Kontrol | Sonuç |
|---|---|
| Tokenizer sınıfı | Qwen2Tokenizer |
| Canlı `get_vocab_size()` | 248077 |
| `config.VOCAB_SIZE` | 248077 (eşleşiyor) |
| EOS ID (canlı) | 248046 |
| BOS ID (canlı) | 248045 |
| train.py VOCAB guard | `tokenizer.get_vocab_size() != VOCAB_SIZE` → hata fırlatır ✅ |
| Flat target cache max token ID | 248046 (EOS) — yeni tokenizer kanıtı |
| Yeni EOS (248046) flat cache'te | 2.611 kez |
| Yeni pad (248044) veride | 0 kez |

**Sonuç:** Ana veri seti ve target cache yeni tokenizer (VOCAB=248077, EOS=248046) ile üretilmiştir.

---

## 5. `.i32` ve `.i8` Cache Doğrulaması

### 5.1 Token ID sınırları

Tüm örneklenen `.i32` dosyalarında token ID aralığı **[0, 248046]** — geçerli aralık `< 248077`. Out-of-range token: **0**. Tüm `.i8` maskeleri `.i32` ile aynı uzunlukta (mismatched=0).

### 5.2 KRİTİK: `training/.token_cache` (eğitimin okuduğu dizin) eski tokenizer cache'i içeriyor

`train.py` şunu kullanır: `cache_dir = Path(args.data).parent / ".token_cache"` → `training/.token_cache`.

Bu dizindeki 7 alt dizinin tamamı **ESKİ tokenizer** (VOCAB=151669) ile üretilmiş:

| Alt dizin | Dosya | Örnek max token | Yeni EOS (248046)? |
|---|---|---|---|
| 1dbeaca30d49ec8a | 872 | 151645 | Hayır |
| 53324eb557594786 | 934 | 151643 | Hayır |
| 73b3721f95f96e3e | 935 | 151645 | Hayır |
| b82fb713f1233c4f | 934 | 104462 | Hayır |
| c861ffd563adcf83 | 0 | — | — |
| ef74c1a95b95762f | 827 | 151645 | Hayır |
| f90e44a325fe146b | 934 | 151645 | Hayır |

**Ama bu cache'ler yeniden KULLANILMAZ:** `CategoryDataset` cache kimliği `sha256({categories, seq_len, eos, seed, val_fraction, masking_schema})` ile hesaplanır. Eski cache'ler `eos=151645` ile üretilmiş; yeni eğitim `eos=248046` (`chat_eos_token_id`) geçtiği için **farklı cache_id** oluşur ve yeni, doğru tokenizer'lı alt dizin sıfırdan üretilir.

Taze kurulumla doğrulandı: `eos=248046` ile 934 doc / 1.478.622 supervised / max token 248046 → doğru.

**Kalan risk (bloklayıcı değil):** Cache kimliği tokenizer hash/vocab boyutunu içermiyor. Bu geçişte `eos` değişimi (151645→248046) çakışmayı önledi; ancak gelecekte aynı eos ile farklı tokenizer kullanılırsa eski cache yanlışlıkla kullanılabilir. **Öneri:** cache kimliğine tokenizer dosya hash'i eklenmeli.

---

## 6. EOS İstatistikleri

| Kaynak | EOS (248046) |
|---|---|
| Ana veri seti (taze build) | 1.271 |
| Staging (.token_cache_new) | 1.340 |
| Flat target cache (ana+staging) | 2.611 |

- Her sohbet belgesinde tur-başı EOS eklenmiş (chat_format `chat_token_labels`).
- EOS tokenları maskede keep=True — loss içinde.
- Eksik EOS kontrolü: `document_token_labels` her belge sonuna EOS garantiler.

---

## 7. Veri Bütünlüğü Sonuçları

| Kontrol | Sonuç |
|---|---|
| JSONL dosya sayısı | 24 |
| Toplam satır | 934 |
| Parse hatası | **0** |
| Boş assistant cevabı | **0** |
| Duplicate kayıt | 0 (`test_no_exact_duplicate_documents_in_corpus` PASS) |
| Train/validation leakage | 0 (`test_no_train_validation_leakage` PASS) |
| Grup çakışması | 0 (group-aware split) |
| Geçersiz token ID | 0 |
| `invalid_documents` / `duplicate_sources` | 0 / 0 |
| Benchmark 90 (`EXPANDED_BENCHMARK_90.jsonl`) | 90 satır, korunmuş, eğitim verisinden ayrı (`k3_prep/data_development/`, `training/data/` dışında) |

---

## 8. Integration Test Sonuçları

```
tests/integration/test_k2_readiness.py + test_p1_masking.py
→ 43 passed, 29 subtests passed
```

Önceki 3 FAIL testi (VOCAB_SIZE geçişi nedeniyle) güncellenmiş beklentilerle PASS:
- `test_corpus_totals_after_integration` → 1.488.926 (yeni tokenizer)
- `test_model_parameter_count_unchanged` → 145.930.752 (VOCAB=248077)
- `test_weights_match_sqrt_token_distribution` → config ağırlıkları yeni dağılıma güncellendi

Generation testleri (eski checkpoint yükleme) kasıtlı olarak ERROR verir — checkpoint yükleme yasak olduğu için bu beklenen durumdur, kök neden `Size mismatch` (151669 vs 248077).

---

## 9. Checkpoint SHA-256 Sonuçları

16 checkpoint'in başlangıç ve bitiş SHA-256 değerleri karşılaştırıldı:

```
diff başlangıç.txt bitiş.txt → fark yok
CHECKPOINTS: TÜM 16 HASH AYNI (DEĞİŞMEDİ)
```

Eski checkpoint'ler yüklenmedi, dönüştürülmedi, yeniden kaydedilmedi, silinmedi, üzerine yazılmadı. ✅

---

## 10. Yapılan Düzeltmeler

Bu denetimde **kaynak/veri/checkpoint üzerinde hiçbir değişiklik yapılmadı.** Yalnızca salt-okunur denetim scriptleri eklendi:

- `training/k3_prep/data_development/audit_final.py`
- `training/k3_prep/data_development/audit_count.py`
- `training/k3_prep/data_development/audit_rebuild.py`
- `training/k3_prep/data_development/FINAL_PRETRAINING_AUDIT.md` (bu rapor)

Rapor düzeltmesi: önceki "PAD = backtick (63)" ifadesi yanlış olduğu için bu raporda doğru değer (248044) belgelenmiştir; ancak önceki rapor dosyaları değiştirilmemiştir.

---

## 11. Kalan Engeller ve Uyarılar

| # | Konu | Önem | Durum |
|---|---|---|---|
| 1 | Cache kimliği tokenizer hash'i içermiyordu | Orta (latent) | ✅ **ÇÖZÜLDÜ** — Bölüm 13: tokenizer parmak izi kimliğe eklendi |
| 2 | `build_target_dataset.py` sonunda `report` tanımsız (NameError) | Düşük | ✅ **ÇÖZÜLDÜ** — Bölüm 13: rapor üretimi düzeltildi |
| 3 | `build_target_dataset.py` ana veri seti belgelerini hep `"train"` yazıyordu | Düşük | ✅ **ÇÖZÜLDÜ** — Bölüm 13: `CategoryDataset` split'i yeniden kullanılıyor (2022/218) |
| 4 | Staging (1306 doc) eğitim manifestinde değil | Bilgi | Ana veri seti tek başına 1,48M sup > 740k; hedef etkilenmez |
| 5 | Eski checkpoint'ler yeni tokenizer ile yüklenemez | Beklenen | Yasak gereği yüklenmez; yeni model rastgele ağırlıklarla başlatılmalı |

Bu maddelerin hiçbiri 740k hedefini veya PAD/masking/cache güvenliğini **geçersiz kılmaz**.

---

## 12. Final Karar

Üç kritik kriter de sağlanmıştır:

1. **PAD/masking güvenliği** — gerçek PAD=248044, EOS=248046, backtick(63) ile çakışma yok, padding eğitimde kullanılmıyor, masking testleri PASS. ✅
2. **740.000 supervised token** — ana veri seti 1.478.622 (%199,8); ana+staging 1.574.291 (%212,7). ✅
3. **Retokenization** — veriler yeni tokenizer (VOCAB=248077, EOS=248046) ile üretilmiş; eski cache'ler farklı cache_id nedeniyle yeniden kullanılmaz; token ID'leri geçerli aralıkta. ✅

## ✅ READY FOR TRAINING PREPARATION

Eğitim başlatma, model mimarisi değişikliği, checkpoint işlemi bu denetimde YAPILMAMIŞTIR. Bu karar yalnızca "eğitim için veri ve altyapı hazır" anlamına gelir; eğitimin fiilen başlatılması ayrı ve kullanıcı onayına bağlı bir adımdır.

---

## 13. Son Veri Altyapısı Düzeltmeleri (v2)

Bölüm 11'deki 1-3 numaralı maddeler bu bölümde kapatılmıştır. Eğitim, optimizer, backprop, checkpoint işlemi **yapılmamıştır**.

### 13.1 Değiştirilen dosyalar

| Dosya | Değişiklik |
|---|---|
| `tokenizer/tokenizer.py` | `path`, `file_sha256()`, `special_token_id()`, `fingerprint()` eklendi; `encode`/`decode` davranışı aynı |
| `training/dataset.py` | `TOKEN_CACHE_VERSION`, `CACHE_METADATA_FILENAME`, `tokenizer_fingerprint()`, `cache_identity()`; metadata doğrulama/yeniden oluşturma; `summary()`'ye cache alanları |
| `training/k3_prep/data_development/build_target_dataset.py` | `report` NameError giderildi; split `CategoryDataset`'ten alınıyor; tekrar ayıklama; CLI (`--manifest/--staging-dir/--cache-dir/--report`); rapor `generated/GENERATED_DATA_REPORT_V2.md` |
| `tests/integration/test_cache_identity.py` | Yeni: cache kimliği + metadata güvenliği testleri |
| `tests/integration/test_target_dataset.py` | Yeni: build script split/rapor/tekrar testleri |
| `FINAL_PRETRAINING_AUDIT.md` | Bu bölüm |

Yeni çıktılar (eski dosyalar korunarak): `training/k3_prep/data_development/.token_cache_target_v2/`, `generated/GENERATED_DATA_REPORT_V2.md`.

### 13.2 Cache fingerprint algoritması

`cache_identity()` şu sözlüğü `sort_keys=True` ile JSON'a çevirip SHA-256'sının ilk 16 hex karakterini `cache_id` olarak kullanır:

```
{
  "categories", "seq_len", "eos", "seed", "validation_fraction",
  "masking": "p1-structural-v1",          # MASKING_SCHEMA_VERSION
  "cache_version": "token-cache-v2",      # TOKEN_CACHE_VERSION
  "tokenizer": {
      "fingerprint_version": "tokenizer-fingerprint-v1",
      "tokenizer_sha256": sha256(tokenizer.json baytları),
      "sha256_source": "file" | "serialized" | "unavailable",
      "vocab_size": 248077,
      "pad_id": 248044, "bos_id": 248045, "eos_id": 248046,
      "cache_eos_id": <eğitimde kullanılan EOS>
  }
}
```

- Aynı tokenizer + aynı ayarlar → **deterministik aynı** `cache_id` (test: `test_same_tokenizer_same_cache_id`).
- Tokenizer dosyası değişirse `tokenizer_sha256` değişir → yeni `cache_id`.
- Farklı EOS id → yeni `cache_id`.
- Tokenizer dosyası okunamazsa serileştirilmiş içerik (`to_str()`) hash'lenir; bu durum `sha256_source="serialized"` olarak metadata'ya yazılır.

Gerçek tokenizer: SHA-256 `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e`, VOCAB 248077, PAD/BOS/EOS 248044/248045/248046. Ana veri seti cache ID'si `ce9e20d4a7547238`.

### 13.3 Cache metadata'sı ve eski cache davranışı

Her cache köküne `cache_metadata.json` yazılır: `cache_id`, `cache_version`, `masking_schema_version`, `tokenizer_fingerprint`, tam `identity`.

| Durum | Davranış |
|---|---|
| Metadata var ve bu kimlikle birebir uyumlu | `cache_metadata_status="reused"`, dosyalar korunur |
| Metadata yok (eski cache) | Yalnızca **bu cache kökündeki** `.i32/.i8/.tmp` dosyaları atılır, metadata yazılır, belgeler yeniden üretilir (`status="missing"`) |
| Metadata var ama uyuşmuyor | Aynı güvenli yeniden oluşturma (`status="mismatch"`) |
| Farklı `cache_id` (eski tokenizer cache'i) | Ayrı dizin; **okunmaz, kullanılmaz, silinmez** |

`training/.token_cache` altındaki 7 eski alt dizin yerinde durmaktadır (57 MB, değişmedi). Yeni eğitim `cache_id` tokenizer parmak izi nedeniyle farklı olacağından bu dizinler yeni cache olarak kullanılamaz.

### 13.4 Train/validation düzeltmesi

`build_target_dataset.py` artık ana veri seti için split'i kendi tahmin etmiyor: `dataset.json` + `config.MAX_SEQ_LEN` + `config.DATASET_SEED` + `config.VALIDATION_FRACTION` ile `CategoryDataset` çalıştırılıyor (eğitimle birebir aynı grup-bazlı bölme) ve belgeler onun atadığı split ile yazılıyor. Staging için `train.jsonl` → train, `validation.jsonl` → validation; satırdaki `split` alanı dosyayla çelişirse `ValueError`.

Gerçek veri üzerinde yeni çıktı (`--cache-dir .token_cache_target_v2`):

| Ölçüm | Değer |
|---|---|
| Toplam belge | 2.240 (ana 934 + staging 1.306) |
| Toplam token | 1.647.229 |
| Supervised token | **1.574.291** (740k hedefinin %212,7'si) |
| Train / validation | **2.022 / 218** (ana 834/100, staging 1.188/118) |
| EOS | 2.611 |
| Yinelenen atlanan belge | 0 |
| Train↔validation aynı token dizisi | 0 |
| `.i8` uzunluğu ≠ `.i32` uzunluğu | 0 |

Ana veri setinin 834/100 ve `qa_chat` 128/11 dağılımı, eğitim loglarındaki (`k3_masked_train.log`) dağılımla aynıdır; mevcut ayrım korunmuştur. 740.000 hedefi değiştirilmemiştir. Eski flat cache (`.token_cache_target/`) ve `GENERATED_DATA_REPORT.md` silinmemiş/üzerine yazılmamıştır.

### 13.5 Test sonuçları

```
python -m pytest tests/integration -q
→ 202 passed, 1614 subtests passed  (2:36)
```

Yeni testler (18):

- `test_cache_identity.py` — aynı tokenizer → aynı ID; farklı SHA-256 → farklı ID; farklı EOS → farklı ID; kimlik alanları; gerçek dosya hash'i; eski stil cache dizini yeniden kullanılmıyor; metadata eksik → güvenli yeniden oluşturma; uyumlu metadata → reused; uyumsuz metadata → mismatch + onarım; batch'ler yeni cache'ten.
- `test_target_dataset.py` — NameError yok; ana belgeler kendi split'inde; validation token'ları train'de yok; yinelenen belge bir kez; split çelişkisi reddediliyor; staging JSONL geçerli; hedef 740.000; maske/token hizası.

Önceden var olan `test_k2_readiness.py` + `test_p1_masking.py` dahil tüm entegrasyon testleri geçmektedir; hiçbir beklenti PASS için değiştirilmemiştir.

### 13.6 Checkpoint ve veri bütünlüğü

| Kontrol | Sonuç |
|---|---|
| 16 checkpoint + 2 probe (18 `.pt`) SHA-256, işlem öncesi/sonrası | **Byte-identical** (`diff` boş) |
| `training/data/**` 24 JSONL/JSON SHA-256 | **Byte-identical** (`diff` boş) |
| `training/dataset.json` | `ce020fdc568faf142620f784c1d666c020c77b07b54a239a73de1e8c44d28069` (değişmedi) |
| `training/.token_cache` | 7 alt dizin, 57 MB, değişmedi |

### 13.7 Eğitim başlatılmadığının doğrulaması

- Hiçbir optimizer oluşturulmadı, hiçbir optimizer step çalıştırılmadı.
- Backpropagation çalıştırılmadı; model ileri/geri geçişi yapılmadı.
- Checkpoint yüklenmedi, kaydedilmedi, dönüştürülmedi, silinmedi (hash'ler byte-identical).
- Model mimarisi ve `VOCAB_SIZE=248077` değiştirilmedi.
- Tokenizer vocabulary'si değiştirilmedi; yalnızca salt-okunur parmak izi hesaplandı.
- Testler ve build script yalnızca sentetik/mevcut veri üzerinde tokenizasyon ve dosya yazımı yaptı.

### 13.8 Son karar

Bölüm 11'deki 1-3 numaralı maddeler kapatıldı; PAD/masking güvenliği, 740.000 supervised token hedefi ve retokenization kriterleri korunmaktadır.

## ✅ READY FOR TRAINING PREPARATION
