# K3 — Entegrasyon Uyarılarını Giderme Raporu

**Tarih:** 2026-12-04
**Kapsam:** `K3_INTEGRATION_AUDIT.md` içindeki 3 WARNING'in incelenmesi ve doğrulanmış altyapı düzeltmeleri
**Durum:** Eğitim başlatılmadı. `dataset.json`, mevcut JSONL'ler, checkpoint'ler, tokenizer ve eski cache dizinleri değiştirilmedi. `config.py` ağırlıkları **onay olmadan uygulanmadı**.

---

## 1. Yönetici Özeti

| # | Önceki WARNING | Durum | Kanıt |
|---|---|---|---|
| W1 | Cache kimliği kaynak dosya içeriğini hash'lemiyor; aynı manifest/yol ile içerik değişince kimlik değişmiyor | **PASS — düzeltildi** | İçerik değişimi kimliği değiştiriyor; dosya sırası değiştirmiyor; 23 yeni test PASS |
| W2 | Yeni 160 belgenin tamamı `split: "train"`; yeni validation yok | **PASS — düzeltildi** | Deterministik **144 train / 16 validation**; split dosyaları gerçek `CategoryDataset` ile 144/16 yüklendi |
| W3 | 8 staging kategorisi mevcut kategori/ağırlık sisteminde yok; `qa_chat` hacmi büyüyor | **PASS (eşleme) / WARNING (ağırlık onayı)** | 8 kategori `qa_chat` altında; sıfır ağırlık riski yok. Yeni ağırlık önerisi hazır, config değiştirilmedi |

**Özet:** W1 ve W2 altyapı olarak çözüldü ve test edildi. W3'te yeni kategori açmak yerine mevcut `qa_chat` kategorisi korundu; `qa_chat` ağırlığının `0.056571 → 0.075106` olması öneriliyor. Bu değişiklik açık onay gerektirdiği için `config.py`'ye uygulanmadı.

---

## 2. W1 — Cache Kimliği

### 2.1 Önceki sorun

`cache_identity()` yükü kategori tanımı, `seq_len`, EOS, seed, validation oranı, maskeleme şeması, cache sürümü ve tokenizer parmak izini içeriyordu. Kategori tanımı yalnızca dosya **yollarını** taşıdığı için aynı yol ve manifest altında dosya içeriği değiştiğinde kimlik değişmiyordu. Önceki denetimde bu durum `in_place_content_change_changes_id = false` olarak ölçülmüştü.

### 2.2 Yapılan değişiklik — `training/dataset.py`

- `SOURCE_FILES_FINGERPRINT_VERSION = "source-files-v1"` eklendi.
- `source_files_fingerprint(categories, source_root)` eklendi:
  - `files` girdileri ve `documents[].path` referansları taranır.
  - Her dosya için manifest köküne göre normalize yol, bayt boyutu ve içerik SHA-256'sı alınır.
  - Kayıtlar `(path, size, sha256)` ile deterministik sıralanır; dosya sırası kimliği değiştirmez.
  - Aynı dosya birden çok kez listelenirse bir kez sayılır; bulunamayan dosya `missing` olarak işaretlenir.
  - Tüm kayıtların birleşik SHA-256'sı da (`combined_sha256`) saklanır.
- `cache_identity()` yüküne `source_files` alanı eklendi; `source_root` parametresi eklendi.
- `_canonical_categories()` eklendi: kimlik hesaplanırken `files` listeleri ve `documents` içindeki dosya referansları sıralanır. Satır içi (inline) belgelerin sırası korunur.
- `CategoryDataset` kimliği `source_root=self.manifest_dir` ile hesaplıyor; göreli yollar manifest dizinine göre çözülüyor.
- `TOKEN_CACHE_VERSION` `token-cache-v2` → **`token-cache-v3`** yükseltildi.
- Mevcut alanlar (`categories`, `seq_len`, `eos`, `seed`, `validation_fraction`, `masking`, `cache_version`, `tokenizer`) aynen korundu.

### 2.3 Test sonucu

| Test | Sonuç |
|---|---|
| Aynı veri iki kez işlendiğinde kimlik aynı | **PASS** (`c3255151b1b5d313` = `c3255151b1b5d313`) |
| Bir JSONL'de tek karakter değişince kimlik değişir | **PASS** (`c3255151b1b5d313` → `793b9cc9b78303ca`) |
| Dosya sırası değişince kimlik aynı | **PASS** |
| Tokenizer değişince kimlik değişir | **PASS** |
| Boyut + SHA-256 parmak izinde | **PASS** (her dosya için doğrulandı) |
| Gerçek `CategoryDataset` içerik değişiminde yeni cache kökü açar | **PASS**; eski kök ve dosyaları byte-byte aynı |
| Eski cache dizini yeniden kullanılmaz / değiştirilmez | **PASS** |

**Durum: PASS.** Eski cache formatları geriye dönük okunmaz; bu bilinçli bir güvenlik tercihidir. Eski kimlikler `token-cache-v3` ve `source_files` nedeniyle asla yeni kimlikle çakışmaz. Eski dizinler silinmez; yeni eğitim yeni kimlik altında cache'i yeniden üretir.

**Kalan risk:** İlk eğitimde tüm token cache yeniden oluşacak (tek seferlik maliyet). Kaynak dosya her yüklemede hash'lendiği için küçük bir I/O maliyeti var (mevcut veri ~6 MB). Yol yeniden adlandırılırsa içerik aynı olsa bile kimlik değişir; bu, istenen "yol + boyut + içerik" tanımının doğal sonucudur.

---

## 3. W2 — Deterministik 144/16 Split

### 3.1 Önceki sorun

Staging'in 160 satırının tamamı `split: "train"` taşıyordu. `CategoryDataset` dosya bazlı grupladığı için yeni veri yalnızca train'e giriyor, validation 100 belgede kalıyordu.

### 3.2 Yapılan değişiklik

Yeni üretici: `training/k3_prep/data_development/k3_split_manifest.py`

- Belge düzeyinde, seed **42**, kategori katmanlı split.
- Sıralama `sha256(f"{seed}:{category}:{id}")` ile; çalıştırmalar ve girdi sırası sonucu değiştirmez.
- Kategori kotaları en büyük kalan yöntemiyle; toplam validation 16.
- Tam ve yakın tekrarlar union-find ile gruplanır; grup bütün olarak tek split'e gider.
- Çok turlu belge tek metin/belge olduğu için bölünmez.
- `dataset.py`'ye `split_group` metadata desteği eklendi: her belge kendi grubudur; aynı başlıklı farklı belgeler yanlışlıkla birleşmez.
- Çıktılar yalnızca yeni staging alanına yazıldı:
  - `k3_generated/k3_split/K3_SPLIT_MANIFEST.json`
  - `k3_generated/k3_split/train.jsonl` (144 satır)
  - `k3_generated/k3_split/validation.jsonl` (16 satır)
- Kaynak `k3_generated/*.jsonl` dosyaları değişmedi (`source_integrity.unchanged = true`, SHA-256'lar raporda).

### 3.3 Split sonucu

| Kategori | Belge | Train | Validation | Token | Supervised |
|---|---:|---:|---:|---:|---:|
| bilgi_sorulari | 25 | 22 | 3 | 3.631 | 3.145 |
| cok_turlu_konusma | 20 | 18 | 2 | 4.221 | 3.190 |
| genel_turkce_sohbet | 30 | 27 | 3 | 2.314 | 1.624 |
| ingilizce_ceviri | 15 | 13 | 2 | 2.029 | 1.602 |
| javascript_programlama | 20 | 18 | 2 | 2.023 | 1.506 |
| mantik_akil_yurutme | 15 | 14 | 1 | 2.773 | 2.073 |
| matematik | 15 | 14 | 1 | 2.952 | 2.419 |
| python_programlama | 20 | 18 | 2 | 1.907 | 1.400 |
| **Toplam** | **160** | **144** | **16** | **21.850** | **16.959** |

Train token: **19.668**, validation token: **2.182**.

### 3.4 Testler

| Test | Sonuç |
|---|---|
| 144 train / 16 validation | **PASS** |
| Aynı seed, aynı sonuç | **PASS** |
| Girdi sırası ters çevrilince aynı sonuç | **PASS** |
| Belge iki split'te birden yok | **PASS** |
| Her kategoride train ve validation var | **PASS** |
| 20 çok turlu belge bölünmedi; tam metin tek split'te | **PASS** |
| Split dosyaları `CategoryDataset` ile 144/16 yüklendi | **PASS** |
| Her belgenin token sayısı manifestle aynı | **PASS** |
| Tekrar grubu yok; yapay yakın tekrar aynı grupta | **PASS** |
| Kaynak JSONL SHA-256'ları değişmedi | **PASS** |

**Durum: PASS.** Mevcut 100 validation belgesi değiştirilmedi; yeni validation ayrı staging dosyasındadır. `dataset.json`'a ekleme yapılmadı.

**Kalan risk:** Yeni split dosyalarının entegrasyonda `qa_chat` kategorisine eklenmesi gerekir. Kaynak `k3_generated/*.jsonl` dosyaları hâlâ `split: "train"` taşıdığı için **kaynak dosyalar doğrudan manifeste eklenirse split uygulanmaz**; `k3_split/train.jsonl` ve `k3_split/validation.jsonl` kullanılmalıdır.

---

## 4. W3 — Kategori Eşlemesi ve Ağırlıklar

### 4.1 Sekiz staging kategorisinin eşlemesi

Tümü `dataset_category: "qa_chat"` ile mevcut kategoriye bağlanır:

| Staging kategorisi | Belge | Token | Supervised | Dataset kategorisi |
|---|---:|---:|---:|---|
| bilgi_sorulari | 25 | 3.631 | 3.145 | qa_chat |
| cok_turlu_konusma | 20 | 4.221 | 3.190 | qa_chat |
| genel_turkce_sohbet | 30 | 2.314 | 1.624 | qa_chat |
| ingilizce_ceviri | 15 | 2.029 | 1.602 | qa_chat |
| javascript_programlama | 20 | 2.023 | 1.506 | qa_chat |
| mantik_akil_yurutme | 15 | 2.773 | 2.073 | qa_chat |
| matematik | 15 | 2.952 | 2.419 | qa_chat |
| python_programlama | 20 | 1.907 | 1.400 | qa_chat |

### 4.2 `dataset_category: qa_chat` etkisi

- Yeni belgeler `qa_chat` örnekleme havuzuna girer; `TRAIN_CATEGORY_WEIGHTS` anahtarı `qa_chat` olduğu için **sıfır ağırlık riski yoktur**.
- Alt kategori payları ayrı ağırlıklarla değil, `qa_chat` içindeki doğal belge/token dağılımıyla belirlenir. `_sample_doc` belgeyi `token_count - 1` ağırlığıyla seçtiğinden uzun belgeler daha sık gelir.
- Sekiz kategori ayrı üst düzey kategori yapılırsa `dataset.py` verilmeyen kategoriye **0.0** ağırlık verir; ayrıca her biri için validation grubu gerekir ve `qa_chat` sinyali gereksiz yere parçalanır. Bu nedenle ayrı kategori **önerilmez**.

### 4.3 Yeniden hesaplanan ağırlıklar (ÖNERİ — uygulanmadı)

Formül: `w_i = sqrt(train_tokens_i) / Σ sqrt(train_tokens_j)`

Ölçüm, gerçek `CategoryDataset` yüklemesiyle (geçici cache) yapıldı. Mevcut config ağırlıkları aynı formülle **birebir** uyuşuyor (maksimum sapma `0.0`); yani öneri aynı normalizasyon mantığının güncel token hacimlerine uygulanmış halidir.

| Kategori | Eski train token | Yeni train token | Eski ağırlık | Öneri | Fark |
|---|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 374.240 | 374.240 | 0,225354 | 0,220928 | −0,004426 |
| coding_programming | 85.565 | 85.565 | 0,107755 | 0,105638 | −0,002117 |
| mathematics_logic | 12.790 | 12.790 | 0,041661 | 0,040842 | −0,000819 |
| science_technology | 321.021 | 321.021 | 0,208717 | 0,204616 | −0,004101 |
| qa_chat | 23.583 | **43.251** | 0,056571 | **0,075106** | **+0,018535** |
| technical_explanations | 140.547 | 140.547 | 0,138103 | 0,135389 | −0,002714 |
| english_other_languages | 362.656 | 362.656 | 0,221839 | 0,217481 | −0,004358 |
| **Toplam** | | | **1,000000** | **1,000000** | 0 |

- `qa_chat` train token artışı: **%83,4** (23.583 → 43.251).
- Ağırlık artışı: **+0,018535** (göreli ~1,33×).
- Normalizasyon: tüm ağırlıklar pozitif, toplam tam `1.000000000000`; maksimum/minimum oranı 5,409.
- `dataset.py` negatif/sonsuz ağırlığı reddeder, verilmeyen kategoriyi 0 kabul eder, tümü sıfırsa hata verir; `random.choices` ham ağırlıkları kendi içinde normalize eder.

**Durum: PASS (eşleme) / WARNING (config onayı).** Talimat gereği `config.py` değiştirilmedi. Onay verilirse yalnızca `TRAIN_CATEGORY_WEIGHTS` değerleri yukarıdaki "Öneri" sütunuyla değiştirilmelidir; başka config alanı değişmemelidir.

---

## 5. Yeni ve Mevcut Testler

Yeni dosya: `tests/integration/test_k3_warning_resolution.py` — **23 test, 23 PASS**.

| Test grubu | Kapsam | Sonuç |
|---|---|---|
| `SourceFileCacheIdentity` | içerik hash'i, tek karakter, dosya sırası, tokenizer, alanlar | 7/7 PASS |
| `CacheDirectorySafety` | içerik değişiminde yeni cache, eski cache korunumu | 2/2 PASS |
| `DeterministicSplit` | 144/16, determinizm, sıra bağımsızlığı, tekillik, çok turlu, duplicate, kaynak bütünlüğü | 7/7 PASS |
| `CategoryMapping` | 8→qa_chat, sıfır ağırlık riski, config normalizasyonu | 3/3 PASS |
| `WeightCalculation` | sqrt formülü, normalizasyon, öneri tutarlılığı, split toplamları | 4/4 PASS |

Mevcut paket regresyonu:

| Test dosyası | Sonuç |
|---|---|
| `test_cache_identity.py` | 10/10 PASS |
| `test_p1_masking.py` | 20/20 PASS |
| `test_dataset_quality.py` | 27/27 PASS |
| `test_k3_chat_pipeline.py` | 47/47 PASS |
| `test_target_dataset.py` | 8/8 PASS |
| `test_release_gate.py` | 24/25 PASS — **1 FAIL (önceden var olan, ilgisiz)** |

**Toplam:** 160 test; 159 PASS, 1 FAIL.

### Release-gate FAIL ayrıntısı

`test_checkpoint_set_has_no_extra_or_missing_files`, `checkpoint_hashes.json` baseline'ında bulunmayan dört checkpoint'i görüyor:

- `training/checkpoints/equinoxai_k1_v2.pt`
- `training/checkpoints/equinoxai_k1_v2_best.pt`
- `training/checkpoints/equinoxai_k2_v2.pt`
- `training/checkpoints/equinoxai_k2_v2_best.pt`

Bu dosyalar **3 Aralık 2026** tarihli olup baseline 28–29 Kasım checkpoint'lerini içeriyor. Bu görevde checkpoint yazılmadı/okunmadı; `equinoxai_k2_v2_best.pt` SHA-256'sı önceki denetimle aynı: `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0`. Hata, baseline'ın güncellenmemesinden kaynaklanan **önceden var olan test fixture sorunudur**; cache/split değişikliklerinin regresyonu değildir. Baseline'ı bu görevde değiştirmedim (checkpoint kümesini onaylamak ayrı bir karardır).

---

## 6. Korunan Dosyalar ve Bütünlük

- `training/k3_prep/data_development/k3_generated/_integrity.json` içindeki **53 korumalı dosyadan yalnızca `training/dataset.py` değişti** (bu görevin izin verdiği tek altyapı dosyası). Diğer 52 dosya byte-byte aynı.
- `dataset.json`, `training/data/**/*.jsonl`, staging kaynak JSONL'leri, `tokenizer/*`, K1/K2 checkpoint'leri değişmedi.
- `training/.token_cache` altındaki **9.173 dosya** korundu; hiçbiri silinmedi/değiştirilmedi. Tüm yeni cache'ler sistem geçici dizinlerinde oluşturuldu ve silindi.
- `config.py` değişmedi.
- Eğitim, optimizer adımı, backward veya checkpoint kaydı çalıştırılmadı.

---

## 7. Açık Riskler / Sonraki Adımlar

1. **Ağırlık onayı:** `qa_chat 0.075106` ve diğer altı değer, onay verilene kadar config'e uygulanmayacak. Uygulanmazsa K3 eğitimi eski `qa_chat 0.056571` ağırlığıyla, yani artan qa hacmine göre daha az qa örneklemesiyle çalışır.
2. **Split entegrasyonu:** `dataset.json`'a doğrudan `k3_generated/*.jsonl` eklenmemeli; `k3_split/train.jsonl` ve `k3_split/validation.jsonl` eklenmelidir. Aksi halde tüm yeni belgeler train'e gider.
3. **Cache yeniden üretimi:** `token-cache-v3` nedeniyle ilk yüklemede tüm cache yeniden oluşur; eski `token-cache-v2` dizinleri kullanılmaz.
4. **Yakın tekrar eşiği:** Split, `0.90` SequenceMatcher eşiğini kullanır (veri üretimindeki eşikle aynı). Bu eşiğin altındaki anlamsal tekrarlar ayrı belge sayılır; mevcut 160 belgede tekrar grubu **0** ölçüldü.
5. **Kaynak yol bağımlılığı:** Cache kimliği dosya yolunu da içerdiği için dosya taşınması/yeniden adlandırılması, içerik aynı olsa bile yeni cache kimliği üretir.

---

## 8. Üretilen Dosyalar

| Dosya | Açıklama |
|---|---|
| `training/k3_prep/data_development/k3_split_manifest.py` | Deterministik split üreticisi + sqrt-token ağırlık fonksiyonları |
| `training/k3_prep/data_development/k3_weight_proposal.py` | Gerçek veriyle ağırlık ölçümü; config'e yazmaz |
| `training/k3_prep/data_development/k3_generated/k3_split/K3_SPLIT_MANIFEST.json` | 160 belgenin split ataması, kategori istatistikleri, kaynak SHA'ları |
| `training/k3_prep/data_development/k3_generated/k3_split/train.jsonl` | 144 train belgesi (`split_group` ve `split` alanlarıyla) |
| `training/k3_prep/data_development/k3_generated/k3_split/validation.jsonl` | 16 validation belgesi |
| `training/k3_prep/data_development/_k3_weight_proposal.json` | Eski/yeni ağırlıklar, token hacimleri, kategori eşlemesi |
| `tests/integration/test_k3_warning_resolution.py` | 23 yeni test |
| `training/dataset.py` | Kaynak dosya parmak izi, kanonik kategori yükü, `token-cache-v3`, `split_group` desteği |
| `training/k3_prep/data_development/k3_integration_audit.py` | `cache_identity` çağrılarına `source_root` eklendi (denetim doğruluğu) |

**Sonuç:** W1 ve W2 kapatıldı. W3'te sıfır ağırlık riski ortadan kaldırıldı ve gerekçeli ağırlık önerisi sunuldu; config değişikliği onay bekliyor.
