# STEP 100 — Validation Veri Hatası Raporu

**Tarih:** 2026-12-08
**Kapsam:** V5 ilk gerçek eğitim oturumunun 100. adımda durması
**Durum:** Kök neden kanıtlandı, düzeltildi, gerçek V5 verisi üzerinde doğrulandı
**Eğitim:** Bu inceleme sırasında **hiçbir eğitim başlatılmadı**, `--continue` çalıştırılmadı, optimizer adımı atılmadı

---

## 0. Özet

| Soru | Cevap |
|---|---|
| Hata | `ValueError: Categories without validation documents: [8 kategori]` |
| Nerede | `evaluate.category_macro_metrics`, `train.py` doğrulama bloğu (`EVAL_EVERY = 100`) |
| Kök neden | Veri değil, **split algoritması**: V5 satırlarının tamamı kategori düzeyi tek bir `title` taşıdığı için grup anahtarı tüm belgelerde aynı çıkıyor ve grup bölmesi tek gruba düşüyor |
| Etkilenen | `training/dataset.py` `CategoryDataset._prepare` (grup bölme), üretim kodu |
| Veri kaybı | Yok — 253.002 belgenin tamamı yüklendi, yalnızca hepsi `train` tarafına atandı |
| Checkpoint | `equinoxai_v5.pt` **hiç oluşmadı** (100 adım hiçbir dosyaya yazılmadı) |
| Baseline | `equinoxai.pt` / `equinoxai_best.pt` değişmedi (SHA-256 aynı) |
| Düzeltme sonrası | 8/8 kategoride train + validation; 22.789 validation belgesi, 835.839 validation token |
| Karar | **DECISION A — VALIDATION FIX VERIFIED, SAFE TO RESUME** (ilk oturum 0. adımdan yeniden başlatılır) |

---

## 1. Checkpoint durumu

`training/checkpoints/` incelendi (salt okunur):

| Dosya | Durum |
|---|---|
| `equinoxai_v5.pt` | **Yok** |
| `equinoxai_v5_best.pt` | **Yok** |
| `*.tmp` kalıntısı | Yok |
| Dizindeki en yeni dosya | `equinoxai_v2_100step_test*.pt`, 2026-12-07 16:50 (bu çalışmadan önce) |

**Yorum:** Checkpoint yazımı yalnızca doğrulama bloğunun içinde, `macro_loss` iyileştiğinde
(`save_checkpoint(best_checkpoint_path, ...)`) ve oturum sonunda yapılıyor. İlk doğrulama
100. adımda çalıştı ve **checkpoint yazımından önce** `category_macro_metrics` içinde
exception attı. Sonuç: 100 optimizer adımı yalnızca RAM'de kaldı, diske hiçbir ağırlık,
optimizer state, scheduler state veya GradScaler state yazılmadı.

Bu nedenle:

* Global step bilgisi diske yazılmadı → okunacak bir step yok.
* Model ağırlıkları / optimizer / scheduler / GradScaler state diske yazılmadı.
* "Son güvenli checkpoint" **V5 için yoktur**; dolayısıyla 100. adımdan devam edilemez.

Baseline bütünlüğü (bu inceleme sırasında yeniden hesaplandı):

| Dosya | SHA-256 | Önceki kayıtla |
|---|---|---|
| `training/checkpoints/equinoxai.pt` | `0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14` | Aynı (`0802d282…`) |
| `training/checkpoints/equinoxai_best.pt` | `9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009` | Aynı (`9372f040…`) |

Hiçbir checkpoint dosyası bu görev sırasında silinmedi, taşınmadı veya yazılmadı.

---

## 2. Kök neden

### 2.1 Kanıt zinciri

1. **Hata anı:** `evaluate.category_macro_metrics` şu kontrolü yapıyor:

   ```python
   missing = [name for name, docs in dataset.validation.items() if not docs]
   if missing:
       raise ValueError(f"Categories without validation documents: {missing}")
   ```

2. **Dataset summary (100. adımda yazdırılan):** 8 kategorinin tamamında
   `validation_documents = 0`, `train_documents` ise manifestteki toplam belge sayısına eşit.

3. **Cache indeksi** (`training/.token_cache/d98bbc12c0ea0e99/cache_index.json`,
   253.002 kayıt) doğrudan okundu:

   ```
   coding_programming     train 34517
   english_translation    train 20930
   general_knowledge      train 43253
   instruction_following  train 28195
   mathematics_logic      train 28602
   qa_chat                train 37245
   science_technology     train 23249
   technical_explanations train 37011
   ```

   **Tek bir `validation` kaydı yok.** Yani belgeler yüklenmiş, tokenize edilmiş,
   `.i32/.i8` dosyaları yazılmış; ama split ataması hepsini `train` işaretlemiş.

4. **V5 kaynak satırları:** her satır şu alanları taşıyor:
   `id, title, category, source_type, license, provenance, text`.
   `title` alanı **kategori düzeyinde sabit**:

   | Kategori | Satır | Benzersiz `title` |
   |---|---|---|
   | `qa_chat` | 37.245 | **1** (`"V5 qa_chat"`) |
   | `general_knowledge` | 43.253 | **1** (`"V5 general_knowledge"`) |
   | `coding_programming` | 34.517 | **1** (`"V5 coding_programming"`) |

5. **Grup anahtarı üretimi** (`CategoryDataset._group_key`):

   ```python
   split_group → url → (path) → topic → title → file
   ```

   V5 satırlarında `split_group`, `url` ve `topic` yok; bu yüzden anahtar
   `title:<kategori>:<başlık>` oluyor. Başlık her satırda aynı olduğundan
   **kategorinin tamamı tek bir grup** oluyor.

6. **Bölme mantığı** (`CategoryDataset._prepare`):

   ```python
   if len(keys) >= 2:
       ... validation grubu seç ...
   ```

   Tek grup olduğunda `len(keys) == 1` → blok hiç çalışmıyor →
   `validation_groups` boş kalıyor → tüm belgeler `train` tarafına yazılıyor.
   Kod bu durumda sessizce devam ediyor; hata ancak 100. adımdaki değerlendirmede
   ortaya çıkıyor. Bu yüzden eğitim 100 adım boyunca "sağlıklı" göründü.

### 2.2 Neden üretim kodu hatası, veri hatası değil

Grup bölmesi, aynı kaynaktan türetilen belgelerin train/validation arasında
sızmasını engellemek için tasarlanmış. V1–V3 verisinde her kategori onlarca
dosya/URL/başlık içerdiği için bu tasarım doğru çalıştı. V5 ise kategori başına
**tek bir JSONL** ve **tek bir kategori başlığı** kullanıyor; grup bilgisi
ayırt edici değil. Algoritma "tek grup = bölme yapma" varsayımını sessizce
uyguladığı için validation hiç oluşmadı. V5 kaynak verisi bu açıdan doğru:
her satır bağımsız bir belge (`id` alanı benzersiz).

### 2.3 `too_short_documents: 253002` ne anlama geliyor?

`_prepare` içinde:

```python
if len(ids) <= self.seq_len:
    self.short_documents += 1
```

Yani sayaç, **`seq_len`'den (1000 token) kısa olan belgeleri** sayıyor; bu
belgeler **atılmıyor**, aynı split içinde ardışık belgelerle birleştirilerek
tam pencere üretiliyor (`_sample_window`). V5 belgeleri kısa (örnek metin
~99–257 karakter) olduğu için 253.002 belgenin tamamı bu koşulu sağlıyor.

Sonuç: `too_short_documents = 253002` **veri kaybı göstergesi değil**, "tek
pencereye sığan belge" sayısıdır ve validation sorunuyla ilgisi yoktur. Bu
görevde bu sayacın semantiği değiştirilmedi.

---

## 3. Cache incelemesi

| Öğe | Eski cache | Yeni cache |
|---|---|---|
| Dizin | `training/.token_cache/d98bbc12c0ea0e99` | `training/.token_cache/ceb339611df9a180` |
| `cache_version` | `token-cache-v3` | `token-cache-v4` |
| Tokenizer fingerprint | `2495c99f…`, vocab 248077, PAD/BOS/EOS 248044/248045/248046 | Aynı (değişmedi) |
| `source_files` parmak izi | 8 dosya, `582c097c…` | Aynı |
| `cache_metadata.json` mtime | 2026-12-08 19:27 | 2026-12-08 (bu doğrulama) |
| `cache_index.json` mtime | 2026-12-08 20:46 (başarısız oturumun yeniden kurulumu) | Bu doğrulama |
| Kayıt sayısı | 253.002 | 253.002 |
| validation kaydı | **0** | **22.789** |
| Durum | **Korundu, silinmedi** | Yeni, doğrulanmış |

Cevaplar:

* **Cache ID ve tokenizer fingerprint doğru muydu?** Evet. Kimlik doğru hesaplanmıştı;
  sorun kimlikte değil, kimliğin kapsamadığı **split algoritmasındaydı**.
* **Cache index validation kayıtlarını içeriyor muydu?** Hayır — index, split
  ataması üretildiği anda yazıldığı için hatalı atamayı "doğru" biçimde
  dondurmuştu. Bu yüzden sonraki açılışlar da validation'sız açılacaktı.
* **`cache_metadata` neden "missing"?** Yeni `cache_version` (`v4`) kimliği
  değiştirdiği için yeni `cache_id` altında metadata henüz yoktu; build onu
  yazdı. Eski `v3` metadata dosyası olduğu gibi duruyor.
* **Eski/yeni cache uyumsuzluğu?** Kasıtlı: split semantiği değiştiği için `v3`
  cache yeniden kullanılmamalıydı. Kimlik `cache_version` içerdiğinden `v3`
  dizini asla yanlışlıkla açılmaz.
* **Cache oluşturma validation kayıtlarını yanlışlıkla train mi işaretliyordu?**
  Evet; nedeni yukarıdaki tek-grup davranışı.

---

## 4. Manifest ↔ gerçek split karşılaştırması

`training/dataset_v5.json` bildirimi belge bazlı rastgele %10 bölmeyi varsayıyor;
çalışma zamanı ise **grup/belge bölmesini** (token hedefli) uyguluyor. Bu yüzden
sayılar birebir eşleşmez, oran eşleşir:

| Kategori | Manifest train/val | Gerçek train | Gerçek val | Gerçek val token |
|---|---|---|---|---|
| qa_chat | 33.520 / 3.725 | 33.893 | 3.352 | 167.434 |
| general_knowledge | 38.927 / 4.326 | 39.361 | 3.892 | 125.559 |
| mathematics_logic | 25.741 / 2.861 | 26.027 | 2.575 | 83.721 |
| coding_programming | 31.065 / 3.452 | 31.408 | 3.109 | 125.576 |
| science_technology | 20.924 / 2.325 | 21.156 | 2.093 | 83.723 |
| instruction_following | 25.375 / 2.820 | 25.657 | 2.538 | 83.724 |
| english_translation | 18.837 / 2.093 | 19.044 | 1.886 | 40.522 |
| technical_explanations | 33.309 / 3.702 | 33.667 | 3.344 | 125.580 |
| **Toplam** | **227.698 / 25.304** | **230.213** | **22.789** | **835.839** |

* Validation oranı: **%9,01** (belge), hedef %10 (token hedefli seçim nedeniyle %9).
* `categories_without_validation`: `[]`
* `invalid_documents`: `0`
* Toplam yüklenen belge: **253.002** (manifest `total_actual_documents` ile aynı)
* `validation_batches` her kategori için ve genel olarak `(2, 1000)` şeklinde
  pencere üretti → değerlendirme yolu artık çalışıyor.

---

## 5. Yapılan değişiklikler

Yalnızca doğrulanmış hata düzeltildi. **V5 kaynak JSONL'leri, manifest,
tokenizer, model mimarisi ve checkpoint'ler değiştirilmedi.**

### 5.1 `training/dataset.py`

1. `TOKEN_CACHE_VERSION`: `token-cache-v3` → **`token-cache-v4`**
   * Split algoritması değiştiği için eski (tamamı train) cache yeniden
     kullanılmamalı. Yeni sürüm yeni `cache_id` üretir; **eski cache dizini
     silinmez**, olduğu gibi korunur (yedek görevi görür).

2. `CategoryDataset._prepare` içine tek-grup (dejenere) bölme düzeltmesi:
   * Grup sayısı 1 ise ve açık `split` ipucu yoksa, belgeler kendi gruplarına
     ayrılır (`doc:<kategori>:<index>`) ve normal grup bölme akışı uygulanır.
   * Böylece ~%10 token validation'a ayrılır, train/validation arasında belge
     çakışması olmaz (her belge tek tarafta).
   * Açık `split` ipucu olan (V1–V3, K2/K3) veri için davranış **değişmez**:
     ipucu varsa düzeltme devreye girmez.
   * Tek belgeli kategoriler yine tamamen `train` kalır (davranış korunur).

### 5.2 `tests/integration/test_split_degenerate_groups.py` (yeni)

* `test_shared_category_title_still_produces_validation`
* `test_split_is_deterministic_across_cache_rebuild`
* `test_single_document_category_stays_in_train`

---

## 6. Test sonuçları

Tümü CPU'da, gerçek eğitim başlatılmadan çalıştırıldı (`py -3 -m pytest`).

| Grup | Sonuç |
|---|---|
| `test_split_degenerate_groups.py` (yeni regresyon) | **3 passed** |
| `test_cache_identity.py` + `test_dataset_quality.py` (cache + split + CategoryDataset) | **37 passed, 4 subtests** |
| `test_p1_masking.py` + `test_release_gate.py` + `test_1000_step_continuation.py` + `test_cache_identity.py` + `test_dataset_quality.py` (eğitim döngüsü, validation yükleme, maskeleme) | **98 passed, 29 subtests**, 1 başarısız |
| `test_evaluate_stage.py` + `test_target_dataset.py` + yeni regresyon (category_macro_metrics, hedef veri) | **17 passed** |
| `test_remaining.py` + `test_k3_chat_pipeline.py` + `test_k2_readiness.py` | 74 passed, **7 bilinen eski (legacy) hata** |

Bilinen / bu değişiklikle ilgisiz başarısızlar:

1. `test_release_gate.py::CheckpointIntegrity::test_checkpoint_set_has_no_extra_or_missing_files`
   — envanterde 15 fazla checkpoint dosyası (bu oturumdan önce de aynıydı, dosya silinmedi).
2. `test_k3_chat_pipeline.py` (2 test) ve `test_k2_readiness.py` (5 test) — V1
   `training/dataset.json` sayıları ve V1 kategori adları (`turkish_general_knowledge`,
   `english_other_languages`) üzerine yazılmış eski beklentiler; V5 config'i ile
   uyuşmuyorlar (ayrıca `299 != 139` farkı veri büyümesinden kaynaklanıyor,
   split mantığından değil — toplam belge sayısı bölmeden bağımsızdır).

Gerçek V5 verisi üzerinde doğrulama (tek seferlik script, sonra silindi):

```
cache_id: ceb339611df9a180
validasyon: 8/8 kategori dolu, categories_without_validation: []
TOTAL train_docs=230213 val_docs=22789 val_tokens=835839
overall validation batches: 2 [(2, 1000), (2, 1000)]
RESULT: PASS — 8/8 kategori train ve validation iceriyor
```

Build süresi: **4958 s** (~83 dk, 506.006 token/maske dosyası — OneDrive üzerinde
fsync maliyeti). Cache tek seferlik; sonraki açılışlar `cache_index.json`
sayesinde saniyeler içinde yüklenir (`cache_metadata_status: reused`,
`cache_index_status: loaded` — regresyon testiyle doğrulandı).

**Kapsam dışı bırakılan doğrulama:** tam modelle `category_macro_metrics`
çalıştırılmadı (GPU'da model yükleme + ileri geçiş gerekir ve eğitim
başlatmadan ayırt edilemez). Bunun yerine değerlendirmenin veri tarafı
(`validation_batches`, kategori bazlı ve genel) gerçek V5 verisiyle çalıştırıldı
ve `test_evaluate_stage.py` (17 test) geçti.

---

## 7. Eğitimden devam

* **100. adımdan devam etmek mümkün değil.** `equinoxai_v5.pt` hiç yazılmadı;
  devam edilecek state yok. `--continue` çalıştırılırsa `train.py`
  "Resume requested but checkpoint not found" ile reddeder (bu doğru davranış).
* **Güvenli başlangıç noktası: 0. adım**, `--checkpoint` hedefi
  `training/checkpoints/equinoxai_v5.pt` (henüz yok → üzerine yazma riski yok).
* Kaybedilen iş: 100 optimizer adımı (~birkaç dakika). Baseline dosyaları ve
  V1–V4 verileri etkilenmedi.
* İlk oturum komutu (bu raporda **çalıştırılmadı**):

  ```
  python training/train.py --steps 1000 --scheduler-total 10000
  ```

* Beklenen ilk doğrulama (100. adım) artık çalışmalı: her kategoride validation
  belgesi var, `validation_tokens` sıfır değil.

---

## DECISION A — VALIDATION FIX VERIFIED, SAFE TO RESUME

Gerekçe: kök neden kanıtlandı (tek-gruplu split), düzeltme yalnızca bu hatayı
kapsıyor, kaynak veri/tokenizer/model/checkpoint değişmedi, eski cache silinmeden
yeni cache üretildi ve gerçek V5 verisinde 8/8 kategoride train + validation
belgeleri ile sıfır olmayan validation token sayıları doğrulandı.

Not: "resume" burada **0. adımdan yeni oturum** anlamına gelir; 100. adımdan
devam edilemez çünkü o adımlar hiçbir checkpoint'e yazılmadı.
