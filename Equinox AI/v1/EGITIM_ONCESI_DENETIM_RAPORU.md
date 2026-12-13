# EquinoxAI V2 — Büyük Ölçekli Eğitim Öncesi Veri ve Validation Denetimi

Tarih: 2026-12-07
Kapsam: `training/` altındaki bütün gerçek JSONL dosyaları, `CategoryDataset` yükleme yolu,
`equinoxai_v2_best.pt` / `rescue_v2_step200.pt` / `equinoxai_v2_step300.pt` validation karşılaştırması.

**Hiçbir veri, manifest veya checkpoint değiştirilmedi.** Denetim `training/pre_training_audit.py`
(SALT-OKUNUR) ile yapıldı; token cache yalnızca okundu (`.rescue_cache`, `reused`).

Ortam: RTX 5060 Ti, BF16, tokenizer `tokenizer.json` SHA-256 `2495c99f…98f8e`,
EOS 248046, PAD 248044, BOS 248045, vocab 248,077, `MAX_SEQ_LEN` 1000.

---

## 0. Tek cümlelik sonuç

Eğitim 1,51 M tokenlik **v1 korpusuyla** yapıldı; modele asıl üretilen **19,22 M tokenlik v2 korpusu
hiç yüklenmedi** (manifest yolları bozuk, kategori adları config ile uyuşmuyor). 9,1849 ile 11,2943
arasındaki fark bir hata değil, **iki farklı validation korpusudur**. 145,9 M parametreli model için
mevcut veri Chinchilla ölçeğinin ~150 katı altındadır; bu veriyle anlamlı Türkçe üretimi beklenemez.

---

## 1. Veri miktarı (gerçek dosyalardan, gerçek tokenizer ile)

### 1.1 v1 korpusu — `training/dataset.json` (eğitimde gerçekten kullanılan)

26 dosya, 7 kategori. `tokens_training` = ham token + her assistant turu için bir EOS (belge başına
son EOS dahil). Formül, `document_token_labels` ile her dosyanın ilk ve son 30 belgesinde
(≈1.500 örnek) **0 uyuşmazlık** verdi.

| Kategori | Dosya | Belge | Ham karakter | Ham token | Eğitim token | Chat belgesi | Boş | Tekrar | TR/EN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| turkish_general_knowledge | 1 | 202 | 1.307.889 | 419.965 | 420.167 | 0 | 0 | 0 | 202/0 |
| coding_programming | 4 | 39 | 390.015 | 97.351 | 97.390 | 0 | 0 | 0 | 0/39 |
| mathematics_logic | 5 | 20 | 34.474 | 14.431 | 14.451 | 0 | 0 | 0 | 20/0 |
| science_technology | 1 | 184 | 1.239.195 | 364.725 | 364.909 | 0 | 0 | 0 | 184/0 |
| qa_chat | 13 | 299 | 142.618 | 47.188 | 47.844 | 299 | 0 | 0 | 298/1 |
| technical_explanations | 1 | 92 | 574.915 | 164.109 | 164.201 | 0 | 0 | 0 | 92/0 |
| english_other_languages | 1 | 258 | 1.805.126 | 401.556 | 401.814 | 0 | 0 | 0 | 0/258 |
| **Toplam** | **26** | **1.094** | **5.494.232** | **1.509.325** | **1.510.776** | **299** | **0** | **0** | **796/298** |

- Gerçek yükleme sonucu: **train 978 belge / 1.340.070 token**, **validation 116 belge / 170.706 token**.
- Denetimli (maskede `keep=1`) token: train **1.326.227**, validation **169.354**.
  `qa_chat` train tokenının yalnızca **29.408**'i ( %68 ) denetimli; kullanıcı turları maskeli.
- Kurtarma testinde kullanılan "1,29 M token" buradan geliyor: **1.340.070 train tokenı**
  (ölçülen değer; önceki 1,29 M ifadesi ~%3,7 düşük).

### 1.2 v2 korpusu — `training/data_v2/*.jsonl` (üretilmiş, **hiç kullanılmadı**)

| Kategori | Belge | Ham karakter | Ham token | Eğitim token | Val belgesi | Assistant turu | Tekrar eden cevap |
|---|---:|---:|---:|---:|---:|---:|---:|
| chat | 20.909 | 9.283.376 | 3.150.120 | 3.212.847 | 1.673 | 62.727 | 59.745 |
| general_knowledge | 15.851 | 6.171.559 | 2.100.060 | 2.146.525 | 1.268 | 46.465 | 30.614 |
| math_logic | 30.396 | 4.102.604 | 2.100.027 | 2.130.423 | 2.432 | 30.396 | 0 |
| programming | 15.734 | 8.298.341 | 3.150.056 | 3.196.916 | 1.259 | 46.860 | 31.053 |
| science_technology | 19.223 | 6.265.779 | 2.100.028 | 2.136.147 | 1.538 | 36.119 | 16.716 |
| instruction_following | 13.353 | 9.601.025 | 3.150.031 | 3.177.282 | 1.068 | 27.251 | 1.591 |
| english_translation | 11.049 | 2.939.955 | 1.050.045 | 1.082.946 | 884 | 32.901 | 21.841 |
| technical_explanations | 11.145 | 6.674.900 | 2.100.035 | 2.132.510 | 892 | 32.475 | 20.754 |
| **Toplam** | **137.660** | **53.337.539** | **18.900.402** | **19.215.596** | **11.014** | **315.194** | **182.314** |

- Val token (satırdaki `split=validation` alanına göre, yeniden ölçüldü): **1.537.238**, denetimli **896.056**.
  Train ≈ **17.678.358**.
- Manifestte yazan belge sayıları gerçek dosyalarla **birebir uyuşuyor** (137.660).
- Manifestte yazan token 18.900.402 = ham token (doğru); eğitimde tur başına EOS eklendiği için
  gerçek hedef **19.215.596**.

### 1.3 Diğer havuzlar (kullanılmayan)

| Havuz | Dosya | Belge | Token | Not |
|---|---:|---:|---:|---|
| `training/k3_prep/data_development` | 23.360 | 4.875 | 484.820 | 23.252 dosya `.i32/.i8` cache; 1.664 tam tekrar |
| `training/data_v2_tmp/math_logic.jsonl` | 1 | 2.925 | 210.011 | v2 math'ın ara ürünü |
| `training/k2_prep` | 5 | 84 | 126.234 | 4 dosya `data/` kopyası + 45 K2 diyaloğu |
| `training/data_core` | 8 | 247 | 13.511 | v1'in alt kümesi (core_train/validation) |
| `training/k3_prep/backup_before_p0_2` | 8 | 32 | 19.519 | eski qa_chat yedeği |
| `training/data_v3` | 0 | 0 | 0 | **boş** (planlanmış, üretilmemiş) |

### 1.4 Neden eğitim dışı kaldı (kanıtlı)

1. `dataset_v2.json` içindeki yollar `training/data_v2/chat.jsonl`. Manifest dizini `training/`
   olduğu için çözüm `training/training/data_v2/...` oluyor → **8/8 dosya yok**.
   `CategoryDataset` denemesi: `invalid_documents = 8`, train/validation belge = **0**, `usable=False`.
   (`data_v2_build/build.py` doğru yolu `data_v2/{fname}` olarak yazıyordu; sonradan "düzeltme"
   bozmuş.)
2. Yollar düzelse bile `config.TRAIN_CATEGORY_WEIGHTS` anahtarları v2 adlarıyla uyuşmuyor
   (`turkish_general_knowledge`, `english_other_languages` v2'de yok; `instruction_following` ağırlıkta yok).
   `dataset._sample_core` bilinmeyen anahtarda hata veriyor — canlı doğrulama:
   `ValueError: Unknown category weight keys: ['instruction_following']`.
   Aynı hata `turkish_general_knowledge` / `english_other_languages` için de oluşur.
3. `train.py` varsayılan `--data` = `training/dataset.json`. v1 manifesti 26 dosyayı eksiksiz kapsıyor.

---

## 2. Veri yükleme sistemi denetimi

| Soru | Ölçüm | Sonuç |
|---|---|---|
| Bütün kategoriler yükleniyor mu? | 7/7 kategori, `categories_without_validation = []` | Evet (v1). v2: 0/8 |
| Dosya yolları doğru mu? | 26/26 v1 dosyası bulundu; 8/8 v2 dosyası bulunamadı | v1 doğru, v2 bozuk |
| Manifest bütün dosyaları içeriyor mu? | v1 manifesti `data/` altındaki 26 dosyanın tamamını listeliyor; `data_v2/` altındaki 8 dosya hiçbir çalışan manifestte yok | Hayır (v2 dışarıda) |
| Split filtrelemesi veriyi eliyor mu? | 1.510.776 → train 1.340.070 + val 170.706 ( **%88,7 / %11,3** ) | Hayır; oran tasarım gereği |
| Cache eski/eksik mi? | `.rescue_cache/1ea5ad6e8cb6ce7b` `cache_metadata_status = reused`; kimlik = tokenizer SHA-256 + dosya SHA-256'ları + EOS + seq + seed + val oranı + maske şeması | Güncel, kaynak değişirse otomatik geçersiz |
| `MAX_SEQ_LEN` yüzünden veri kaybı var mı? | 371/1.094 belge ≤1000 token; kısa belgeler aynı split içinde birleştiriliyor, uzun belgeler rastgele kırpılıyor | Kayıp yok; yalnızca maskeleme sınırı ve son yarım pencere |
| Batch'ler aynı örnekleri tekrar ediyor mu? | 200 adım × 8 mikro-batch × 2 = **3.200 pencere = 3,2 M token = 1,34 M'luk train splitin 2,39 epochu**. Farklı pencere: **1.597/3.200 (%49,9)**. EOS-sonu pencere: **2.399/3.200**. | **Evet, ciddi tekrar** |

Ek: 978 train belgesinin **642**'si 1.000 token'dan uzun. `end_at_boundary` bu belgelerde başlangıcı
`uzunluk-1000` yaptığı için pencere **her seferinde birebir aynı**. 2.399 EOS-sonu pencerenin en fazla
978'i farklı olabilir → **EOS-sonu pencerelerin ≥%59'u tam tekrar**. Modelin gördüğü bağlamın %75'i
belge kuyruğudur; bu, kopyalamayı ve belge sonu kalıplarını öğretir.

---

## 3. Validation loss tutarsızlığı (9,1849 vs 11,2943)

### 3.1 Kaynak

- `equinoxai_v2_best.pt`: `step=100`, `best_val_loss=9.184895…`, yalnızca `model_state_dict` var
  (optimizer/scheduler/config yok).
- `training/core_fix/reports/DATASET_V2_TRAINING_REPORT.md`: v2 eğitimi **data_v2** üzerinde,
  8 kategori, 126.646 train / 11.014 val belge, `EVAL_EVERY=100`.
- Kurtarma testi `rescue_v2.py` ise `--data training/dataset.json` (7 kategori, 1,34 M train token) yükledi.
- v2'nin token cache'i silinmiş (yalnızca `.rescue_cache` kaldı) → 9,1849'un **tam aynı 200 penceresi**
  yeniden üretilemez; korpus düzeyinde yeniden değerlendirme yapıldı.

### 3.2 Aynı koşullarda yeniden değerlendirme (maskeli CE, `y` ile hizalı maske, BF16, seq 1000)

**v1 validation (dataset.json, 116 belge / 170.706 token):**

| Checkpoint | 20 pencere | 24 pencere | 100 pencere | 24 pencere, maskesiz |
|---|---:|---:|---:|---:|
| `equinoxai_v2_best.pt` | 11,2794 | **11,2939** | 11,2721 | 11,1296 |
| `rescue_v2_step200.pt` | 7,5873 | **7,6108** | 7,6274 | 7,5360 |
| `equinoxai_v2_step300.pt` | 9,9619 | 9,9894 | 10,0179 | 9,8275 |

→ Kurtarma logundaki **11,2943** birebir doğrulandı (fark 0,0004).

**data_v2 validation (11.014 belge / 1.537.238 token; 60 eşit aralıklı 1.000-token pencere):**

| EOS ayarı | `v2_best` maskeli | `v2_best` maskesiz | `rescue200` maskeli | `v2_step300` maskeli |
|---|---:|---:|---:|---:|
| 248046 | **9,6903** | 8,5845 | 6,4157 | 7,2437 |
| 248044 | 9,6877 | 8,5085 | 6,6863 | 7,0698 |
| 151645 | 9,7199 | 8,6122 | 6,7461 | 7,2470 |

### 3.3 Neden

| Etken | Ölçülen etki | Açıklama mı? |
|---|---|---|
| **Validation korpusu** | v1 11,29 ↔ v2 9,69 (aynı checkpoint) — **1,60 fark** | **Evet, ana neden** |
| EOS ID (248044 / 248046 / 151645) | ≤ 0,05 | Hayır |
| Loss normalizasyonu (token-ağırlıklı vs batch ortalaması) | ≤ 0,04 | Hayır |
| Maskeleme (maskeli vs maskesiz) | 1,11 | Kısmi; 9,18 maskeli ölçüme denk gelir |
| Pencere sayısı (20/24/100) | ≤ 0,04 (v1), ~0,5 (v2 60 vs 200 pencere) | Kısmi |
| Sequence uzunluğu / tokenizer | Aynı (1000 / aynı dosya hash'i) | Hayır |

**Sonuç:** 9,1849, `equinoxai_v2_best.pt`'nin **kendi (data_v2) validation'ında** ölçülmüştür;
11,2943 ise aynı ağırlıkların **v1 validation'ında** ölçümüdür. İki sayı aynı ölçeğe ait değildir;
"model 1,9 puan kötüleşti" yorumu yanlıştır. Aynı korpusta (v2) eski checkpoint 9,69, kurtarma
checkpoint'i 6,42'dir — yani 200 adımlık kurtarma, v2 validation'ında da gerçekten iyileşmiştir.

### 3.4 Kategori bazında v1 validation (24 pencere × 1.000 token = 24.000 token/kategori)

| Kategori | `v2_best` loss | `v2_best` top-1 | `rescue200` loss | `rescue200` top-1 |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 11,3493 | %3,35 | 7,5597 | %5,88 |
| coding_programming | 11,5824 | %3,99 | 8,0945 | %6,10 |
| mathematics_logic | 10,2057 | %11,73 | 5,8610 | %16,80 |
| science_technology | 11,3913 | %3,14 | 7,6946 | %5,74 |
| qa_chat | 11,0662 | %6,61 | 7,2184 | %9,95 |
| technical_explanations | 11,3344 | %3,61 | 7,8866 | %5,51 |
| english_other_languages | 11,7492 | %3,37 | 8,5442 | %7,47 |
| **Makro** | **11,2398** | — | **7,5513** | — |

Top-1 %3–%17: model hâlâ rastgeleliğe çok yakın (248.077 sınıfta şans %0,0004; ama kullanılabilir
üretim için gereken seviye ~%40+).

---

## 4. Veri kalitesi

### 4.1 Karakter profili

| Ölçüm | v1 (5.494.232 karakter) | v2 (53.337.539 karakter) |
|---|---:|---:|
| Latin harf | %80,95 | %77,85 |
| Türkçeye özgü harf (çğıöşü…) | %5,23 | %7,72 |
| Rakam | %1,35 | %2,24 |
| Noktalama | %3,64 | %6,04 |
| Boşluk | %13,91 | %13,87 |
| CJK / Kiril / Arap | %0,009 / %0,010 / %0,023 | 0 / 0 / 0 |
| Bozuk karakter (U+FFFD) | 0 | 0 |
| Dil ipucu (TR/EN/diğer belge) | 796 / 298 / 0 | 137.636 / 12 / 12 |

Bozuk metin, CJK veya encoding hatası **yok**. Asıl sorun içerik tekrarı ve uzunluk.

### 4.2 Sohbet formatı

- v1: 299 chat belgesi, 656 assistant turu, **0 parse hatası**.
- v2: 137.660 chat belgesi, 315.194 assistant turu, **0 parse hatası**.
  `Kullanıcı:` / `EquinoxAI:` biçimi tutarlı.

### 4.3 Assistant cevap uzunluğu (karakter)

| Kategori | adet | ort. | medyan | p90 | max |
|---|---:|---:|---:|---:|---:|
| v1 qa_chat | 18 | 289,5 | 207 | 450 | 490 |
| v2 chat | 62.727 | 84,2 | 88 | 113 | 131 |
| v2 general_knowledge | 46.465 | 76,8 | 75 | 98 | 171 |
| v2 math_logic | 30.396 | 72,4 | 58 | 110 | 134 |
| v2 programming | 46.860 | 115,5 | 109 | 160 | 307 |
| v2 science_technology | 36.119 | 104,0 | 92 | 151 | 205 |
| v2 instruction_following | 27.251 | 136,8 | 117 | 247 | 363 |
| v2 english_translation | 32.901 | 31,1 | 29 | 57 | 280 |
| v2 technical_explanations | 32.475 | 141,3 | 112 | 231 | 418 |

Medyan 88 karakter ≈ 20–25 token. Tek turluk, kısa, kalıp cevaplar; uzun/akıl yürüten cevap yok.

### 4.4 Tekrar (en kritik bulgu)

- v2 toplam 315.194 assistant turunun **182.314'ü (%57,8) birebir tekrar**; yalnızca 132.880 farklı cevap var.
- `chat.jsonl`: 62.727 tur, **2.982 farklı cevap (%4,8)**. En sık cevaplar:
  - 3.364× "Yarın da benzer koşullar bekleniyor; şemsiye veya güneş gözlüğü almanı öneririm."
  - 3.294× "Tahminlere göre yarın daha iyi olacak; keyifli bir gün geçirebilirsin."
  - 3.230× "Hava biraz değişebilir; hafif bir ceket almak iyi olur."
  - 2.308× / 2.241× / 2.219× yemek servisi kalıpları.
- Belge düzeyinde tam tekrar 0 (v1 ve v2). Yani tekrar **belge içinde**, cevap düzeyinde.
- Bu, modelin "kalıp cevabı kopyala" davranışını doğrudan ödüllendirir; SFT için en zararlı kalıp.

### 4.5 Token frekansı — model neden sayı/noktalama üretiyor

v1 korpusunda 1.509.325 token, 37.155 farklı token:

| Token | Adet | Token | Adet |
|---|---:|---|---:|
| `,` | 44.612 | `0` | 13.301 |
| `.` | 43.014 | ` ve` | 12.985 |
| ` the` | 19.886 | ` of` | 11.972 |
| ` ` (boşluk) | 19.813 | ` ı` | 10.901 |
| `1` | 15.509 | ` and` | 10.183 |
| `\n` | 15.260 | `2` | 9.603 |

- **Yalnızca rakamdan oluşan token: %4,92**, **yalnızca noktalamadan oluşan token: %9,93** → toplam **%14,85**.
- Üstelik hedefin **%97,8'i sohbet dışı** (wiki + kod). Denetimli assistant metni 1,34 M tokenın
  yalnızca **29.408'i (%2,2)**.
- 1,34 M token gören bir model yalnızca tek/çift-token istatistiğini öğrenir; en sık devam eden
  tokenlar virgül, nokta, boşluk ve rakamlardır. "Sayı + noktalama" çıktısı bir hata değil,
  **bu verinin beklenen sonucudur**.
- Belge sonu davranışı: v2 validation'da 248044 hedef pozisyonlarında eski checkpoint %90,1 oranında
  `\n` (198) tahmin ediyor, 248046'yı **hiç** tahmin etmiyor → model durmayı öğrenmemiş.

---

## 5. Eğitim kapasitesi

| Ölçüm | Değer |
|---|---:|
| Parametre | 145.930.752 |
| v1 train token | 1.340.070 |
| v1 token/parametre | **0,0092** |
| v2 train token (kullanılırsa) | 17.678.358 |
| v2 token/parametre | **0,121** |
| Chinchilla dengeli oran (~20 token/parametre) | **2,92 milyar token** |
| v2 step100'ün gördüğü token | 1,60 M (= 1 epochun %9,1'i) |
| v2 step300'ün gördüğü token | 4,80 M (= 1 epochun %27,1'i) |
| Kurtarma 200 adım | 3,20 M token (= v1 train'in 2,39 epochu) |

- Mevcut toplam kullanılabilir veri ≈ **20,7 M token** (v2 dahil). 145,9 M parametre için bu,
  Chinchilla'nın **~1/140'ı**; "yetersiz" değil, **tamamen yetersiz**.
- v2 korpusunun tamamı kullanılsa bile model bir epochun ancak %27'sini görmüş olur (300 adım).
- Anlamlı Türkçe için iki gerçekçi yol:
  1. **Modeli küçültmek**: ~20–30 M parametre + 100–200 M token (Chinchilla ölçeğine yakın).
  2. **Veriyi büyütmek**: 145,9 M parametre için **≥1 milyar** (ideal 2–3 milyar) token.
- Ara hedef olarak 300–500 M token, bu mimariyle "konuşabilen" bir model için alt sınırdır.

**Öneri (veri toplama henüz başlatılmadı):** önce 5. bölümdeki düzeltmeler, sonra en az 300 M token;
kategori hedefleri (toplam 400 M): sohbet 120 M, genel kültür 60 M, matematik/mantık 40 M, programlama 60 M,
bilim/teknoloji 50 M, talimat takibi 40 M, teknik açıklama 30 M, İngilizce/çeviri 20 M — cevaplar
medyan ≥300 karakter, cevap tekrarı <%1.

---

## 6. Sonuçlar (istenen 9 madde)

1. **Toplam gerçek belge sayısı:** kullanılan v1 = **1.094** (train 978 / val 116);
   v2 = **137.660** (train 126.646 / val 11.014); yan havuzlar ≈ 8.163 belge.
2. **Toplam gerçek token sayısı:** v1 = **1.510.776**; v2 = **19.215.596**;
   tüm havuzlar ≈ **21,58 M** (kopyalar dahil).
3. **Eğitimde gerçekten kullanılan:** **1.340.070 train tokenı** (denetimli 1.326.227) +
   170.706 validation tokenı. Kurtarma: 3,2 M token (2,39 epoch).
4. **Kategori bazında token dağılımı (kullanılan v1):** turkish_general 374.240 · coding 85.565 ·
   math 12.790 · science 321.021 · qa_chat 43.251 · technical 140.547 · english 362.656.
5. **Kullanılmayan veri:** v2 **19.215.596 token (%92,7)** hiç yüklenmedi; ayrıca v2_tmp 210.011,
   k3_dev 484.820, k2_prep 126.234, data_core 13.511, backup 19.519.
6. **Validation farkının nedeni:** 9,1849 = data_v2 validation (kendi dağılımı), 11,2943 = v1 validation.
   Aynı checkpoint, aynı tokenizer, aynı EOS, aynı maske, aynı seq; **fark korpus**. Aynı korpusta
   (v2) eski 9,69 / kurtarma 6,42.
7. **Veri kalitesi sorunları:** cevap tekrarı %57,8 (chat'te %95,2), medyan cevap 88 karakter,
   v1'de denetimli sohbet %2,2, rakam+noktalama token payı %14,85, 75% EOS-sonu pencerelerin ≥%59'u
   tam tekrar, v2 manifesti çalışmıyor, iki korpus arasında kategori adı uyuşmazlığı.
8. **Mevcut veriyle eğitime devam mantıklı mı?** **Hayır.** v1 ile devam = 1,34 M token üzerinde
   ezber; v2 ile devam = 17,7 M token, Chinchilla'nın ~1/170'i ve %58 tekrar. Ayrıca
   `equinoxai_v2_best.pt` bir epochun %9'unda, durmayı öğrenmemiş; bu ağırlıklardan devam etmek
   yerine **doğru EOS + temiz veri ile sıfırdan** başlamak daha doğru.
9. **Eğitim öncesi kesin düzeltmeler:** aşağıdaki 8 madde.

### Eğitim öncesi yapılması gereken kesin düzeltmeler

1. `dataset_v2.json` yollarını `data_v2/<dosya>.jsonl` yap (veya `train.py --data` için
   `manifest_dir` semantiğini netleştir). Şu an 0/8 dosya yükleniyor.
2. Kategori adlarını tek sözlükte birleştir: `turkish_general_knowledge` yerine v2'de
   `general_knowledge` kullanılıyorsa `config.TRAIN_CATEGORY_WEIGHTS`'i buna göre güncelle
   (`instruction_following` dahil, toplam 1,0). Aksi hâlde `_sample_core` `ValueError` veriyor.
3. Cevap tekrarını gider: hedef **cevap düzeyinde tekrar <%1**; chat.jsonl'de 62.727 turdan
   yalnızca 2.982'si farklı, bu veri SFT için kullanılamaz.
4. Cevap uzunluğunu artır: medyan ≥300 karakter, p90 ≥800; şu an 88 karakter.
5. `EOS_BOUNDARY_FRACTION` (0,75) ve tekrar sorununu düzelt: sabit `uzunluk-1000` kırpması yerine
   belge içinde rastgele konum; her belge en fazla N kez EOS-sonu örneklensin.
6. Sohbet payını yükselt: denetimli assistant token oranı %2,2 → en az %30.
7. Tek bir validation korpusu sabitle (data_v2 val, 11.014 belge / 1,54 M token) ve bütün
   checkpoint'leri yalnızca onunla karşılaştır; 170 K tokenlik v1 val'i ana metrik yapma.
8. Eğitim bütçesini veriye göre seç: en az 300 M token (ideal 1–3 milyar) veya modeli 20–30 M
   parametreye küçült; 100–300 adımda "eğitim tamamlandı" denmemeli.

---

## Ek: yeniden üretim

```
python training/pre_training_audit.py --part data   # 1, 2, 4, 5. bölümler
python training/pre_training_audit.py --part val    # 3. bölüm
```

Salt okunur; sonuçlar `%TEMP%/eqx_pre_training_audit.json` ve `eqx_val_audit.json`.
Veri, manifest, checkpoint ve tokenizer değiştirilmedi.
