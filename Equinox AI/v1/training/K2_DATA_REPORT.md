# EquinoxAI 1.0 — K2 Öncesi Veri Seti ve Eğitim Stratejisi Raporu

Bu rapordaki bütün sayılar gerçek dosyalardan üretilmiştir:
`training/dataset.json`, `training/data/**/*.jsonl`, `training/dataset.py`,
`config.py`, `training/stage_reports/stage_k1_*.json`,
`training/stage_reports/train_steps_k1.jsonl` ve yeni
`training/stage_reports/k2_audit.json`.

**Kapsam dışı bırakılanlar:** Eğitim başlatılmadı, GPU'da eğitim işlemi
çalıştırılmadı, checkpoint okunmadı/yazılmadı, model ağırlıkları, mimari,
tokenizer, sözlük boyutu ve mevcut veri dosyaları değiştirilmedi.

---

## 1. Mevcut veri setinin durumu

| Ölçü | Değer |
|---|---:|
| JSONL dosyası | 21 |
| Belge | 827 |
| Karakter | 5.498.661 |
| Token (EOS dahil) | 1.608.285 |
| Train token | 1.424.330 |
| Validation token | 183.955 (%11,44) |
| Bozuk JSON satırı | 0 |
| U+FFFD (bozuk karakter) | 0 |
| Mojibake (`Ã¼`, `ÅŸ`, `â€` …) | 0 |
| Kontrol karakteri | 0 |
| Boş belge | 0 |
| Tam yinelenen belge (normalize) | 0 |
| Biçim farkı dışında yinelenen belge | 0 |
| Train/validation grup sızıntısı | 0 (7/7 kategori) |
| 1.000 token altındaki belge | 101 (aynı split içinde birleştirilerek kullanılıyor) |
| En uzun belge | 10.392 token (pencere örneklemesiyle işleniyor) |

`training/verify_dataset.py` çıktısı: **TEST BAŞARILI**, exit 0; tek uyarı
101 kısa belgenin aynı split içinde birleştirilmesi. Belge korunumu
(827 = 827) ve token korunumu (1.607.458 + 827 EOS = 1.608.285) doğrulandı.

**Önemli yapısal not:** `training/dataset.py` bozuk JSONL satırını
`ValueError` ile bildirir, `_prepare` bunu yakalayıp `invalid_documents`
sayacına ekler ve satırı atlar. Bu, sessiz veri kaybı riskidir; şu anki
veride tetiklenmiyor (0). K2 veri hazırlığında bu sayacın eşik üstünde
olması hata kabul edilmelidir.

## 2. Kategori bazlı token dağılımı

| Kategori | Belge | Train token | Val token | Val % | Train payı % | Ort. token | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 202 | 407.673 | 49.742 | 10,87 | 28,62 | 2.264 | 247 | 3.409 |
| coding_programming | 39 | 103.919 | 15.058 | 12,66 | 7,30 | 3.051 | 559 | 10.392 |
| mathematics_logic | 20 | 13.280 | 1.713 | 11,43 | 0,93 | 750 | 589 | 906 |
| science_technology | 184 | 361.906 | 49.550 | 12,04 | 25,41 | 2.236 | 388 | 3.094 |
| qa_chat | 32 | 18.891 | 2.222 | 10,52 | 1,33 | 660 | 572 | 817 |
| technical_explanations | 92 | 157.420 | 26.631 | 14,47 | 11,05 | 2.001 | 381 | 2.918 |
| english_other_languages | 258 | 361.241 | 39.039 | 9,75 | 25,36 | 1.552 | 538 | 2.656 |

Kategori içi belge uzunluğu ağırlıklı, kategoriler arası **eşit** örnekleme
(`dataset.sample_batch`, `category_weights=None`) kullanılıyor. Sonuç:
her adımda her kategoriye ortalama 16/7 ≈ 2,3 dizi düşer.

| Kategori | 2.000 adımda yaklaşık epoch (eşit örnekleme) |
|---|---:|
| turkish_general_knowledge | 11,2 |
| coding_programming | 44,0 |
| mathematics_logic | **344,2** |
| science_technology | 12,6 |
| qa_chat | **242,0** |
| technical_explanations | 29,0 |
| english_other_languages | 12,7 |

2.000 adım = 32.000.000 token = train korpusunun **22,5 katı**. Küçük
kategoriler (matematik %0,93, QA %1,33) eşit örnekleme yüzünden yüzlerce
kez görülüyor; K1'de bu iki kategoride validation loss'un 1.000 → 2.000
adımda yükselmesi (matematik +0,7048, QA +0,4404) bununla tutarlıdır.

K1 1.000 → 2.000 kategori loss değişimi: genel **−0,2034**, bilim
**−0,1000**, teknik +0,1473, İngilizce +0,1637, QA +0,4404, kodlama
+0,6265, matematik +0,7048. Yalnızca büyük kategoriler iyileşti.

## 3. QA veri seti analizi

### 3.1 Mevcut durum (`qa_chat`, 8 dosya)

| Ölçü | Değer |
|---|---:|
| Belge | 32 |
| Diyalog turu | 711 |
| Belge başına tur | 18–24 (ort. 22,22) |
| Farklı konuşmacı adı | 39 |
| Sıra tutarlılığı (aynı konuşmacı üst üste yok) | 32/32 |
| Soru turu | 302 |
| Cevap/açıklama turu | 409 |
| Cevap uzunluğu | 1–29 kelime (ort. 13,64, medyan 13) |
| ≤3 kelimelik cevap | 5 (%1,22) |
| Birebir yinelenen cevap | 0 |
| `Kullanıcı:` / `EquinoxAI:` / `Soru:` / `Cevap:` | **0 / 0 / 0 / 0** |
| Birebir yinelenen belge | 0 |

Kalite açısından mevcut QA verisi iyi: sıra tutarlı, cevaplar birbirinden
farklı, tek kelimelik cevap oranı düşük, cevap uzunlukları çeşitli,
soru-cevap ilişkisi konu bütünlüğü içinde. Sorunlar içerik değil **biçim ve
örnekleme** kaynaklı:

1. **Hedef format korpusta yok.** Diyaloglar `Elif:`, `Mehmet:`, `Ayla:`
   gibi 39 farklı adla yazılmış; `Kullanıcı:` / `EquinoxAI:` hiç geçmiyor.
   Modelin "Kullanıcı → EquinoxAI" eşlemesini öğrenmesi imkânsız.
2. **Tek soru-cevap çifti yok.** Her belge 18–24 turluk uzun bir sohbet.
   K1 üretim testleri ise iki turluk (`Soru\nAd:`) istemler kullanıyor;
   eğitimde böyle kısa bir örnek bulunmadığı için model ilk cevaptan sonra
   sohbeti sürdürmeye çalışıyor (üretim çıktılarında görülen
   "…\nMehmet: …" devamları).
3. **QA payı çok küçük:** train token'ın %1,33'ü; eşit örneklemede bile
   mutlak örnek sayısı 32 belge. 0/5 üretim başarısının ana nedenlerinden
   biri budur.

### 3.2 Hedef format ile fark

| Boyut | Mevcut korpus | Hedef |
|---|---|---|
| Konuşmacı etiketi | Gerçek adlar (39 ad) | Sabit `Kullanıcı` / `EquinoxAI` |
| Tur sayısı | 18–24 | 1–4 (tek soru-cevap dahil) |
| Belge başlangıcı | Selamlama/sohbet | Doğrudan soru olabilir |
| Soru biçimi | 302 soru, çoğu sohbet içinde | Kısa, bağımsız, çeşitli sorular |
| Cevap uzunluğu | 1–29 kelime | 3–25 kelime, çeşitli |
| Fazladan etiket | — | `Soru:`/`Cevap:` **kullanılmamalı** |

### 3.3 Ayrı hazırlık çıktısı (aktif değil)

`training/k2_prep/qa_chat_k2_dialogues.jsonl` oluşturuldu. Mevcut dosyalara
dokunulmadı, `dataset.json`'a **eklenmedi**; bu yüzden mevcut eğitim/validation
bölmesi ve K1 sonuçları etkilenmedi.

| Ölçü | Değer |
|---|---:|
| Diyalog | 45 |
| Tur | 102 |
| Belge başına tur | 2–4 (ort. 2,27) |
| Soru / cevap | 50 / 52 |
| Cevap uzunluğu | 3–25 kelime (ort. 15,48, medyan 15) |
| ≤3 kelimelik cevap | 1 |
| Sıra tutarlılığı | 45/45 |
| Birebir yinelenen cevap/belge | 0 |
| `Kullanıcı:` / `EquinoxAI:` | 51 / 51 |

Her satırda `source_type: authored_for_k2` ve `based_on` alanı vardır;
içerik yalnızca mevcut korpustaki doğrulanabilir bilgilere dayanır
(başkent, 7 bölge, iklim/tarım, Python sözdizimi, matematik çözümleri,
fizik/yapay zekâ tanımları, günlük yaşam önerileri). Uydurma istatistik,
tarih veya kaynak eklenmedi. `based_on` alanları ilgili mevcut dosyayı
gösterir (ör. `data/mathematics_logic/math_original_03.jsonl`).

## 4. Kodlama veri seti analizi

| Ölçü | Değer |
|---|---:|
| Belge | 39 |
| Train / validation token | 103.919 / 15.058 (%12,66) |
| Kod bloğu içeren belge | 37 |
| Toplam kod örneği | 1.485 |
| Doctest (`>>>`) örneği | 1.252 |
| Düz girintili blok | 233 |
| Derlenen doctest örneği | **1.160 / 1.252 (%92,7)** |
| Derlenen düz blok | 112 / 233 (HTML→metin bölünmesi nedeniyle alt sınır) |
| JavaScript geçişi | 4 (kod bloğu 7) |
| Python geçişi | 1.087 |
| Yinelenen kod bloğu | 640 |
| İngilizce (ASCII ağırlıklı) belge | **39 / 39** |
| Markdown başlık / ¶ / Markdown bağlantı içeren belge | 18 / 26 / 12 |

**Seviye dağılımı (anahtar kelime sıklığı):** temel/orta ağırlıklı —
`for` 835, `list` 448, `if` 368, `print(` 310, `string` 344, `while` 70;
ileri düzey seyrek — `class` 274, `__init__` 55, `generator` 33, `lambda` 21,
`dataclass` 13, `yield` 9. Başlangıç ve orta seviye örnek bol, ileri seviye
(süsleyici, async/await, metaclass, context manager) yok denecek kadar az.

**Neden coding validation loss 5,770 → 6,396 yükseldi?**

1. **Dil uyuşmazlığı:** Kategorinin tamamı İngilizce Python dokümantasyonu;
   modelin geri kalanı Türkçe. Validation'ın 15.058 token'ı bu dağılımı
   temsil ediyor ve İngilizce genel kaybı (6,42) ile aynı seviyeye yaklaşıyor.
2. **Dar validation konusu:** 5 validation belgesi yalnızca
   `introduction.html` (3 parça) ve `venv.html` (2 parça). Kodlama
   kategorisinin geri kalanı (sınıflar, hatalar, veri yapıları) validation'da
   yok; ölçüm gürültülü ve temsil gücü düşük.
3. **Tekrarlanan içerik:** `introduction.html` iki kez işlenmiş:
   `coding_python_01.jsonl` içindeki "Python'a gayri resmi giriş" belgesi ile
   `coding_python_advanced.jsonl` içindeki 3 parça aynı paragrafları
   içeriyor. 123 yinelenen paragraf grubu, 246 belge ve **11.430 fazla token**
   (kodlama train token'ının ≈%11'i). Aynı URL grubunda kaldıkları için
   train/validation sızıntısı **yok**, ancak eğitimde gereksiz tekrar var.
4. **HTML→metin gürültüsü:** `¶`, `## başlık`, Markdown bağlantıları ve
   yorumlayıcı çıktısı. Bu, sözdizimi denetiminde "başarısız" görünen
   örneklerin çoğunu açıklar; gerçek kaynak kodu hatalı değildir.

## 5. Veri kalitesi sorunları

| # | Sorun | Kanıt | Etki | Öneri |
|---|---|---|---|---|
| 1 | `introduction.html` iki kez | 123 paragraf grubu, 11.430 fazla token (kodlama) | Eğitimde tekrar, kodlama loss'u | Eski kopyayı kaldır veya parçalarla değiştir (onay gerekli) |
| 2 | QA'da hedef format yok | `Kullanıcı:`/`EquinoxAI:` = 0 | 0/5 üretim | `training/k2_prep` setini onayla, manifeste ekle |
| 3 | QA diyalogları 18–24 tur | Tur ort. 22,22; tek Q&A yok | Kısa soru-cevap davranışı öğrenilmiyor | Kısa diyaloglar ekle |
| 4 | Kodlama tamamen İngilizce | 39/39 ASCII ağırlıklı | Yüksek validation loss | Türkçe açıklamalı kod örnekleri ekle |
| 5 | JavaScript yok denecek kadar az | 4 geçiş / 7 blok | Kapsam eksik | Temel JS örnekleri ekle |
| 6 | İleri seviye kod az | `yield` 9, `dataclass` 13 | Derinlik sınırlı | Süsleyici/async/context manager örnekleri |
| 7 | Kodlama validation dar | 5 belge = intro + venv | Ölçüm güvenilmez | Validation'ı URL grubu bazında çeşitlendir |
| 8 | Bozuk JSONL sessizce atlanıyor | `invalid_documents` sayacı | Gizli veri kaybı | K2'de eşik > 0 ise hata ver |
| 9 | Küçük kategoriler aşırı örnekleniyor | Matematik ~344, QA ~242 epoch/2.000 adım | Overfit | Ağırlıklı örnekleme (bkz. §9.2) |
| 10 | 101 belge 1.000 token altı | verify uyarısı | Pencere birleştirme | Kabul edilebilir; belge sınırı bilgisi kayboluyor |

Anlamsız/bozuk metin taraması: U+FFFD, mojibake, kontrol karakteri ve boş
belge **0**. Türkçe kategorilerde Türkçe'ye özgü harf içermeyen belge yalnızca
kodlama kategorisinde (39/39, İngilizce olması nedeniyle beklenen).

## 6. Düzeltilen hatalar

Bu görevde üretim kodu ve veri **değiştirilmedi**. Düzeltilenler yalnızca
yeni denetim/test araçlarının kendi hatalarıdır:

1. **Kod bloğu çıkarımı:** İlk sürüm `>>>` istemlerini ve yorumlayıcı
   çıktısını Python kodu sayıp 248 yanlış sözdizimi hatası üretti.
   `doctest.DocTestParser` kullanılarak yalnızca girdi satırları alındı;
   doğru sonuç 1.160/1.252 (%92,7).
2. **Serbest biçim yinelenme normalizasyonu:** Türkçe aksanlar (ü/u, ş/s)
   farklı sayılıyordu; `TURKISH_FOLD` eklendi.
3. **Test beklentileri gerçek davranışa göre düzeltildi:** bozuk JSONL satırı
   `ValueError` fırlatmıyor, `invalid_documents` olarak sayılıyor; belge
   metni `strip()` edildiği için trailing boşluk token sayısını değiştiriyor.

Veri setindeki gerçek sorunlar (yinelenen `introduction.html` gibi) **silme/
üzerine yazma izni olmadığı için düzeltilmedi**; yalnızca raporlandı.
`dataset.py`, `train.py`, `config.py`, `model/`, `tokenizer/` ve checkpoint'ler
değiştirilmedi.

## 7. Oluşturulan veya değiştirilen dosyalar

**Eklendi**
- `training/audit_k2.py` — salt okunur K2 denetimi (kategori, tekrar, QA, kod,
  bölme, örnekleme, eğitim eğilimi; `--json` çıktısı).
- `training/stage_reports/k2_audit.json` — denetimin makine okunur çıktısı.
- `tests/integration/test_dataset_quality.py` — 18 sentetik veri kalitesi testi.
- `training/k2_prep/qa_chat_k2_dialogues.jsonl` — 45 hedef formatlı diyalog
  (henüz manifestte değil, eğitime girmiyor).
- `training/K2_DATA_REPORT.md` — bu rapor.

**Değiştirilmedi**
- `training/dataset.json`, `training/data/**/*.jsonl` (mevcut veri).
- `training/dataset.py`, `train.py`, `train_k1.py`, `evaluate.py`, `k1_eval.py`.
- `config.py`, `model/**`, `tokenizer/**`, `test_main.py`.
- `training/checkpoints/*.pt` — mtime'lar 2026-11-28 olarak korundu;
  `equinoxai.pt` sha256 `0802d282…`, `equinoxai_best.pt` `9372f040…`
  (bilinen değerlerle aynı).

## 8. Çalıştırılan testler ve sonuçları

| Komut | Sonuç |
|---|---|
| `python training/audit_k2.py --json training/stage_reports/k2_audit.json` | exit 0 |
| `python -m unittest tests/integration/test_dataset_quality.py` | **18/18 OK** |
| `python -m unittest tests/integration/test_remaining.py` | **8/8 OK** |
| `python training/verify_dataset.py` | **exit 0**, yalnızca 101 kısa belge uyarısı |

Testler tamamen sentetiktir, CPU'da çalışır, `tempfile` altında geçici
dizin kullanır; gerçek veri/checkpoint okumaz veya yazmaz. Kapsam: bozuk
JSONL, boş/kısa belge, tam ve biçim farklı yinelenme, paragraf tekrarı,
token uzunluğu, batch şekli ve sözlük sınırı, kategori ağırlıkları (negatif,
NaN, bilinmeyen, sıfır toplam), ağırlığa uygun örnekleme, QA sıra tutarlılığı
ve format tespiti, doctest çıktısının kod sayılmaması, kabuk komutunun
elenmesi, konu grubu sızıntısı.

Kod örnekleri **çalıştırılmadı**; yalnızca `compile(source, "<corpus-block>",
"exec")` ile sözdizimi denetlendi. Dokümantasyondan gelen bilinmeyen kodun
çalıştırılması dosya yazma, `input()` beklemesi veya sonsuz döngü gibi yan
etkiler doğurabileceği için güvenli kabul edilmedi.

## 9. K2 için önerilen eğitim stratejisi

### 9.1 Aşırı öğrenmenin kanıtı

- Train loss 7,81 → 1,53; min 1,0503 @1880; son 200 adımda eğim −0,000951/adım
  (düşüş sürüyor).
- Validation: 4,7350 @1000 → 5,0175 @2000; perplexity 113,87 → 151,03.
- Train–validation farkı 1000'de 2,2469, 2000'de 3,4800.
- 2.000 adım = korpusun 22,5 geçişi; 1,42M train token için 10.000 adım
  (112 geçiş) gerçekçi değil.

### 9.2 Kategori ağırlıklı örnekleme önerisi

`dataset.sample_batch` kategorileri eşit olasılıkla seçiyor; belge içi seçim
uzunluk ağırlıklı. Küçük kategorilerin aşırı tekrarını azaltmak için
**karekök-token ağırlığı** önerilir: `w_i ∝ sqrt(train_token_i)`.

| Kategori | Train token | Token payı % | Önerilen `w` | Pay % |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 407.673 | 28,62 | 0,2270 | 22,70 |
| coding_programming | 103.919 | 7,30 | 0,1146 | 11,46 |
| mathematics_logic | 13.280 | 0,93 | 0,0410 | 4,10 |
| science_technology | 361.906 | 25,41 | 0,2139 | 21,39 |
| qa_chat | 18.891 | 1,33 | 0,0489 | 4,89 |
| technical_explanations | 157.420 | 11,05 | 0,1410 | 14,10 |
| english_other_languages | 361.241 | 25,36 | 0,2137 | 21,37 |

Gerekçe: eşit örnekleme matematik/QA'yı 240–344 kez tekrar ederken büyük
kategorileri 11–13 kez görüyor. Karekök ağırlık, küçük kategorileri
görünür tutarken (≈%4–5) tekrar sayısını 2.500 adımda ≈103–123'e indirir;
token-orantılı ağırlık ise matematiği %0,93'e düşürüp pratikte yok sayar.

**Kritik uyarı:** `config.CATEGORY_WEIGHTS` hem train hem validation
örneklemesinde kullanılıyor (`train.evaluate`, `k1_eval.windows_metrics`).
Ağırlık tanımlanırsa K1 ile karşılaştırılabilir "overall validation loss"
değişir. Bu yüzden ya (a) ağırlıklar yalnızca train'e uygulanacak şekilde
kod ayrımı yapılmalı (onay gerekli), ya da (b) raporlamada sabit/eşit
validation penceresi ayrıca korunmalıdır. Sadece ağırlık tanımlayıp
validation'ı olduğu gibi bırakmak yanlış olur.

### 9.3 Learning rate ve scheduler

- Horizon 10.000 iken 1.000 → 2.000 adımda LR yalnızca %6,9 düştü
  (2,939e-4 → 2,736e-4); "cosine" pratikte sabit LR gibi davrandı.
- Öneri: `SCHEDULER_TOTAL_STEPS = planlanan toplam adım` (ör. 2.500) ve
  warmup 100 (adımların %4'ü) korunmalı. 2.500 adım × 16.000 token = 40M
  token (28 geçiş).
- 10.000 adımlık bir koşu ancak veri ≥3–5M token'a çıkarıldıktan sonra
  anlamlı olur; aksi halde erken durdurma zorunludur.

### 9.4 Değerlendirme, best checkpoint ve erken durdurma

- Overall validation 20 pencere × 1.000 = 20.000 token; bu, 0,01 mertebesindeki
  farkları ayırt etmek için gürültülüdür. **100 pencere (100.000 token)** ve
  aynı tohumlu sabit pencereler önerilir.
- `eval_every=100`, `patience=4–5`, `min_delta=0,005`; erken durdurma
  yalnızca overall'a değil **kategori ortalamasına (makro ortalama)** da
  bakmalı. Aksi halde büyük kategoriler (genel/bilim/İngilizce) küçük
  kategorilerdeki bozulmayı maskeler.
- Best checkpoint seçimi: overall + makro kategori loss'un ikisini de kaydet;
  best'i makro loss'a göre seçmek K1'deki "1000'de en iyi" davranışını
  kodlama/matematik aleyhine ödüllendirmeyi engeller.
- Validation bölmesi grup bazlı ve tohum 42 ile deterministik; K2'de veri
  eklendikten sonra yeni bir bölme sürümü üretilip K1 raporlarıyla
  karşılaştırma "sürüm" etiketiyle yapılmalı.

### 9.5 Önerilen K2 koşusu (onay sonrası)

| Parametre | Öneri |
|---|---|
| Başlangıç | Sıfırdan (K1 checkpoint'inden devam yok) |
| Adım | 2.500 (2.000'de milestone değerlendirme) |
| LR horizon | 2.500, warmup 100, tepe LR 3e-4 |
| Batch | 2 × grad-accum 8 = 16.000 token/adım (değişmiyor) |
| Örnekleme | §9.2 karekök ağırlıkları (train/val ayrımı düzeltildikten sonra) |
| Değerlendirme | her 100 adım, 100 pencere; 1.000 ve 2.500'de tam rapor |
| Best checkpoint | makro kategori loss + overall |
| Veri | yinelenen intro temizliği + QA hazırlık seti + Türkçe kod/JS eklemeleri |

## 10. K2 öncesinde tamamlanması gereken işler

1. **Onay:** `training/k2_prep/qa_chat_k2_dialogues.jsonl` içeriğinin gözden
   geçirilmesi ve manifeste eklenmesi (mevcut QA korunarak).
2. **Onay:** `introduction.html` çift kopyasının birleştirilmesi
   (11.430 fazla token); silme yerine parça setinin tekilleştirilmesi.
3. **Karar:** `CATEGORY_WEIGHTS` için train/validation ayrımı yapılacak mı?
   Yapılmadan ağırlık tanımlanmamalı.
4. **Veri büyütme:** Türkçe açıklamalı Python örnekleri, temel JavaScript,
   ileri seviye Python (decorator/async/context manager) ve QA'da 150+ kısa
   diyalog hedefi. Kaynak/lisans alanları zorunlu.
5. **Scheduler:** `SCHEDULER_TOTAL_STEPS` planlanan adım sayısına çekilmeli.
6. **Değerlendirme:** 100 pencereli sabit validation ve makro kategori
   metriği eklenmeli.
7. **Doğrulama:** `verify_dataset.py`, `audit_k2.py` ve veri kalitesi
   testleri yeni veriyle yeniden çalıştırılmalı; `invalid_documents == 0`
   ve grup sızıntısı 0 olmalı.
8. **Son kontrol:** mimari, tokenizer, sözlük ve parametre sayısı
   (96.569.856) değişmemeli; checkpoint adları K1 dosyalarıyla çakışmamalı.

K2 eğitimi bu raporla **başlatılmadı**; ayrıca onay beklenmektedir.
