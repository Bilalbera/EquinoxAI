# EquinoxAI K3 — Veri Geliştirme Planı (DATA_DEVELOPMENT_PLAN)

Tarih: 2026-12-02
Durum: **Plan hazır. Hiçbir veri ana sete eklenmedi, eğitim başlatılmadı.**
Dayanak: `DATASET_AUDIT.md` (gerçek token/maske sayımları) ve
`DATA_GAP_ANALYSIS.md` (36 istemlik gerçek doğruluk ölçümü).

---

## 1. Planın ilkesi

Mevcut korpus **temiz ama yanlış dengeye sahip**: 1,59M token'ın %91,4'ü açıklayıcı
vikipedi metni, assistant supervision'ı %1,07. Bu yüzden plan "daha çok token"
değil, **hedef dağılımı değiştirmek** üzerine kuruludur:

1. Mevcut vikipedi korpusu **korunur** (silinmez, küçültülmez).
2. Üstüne **davranış verisi** eklenir: sohbet, talimat, doğrulanmış matematik,
   çalışan kod, soru-cevap bilgi.
3. Yeni veri **ana sete otomatik eklenmez**; ayrı klasörde üretilir, doğrulanır,
   sonra açık onayla manifest'e alınır.
4. Chat formatı **yalnızca** `training/chat_format.py` ile üretilir; elle biçim
   yazılmaz.
5. Hedefler model kapasitesine göre gerçekçi tutulur (96,6M parametre).

---

## 2. Mevcut → hedef supervision tablosu

Mevcut supervised toplam: **1.579.469 token**. Hedef ekleme: **~740.000 token /
3.150 belge**. Yeni toplam: **~2.319.600 supervised token** (+%47).

| Kategori | Mevcut sup. | Hedef sup. | Eklenecek | Yeni belge | Ort. sup./belge | Öncelik |
|---|---:|---:|---:|---:|---:|---|
| TR tek turlu sohbet | 3.001 | 40.000 | +37.000 | 700 | 53 | P1 |
| TR çok turlu sohbet | 13.834 | 230.000 | +216.000 | 600 | 360 | **P0** |
| Talimat takibi | 0 | 110.000 | +110.000 | 500 | 220 | **P0** |
| TR açıklama / öğretici | 0 | 45.000 | +45.000 | 200 | 225 | P1 |
| Matematik soru-cevap | 0 | 150.000 | +150.000 | 600 | 250 | **P0** |
| Python kodlama | 0 | 100.000 | +100.000 | 250 | 400 | **P0** |
| JavaScript / HTML | 0 | 40.000 | +40.000 | 100 | 400 | P2 |
| Genel bilgi / muhakeme | 0 | 42.000 | +42.000 | 200 | 210 | P1 |
| **TOPLAM** | **16.880** | **757.000** | **+740.000** | **3.150** | **240** | — |

Not: "Mevcut" sütununda yalnızca sohbet formatındaki supervision yazılıdır. Düz metin
kategorileri (vikipedi, tutorial) tabloda yoktur çünkü onlar **davranış hedefi**
değildir; korunurlar ama sayılmazlar.

### 2.1 Neden bu sayılar (rastgele değil)

| Karar | Gerekçe (ölçüm) |
|---|---|
| Neden ~740k? | 200 adımlık bir koşu 3,2M token yuvası görüyor (200×2×8×1000). Bugün bu 1,59M korpusta **2,03 epoch**; 740k eklenince **1,38 epoch**. Yani aynı adım bütçesiyle daha az tekrar, daha az ezber. |
| Neden %47 büyüme? | Korpus 2,3M'yi aşarsa 96,6M parametreli model için 200 adım yetersiz kalır (yarım epoch). 2,3M, mevcut eğitim bütçesiyle uyumlu üst sınırdır. |
| Neden çok turlu 600 belge? | Bugün 51 belge / 22,8k token var ve çok turlu başarı 0/5. 600 belge, 5 farklı senaryo tipinin (hatırlama, düzeltme, konu değişimi, takip sorusu, tutarlılık) her birinde ~120 örnek demektir. |
| Neden talimat 500 belge? | 6 farklı kısıt tipi (kelime sayısı, madde, JSON, tek kelime, dil, uzunluk) × ~80 örnek. Bugün 0. |
| Neden matematik 600 belge? | 8 alt tip (dört işlem, kesir, yüzde, denklem, sözel, oran, ortalama, birim) × 75. Bugün 0 soru-cevap çifti. |
| Neden Python 250 belge? | 400 sup. token'lık ortalama, 4–6 turlu "açıkla → yaz → düzelt" diyalogları; 250 belge ≈ 1.000–1.500 kod örneği. |
| Neden JS/HTML yalnızca 100? | Kapasite ve öncelik: P2. Yine de 0 validation belgesi sorununu kapatmak için minimum ölçülebilir set. |
| Neden GK 200? | Kapasite sınırı: genel bilgi ezberi 96,6M'de zayıf kalır; 200 belge "soru-cevap formatını" öğretir, bilgi hacmini değil. |

---

## 3. Denge: sohbet diğer kategorileri ezmemeli

Yeni toplam supervised ~2,32M. Hedef paylar:

| Grup | Token | Pay |
|---|---:|---:|
| Açıklayıcı düz metin (mevcut vikipedi + tutorial) | 1.562.589 | **%67,4** |
| Sohbet-formatı supervision (toplam) | 757.046 | **%32,6** |
| — bunun içinde saf sohbet (tek+çok turlu) | 270.001 | %11,6 |
| — talimat takibi | 110.000 | %4,7 |
| — matematik QA | 150.000 | %6,5 |
| — Python + JS/HTML QA | 140.000 | %6,0 |
| — TR açıklama + GK QA | 87.000 | %3,7 |

Okuma: "sohbet payı" iki tanımla raporlanmalıdır.

- **Saf sohbet payı: %1,07 → %11,6** (10,8× artış).
- **Sohbet-formatı supervision payı (talimat+QA dahil): %1,07 → %32,6**.

İkincisi %32,6 olsa da bunun yalnızca %11,6'sı günlük sohbet; matematik, kod ve
talimat ayrı kategoriler olarak korunur. Böylece "sohbeti artırırken Python/matematik
ezilmesin" kuralı sayısal olarak sağlanır.

### 3.1 Örnekleme ağırlıkları (eğitim anında, onayla)

Bugünkü `TRAIN_CATEGORY_WEIGHTS` qa_chat = 0,0573. Yeni veri manifest'e alındığında
karekök-token ağırlıkları **yeniden hesaplanmalıdır** (tahmini qa_chat ≈ 0,176).
Bu bir `config.py` değişikliğidir ve **bu çalışmada yapılmamıştır**; entegrasyon
aşamasında ayrı onay gerektirir. Ağırlıklar değişmeden eklenecek 740k token,
qa_chat'in gerçek ağırlığını yarıya düşürür — bu yüzden entegrasyonla birlikte
yapılmalıdır.

---

## 4. Train/validation dağılımı

| Kural | Değer |
|---|---|
| Genel oran | %90 train / %10 validation, **grup-duyarlı** (aynı konu/URL aynı tarafta) |
| Yeni validation belgesi | ~315 (3.150'nin %10'u) |
| Kategori başına minimum validation | **20 belge** (matematik/kodlama dahil) |
| Mevcut validation | **Değiştirilmez.** Yeni validation ayrı dosyalarda, `split: "validation"` ipucuyla |
| Leakage | Aynı senaryo/şablon ailesinden belgeler tek tarafa; near-dup eşiği 0,80 |

Mevcut validation sayıları (math 2, coding 5, JS/HTML 0) bu planla **20+**'ya çıkar;
böylece "iyileşti/kötüleşti" kararı gürültüden ayrılabilir.

---

## 5. Aşamalı üretim takvimi (öneri)

| Aşama | İçerik | Belge | Sup. token | Çıkış ölçütü |
|---|---|---:|---:|---|
| **A1 — Pilot** | Her kategoriden 50 belge; tüm doğrulama hattı çalıştırılır | 400 | ~96k | Doğrulama kapıları %100 geçer; ölçütler insan örneklemiyle %95+ uyumlu |
| **A2 — P0** | Çok turlu + talimat + matematik + Python | 1.950 | ~576k | Kategori başına ≥20 validation; leakage 0 |
| **A3 — P1/P2** | Tek turlu sohbet + açıklama + GK + JS/HTML | 800 | ~68k | Denge tablosu ±2 puan içinde |
| **A4 — Entegrasyon (onaylı)** | Manifest'e ekleme, ağırlık yeniden hesaplama, tam denetim | 3.150 | ~740k | Aşağıdaki kabul kapıları |

> A1 bitmeden A2'ye geçilmemeli: pilot, ölçütlerin ve doğrulama hattının çalıştığını
> kanıtlar. Bu, "sürekli küçük onarım döngüsü" değil, tek seferlik kalite kapısıdır.

---

## 6. Eğitim bütçesi etkisi (eğitim başlatılmıyor, yalnızca plan)

| Parametre | Bugün | Yeni veriyle |
|---|---|---|
| Supervised token | 1.579.469 | ~2.319.600 |
| 200 adımda epoch | 2,03 | **1,38** |
| 300 adımda epoch | 3,05 | **2,07** |
| Önerilen adım | 200 | **250–300** (LR 8e-5, warmup 20–25, cosine) |
| Best seçimi | makro val loss | makro val loss **+ generation pass** (birlikte) |

Gerekçe: korpus büyüdüğü için aynı 200 adım artık daha az epoch; 250–300 adım
overfitting sınırına yaklaşmadan veriyi iki kez görür. Bu bir öneridir; karar
entegrasyon sonrası ölçümle verilmelidir.

---

## 7. Riskler ve önlemler

| Risk | Önlem |
|---|---|
| Sentetik veride halüsinasyon | Matematik/kod **makineyle doğrulanmadan** kabul edilmez (bkz. VALIDATION) |
| Şablon tekdüzeliği | Her kategoride ≥5 farklı cümle yapısı, ≥3 farklı uzunluk bandı; near-dup kapısı |
| Sohbetin diğer kategorileri ezmesi | Hedef pay tablosu + yeniden hesaplanan örnekleme ağırlıkları |
| Validation sızıntısı | Grup-duyarlı split, `split` ipucu, cross-split near-dup kontrolü |
| Kapasite yanılsaması | Başarı ölçütleri gerçek doğruluk (sayı/kod çalıştırma), "anlamlı cevap" değil |
| Mevcut checkpoint'lerin bozulması | Yalnızca yeni isimler; SHA öncesi/sonrası doğrulama |

---

## 8. Bu planın kapsamı dışında olanlar

- Eğitim başlatma, optimizer adımı, checkpoint yazma.
- Mevcut veri/tokenizer/mimari/config değişikliği.
- Yeni veriyi ana `dataset.json`'a otomatik ekleme.
- Mevcut validation kayıtlarını değiştirme.
- MODEL READY kararı.
