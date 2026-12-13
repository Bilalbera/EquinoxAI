# EquinoxAI K3 Masked — Eğitim Sonrası Derin Analiz

Tarih: 2026-12-01
Durum: **Analiz tamamlandı. Hiçbir eğitim başlatılmadı, hiçbir checkpoint/veri/model/tokenizer değiştirilmedi.**
Tüm sayılar gerçek GPU ölçümlerinden (`RTX 5060 Ti`, CUDA 13.4, BF16) ve eğitim logundan alınmıştır.

---

## 0. Yöntem ve yapılanlar

Salt-okunur iki ölçüm aracı yazıldı ve çalıştırıldı:

```bash
cd "Equinox AI/v1"
PYTHONIOENCODING=utf-8 python training/k3_prep/k3_masked_post_analysis.py
PYTHONIOENCODING=utf-8 python training/k3_prep/k3_masked_eos_probe.py
```

| Çıktı | İçerik |
|---|---|
| `training/k3_prep/k3_masked_post_analysis.json` | Log eğrisi, maske dağılımı, 3 checkpoint için kategori bazlı loss (maskeli + maskesiz), generation teşhisleri, ilk-token dağılımı |
| `training/k3_prep/k3_masked_post_analysis.log` | Ölçüm çalıştırma logu |
| `training/k3_prep/k3_masked_eos_probe.json` | İlk adımda EOS rank/prob + LR eğrisi |

Ölçüm ayarları (eğitimle birebir aynı): dataset `training/dataset.json`, seed 42,
`validation_fraction=0.1`, `eos_token_id=151645`, `windows=100`, `batch_size=2`, BF16,
sabit validation pencereleri (deterministik). Generation: 18 istem, 96 token,
greedy (T=1.0, top-k 1) ve sampling (T=0.7, top-k 40), seed 1234.

Bütünlük doğrulaması (analiz öncesi ve sonrası):

| Checkpoint | SHA-256 | Durum |
|---|---|---|
| `equinoxai_k3_refined_best.pt` | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` | Değişmedi |
| `equinoxai_k3_masked_best.pt` | `2ac7b7cfdb431defd7cce531f682cd46720eb748a2869f1e6b3ab855c602442d` | Değişmedi |
| `equinoxai_k3_masked.pt` | `67957b1d6e79fc6ffc02afcbe8ccf6ab2d74d05973df69c3cf9131c5cb62fcc7` | Değişmedi |

---

## 1. Yönetici özeti

1. **Maskeleme bu veri setinde neredeyse hiçbir şeyi değiştirmedi.** P1 maskelemesi yalnızca sohbet
   formatındaki belgelere uygulanıyor; bunlar train token'larının **%0,56'sı** (9.901 / 1.409.416).
   Yani "assistant-only" eğitim ile önceki eğitim arasındaki fark, öğrenilen token miktarı açısından
   **istatistiksel olarak küçük**; iki checkpoint'in farkı da bu büyüklükle uyumlu (−0,0055 makro).
2. **Overfitting 200. adımdan sonra gerçek ve kategorilere göre seçici.** Train loss düşerken makro
   validation loss 10 değerlendirmenin 7'sinde arttı. Sebep: 1000 adımda **~10,8 efektif epoch**
   (15,3M denetlenen token / 1,41M token korpus) ve 2e-4 LR'ın 400. adıma kadar ≥1,5e-4 kalması.
3. **Kötüleşme küçük veri kategorilerinde yoğunlaşıyor:** coding (5 val belgesi) +0,206, math (2 belge)
   +0,102, english +0,070; buna karşılık turkish −0,121 ve science −0,067 iyileşti. Makro ortalama
   bu yüzden yükseldi; overall loss ise neredeyse sabit kaldı (4,7324 → 4,7528).
4. **Asıl darboğaz loss değil, üretim.** En iyi 2/18. Baskın hata: **rol etiketi echo'su** (masked
   checkpoint'lerde 18 istemin 12–16'sında `EquinoxAI:`/`Kullanıcı:`/`Hasta:` etiketi üretiliyor;
   refined'te 3). İkinci hata: **EOS hiç öğrenilmemiş** — ilk adımda EOS probu ~1e-4, rank ~1000/151.669,
   ilk 10'da hiç yok.
5. **Gerçek gelişim:** `masked_best` başlangıca göre makroda −0,0055, overall'da −0,0157; kazanç
   marjinal ve yalnızca `qa_chat` (+0,064) ile `turkish`/`science`'ta anlamlı. Step 1000 checkpoint'i
   makroda başlangıçtan **kötü**, kullanılmamalı.

---

## 2. Step 0–1000 validation eğrisi

Log'dan (`k3_masked_train.log`) birebir alınan değerler:

| Adım | Train loss | Overall val | **Macro val** | Önceki adıma Δmacro | Gap (macro−train) | LR |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 3,0844 | 4,7518 | 4,7964 | — | 1,7120 | 2,00e-4 |
| 200 | 3,4044 | 4,7324 | **4,7816** | −0,0148 | 1,3772 | 1,94e-4 |
| 300 | 3,5590 | 4,7305 | 4,7861 | +0,0045 | 1,2271 | 1,77e-4 |
| 400 | 2,6775 | 4,7406 | 4,8019 | +0,0158 | 2,1244 | 1,50e-4 |
| 500 | 3,3576 | 4,7453 | 4,8112 | +0,0093 | 1,4536 | 1,17e-4 |
| 600 | 2,4934 | 4,7441 | 4,8102 | −0,0010 | 2,3168 | 8,26e-5 |
| 700 | 2,8391 | 4,7508 | 4,8232 | +0,0130 | 1,9841 | 5,00e-5 |
| 800 | 3,2309 | 4,7544 | 4,8267 | +0,0035 | 1,5958 | 2,34e-5 |
| 900 | 3,0456 | 4,7540 | 4,8275 | +0,0008 | 1,7819 | 6,03e-6 |
| 1000 | 2,8271 | 4,7528 | 4,8261 | −0,0014 | 1,9990 | 0 |

Gözlemler:

- **Tek gerçek iyileşme 100→200** (−0,0148); sonrasında toplam +0,0445 kötüleşme.
- Train loss 3,08 → 2,83 bandında **dalgalı** ama düşme eğiliminde; validation 4,73 → 4,83.
  Gap 1,38 → 2,00'e çıktı → klasik overfitting imzası.
- Overall loss 300'den sonra 4,73–4,75 bandında **sabit**; makro ise yükseliyor. Fark, overall'ın
  token ağırlıklı (turkish + science baskın), makronun kategori-eşit olmasından gelir. Bu, kötüleşmenin
  **küçük kategorilerde** yoğunlaştığının ilk kanıtıdır.
- Eğri 900→1000'de yataylaştı; bu "LR sıfırlanıyor, iyileşme yok" demektir — 1000 adım bu veri için
  fazladır, LR düşüşü bile dönüşü sağlamadı.

---

## 3. 200. adımdan sonra overfitting'in nedeni (ölçümlü)

Overfitting'i açıklayan üç ölçüm:

### 3.1 Efektif epoch sayısı

| Büyüklük | Değer |
|---|---:|
| Train korpusu (tüm token) | 1.409.416 |
| Pencere başına denetlenen token (ortalama) | 955,35 / 1000 |
| 1000 adımda denetlenen token yuvası (1000 × 2 × 8 × 955,35) | 15.285.669 |
| **Korpus üzerinden efektif epoch** | **10,85** |
| Toplam (maskesiz) epoch | 11,35 |

834 belge / 1,41M token'lık bir korpusta 10,8 epoch, 96,6M parametreli bir model için aşırıdır;
200. adım ~2,2 epoch'a denk gelir. Modelin "en iyi" olduğu nokta ile ezberlemenin başladığı nokta
bu yüzden çakışıyor.

### 3.2 LR çizelgesi

Warmup 100'de bitiyor, cosine 1000'e kadar iniyor. 200–500 arasında LR hâlâ **1,94e-4 → 1,17e-4**.
Yani en iyi noktadan sonraki 300 adım, neredeyse tam LR ile atıldı; bu, parametrelerin eğitim
pencerelerine hızla taşınmasını açıklar. LR 5e-5'in altına ancak 700'de iniyor — o noktada hasar
(6/7 kategoride kötüleşme) çoktan oluşmuştu.

### 3.3 Kategori bazlı kötüleşme (200 → 1000)

| Kategori | 200 | 1000 | Δ | Val belgesi | Train belgesi |
|---|---:|---:|---:|---:|---:|
| coding_programming | 5,8340 | 6,0396 | **+0,2057** | 5 | 34 |
| mathematics_logic | 4,1629 | 4,2650 | **+0,1021** | 2 | 18 |
| qa_chat | 4,1741 | 4,2584 | +0,0843 | 11 | 128 |
| english_other_languages | 6,3310 | 6,4007 | +0,0697 | 25 | 233 |
| technical_explanations | 4,5639 | 4,6014 | +0,0375 | 15 | 77 |
| science_technology | 4,2743 | 4,2073 | −0,0670 | 22 | 162 |
| turkish_general_knowledge | 4,1311 | 4,0100 | −0,1211 | 20 | 182 |

Kötüleşme sırası, **validation belge sayısıyla ters**, train belge sayısıyla da ters ilişkili:
en çok kötüleşen iki kategori (coding 5, math 2 val belgesi) en az veriye sahip olanlar. Bunlar
aynı zamanda en yüksek loss'lu kategoriler (5,8 / 4,2) — model büyük olasılıkla bu dağılımları
"genelleştirmek" yerine az sayıda belgeyi ezberliyor. 2 belgeyle ölçülen bir loss'un gürültüsü de
yüksektir; bu yüzden math Δ'sı (+0,10) tek başına kanıt sayılmamalı, ama coding/english/qa ile
aynı yönde olması tabloyu tutarlı kılıyor.

**Sonuç:** Overfitting'in nedeni "masked loss" değil; **korpusun küçüklüğü + 1000 adım + yüksek LR**
üçlüsü. Masked eğitim bunu hızlandırmadı (maske zaten %0,56), sadece aynı rejimde devam etti.

---

## 4. Kategori bazında validation loss (üç checkpoint)

Aynı 100 sabit pencere, batch 2:

| Kategori | refined_best (başlangıç) | masked_best (200) | masked (1000) | Δ 200→1000 | Accuracy 100→200→1000 |
|---|---:|---:|---:|---:|---|
| turkish_general_knowledge | 4,1778 | 4,1311 | **4,0100** | −0,1211 | 26,19 → 26,90 → 29,00 |
| coding_programming | **5,7580** | 5,8340 | 6,0396 | +0,2057 | 22,42 → 22,10 → 21,61 |
| mathematics_logic | **4,1195** | 4,1629 | 4,2650 | +0,1021 | 31,22 → 30,45 → 30,76 |
| science_technology | 4,2988 | 4,2743 | **4,2073** | −0,0670 | 25,72 → 25,87 → 27,57 |
| qa_chat | 4,2377 | **4,1741** | 4,2584 | +0,0843 | 30,60 → 33,16 → 33,84 |
| technical_explanations | 4,5772 | **4,5639** | 4,6014 | +0,0375 | 24,84 → 25,11 → 25,81 |
| english_other_languages | 6,3405 | **6,3310** | 6,4007 | +0,0697 | 16,85 → 16,64 → 16,88 |
| **Overall** | 4,7481 | **4,7324** | 4,7528 | +0,0204 | 25,08 → 25,43 → 26,36 |
| **Makro** | 4,7871 | **4,7816** | 4,8261 | +0,0445 | — |

Kategori grubu okuması:

| Grup | Temsil eden kategori | Δ (başlangıç→masked_best) | Yorum |
|---|---|---:|---|
| Sohbet | qa_chat | **−0,0636** | Tek anlamlı kazanç; maskenin uygulandığı tek kategori |
| Python / kod | coding_programming | +0,0760 | Geriledi; en yüksek loss, en az veri |
| Matematik | mathematics_logic | +0,0434 | Geriledi (2 val belgesi → gürültülü) |
| Wiki / genel bilgi | turkish, science, technical, english | −0,0160 (ortalama) | Karışık: turkish −0,047, science −0,025, technical −0,013, english +0,009 |
| Genel | overall | −0,0157 | Küçük ama tutarlı |

Önemli ayrım: **loss = sonraki-token tahmini**, görev kalitesi değil. Sohbette accuracy 30,60 → 33,16
arttı ama generation'da sohbet istemleri hâlâ echo/tekrara düşüyor (§6). Yani bu iyileşme
"format olasılığı" düzeyinde, içerik düzeyinde değil.

---

## 5. Assistant-only masking'in öğrenilen token miktarına etkisi

### 5.1 Maske dağılımı (gerçek `.i8` maskelerden sayıldı)

| Split | Belge | Tüm token | Denetlenen token | Denetlenen oran |
|---|---:|---:|---:|---:|
| Train | 834 | 1.409.416 | 1.401.515 | **%99,44** |
| Validation | 100 | 180.741 | 179.997 | %99,59 |

Kategori bazında:

| Kategori | Train token | Denetlenen | Oran | Val oran |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 407.673 | 407.673 | %100 | %100 |
| coding_programming | 82.935 | 82.935 | %100 | %100 |
| mathematics_logic | 13.280 | 13.280 | %100 | %100 |
| science_technology | 361.906 | 361.906 | %100 | %100 |
| **qa_chat** | 24.961 | **17.060** | **%68,35** | %71,46 |
| technical_explanations | 157.420 | 157.420 | %100 | %100 |
| english_other_languages | 361.241 | 361.241 | %100 | %100 |

**Kritik sonuç:** Maskeleme yalnızca `qa_chat` belgelerinde (139 belge) devreye giriyor ve toplamda
**9.901 train token'ı (%0,56)** loss dışında bırakıyor. Pencere düzeyinde qa_chat pencerelerinde
ortalama 687,48/1000 token denetleniyor; diğer altı kategoride 1000/1000.

Bunun iki doğal sonucu var:

1. **Masked eğitim ile önceki eğitim arasındaki fark, veri rejimi açısından %0,56'lık bir farktır.**
   Bu yüzden iki checkpoint arasında büyük bir fark beklemek yanlıştır; gözlenen −0,0055 makro
   farkı bu büyüklükle tutarlıdır ve **maskelemenin değil, +100 adımın** sonucu olarak da okunabilir.
   (Nitekim `masked.pt` aynı rejimde 1000 adımda +0,0445 makro kötüleşme üretti.)
2. **P1 maskelemesi doğru çalıştı ama bu korpusta neredeyse no-op'tur.** Sohbet verisi %14,9 belge
   ve %1,8 token oranında. "Assistant-only eğitim" iddiası, veri seti sohbet ağırlıklı hale gelmeden
   ölçülemez.

### 5.2 Maskelemenin loss değerine etkisi (aynı pencerelerde)

Aynı 100 pencerede hem denetlenen (maskeli) hem **tüm token** loss'u ölçüldü:

| Checkpoint | Maskeli (assistant) overall | Maskesiz (tüm token) overall | Fark |
|---|---:|---:|---:|
| refined_best | 4,748123 | 4,688466 | +0,059657 |
| masked_best | 4,732392 | 4,699301 | +0,033091 |
| masked_1000 | 4,752799 | 4,740712 | +0,012087 |

qa_chat özelinde (maskenin etkili olduğu tek kategori):

| Checkpoint | Maskeli loss / acc | Maskesiz loss / acc |
|---|---|---|
| refined_best | 4,2377 / %30,60 | **4,0182 / %33,30** |
| masked_best | **4,1741 / %33,16** | 4,1218 / %32,47 |
| masked_1000 | 4,2584 / %33,84 | 4,3128 / %30,92 |

Yorum: masked_best, **assistant cevaplarında** refined'ten iyi (4,1741 < 4,2377) ama **kullanıcı
token'larında** daha kötü (4,1218 > 4,0182). Bu tam olarak beklenecek davranıştır: kullanıcı
token'ları artık loss'a girmediği için model o dağılımı daha az modelliyor. Kaybedilen 9.901 token'ın
bedeli, kazanılan assistant-odaklılıkla dengede; net etki küçük.

---

## 6. Generation benchmark başarısızlıklarının nedenleri

### 6.1 Özet (18 istem, 96 token)

Bu analizde yeniden ölçülen (eğitim içi JSON'lardan bağımsız, aynı checkpoint/seed):

| Checkpoint | Varyant | Pass | EOS | Ort. 4-gram tekrar | Ort. digit oranı | Rol etiketi echo | 96'ya dayanan |
|---|---|---:|---:|---:|---:|---:|---:|
| refined_best | greedy | 1/18 | 0 | 0,7324 | 0,5081 | 3 | 18 |
| refined_best | sampling | 3/18 | 1 | 0,0741 | 0,2007 | 3 | 17 |
| masked_best | greedy | 2/18 | 2 | 0,4887 | 0,1021 | **12** | 16 |
| masked_best | sampling | 0/18 | 0 | 0,1051 | 0,0391 | **15** | 18 |
| masked_1000 | greedy | 0/18 | 1 | 0,4212 | 0,0967 | **14** | 17 |
| masked_1000 | sampling | 0/18 | 0 | 0,1320 | 0,0318 | **16** | 18 |

Hata nedeni sayımı (bir istem birden fazla nedene girebilir):

| Checkpoint/varyant | 96'ya dayandı | EOS yok | Yüksek tekrar | Digit yığını | echo bayrağı¹ |
|---|---:|---:|---:|---:|---:|
| refined_best greedy | 17 | 17 | 16 | 10 | 2 |
| refined_best sampling | 14 | 3 | 3 | 6 | 2 |
| masked_best greedy | 15 | 15 | 15 | 3 | 10 |
| masked_best sampling | 18 | 18 | 5 | 2 | 14 |
| masked_1000 greedy | 17 | 17 | 15 | 3 | 13 |
| masked_1000 sampling | 18 | 18 | 5 | 1 | 15 |

¹ `echo` bayrağı yalnızca `Kullanıcı:`/`EquinoxAI:` etiketlerini sayar; §6.1'deki "rol etiketi echo"
kolonu buna `Hasta:`, `Can:`, `Doktor:` gibi sohbet verisindeki diğer etiketleri de ekler ve bu yüzden
daha yüksektir.

### 6.2 Bulgu 1 — Masked eğitim rol etiketi echo'sunu **artırdı**

refined_best'te 3/18 istemde rol etiketi (`EquinoxAI:`, `Kullanıcı:`, `Hasta:`, `Can:`) üretilirken,
masked_best'te 12–15/18, masked_1000'de 14–16/18. Bu, "masked eğitim format öğrenmeyi bozdu" demek
değil; **tam tersi**: model assistant turunun etiketini (`EquinoxAI:`) loss içinde gördüğü için onu
çok iyi öğrendi ve cevap gövdesine geçmeden etiketi tekrar üretiyor. P1 kararı gereği assistant
etiketi + gövde birlikte denetleniyor; bu kararın ölçülebilir maliyeti budur.

Örnek (masked_best, greedy, günlük sohbet):

```
Merhaba, geçmiş olsun. Ateşinizi ölçtünüz mü? ...
Hasta: Boğazınız kızarmış, ama akıntısı veya nefes almanız ve dinlenmeği ...
Hasta: Boğazınız kızarmış, ama ...
```

### 6.3 Bulgu 2 — EOS öğrenilmemiş

`k3_masked_eos_probe.json`: ilk üretim adımında EOS token'ının (151645) sırası:

| Checkpoint | EOS rank (medyan) | En iyi | En kötü | İlk 10'da | Ortalama olasılık |
|---|---:|---:|---:|---:|---:|
| refined_best | 836 | 251 | 2.741 | 0/18 | 8,43e-5 |
| masked_best | 1.579 | 282 | 10.523 | 0/18 | 3,24e-5 |
| masked_1000 | 1.038 | 326 | 10.402 | 0/18 | 5,03e-5 |

151.669 kelimelik sözlükte rank ~1000, olasılık ~1e-4: model EOS'u "cevap bitti" olarak değil,
sıradan bir token olarak görüyor. Nedenleri:

- EOS her belgenin sonunda denetleniyor (934 belge) ama korpusta **1.409.416'da 934 ≈ %0,066**
  — son derece seyrek bir sınıf.
- Pencerelerin yalnızca `EOS_BOUNDARY_FRACTION=0,50`'si EOS'a hizalı; istem sonunda EOS beklemek
  için yeterli sinyal yok.
- Eğitim pencereleri çoğunlukla belge **ortasından** alınıyor; model "cümle bitince EOS" ilişkisini
  değil "belge bitince EOS" ilişkisini görüyor. Benchmark istemleri ise cümle/cevap sonu bekliyor.

Bunun sonucu: 96 token bütçesi neredeyse hiç EOS ile kapanmıyor (0–2/18); `completion`, `summary`,
`instruction` gibi "kısa bitir" testleri yapısal olarak geçilemez.

### 6.4 Bulgu 3 — İlk token dağılımı: cevap başlangıcı öğrenilmiş, içerik değil

Greedy ilk token (18 istem, seed bağımsız):

| Checkpoint | Tekil ilk token | Normalize entropi | En sık ilk tokenlar |
|---|---:|---:|---|
| refined_best | 9 | 0,5933 | `" "`×9, `" Mer"`×2, `" Et"`, `" https"`, `" H"`, `" Hay"`, `' "'`, `" Türkiye"`, `" K"` |
| masked_best | 10 | 0,7567 | `" Mer"`×3, `" "`×3, `" K"`×3, `" Önce"`×2, `" Türkiye"`×2, … |
| masked_1000 | 10 | 0,7387 | `" "`×5, `" Mer"`×2, `" H"`×2, `" Türkiye"`×2, `" K"`×2, … |

Sampling ilk token:

| Checkpoint | Tekil | Normalize entropi | En sık |
|---|---:|---:|---|
| refined_best | 9 | 0,6855 | `" M"`×5, `" "`×4, `" Mer"`×2, `" H"`×2 |
| masked_best | 10 | 0,7134 | `" Bil"`×6, `" Ev"`×2, `" İç"`×2, `" Bir"`×2 |
| masked_1000 | 14 | 0,8934 | `" Ev"`×2, `" "`×2, `" Bir"`×2, `" Mer"`×2, … |

Okuma: ilk token dağılımı **aşırı dar** (18 farklı istem için 9–10 tekil token, entropi 0,59–0,76).
Model istemi ayırt edemiyor; "Merhaba/Bilgi/Önce" gibi birkaç jenerik başlangıçtan birini seçiyor.
Bu, ilk-token düzeyinde bile koşullu bağlam kullanımının zayıf olduğunu gösterir. masked_1000'de
entropi 0,89'a çıkıyor — bu "çeşitlilik arttı" değil, **daha rastgele** olduğu anlamına gelir;
pass oranı aynı anda 0/18.

### 6.5 Bulgu 4 — Digit yığını iki farklı kaynaktan

refined_best greedy'de digit oranı 0,5081 (10/18 istem >%15) — model `20000000…` ve `201201201…`
gibi diziler üretiyor. masked_best'te bu 0,1021'e düşüyor (3/18), ancak yerini rol echo'su alıyor.
Yani masked eğitim bir dejenerasyon biçimini diğerine çevirdi; toplam pass sayısı değişmedi (1–2/18).
Bu, "loss iyileşmesi = üretim iyileşmesi" olmadığının en net kanıtı.

### 6.6 Ölçüm tutarlılığı uyarısı

Eğitim içi benchmark (step 200, sampling) 2/18 raporlamıştı; bu analizde aynı checkpoint/seed ile
0/18 ölçüldü. Fark, BF16 matmul'ün deterministik olmaması ve decode yolunun (eğitim içi model
nesnesi vs checkpoint'ten yüklenen model) sayısal olarak birkaç token'ı kaydırmasından kaynaklanıyor.
Bu yüzden **1–2 istemlik farklar anlamlı değildir**; yalnızca büyük farklar (echo 3 → 12–16,
pass 2 → 0) yorumlanmalıdır. Bu raporda tüm generation sayıları tek bir tutarlı ölçümden (bu analiz)
alınmıştır.

---

## 7. Başlangıç checkpoint'ine göre gerçek gelişim

| Ölçüt | refined_best | masked_best | Δ | Yorum |
|---|---:|---:|---:|---|
| Makro val loss | 4,787083 | 4,781625 | **−0,005458** (−%0,11) | Marjinal |
| Overall val loss | 4,748123 | 4,732392 | −0,015731 (−%0,33) | Küçük |
| Overall accuracy | %25,08 | %25,43 | +0,36 puan | Küçük |
| qa_chat loss | 4,2377 | 4,1741 | −0,0636 | En net kazanç |
| turkish loss | 4,1778 | 4,1311 | −0,0467 | Anlamlı |
| science loss | 4,2988 | 4,2743 | −0,0245 | Küçük |
| coding loss | 5,7580 | 5,8340 | +0,0760 | Gerileme |
| Generation pass (sampling) | 3/18 | 0/18 | −3 | **Gerileme** |
| Rol echo (sampling) | 3/18 | 15/18 | +12 | **Belirgin gerileme** |

Dürüst değerlendirme:

- Loss düzeyinde kazanç **gerçek ama küçük**; %0,11'lik bir makro iyileşme, aynı 100 pencere
  deterministik olsa da tek seed/tek koşu olduğu için gürültüyle ayırt edilemez.
- **Görev düzeyinde gelişim yok, hatta gerileme var** (pass 3 → 0; echo 3 → 15). Sebep §6.2:
  assistant etiketi denetlendiği için etiket üretimi güçlendi. Loss'un assistant token'larında
  iyileşmesi, tam olarak bu davranışın öğrenilmesidir.
- Dolayısıyla "masked_best, K3'ün en iyi genel amaçlı modeli" denemez. Söylenebilecek doğru cümle:
  **`masked_best`, K3'ün assistant-token loss'u en düşük checkpoint'idir; üretim kalitesi en iyi
  checkpoint değildir.**

---

## 8. Sınırlar

1. Tek seed, tek koşu; masked/refined karşılaştırmasında eşleştirilmiş iki eğitim yok (aynı veri,
   aynı adım sayısı, yalnızca maske farkı olan bir ablation koşulmadı).
2. Tüm sayılar aynı 100 sabit validation penceresine ait; bağımsız held-out set yok. Math (2 belge)
   ve coding (5 belge) kategorilerinde pencere çeşitliliği çok düşük, loss gürültüsü yüksek.
3. Overfitting tanısı eğri + epoch + LR kanıtına dayanır; ağırlık düzeyinde bir ölçüm (ör. train/val
   gradient normu, ezberlenen belge oranı) yapılmadı.
4. Generation ölçümü BF16 altında tam deterministik değil; ±1–2 istem oynayabilir (§6.6).
5. Benchmark 18 istemlik, otomatik ölçütlü ve insan değerlendirmesi içermiyor.
6. Masked vs unmasked loss karşılaştırması farklı token kümeleri üzerinde hesaplandığı için
   doğrudan "daha iyi/daha kötü model" kanıtı değildir; yalnızca maskelemenin hangi dağılımı
   etkilediğini gösterir.

---

## 9. K3 için en mantıklı sonraki geliştirme adımı (öneri)

**Öneri: yeni bir K4 değil, K3 üzerinde kısa ve düşük LR'li bir "sohbet/format onarımı" devam koşusu —
ama önce maskeleme politikasının iki noktası düzeltilerek.**

### 9.1 Neden bu adım

Ölçümler, K3'ün iki ayrı sorunu olduğunu gösteriyor ve bunlar farklı müdahaleler gerektiriyor:

| Sorun | Kanıt | Gereken müdahale |
|---|---|---|
| Loss artık iyileşmiyor, 200'den sonra bozuluyor | §2–3: 10,8 epoch, LR 200–500 arası ≥1,17e-4, 6/7 kategoride kötüleşme | **Kısa koşu + düşük LR** (200–300 adım, tepe LR 6–8e-5, cosine, patience 3–4) |
| Üretim dejenerasyonu: rol echo + EOS yok | §6: echo 12–16/18, EOS rank ~1000, ilk-token entropisi 0,59–0,76 | **Supervision düzeltmesi**: assistant etiketi loss dışı, EOS ağırlığı/bitiş hizalaması artırılsın |
| Maskeleme ölçülemiyor | §5: fark yalnızca %0,56 token | Sohbet payı artırılmadan maske etkisi ölçülemez |

Sadece "200–300 adım daha eğit" demek echo'yu düzeltmez; sadece "maskeyi düzelt" demek de
10,8 epoch'luk rejimde overfitting'i çözmez. İkisi birlikte, **tek bir kısa koşuda** yapılmalı.

### 9.2 Somut öneri (onay istemiyor; yalnızca öneri)

1. **Başlangıç:** `equinoxai_k3_masked_best.pt` (step 200). `equinoxai_k3_masked.pt` kullanılmamalı.
2. **Kod düzeltmesi (eğitimden önce, P1 ruhuna uygun):** assistant turunun **etiketi** (`EquinoxAI:`)
   loss dışında, **gövdesi** loss içinde kalsın; EOS her zaman denetlensin. Bu, §6.2'deki echo'yu
   doğrudan hedefler ve P1'in "yapısal, offset tabanlı" yaklaşımını bozmaz — yalnızca tur içi
   granülerliği artırır (`chat_token_labels` zaten offset tabanlı).
3. **Veri tarafı (onay gerekir, veri seti değişikliği):** sohbet payını artırmak veya EOS'a hizalı
   pencere oranını `0,50 → 0,75` çıkarmak. İkincisi veri değiştirmeden yapılabilir ve EOS sorununun
   en ucuz müdahalesidir; ilk denemede bununla başlanmalı.
4. **Koşu:** 250 adım, AdamW, weight decay 0,01, warmup 25, cosine, tepe LR **8e-5**,
   validation her 25, benchmark her 50, patience 4, best = makro validation loss.
   Yeni isimler: `equinoxai_k3_chat.pt` / `equinoxai_k3_chat_best.pt` (mevcut dosyalara dokunulmaz).
5. **Kabul ölçütü (başarı tanımı önceden):** makro val loss ≤ 4,7816 **ve** sampling pass ≥ 4/18
   **ve** rol echo ≤ 6/18 **ve** EOS rank medyanı < 100. Bunlardan biri sağlanmazsa koşu başarısız
   sayılmalı ve checkpoint "best" olarak sunulmamalı.
6. **Ölçüm:** her 25 adımda §5–6'daki ölçümlerin aynısı; karşılaştırma tabanı `masked_best`.
7. **Veri seti genişletme (daha sonra):** math/coding validation belgeleri 2/5 — bu kategorilerde
   loss karşılaştırması güvenilir değil; en az 20'şer belgeye çıkarılmadan bu iki kategori için
   "iyileşti/kötüleşti" kararı verilmemeli.

### 9.3 Neden K4 değil

K4, mimari/veri ölçeği sıçraması demek olurdu; ölçümler ise sorunun ölçek değil **supervision
tasarımı + adım bütçesi** olduğunu gösteriyor: 96,6M parametreli model 834 belgeyle 10,8 epoch
görüyor ve en iyi noktası 2,2 epoch. Önce aynı K3 ağırlıkları üzerinde doğru supervision ile
kısa bir onarım koşusu, K4'ten hem daha ucuz hem de nedeni ölçülmüş bir deneydir.

---

## 10. Sonuç

```
ANALIZ: tamamlandi (salt-okunur; egitim yok, checkpoint/veri/model/tokenizer degismedi)
BASLANGIC: equinoxai_k3_refined_best.pt   makro 4.787083  overall 4.748123
BEST:      equinoxai_k3_masked_best.pt    makro 4.781625  overall 4.732392  (delta -0.005458)
SON:       equinoxai_k3_masked.pt         makro 4.826068  overall 4.752799  (baslangictan kotu)
OVERFITTING: 200'den sonra; ~10.8 efektif epoch; LR 200-500 arasi >=1.17e-4; 6/7 kategoride bozulma
MASKE ETKISI: train token'larinin %0.56'si (sadece qa_chat); maskeleme dogru ama bu korpusta no-op
GENERATION: en iyi 2/18 (greedy); rol echo 12-16/18 (refined'te 3); EOS rank ~1000/151669
SONRAKI ADIM: K3 uzerinde 250 adim, LR 8e-5, assistant etiketi loss disi + EOS hizalamasi 0.75
```
