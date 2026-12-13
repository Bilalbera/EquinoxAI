# EquinoxAI K3 — Yetenek Açığı Analizi (DATA_GAP_ANALYSIS)

Tarih: 2026-12-02
Durum: **Ölçüm tamamlandı. Eğitim başlatılmadı, hiçbir ağırlık/veri değişmedi.**
Kaynak: `training/k3_prep/data_development/benchmark_capability.py` →
`capability_benchmark.json` (gerçek GPU üretimi, greedy decode).

---

## 1. Neden yeni bir ölçüm gerekti

Mevcut 18 istemlik benchmark "anlamlı cevap" ölçütü kullanıyordu (kelime sayısı,
Türkçe oranı, tekrar). Bu, **içerik doğruluğunu ölçmez**: "Kritik olarak tanımlamak
kullanma riskini sağlar." cümlesi "anlamlı" sayılıyordu.

Bu çalışmada 36 istem, **göreve özgü programatik ölçütlerle** değerlendirildi:

| Grup | İstem | Ölçüt türü |
|---|---:|---|
| TR sohbet | 6 | sözcük/uzunluk/Türkçe/rol etiketi |
| Çok turlu sohbet | 5 | bağlam hatırlama, düzeltme, konu değişimi |
| Talimat takibi | 6 | kelime sayısı, madde, JSON, dil |
| Matematik | 8 | sayısal cevap eşleşmesi |
| Kodlama | 6 | **derleme + çalıştırma**, HTML etiketi, hata teşhisi |
| Genel bilgi | 5 | tek doğru cevap |

Kodlama ölçütü gerçekten kodu çalıştırır (`1..10 yazdır`, `def+return`, `max`);
matematik ölçütü cevaptaki sayıyı beklenen değerle karşılaştırır. "Model bir şey
yazdı" hiçbir maddede başarı sayılmaz.

---

## 2. Sonuçlar (gerçek ölçüm)

Greedy decode (T=1,0, top-k 1), 30–120 yeni token, seed bağımsız.

| Grup | `turnstop.pt` (adım 200) | `turnstop_best.pt` (adım 25) |
|---|---:|---:|
| TR sohbet | 2/6 | **4/6** |
| Çok turlu sohbet | **0/5** | **0/5** |
| Talimat takibi | **0/6** | **0/6** |
| Matematik | 1/8 | 2/8 |
| Kodlama | **0/6** | **0/6** |
| Genel bilgi | **0/5** | **0/5** |
| **TOPLAM** | **3/36 (%8,3)** | **6/36 (%16,7)** |
| Rol etiketi echo | 2 | 1 |
| EOS ile biten | 15/36 | 17/36 |
| Boş cevap | 0 | 0 |

Geçen maddeler:

- `turnstop`: `chat_greeting`, `chat_smalltalk`, **`math_fraction`** (3/4+1/4 = 1).
- `turnstop_best`: yukarıdakiler + `chat_opinion`, `chat_context`, `math_third`
  (45'in 1/3'ü = 15).

Yani modelin **güvenilir tek yaptığı şey kısa Türkçe selamlaşma**; matematikte 1–2
şanslı eşleşme var. Çok turlu, talimat, kodlama ve bilgi gruplarında **sıfır**.

### Doğrulama: aynı checkpoint, mevcut benchmark

Aynı `turnstop.pt` mevcut `tests/generation/test_conversation_benchmark.py` ile
yeniden çalıştırıldı (sampling T=0,7 top-k 40): **4/18 pass, meaningful 15/18,
EOS 17/18**. "Meaningful" 15 iken gerçek pass 4 — bu, iki ölçümün tutarlı olduğunu
ve düşük başarının harness hatası olmadığını gösterir.

---

## 3. Yetenek bazında açık ve veri nedeni

### 3.1 Türkçe sohbet — 2/6 (veya 4/6)

| İstem | `turnstop` cevabı | Sorun |
|---|---|---|
| "Merhaba, nasılsın?" | (geçti) | — |
| "Bugün canım sıkılıyor…" | (geçti) | — |
| "Sence kahve mi çay mı?" | "Peki ulaşım saatlerinde nazik bir yerine bak. Ama bunu katıç olur." | **Soruyu anlamıyor**, konu dışı |
| "Buzdolabı nasıl çalışır?" | "Evet, otobüs dözer. Ama tarihlerinde koy…" | Konu dışı, anlamsız |
| "Müze gezmek istiyorum" (bağlamlı) | "Evet, ulaşım saatlerinde yazın." | **Bağlamı kullanmıyor** |
| "Fotosentezi açıkla" | "Kütüphane deneyimlerini belir…" | Konu dışı |

**Veri nedeni:** Assistant supervision 16.880 token ve bunun önemli kısmı
selamlama/kısa günlük diyalog. Model "Türkçe sohbet tonunu" öğrenmiş, "soruya cevap
verme" davranışını öğrenecek örnek sayısını görmemiş. Cevap üretiyor ama istemle
ilişkisiz — bu, düşük supervision + yüksek kapasite baskısının klasik imzasıdır.

### 3.2 Çok turlu sohbet — 0/5

| İstem | Cevap | Beklenen |
|---|---|---|
| "Adım Ali." → "Adım neydi?" | "Ama, sonra bir kapanıyor. Ama önce zeytinyağında…" | Ali |
| "Liste nasıl oluşturulur?" → "İlk elemanı nasıl alırım?" | "Bir dosyaları yedek, geri yüklenebilir…" | [0] / indeks |
| "Fransa'nın başkenti?" → "5 × 6 kaçtır?" | "120-5-5-5-5-5-10-10,…" | 30 |
| "12 × 8?" → "Yanlış söyledim, 12 × 9?" | "500000 = 50 lira olur." | 108 |
| "Kahveyi sade içiyorum" → öneri | "Önce sabahvaltı, sonra protein…" | sade kahve |

Model **hiçbir** çok turlu maddede önceki turu kullanmadı; hatta sayı istemlerinde
sayı yığınına düştü.

**Veri nedeni:** 51 çok turlu belge, 22.831 token. Bu belgelerin çoğu 4–8 turlu günlük
diyalog; "bilgi taşıyan" çok turlu senaryo (ad hatırlama, düzeltme, konu değişimi)
neredeyse yok. Ayrıca eğitim pencereleri belge ortasından örneklendiği için model
"önceki tura bakma" sinyalini seyrek görüyor.

### 3.3 Talimat takibi — 0/6

| Talimat | Cevap | İhlal |
|---|---|---|
| "Sadece üç kelimeyle" | 40 token | Uzunluk |
| "Maddeler halinde üç avantaj" | Tek cümle | Biçim |
| "Yalnızca JSON" | URL + "11110 10 10…" | Format yok |
| "Tek kelimeyle: suyun formülü" | `"sodyum" kuralına göre…` + rol etiketi | Uzunluk + echo |
| "En fazla 10 kelime" | "10-10-10-…" | Uzunluk + dejenerasyon |
| "Türkçe cevap ver" | İngilizce "the Roman Empire…" | Dil |

**Veri nedeni:** Korpusda **tek bir biçim kısıtlı talimat örneği yok**. Format
talimatları ("sadece X kelime", "JSON ver", "madde madde") supervision'da hiç
görülmediği için model bunları yok sayıyor. Bu, veriyle doğrudan açıklanabilen en net
açıktır.

### 3.4 Matematik — 1/8 veya 2/8

| İstem | Cevap |
|---|---|
| 7 × 8 | "20 = 20 lira olur? Çözüm: Yüzde 20 × 20 = 20 liradır." |
| 144 ÷ 12 | "255555555555555555555555555555555555555" |
| 200'ün %25'i | "200000000000000000000000000000000000000" |
| 2x + 5 = 17 | "2x + 2 = 2125. 25. 25…" |
| 45'in 1/3'ü | (geçti — 15) |
| 80'in %15'i | "20,25,25,5,25,25,5,…" |
| 3 kalem 12 TL → 5 kalem | "Yedekler, sonra cihazınız kızarmışveriş…" |

Model **problem metnini taklit ediyor**, hesap yapmıyor; iki basamaklı işlemlerde
rakam yığınına düşüyor.

**Veri nedeni:** 20 belge / 14.993 token, tamamı düz metin çözüm. Kısa "soru → sadece
sonuç" çifti yok. Ayrıca 96,6M parametreli 6 katmanlı modelde çok adımlı aritmetik
zaten zayıftır; veri eklenmesi tek başına yetmez, **doğrulanmış kısa cevap** formatı
gerekir.

### 3.5 Kodlama — 0/6

| İstem | Cevap |
|---|---|
| 1..10 yazdıran kod | "10-10-100000…" |
| Toplama fonksiyonu | "f(x) = 1 ve x yerine 1…" |
| Listedeki en büyük | "2000 dakika çalışmak işe yedek almak gerekir." |
| Hata teşhisi | "Bora: Bütün gece sesleri…" |
| `for i in range(3)` ne yapar | "10, 10, 10…" |
| HTML başlık+paragraf | "1: 1: 1:1:1…" |

**Veri nedeni — en ağır açık:**
1. 94.394 token kodlama verisinin tamamı **İngilizce** Python Tutorial metni.
2. Chat/SFT formatında **0 kod bloğu** var (`py_code_blocks_checked = 0`).
3. Validation'da kodlama 5 belge; JS/HTML kovasında **0 validation belgesi**.

Modelin Türkçe "kod yaz" istemine cevap verebilmesi için gereken üç sinyalin
(kod bloğu biçimi, Türkçe talimat, doğru çalışan örnek) hiçbiri veride yok.

### 3.6 Genel bilgi — 0/5

| Soru | Cevap |
|---|---|
| Türkiye'nin başkenti | "1000-10-10-10-10-10-1000000000000000000000" |
| Suyun formülü | `"sodyum" kuralına göre…` |
| Fransa'nın başkenti | "20000-2000-20-3) ve 200000…" |
| Python'u kim geliştirdi | "Kod ve platforma almak için kullanılan bir programlar…" |
| II. Dünya Savaşı yılı | "20 dakika tempolu yürüyüş iyi bir başlamak sakatlanma." |

Modelin elinde 1,05M token Türkçe vikipedi olmasına rağmen "Ankara" diyemiyor.

**Veri nedeni + kapasite:** Vikipedi metni *bilgi içerir* ama **soru-cevap eşlemesi
içermez**. Model "belgenin devamını" üretmeyi öğreniyor; "soru → tek doğru cevap"
eşlemesini görecek supervised örnek yok. Ayrıca 96,6M parametre bu bilgi hacmini
ezberlemek için küçüktür (aşağıdaki kapasite notu).

---

## 4. Kapasite notu (dürüst sınır)

Bu görev mimariyi koruyor. Ölçümler iki ayrı darboğazı ayırıyor:

| Darboğaz | Kanıt | Veriyle çözülür mü? |
|---|---|---|
| **Supervision kompozisyonu** | 16.880 chat token; 0 talimat/QA/kod örneği; 4/5 grupta 0 | **Evet** — bu raporun konusu |
| **Kapasite/ölçek** | 96,6M parametre; ilk-token entropisi düşük; çok adımlı aritmetik ve bilgi ezberi yok | **Kısmen** — daha fazla ve daha iyi hedeflenmiş veri yardım eder, ama 96,6M ile üst sınır düşüktür |

Bu yüzden hedefler gerçekçi tutulmalıdır: veri geliştirmesiyle **talimat takibi, kısa
sohbet, basit kod biçimi ve tek adımlı aritmetik** ölçülebilir biçimde iyileşebilir;
**geniş genel bilgi ve çok adımlı muhakeme** için mimari/ölçek değişikliği gerekir.
Bu raporda "MODEL READY" kararı verilmemektedir.

---

## 5. Açık öncelik tablosu

| Öncelik | Yetenek | Mevcut | Veri nedeni | Giderilebilirlik |
|---|---|---|---|---|
| P0 | Talimat takibi | 0/6 | Biçim kısıtlı örnek yok | Yüksek (veriyle) |
| P0 | Çok turlu bağlam | 0/5 | 51 belge, bilgi taşıyan senaryo yok | Yüksek (veriyle) |
| P0 | Python kodlama | 0/6 | Türkçe QA ve kod bloğu yok | Orta (veri + kapasite) |
| P1 | Matematik (tek adım) | 1–2/8 | QA çifti yok, sadece düz metin | Orta (veri + kapasite) |
| P1 | TR sohbet içeriği | 2–4/6 | Az supervision, konu dışı cevap | Orta |
| P2 | Genel bilgi | 0/5 | QA eşlemesi yok, kapasite sınırı | Düşük–orta |
| P2 | JS/HTML | 0/6 | 0 validation, 0 Türkçe örnek | Düşük |

---

## 6. Sınırlar

1. 36 istem küçük bir settir; her grup 5–8 maddelik. İstatistiksel güven aralığı
   geniştir (±1 madde büyük fark gibi görünebilir).
2. Ölçütler otomatiktir: sohbet cevabının **akıcılığını/uygunluğunu** tam ölçmez;
   yalnızca anahtar içerik, biçim, sayı ve çalışan kodu ölçer. Bu yüzden gerçek
   başarı ölçülenden **daha yüksek** olabilir, daha düşük olamaz (katı ölçüt).
3. Greedy decode kullanıldı; sampling farklı sonuç verebilir. Mevcut benchmark
   sampling'de 4/18 verdiği için sıralama değişmez.
4. Tek checkpoint ailesi karşılaştırıldı (turnstop, turnstop_best); masked/refined
   serisi bu sette ölçülmedi.
