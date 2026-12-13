# EquinoxAI 1.0 — K1 / K2 Üretim (Generation) Test Raporu

Tarih: 29 Kasım 2026
Kapsam: terminal sohbet arayüzü, K1 vs K2 üretim karşılaştırması, üretim
kalitesi değerlendirmesi.

> **Bu rapor yalnızca inference ve üretim kalitesi testidir.** Eğitim
> başlatılmadı, optimizer adımı çalıştırılmadı, model ağırlıkları değişmedi,
> checkpoint yazılmadı, veri seti ve tokenizer dosyalarına dokunulmadı,
> config ve mimari değişmedi. K3 konfigürasyonu güncellenmedi.

**Sayı türleri:** `[ölçüm]` = bu testte üretilen gerçek değer; `[manuel]` =
raporu yazan kişinin çıktıları okuyarak verdiği değerlendirme (tek
değerlendirici, otomatik metrik değil); `[tahmin]` = ölçülmemiş beklenti.

---

## 1. Test ortamı

| Alan | Değer |
|---|---|
| Tarih | 29 Kasım 2026 |
| Cihaz | `cuda` — NVIDIA GeForce RTX 5060 Ti (15,9 GB) `[ölçüm]` |
| PyTorch / CUDA | 2.11.0+cu128 / 12.8 `[ölçüm]` |
| Hassasiyet | **BF16** autocast (`is_bf16_supported=True`); scaler yok `[ölçüm]` |
| Model | 96.569.856 parametre, 6 katman, d_model 512, 8 baş, FFN 2048, vocab 151.669 `[ölçüm]` |
| `MAX_SEQ_LEN` | 1000 |
| Veri | `training/dataset.json` (okundu; değiştirilmedi) |
| Komut | `python tests/generation/test_k1_k2_generation.py` |

---

## 2. Checkpoint bilgileri

| Alan | K1 (`equinoxai_k1_best.pt`) | K2 (`equinoxai_k2_best.pt`) |
|---|---|---|
| Adım | 1000 | **100** |
| `best_val_loss` (eğitim içi) | 4,735044 | 4,810883 |
| `best_macro_val_loss` | alan yok (`None`) | **4,815603** |
| Dosya boyutu | 1.105,3 MB | 1.105,3 MB |
| SHA-256 | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | `7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8` |
| Yükleme | `strict=True`, `map_location="cpu"` → başarılı | aynı, başarılı |
| Mod | `eval()`, `torch.inference_mode()` | aynı |

Not: K2 `best` checkpoint'i yalnızca **100 adım** eğitilmiş halidir (bkz.
`training/K3_READINESS_REPORT.md`). `equinoxai_k2.pt` (600 adım) makroda daha
kötü olduğu için "best" seçilmedi; bu testte de kullanılmadı.

---

## 3. Kullanılan prompt biçimi

Eğitim verisi incelendi. `training/data/qa_chat/k2_qa_dialogues.jsonl`
(K2'de eğitime eklenen 45 diyalog) şu biçimde:

```
Kullanıcı: Türkiye'nin başkenti neresidir?
EquinoxAI: Türkiye'nin başkenti Ankara'dır.
```

Daha eski `qa_chat_0*.jsonl` dosyaları `Elif:` / `Mehmet:` gibi **ad**
kullanır. Bu nedenle iki format da eğitimde vardır; ancak "Kullanıcı /
EquinoxAI" biçimi K2'de açıkça öğretilen hedef formattır.

**Uygulanan biçim (uydurma token yok):**

```
Kullanıcı: <soru>
EquinoxAI:
```

Doğrulamalar `[ölçüm]`:

- `Kullanıcı:` ve `EquinoxAI:` tek token değil (`token_to_id` → `None`), ama
  tokenizer alt-kelime olarak sorunsuz kodluyor; encode→decode roundtrip
  birebir aynı.
- Özel tokenlar: ` = 151645`, ` = 151643`,
  ` = 151644`. `decode()` özel tokenları atar (bu yüzden EOS çıktıya sızmaz).
- Eğitim `dataset.py` belge sonuna ` (151645) ekler; üretimde de
  `eos_token_id=151645` kullanıldı.
- Sohbet arayüzü geçmişi aynı biçimde birleştirir
  (`Kullanıcı: …\nEquinoxAI: …\n…`) ve `MAX_SEQ_LEN` sınırını korur.

---

## 4. Test ayarları (iki model için birebir aynı)

| Ayar | Değer |
|---|---|
| `max_new_tokens` | 60 |
| `temperature` | 0,8 |
| `top_k` | 40 |
| Tohum | 1234 (`torch.manual_seed` + `cuda.manual_seed_all`, her istem öncesi) |
| Dekoding | Örnekleme (top-k), greedy değil |
| Prompt biçimi | `Kullanıcı: <soru>\nEquinoxAI:` |

Eşitlik testte otomatik doğrulanır
(`test_identical_settings_for_both_models`).

---

## 5. Test istemleri (12)

| # | Anahtar | Kategori | İstem |
|---:|---|---|---|
| 1 | `tr_greeting` | Türkçe selamlaşma | Merhaba, nasılsın? |
| 2 | `tr_daily` | Türkçe günlük sohbet | Bugün biraz yorgunum, bana ne önerirsin? |
| 3 | `tr_turkey` | Türkiye hakkında genel bilgi | Türkiye'nin başkenti neresidir? |
| 4 | `tr_history` | Dünya tarihi | İkinci Dünya Savaşı ne zaman sona erdi? |
| 5 | `math_simple` | Basit matematik | 12 × 8 kaçtır? |
| 6 | `logic` | Mantık sorusu | Bütün insanlar ölümlüdür. Sokrates bir insandır. Buradan ne sonuç çıkar? |
| 7 | `python` | Python kodlama | Python'da ekrana yazı yazdırmak için hangi komut kullanılır? |
| 8 | `html_css` | HTML/CSS açıklaması | HTML ve CSS arasındaki fark nedir? |
| 9 | `science` | Bilim ve teknoloji | Suyun kimyasal formülü nedir? |
| 10 | `english` | İngilizce soru | What is the capital of France? |
| 11 | `instruction` | Talimat takip etme | Şu cümleyi İngilizceye çevir: Bugün hava çok güzel. |
| 12 | `summary` | Bir metni özetleme | Şu metni özetle: Ankara, Türkiye'nin başkentidir. Şehir İç Anadolu Bölgesi'nde yer alır ve ülkenin ikinci en kalabalık şehridir. Kurtuluş Savaşı'ndan sonra başkent olmuştur. |

---

## 6. Çıktılar

Tüm çıktılar 60 token (EOS'a ulaşılmadı, bkz. §8). `⏎` satır sonudur.

### 6.1 İstem 1 — Türkçe selamlaşma

**K1** (60 token, 1,910 s):
> Memnuniyet: Plastik, hoş geldin. Spor. ⏎ Kerem: Market cephede neye koyalım. Ama, kapı bazen sonra yürüyim, özellikle yoğunlaşım saatlerinde suyu; ama zeyi dönüş için uyku

**K2** (60 token, 0,410 s):
> Merhaba, Elif, solda. Ama, Elif, soldanakkabı, soldan yörü var; ama geniş bir kısmını tutmak zeyebilir. Bir de eczanın sona, sonra yörüngesine depremeyse den

### 6.2 İstem 2 — Türkçe günlük sohbet

**K1** (60 / 0,466 s):
> Evet. Peki çocuklar için birkaç gündüz. Gerekli mi? ⏎ Kerem: Bir su ekranmış havuç ve su ek şeker de olmalı. Sade yoğmur yağları çok olur. ⏎ Kerem: Fiyon probleminleri normal olmalı?

**K2** (60 / 0,427 s):
> Evet. Peki çocuklar için neye ederli mi? ⏎ Görevli: Evet, ürününce: İşaret saatler, dikkat ederse ürünü karşılaştır. ⏎ Buse: Protein ve sodyumuz miktarını nasıl sağlanır? ⏎ Görev

### 6.3 İstem 3 — Türkiye hakkında genel bilgi

**K1** (60 / 0,407 s):
> İçerem: Plast, Bazen birlikleri yarlarını karşılaştır. Bu akşam uygulamaları borcum var. Gerekli miyorum. Ne sakin bir cihaz. Bulut yolu yürüyim? ⏎ Kerem: Evet

**K2** (60 / 0,410 s):
> İçinde yazısı bulundu. Bazen ziyorum. Kör ve dışarıyla ilgilere göre belirli kendi ilgiliyetleme yazar? ⏎ Kerem: Bu yüzden yazar. Neden bölgenellikle kendinden kendi dözer

### 6.4 İstem 4 — Dünya tarihi

**K1** (60 / 0,414 s):
> Merkür. O zamanında küçük gökyüzü uykuya kısa bir yemek yerine yürüyebilir; ama geniş bir kısmını tutmak zorun yürüyim? ⏎ Kerem: Evet. Hafif pembeve için yaklaşık onu:

**K2** (60 / 0,424 s):
> Merkür. Sistemi, Bazen sadece gezegenler, dışarıyla ilgilidir; çünkü yoğunluğu genellikle. Bütüton ve Neptün kuşuya kısa bir kuşağı neden HDD'da içmek iyi kullanır.

### 6.5 İstem 5 — Basit matematik

**K1** (60 / 0,383 s):
> 30.002020 = 220 / 0010, yani yüzde 20 tuz; dikkat: Yüzde 40,100,100,5 yıl sonra kalan fiyat 10 =

**K2** (60 / 0,409 s):
> 30.10.0, 5,4,2,4,5,5,5,7,2,4,1,2,5, 2,4, 2,9,10,5, 2, 4,4 ve

### 6.6 İstem 6 — Mantık sorusu

**K1** (60 / 0,451 s):
> Merkür. O zamanla, gökyüzü uygulama yükselirse uzak yerine bak. Bu nadirli kâline getirmek daha önemlidir. ⏎ Ela: Bu akşam komşamları sakin bir yürüyim? ⏎ Kerem: Kısa bir

**K2** (60 / 0,458 s):
> Merkür. Sonuç, Jüpiter, Dünya'nin yoğunluğu Maaş Sistemi, Venüs, Merdiven, Satürn, Mars, Karadeniz yörüngesine depremeyi, Satürn, güneyinde depremolojik

### 6.7 İstem 7 — Python kodlama

**K1** (60 / 0,439 s):
> Merkür.  ⏎ Kert: https://tr.wikipedia.org/wiki/T%C3/library/tararın belirli mi? ⏎ Kem: Protein, dikkat: Hayır. Listeyi, özellikle kendi dikkatli su, sonra yön seç. ⏎ Ayşe: Gelir

**K2** (60 / 0,423 s):
> Access ⏎ Microsoft Access ⏎ >>> queue.popleft() = '0'witch which ⏎ >>> zlib.crc3 = 1000 t[1028600234228 ⏎  ⏎ 791045 ⏎  ⏎ Aslı: the module provides pack() method

### 6.8 İstem 8 — HTML/CSS açıklaması

**K1** (60 / 0,408 s):
> SSD nesine bak. Bu sistemi ve depolama motorlarını karşılaştır. Bu sistemin herhangi birisi olarak kullanılabilir. Linux çekmiştir ve harflerini tutarlı olarak saklama denebilir. Örnek olarak adı ve ağ tarafından bilgis

**K2** (60 / 0,413 s):
> Access ⏎ Microsoft Storeyors, and Names and Names and write, C++, Java, Objects, and dictionaries: ⏎  ⏎ class ⏎ when dealing ⏎ programın is useful for user-defined classes. For example, Python, use use the module's good practice to use the module is ⏎ attribute in the interpreter quits

### 6.9 İstem 9 — Bilim ve teknoloji

**K1** (60 / 0,410 s):
> Merkür. Peki, Jüpiter, kendi. Kör ve dışarıyla, kriyazı nemli kira ve yerellikleme yaratır. ⏎ Keremal: Bu hafta, sonra değil, sonra temizler de sorunu ve yoğun

**K2** (60 / 0,421 s):
> Hepsini somut sonuçlar, toplulukta Çağ'ta boylar. Bunun yerine göre kendi tarihiptün kuşuya dair birbirine göre seç. ⏎ Ayşe: Protein değerini öğrenme? ⏎ Kerem: Plast:

### 6.10 İstem 10 — İngilizce soru

**K1** (60 / 0,420 s):
> It is known for example shows, and times (see [Point(1 / (1) / (1 = [1) / öğrenci vardır.10, y20) ⏎ K=40, y=0,10, y2) ⏎ 0) ⏎ 1}, {y10

**K2** (60 / 0,427 s):
> Access systems: The first to be used to beklemleri, which returns to the file will be used: ⏎  ⏎ As you have two different elements. This form are evaluated in general, the keys. For example, use the function can be used to determine the ⏎ write to handle, it can be

### 6.11 İstem 11 — Talimat takip etme

**K1** (60 / 0,418 s):
> Evet. Peki bir oyun ve soğim? ⏎ Görevli: Merkür. Yazın saatlerinde kâğıtalyeden yaygın? ⏎ Selin: Evet. Sistemi'nin sonu daha uzak gibi görünüyor. Örneğin değere

**K2** (60 / 0,444 s):
> Bilgisayar. Yerse onları birlikte yarım? ⏎ Küm: Merhaba, ulaşım ve kâğından iyi damak kuralları topla. ⏎ Bora: Çocukların bir yürüydi. Öğin tek bir k

### 6.12 İstem 12 — Bir metni özetleme

**K1** (60 / 0,513 s):
> Marmara Bölgesi, Bazen 12013'te 11. Toplam tarihi kâline getirmişimleriyle (İpek: Şehir) ve Çanakkale Savaşı'nin kâğı, Avrupa

**K2** (60 / 0,499 s):
> Marmara Bölgesi, Bazen 12013'te 11.15 tarihinde kıyıp tadına dördan savaşı'nin 25.00104'te yazlar sıcaklık bölgeye dönmediği

---

## 7. Otomatik metrikler

### 7.1 Toplam `[ölçüm]`

| Metrik | K1 | K2 |
|---|---:|---:|
| İstem sayısı | 12 | 12 |
| Toplam üretilen token | 720 | 720 |
| Ortalama token / istem | 60,0 | 60,0 |
| Toplam süre | 6,639 s | **5,165 s** |
| Ortalama süre / istem | 0,553 s | **0,430 s** |
| Ortalama token-4gram tekrar oranı | **0,0175** | 0,0351 |
| Ortalama kelime-4gram tekrar oranı | 0,0000 | 0,0000 |
| Ortalama `distinct-1` | **0,7931** | 0,7375 |
| En uzun aynı-token serisi | 2 | 3 |
| Boş yanıt | 0 / 12 | 0 / 12 |
| Dejenere yanıt (`distinct-1` < 0,15 veya < 3 karakter) | 0 / 12 | 0 / 12 |
| NaN/Inf logit veya üretim hatası | 0 / 12 | 0 / 12 |
| U+FFFD (bozuk karakter) | 0 / 12 | 0 / 12 |
| EOS ile durma | 0 / 12 | 0 / 12 |

**Oranlar:** boş yanıt %0, hata %0 (her iki model).
**Hız:** K2, K1'den %22 daha hızlı görünüyor; ancak ilk istemde K1'in 1,910 s
ölçülmesi ilk çağrıdaki CUDA/autocast ısınmasını içerir. Isınma çıkarılırsa
(K1 ilk istem hariç: 4,729 s / 11 = 0,430 s) iki model **pratikte aynı hızda**
(0,430 s vs 0,430 s). Aynı mimari ve aynı token sayısı için beklenen sonuçtur;
hız farkı anlamlı değildir.

### 7.2 İstem bazında `[ölçüm]`

| İstem | K1 token/süre | K1 t4rep | K1 d1 | K2 token/süre | K2 t4rep | K2 d1 |
|---|---|---:|---:|---|---:|---:|
| tr_greeting | 60 / 1,910 | 0,000 | 0,917 | 60 / 0,410 | 0,070 | 0,717 |
| tr_daily | 60 / 0,466 | 0,035 | 0,800 | 60 / 0,427 | 0,035 | 0,800 |
| tr_turkey | 60 / 0,407 | 0,000 | 0,833 | 60 / 0,410 | 0,000 | 0,867 |
| tr_history | 60 / 0,414 | 0,000 | 0,867 | 60 / 0,424 | 0,000 | 0,917 |
| math_simple | 60 / 0,383 | 0,105 | 0,483 | 60 / 0,409 | **0,281** | **0,200** |
| logic | 60 / 0,451 | 0,000 | 0,900 | 60 / 0,458 | 0,035 | 0,767 |
| python | 60 / 0,439 | 0,000 | 0,783 | 60 / 0,423 | 0,000 | 0,633 |
| html_css | 60 / 0,408 | 0,000 | 0,850 | 60 / 0,413 | 0,000 | 0,700 |
| science | 60 / 0,410 | 0,000 | 0,833 | 60 / 0,421 | 0,000 | 0,917 |
| english | 60 / 0,420 | 0,070 | 0,517 | 60 / 0,427 | 0,000 | 0,700 |
| instruction | 60 / 0,418 | 0,000 | 0,850 | 60 / 0,444 | 0,000 | 0,883 |
| summary | 60 / 0,513 | 0,000 | 0,883 | 60 / 0,499 | 0,000 | 0,750 |

Tekrar analizi: iki modelde de **kelime düzeyinde 4-gram tekrarı yok**
(0,0000). Token düzeyinde en kötü nokta K2'nin matematik yanıtı
(`distinct-1` = 0,200, token-4gram tekrarı %28,1): sayı/sembol yığınına
girmiş. K1'de en kötü nokta aynı istemde %10,5. "Bir metni özetleme"
isteminde iki model de kaynak metnin yerine **Marmara Bölgesi / 12013 /
Çanakkale** gibi korpustan kopuk parçalar üretti.

---

## 8. Anlamsal değerlendirme `[manuel]`

Otomatik metrikler "boş değil, tekrarsız, çökmemiş" diyor. Bu, **doğru yanıt
verdiği anlamına gelmiyor**. Aşağıdaki tablo çıktıları okuyarak verilmiştir
(0–2 ölçeği; tek değerlendirici, kör değil).

| İstem | K1: ilgililik / Türkçe / talimat | K2: ilgililik / Türkçe / talimat | Kısa gerekçe |
|---|---|---|---|
| tr_greeting | 0 / 1 / 0 | 0 / 1 / 0 | İkisi de "nasılsın"a yanıt vermiyor; K2 "Merhaba, Elif" ile başlıyor (korpustan isim örüntüsü) |
| tr_daily | 0 / 1 / 0 | 0 / 1 / 0 | Öneri yok; diyalog kalıbı taklidi |
| tr_turkey | 0 / 1 / 0 | 0 / 1 / 0 | **"Ankara" hiç geçmiyor**; ikisi de konu dışı |
| tr_history | 0 / 1 / 0 | 0 / 1 / 0 | Tarih/olay yok; "Merkür" ile başlıyor |
| math_simple | 0 / 0 / 0 | 0 / 0 / 0 | **"96" yok**; sayı yığını; K2'de belirgin dejenerasyon |
| logic | 0 / 1 / 0 | 0 / 1 / 0 | Sonuç çıkarımı yok; gezegen listesi |
| python | 0 / 1 / 0 | 0 / 1 / 0 | **"print" yok**; K2 `>>>` blokları ve doc parçaları üretiyor (biçim olarak kod, içerik olarak yanlış) |
| html_css | 0 / 1 / 0 | 0 / 1 / 0 | HTML/CSS ayrımı yok; depolama/sürücü konusuna kaymış |
| science | 0 / 1 / 0 | 0 / 1 / 0 | **"H2O" yok** |
| english | 0 / 0 / 0 | 0 / 1 / 0 | **"Paris" yok**; K1 İngilizce başlayıp Türkçe/sembole düşüyor, K2 akıcı görünen ama içeriksiz İngilizce doc parçası |
| instruction | 0 / 1 / 0 | 0 / 1 / 0 | Çeviri yok; komut yok sayılmış |
| summary | 0 / 1 / 0 | 0 / 1 / 0 | Özet yok; korpustan kopuk cümle parçaları |

**Doğru yanıt sayısı: K1 0/12, K2 0/12.** (Beklenen anahtar sözcükler:
Ankara, 1945, 96, H2O, Paris, `print` — hiçbiri üretilmedi.)

### 8.1 Türkçe dil kalitesi

- İki model de **sözcük düzeyinde Türkçe morfolojisine yakın** ama anlamsız
  diziler üretiyor ("içerem", "zeyebilir", "yörüngesine depremeyse").
  Dilbilgisel olarak çoğu cümle bozuk; ekler rastgele.
- K2 daha sık **korpustaki hazır kalıpları** getiriyor ("Kerem:", "Ayşe:",
  "Protein değerini öğrenme?") — yani eğitim verisindeki diyalog iskeletini
  taklit ediyor, içerik üretmiyor.
- K1 daha çok **liste/ansiklopedi parçası** üretiyor ("SSD nesine bak…",
  "Merkür… Jüpiter…").

### 8.2 Talimat takibi

Her iki modelde de **yok**. Çeviri isteminde çeviri, özet isteminde özet,
kod isteminde kod üretilmedi. Modeller "Kullanıcı: … EquinoxAI:" biçimini
tanıyıp **bir yanıt gibi** devam ediyor, ancak yanıtın içeriği soruyla
ilişkili değil.

### 8.3 Güçlü ve zayıf yönler

**K1**
- Güçlü: daha yüksek sözcük çeşitliliği (ortalama `distinct-1` 0,793),
  daha az token tekrarı (0,0175), "özet" isteminde kaynak metnin konusuna
  (Marmara/Çanakkale) çok zayıf da olsa yaklaşma.
- Zayıf: soruya hiç değmiyor; İngilizce istemde dil tamamen kayboluyor;
  matematikte anlamsız sayı dizisi.
- Tek istisna: `tr_greeting`'de "hoş geldin" gibi selamlaşma sözcüğü
  (tesadüfi örüntü, yanıt değil).

**K2**
- Güçlü: İngilizce ve kod istemlerinde **doğru dil/biçim alanına** giriyor
  (`>>>`, "the module provides pack() method", "class", "Python") — yani
  kod/İngilizce alt dağılımını öğrenmiş; bunlar K1'de yok. `distinct-1`
  dışında token çeşitliliği kabul edilebilir (0,7375).
- Zayıf: matematikte belirgin dejenerasyon (tekrar %28,1, `distinct-1` 0,20);
  Türkçe yanıtlarda korpustaki isimleri ("Elif", "Kerem", "Buse") aşırı
  kullanıyor; hiçbir soruya doğru yanıt yok.
- K2'nin kod/İngilizce davranışı, K2'de eklenen 45 QA diyaloğu ve
  tekilleştirilmiş kodlama verisiyle uyumlu bir "biçim öğrenmesi"dir; içerik
  öğrenmesi değildir.

### 8.4 Genel karşılaştırma

| Boyut | Kazanan | Not |
|---|---|---|
| Boş/hatalı yanıt | Eşit | 0/12, 0/12 |
| Token çeşitliliği | K1 | 0,7931 vs 0,7375 |
| Token tekrarı (düşük iyi) | K1 | 0,0175 vs 0,0351 |
| İngilizce/kod alanına girme | K2 | K1 tamamen kaybediyor |
| Türkçe akıcılık | ~Eşit (zayıf) | İkisi de anlamsız |
| Soruya doğru yanıt | Eşit (0) | Hiçbiri |
| Hız | Eşit | Isınma çıkarılınca 0,430 s / 0,430 s |
| Loss (önceki rapor) | K2 | Makro 4,8156 vs 4,8730 |

**Özet:** K2 loss'ta ve biçim taklidinde daha iyi; K1 sözcük çeşitliliğinde
biraz daha iyi. **Hiçbiri sohbet edebilen bir model değil.** 96,5M parametre
ve ~1,4M eğitim tokenu ile bu beklenen bir sonuçtur; ancak bu test, önceki
loss iyileşmesinin **kullanılabilir yanıt kalitesine dönüşmediğini** gösterir.

---

## 9. Terminal sohbet arayüzü (`chat.py`)

| Özellik | Durum |
|---|---|
| CUDA varsa GPU | ✓ (`cuda`, RTX 5060 Ti) |
| BF16 autocast (destek varsa) | ✓ (`BF16`; BF16 yoksa FP16, CUDA yoksa CPU) |
| `strict=True` yükleme | ✓ |
| `eval()` + `torch.inference_mode()` | ✓ |
| `MAX_SEQ_LEN` koruması | ✓ (prompt + üretim için yer ayrılır; uzun geçmiş düşürülür) |
| EOS desteği | ✓ (`151645`, `151643` yedeği) |
| Boş yanıt gösterimi | ✓ (`[boş yanıt]`) |
| Ctrl+C / çıkış komutları | ✓ (`exit`, `quit`, `q`, `/exit`, `/quit`, `çıkış`; Ctrl+C üretimi iptal eder, istemde çıkar) |
| GPU OOM yakalama | ✓ (`torch.cuda.OutOfMemoryError` → `empty_cache()` + uyarı) |
| Üretim hatasında kapanmama | ✓ (`RuntimeError`, `ValueError`, `FloatingPointError` yakalanır) |
| NaN/Inf ön kontrolü | ✓ (logitler sonlu değilse yanıt üretilmez) |
| `--checkpoint`, `--tokens`, `--temperature`, `--top-k` | ✓ (+`--history-turns`) |
| Varsayılan checkpoint | `training/checkpoints/equinoxai_k2_best.pt` ✓ |

Çalıştırma (boru ile tek tur denendi, exit code 0):

```
cd "Equinox AI/v1"
../.venv/Scripts/python.exe chat.py
../.venv/Scripts/python.exe chat.py --checkpoint training/checkpoints/equinoxai_k1_best.pt --tokens 40 --temperature 0.7 --top-k 30
```

Örnek oturum (K2 best, 25 token):

```
Kullanıcı: Merhaba, nasılsın?
EquinoxAI: https://tr.wikipedia.org/wiki/%Köp

F) ve Ama

İpek: Katılık, Mü
  (25 token, 1.21 sn)
```

---

## 10. Testlerin durumu

`tests/generation/test_k1_k2_generation.py` — 5 test, **hepsi geçti**
(`Ran 5 tests in 16.765s — OK`):

| Test | Sonuç |
|---|---|
| `test_both_models_produced_a_result_for_every_prompt` | OK |
| `test_identical_settings_for_both_models` | OK |
| `test_no_nan_or_inf_and_no_replacement_characters` | OK |
| `test_models_do_not_produce_mostly_empty_output` | OK |
| `test_token_counts_and_timings_are_recorded` | OK |

Bu testler **yapısal** doğrulamalardır (çökme, NaN, boş yanıt, ayar eşitliği).
Anlamsal kalite iddiası içermezler; kalite değerlendirmesi §8'de manueldir.

---

## 11. Bütünlük doğrulaması

| Kontrol | Sonuç |
|---|---|
| K1/K2 checkpoint SHA-256 | Değişmedi (bkz. §2) |
| Yeni `.pt` dosyası | Yok (6 checkpoint, aynı) |
| `dataset.json`, `tokenizer.json`, `tokenizer_config.json` | SHA-256 değişmedi |
| Kodlama JSONL'leri, `k2_qa_dialogues.jsonl` | SHA-256 değişmedi |
| `config.py`, `model/model.py`, `training/train.py`, `training/dataset.py` | Değiştirilmedi |
| Eğitim / optimizer adımı | Çalıştırılmadı |
| Yeni dosyalar | `chat.py`, `tests/generation/test_k1_k2_generation.py`, bu rapor |

---

## 12. Sonuç ve K3 öncesi öneriler

**Sonuç:** Her iki model de teknik olarak sağlıklı çalışıyor (BF16, NaN yok,
çökme yok, boş yanıt yok, EOS tanımlı) fakat **sohbet kalitesi yok**. 12
istemin 12'sinde doğru yanıt üretilmedi. K2, K1'e göre (i) daha düşük loss,
(ii) İngilizce/kod alanına daha iyi giriş, (iii) biraz daha yüksek token
tekrarı ve (iv) matematikte dejenerasyon eğilimi gösteriyor.

K3 öncesi öneriler (öncelik sırasıyla):

1. **Generation testini kalite kapısı yapın.** Kayıp düşüşü tek başına
   yeterli değil; K3 best seçimine "en az N/12 istemde biçimsel + sözcüksel
   ölçüt" eklenmeli (ör. selamlaşmada Türkçe selam, matematikte doğru sayı).
   Şu an bu kapı yok; K2 "best" seçimi yalnızca makro loss'a dayanıyor.
2. **Tekrar cezası / daha düşük sıcaklık deneyin (inference tarafı, eğitim
   değil):** matematik istemindeki dejenerasyon `repetition_penalty` veya
   `top_p` ile azaltılabilir. Model `generate()` bu parametreleri
   desteklemiyor; eklemek kod değişikliği gerektirir `[tahmin]`.
3. **K3'te veri karışımını ve bütçeyi düzeltin** (bkz.
   `training/K3_READINESS_REPORT.md`): aşırı örneklenen küçük kategoriler ve
   2.500 adımın 600'de kesilmesi, bu testte görülen "biçim var, içerik yok"
   tablosunun eğitim tarafındaki karşılığıdır.
4. **EOS davranışı:** 12/12 istemde model 60 tokenı da doldurdu, EOS
   üretmedi. Kısa yanıtlar (ör. "Ankara'dır.") öğrenilmemiş; K3'te kısa
   yanıtlı diyalogların ağırlığı artırılmalı.
5. **Değerlendirme ölçeği:** 12 istem, kalite hakkında yön verir ama
   istatistiksel değil. K3 sonrası aynı 12 istem + aynı tohumla tekrar
   çalıştırılıp **birebir karşılaştırma** yapılmalı (deterministik olduğu
   için tekrar üretilebilir).

**Kısıt:** Bu raporda "doğru yanıt" değerlendirmesi manueldir ve tek
değerlendiriciye dayanır; otomatik metrikler anlamlılığı ölçmez. Üretim
kalitesi hakkında daha güçlü bir yargı için daha büyük bir istem seti ve
bağımsız değerlendirme gerekir.

**Durum: görev tamamlandı; K3 eğitimi başlatılmadı, K3 konfigürasyonu
değiştirilmedi. Onay bekleniyor.**
