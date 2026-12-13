# EquinoxAI — K3 Failure Analysis

**Checkpoint:** `training/checkpoints/equinoxai_k3_refined.pt` — adım 900
**SHA-256 (ilk 16):** `ee3c5e3a1839f440` (analiz boyunca değişmedi)
**Değerlendirme:** `training/k3_prep/final_quality_evaluation.json` (60 test, raw 4/60, sampling 5/60)
**Tarih:** 30 Kasım 2026
**Kural:** Analiz salt okunurdur. Eğitim başlatılmadı, checkpoint değiştirilmedi, kaynak kod değiştirilmedi, veri eklenmedi, mimari değiştirilmedi.

---

## 1. Yönetici özeti

K3 Refined'in sohbet üretememesinin **tek bir belirleyici teknik nedeni** var ve bu bir veri/kapasite sorunu değil, **eğitim ile çıkarım arasındaki tokenizasyon uyumsuzluğu**:

> `training/chat_format.py` istemi `"EquinoxAI: "` (sonda boşluk) olarak kuruyor. Eğitimde bu boşluk her zaman cevabın ilk kelimesine yapışır (`"ĠMer"`), ama çıkarımda yapışacak kelime olmadığı için **tek başına boşluk tokenı (id 220)** olarak kalıyor. Bu token eğitim korpusunda 19.735 kez geçiyor ve **%92,6'sında arkasından rakam geliyor**. Model de tam olarak bunu yapıyor: sohbet isteminde ilk token dağılımının **%96,1'i rakam**.

Sonuç: her cevap rakamla başlıyor (`"2. yüze…"`, `"4. yüzyılın sonunda…"`, `"2.0.00. URL: …"`). 60 testin **59'unda raw, 59'unda sampling** cevabın ilk karakteri rakam. İlk rakamdan sonra model, veri karışımı gereği Vikipedi/madde moduna geçiyor: tarih, "URL:", "CC BY-SA 4.0", "Wayback Machine", üçüncü şahıs senaryo isimleri ("Selin:", "Görevli:").

Bunu **üç ayrı kanıtla** doğruladım:

| Test | Sonuç |
|---|---|
| İstem `"…EquinoxAI: "` (sonda boşluk) | rakam kütlesi **0,9608**; ilk 5 token `2,1,3,4,5` |
| İstem `"…EquinoxAI:"` (boşluksuz) | rakam kütlesi **0,0002**; ilk tokenlar `Ġ"`, `ĠMer`, `ĠA` |
| Korpusda 220'den sonra gelen tokenlar | **%92,55 rakam** (18.262 / 19.735) |

Bu hata üç checkpoint'te de aynı: `equinoxai_k3.pt` %97,3 · `refined` %96,1 · `refined_best` %93,1. Yani refinement'ın ya da overfitting'in sonucu değil; **K3 tamamlandığında yapısal olarak yerleşmiş**.

Bunun arkasında ikinci bir katman var: gerçek sohbet verisi toplam korpusun **%0,447'si** (7.100 token, 132 asistan cevabı) ve `qa_chat` kategorisinin **%74,8'i** çıkarım formatında değil (üçüncü şahıs "Elif:/Mehmet:" senaryoları). Yani modelin sohbet priorı, rakam priorının yanında yok denecek kadar zayıf.

**Öncelikli düzeltme:** istem sonundaki boşluğu kaldırmak (tek satır), ardından sohbet verisini format olarak birleştirip hacmini en az 10 katına çıkarmak, `Kaynak/Lisans/URL` başlıklarını ve kullanıcı satırlarını loss'tan çıkarmak.

---

## 2. Kapsam ve yöntem

### 2.1 İncelenen dosyalar

| Alan | Dosya |
|---|---|
| Mimari / üretim | `model/model.py` (`EquinoxAI.forward`, `generate`, `_apply_repetition_penalty`, `_ban_repeated_ngrams`) |
| Veri | `training/dataset.py` (`CategoryDataset`, `_sample_window`, `sample_batch`, `validation_windows`) |
| Eğitim | `training/train.py` (loss, early stopping, `--init-from`, benchmark) |
| Format | `training/chat_format.py` (`USER_PREFIX`, `ASSISTANT_PREFIX`, `build_prompt`, `encode_prompt`, `eos_token_id`) |
| Hiperparametre | `config.py` |
| Tokenizer | `tokenizer/tokenizer_config.json`, `tokenizer.py` |
| Veri manifesti | `training/dataset.json` (935 belge, 7 kategori) |
| Geçmiş | `training/stage_reports/*.json`, `training/k3_prep/k3_refined_train.log` |
| Değerlendirme | `training/k3_prep/final_quality_evaluation.json` / `.md` |

### 2.2 Üretilen salt-okunur ölçüm betikleri

Hepsi yalnızca okur; token cache'i `tempfile.mkdtemp()` altında tutar, proje içine yazmaz.

| Betik | Çıktı | Ne ölçüyor |
|---|---|---|
| `k3_failure_analysis.py` | `k3_failure_analysis.json` | Tokenizer, korpus, split/boundary, model logitleri, eğitim geçmişi |
| `k3_format_probe.py` | `k3_format_probe.json` | Başlık kirliliği, format içi/dışı sohbet |
| `k3_logit_probe.py` | `k3_logit_probe.json` | 6 farklı istemde top-10, entropi, EOS, rakam kütlesi |
| `k3_degeneracy_probe.py` | `k3_degeneracy_probe.json` | Gerçek validation penceresinde konum bazlı doğruluk, embedding normları, uzun bağlam |
| `k3_ngram_probe.py` | `k3_ngram_probe.json` | Prefix sıklığı, 220'den sonra gelen token dağılımı |
| `k3_space_digit_probe.py` | `k3_space_digit_probe.json` | 220→rakam geçişlerinin kategori dağılımı ve örnekleri |
| `k3_reply_start_probe.py` | `k3_reply_start_probe.json` | `EquinoxAI:` sonrası gerçek devam tokenları |
| `k3_best_ckpt_probe.py` | — | Aynı çöküşün K3 / best / son checkpoint'te karşılaştırması |

### 2.3 Ölçüm ortamı

`python` (proje venv'i), CUDA, BF16, `MAX_SEQ_LEN=1000`. Tüm ileri geçişler `torch.inference_mode()` ve `model.eval()` ile yapıldı.

---

## 3. Kök neden zinciri

```
chat_format.ASSISTANT_PREFIX = "EquinoxAI: "        (sonda boşluk)
        │
        ├── EĞİTİM: metin "EquinoxAI: Merhaba" olarak tokenize edilir
        │            → [..., 25(":"), 8755("ĠMer"), ...]
        │            boşluk cevabın ilk kelimesine yapışır; 220 ÜRETİLMEZ
        │
        └── ÇIKARIM: istem "EquinoxAI: " olarak tokenize edilir
                     → [..., 25(":"), 220("Ġ")]
                     yapışacak kelime yok; 220 tek başına kalır
                             │
                             ▼
        Korpus istatistiği: 220'den sonra %92,55 rakam
        (çünkü " kelime" tek tokena birleşir, " rakam" birleşemez:
         " 2026" → [220, 17, 15, 17, 21])
                             │
                             ▼
        Model ilk token olarak 2/1/3/4/5 üretir  (rakam kütlesi %96,1)
                             │
                             ▼
        Ardından Vikipedi/madde priorı devreye girer:
        "4. yüzyılın sonunda…", "2.0.00. URL: …", "CC BY-SA 4.0"
        + sohbet formatı kirliliği: "Selin:", "Görevli:", "Kullanıcı:"
```

Kanıtın en net hali, aynı istemin son tokenını değiştirmek:

| İstem sonu | Rakam kütlesi | İlk 3 token |
|---|---|---|
| `…EquinoxAI: ` (220) | 0,9608 | `2` (0,221), `1` (0,198), `3` (0,195) |
| `…EquinoxAI:` (25) | 0,0002 | `Ġ"` (0,128), `ĠMer` (0,088), `ĠA` (0,073) |

Tek bir boşluk tokenı, çıktıyı tamamen değiştiriyor. Bu, "model küçük, veri az" açıklamasıyla kapanabilecek bir davranış değil; **deterministik bir istem hatası**.

---

## 4. Bulgular

Her bulgu şu başlıklarla verilmiştir: **Kanıt**, **İlgili dosya/fonksiyon**, **Etki**, **Kesin hata mı / olası neden mi**, **Önerilen düzeltme**, **Öncelik**.

---

### F-01 — İstem sonundaki tek başına boşluk tokenı (id 220) · **P0**

**Kanıt**

1. `tok.encode("EquinoxAI: ")` → `[24509, 3313, 14673, 40, 25, 220]`; son token `Ġ` (id 220).
2. `tok.encode("EquinoxAI: Merhaba")` → `[…, 25, 8755("ĠMer"), 10573, 64]`. Eğitimde boşluk kelimeye yapışıyor; 220 yok.
3. Korpusda `EquinoxAI:` sonrası 132 cevap var. Bunların **120'sinde** sonraki token birleşik `Ġ<kelime>`; yalnızca **12'sinde** 220 var ve bu 12'nin **tamamında** 220'den sonra rakam geliyor (`1,5,4,9,2,7,3`).
4. Korpus genelinde 220 → sonraki token: `1` %40,21 · `2` %21,28 · `4` %8,04 · `3` %6,39 · `5` %3,85 · `6` %3,10 · `9` %2,76 · `7` %2,68 · `8` %2,57 · `0` %1,67 → **toplam %92,55 rakam**.
5. Model çıktısı: istem 220 ile biterse rakam kütlesi 0,9608; 25 ile biterse 0,0002. Üç checkpoint'te de aynı (K3 %97,33 · refined %96,08 · refined_best %93,05).
6. 60 testin **59/60 raw** ve **59/60 sampling** cevabı rakamla başlıyor. Örnekler: `"2. yüze, birazdan…"`, `"4. yüzyılın sonunda…"`, `"2.0.00. URL: …"`.

**İlgili dosya/fonksiyon**
`training/chat_format.py` → `ASSISTANT_PREFIX = "EquinoxAI: "`, `build_prompt()`, `encode_prompt()`. Çağıran: `training/k3_prep/final_quality_evaluation.py::run_generation`.

**Etki**
Cevapların ilk tokenı deterministik olarak rakam oluyor. Model daha ilk adımda sohbet bağlamından çıkıp sayı/madde bağlamına giriyor; ardından gelen tüm metin bu bağlamın devamı oluyor. Tek başına bu hata, "kullanılabilir sohbet çıktısı üretememe"nin ana nedenidir.

**Kesin hata mı?**
**Kesin hata.** Eğitim ve çıkarım farklı token dizisi kullanıyor; bu, nedensellik zinciriyle ölçülmüş bir uyumsuzluk.

**Önerilen düzeltme**
İstem sonundaki boşluğu kaldır: `ASSISTANT_PREFIX = "EquinoxAI:"` ve istemi burada bitir. Modelin ilk tokenı `ĠMer` gibi birleşik token olur — bu, eğitimdeki dizinin aynısıdır. Üretilen metinde baştaki boşluk kalırsa çıktıda `lstrip()` uygula.
Ek koruma: `build_prompt()` sonunda `assert ids[-1] != tok.encode(" ")[0]` ve `assert ids == tok.encode(training_text)[:len(ids)]` biçiminde bir regresyon testi.
Alternatif (daha maliyetli): cevap metnini ayrı tokenize edip ilk tokenı zorla `"Ġ"+kelime` yapmak; gerek yok, birinci çözüm yeterli.

**Öncelik:** **P0 — bu düzeltilmeden yapılan hiçbir eğitim sohbet çıktısı veremez.**

---

### F-02 — Sohbet verisi hem çok az hem format olarak parçalı · **P0**

**Kanıt**

| Ölçüm | Değer |
|---|---|
| Toplam korpus | 1.589.975 token + 935 EOS = 1.590.910 |
| `Kullanıcı:` + `EquinoxAI:` içeren belge | 108 belge / **7.100 token** |
| Bu verinin korpustaki payı | **%0,447** |
| Toplam asistan cevabı | **132** (1.000 tokenda 0,083) |
| Yalnızca K3'te yazılan diyaloglar | 55 diyalog / 3.599 token = **%0,226** |
| `qa_chat` kategorisi | 28.181 token = %1,77 |
| `qa_chat` içinde çıkarım formatında olan | 7.100 token (**%25,2**) |
| `qa_chat` içinde üçüncü şahıs senaryo | 21.081 token (**%74,8**) |

`qa_chat_01.jsonl` … `qa_chat_08.jsonl` (32 belge, 21.081 token) şu formatta:

```
Kaynak: EquinoxAI proje içi üretilmiş eğitim diyaloğu. Lisans: Proje içi özgün içerik.

Elif: Merhaba, ben Elif. Bu mahalleye yeni taşındım…
Mehmet: Merhaba Elif, hoş geldin…
```

Bu, çıkarımda kullanılan `Kullanıcı:/EquinoxAI:` formatı değil. Model bu belgelerden "isim: replik" senaryo biçimini öğreniyor. Üretimde tam olarak bu görülüyor: `"Selin: Evet. Sınav notlarım?"`, `"Görevli: Evet…"`, `"Burak: Peki çocuklar için…"`, `"Hasta: 3.0.0 dakika…"`.

**İlgili dosya/fonksiyon**
`training/dataset.json` (qa_chat kaynakları), `training/data/qa_chat/qa_chat_01..08.jsonl`, `config.TRAIN_CATEGORY_WEIGHTS["qa_chat"]=0.057268`, `training/dataset.py::sample_batch`.

**Etki**
İlk token düzeltilse bile modelin elinde "kullanıcı sorusuna asistan cevabı" için yalnızca 132 örnek var. Bu, 96,6M parametreli bir modelde format öğrenmek için yetersiz; model en güçlü priora (Vikipedi madde metni) düşüyor. Ayrıca kategori ağırlığı %5,7 olsa da bu ağırlığın %74,8'i yanlış formatta harcanıyor.

**Kesin hata mı?**
**Kesin veri sorunu** (ölçülmüş). Etkinin büyüklüğü, F-01 düzeltildikten sonra yapılacak bir A/B ile kesinleşir; ancak 132 örnekle sohbet davranışı öğrenilemeyeceği açıktır.

**Önerilen düzeltme**
1. `qa_chat_01..08` belgelerini `Kullanıcı:/EquinoxAI:` formatına dönüştür (isimleri kullanıcı/asistan repliklerine map ederek) ya da eğitimden çıkar.
2. Sohbet verisini en az **80.000–150.000 token** (korpusun %5–10'u), **≥3.000–5.000 asistan cevabı** olacak şekilde genişlet.
3. Tekrar eden/şablon cevapları ayıkla; cevap uzunluğu dağılımını çeşitlendir (2–120 token).
4. Kategori ağırlığını gerçek token payıyla uyumlu tut; %5,7 ağırlık, %0,45 gerçek pay için bile düşük.

**Öncelik:** **P0** (F-01 ile birlikte, K4'ün asıl gündemi).

---

### F-03 — `Kaynak: … Lisans: … URL: …` başlıkları hedef metin olarak eğitiliyor · **P1**

**Kanıt**

| Ölçüm | Değer |
|---|---|
| `Kaynak:` ile başlayan belge | **827 / 935 (%88,4)** |
| Bu başlıkların token hacmi | **36.069 token (%2,27)** |
| URL/http içeren belge | 775 |
| "Wayback Machine" içeren belge | 83 |
| Başlıkların kategori dağılımı | TR 202, science 184, English 258, technical 92, coding 39, qa_chat 32, math 20 |

Başlık biçimi:

```
Kaynak: Vikipedi (Türkçe), özgür ansiklopedi. Lisans: CC BY-SA 4.0. URL: https://tr.wikipedia.org/wiki/Türkiye

Türkiye, resmî adıyla Türkiye Cumhuriyeti…
```

Model bunları birebir üretiyor:
- `"EquinoxAI: CC BY-SA 4.0.0.00. URL: yazılarafta…"`
- `"2.0.00. URL: 5 dakika tempolu yürüyüş…"`
- raw: 1 kez `URL:` + 3 kez `Wayback Machine`; sampling: 6 kez `URL:` (Wayback yok).

**İlgili dosya/fonksiyon**
Ham veri dosyaları (`training/data/**/*.jsonl`), `training/dataset.py::CategoryDataset._load_documents` (ön işleme yok).

**Etki**
Her belgenin ilk 1–2 satırı, hedef dil modeli için saf gürültü. Model "belge başlangıcı = Kaynak/Lisans/URL" kalıbını öğreniyor; cevaplarda telif/atıf metni üretiyor. Ayrıca `URL: https://…` tokenları 151k kelime dağarcığını gereksiz şişiriyor.

**Kesin hata mı?**
**Kesin veri kirliliği.**

**Önerilen düzeltme**
Ön işlemede `text.lstrip().startswith("Kaynak:")` ise ilk iki satırı at. Ek olarak gövdedeki `Wayback Machine`, `arşivlendi`, çıplak URL'leri temizle veya en azından belge başına 1 kez geçecek şekilde normalize et. Doğrulama: `assert not any(doc.text.startswith("Kaynak:"))`.

**Öncelik:** **P1.**

---

### F-04 — Loss maskelemesi yok: kullanıcı satırları ve başlıklar da hedef · **P1**

**Kanıt**
`training/train.py`:

```python
loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
```

`ignore_index` yok, maske yok. Sohbet belgelerinde **2.311 kullanıcı tokenı / 7.100 toplam (%32,5)** da hedef olarak öğreniliyor. Başlık tokenları (36.069) da öyle.

Üretimde echo: `Kullanıcı:` içeren cevap **raw 9/60, sampling 29/60**. Örnek (t01):

```
2. yüze, birazdan gitmek iyi kullan. Ama: "Dün gece sesi ne kadar açıkça yazım?
Kullanıcı: "Dün gece sesi ne söyleyim?
EquinoxAI: "Dün gece ses bir yazmak için ne söyleyim?
```

**İlgili dosya/fonksiyon**
`training/train.py::train` (loss hesabı), `training/dataset.py::sample_batch` (`x`, `y` üretimi).

**Etki**
Model "Kullanıcı:" rolünü de üretmeyi öğreniyor; tek turda bile diyalog uydurup rol değiştiriyor. Ayrıca loss'un %32,5'i, çıkarımda asla üretilmemesi gereken kullanıcı metnine harcanıyor — sohbet öğrenimi için efektif sinyal daha da küçülüyor.

**Kesin hata mı?**
Maskelemenin yokluğu **kesin**; echo davranışına katkısı **güçlü olası neden** (tek başına kanıtlanamaz, ancak mekanizma ve korelasyon açık).

**Önerilen düzeltme**
`y` üzerinde `-100` maskesi: kullanıcı satırı, `Kaynak/Lisans/URL` başlığı ve belge dışı dolgu hedefleri loss'tan çıkarılsın; yalnızca asistan tokenları + EOS hedef kalsın. Bu, mevcut 7.100 tokenlık sohbet verisinin etkin sinyalini ~2,5 katına çıkarır.

**Öncelik:** **P1.**

---

### F-05 — EOS öğrenimi zayıf ve validation'da hiç ölçülmüyor · **P1**

**Kanıt**

| Ölçüm | Değer |
|---|---|
| EOS hedef payı (train pencereleri) | **0,000605** (her 1.000 hedefte ~0,6 EOS) |
| EOS-sonu train penceresi | 968/2000 = **%48,4** |
| EOS içeren train penceresi | %54,0 |
| EOS-sonu validation penceresi | **0 / 500 = %0,0** |
| Modelin EOS olasılığı (sohbet istemi) | **8,4e-06**, sıralama **419** |
| Üretimde EOS ile biten cevap | raw 5/60, sampling 12/60 |

**İlgili dosya/fonksiyon**
`config.EOS_BOUNDARY_FRACTION = 0.50`, `training/dataset.py::_sample_window(end_at_boundary=True)`, `sample_batch` ("EOS-sonu örnekleme yalnızca eğitimde"), `validation_windows()`.

**Etki**
İki ayrı sorun:
1. Boundary sampling pencerelerin %48'ini EOS'a hizalasa da her pencere 1.000 hedefin yalnızca **1'ini** EOS yapıyor. EOS priorı 1e-3 mertebesinde kalıyor; model durmayı öğrenemiyor (60 testin 55'inde `max_new_tokens`'a kadar üretim).
2. Validation pencereleri **hiçbir zaman** EOS ile bitmiyor. Yani "cevap bitti" davranışı validation loss'ta hiç ölçülmüyor; early stopping EOS açısından kör bir metrikle karar veriyor.

**Kesin hata mı?**
Ölçümler **kesin**. EOS'un düşük olmasının başlıca nedeni hedef seyrekliği; **kesin neden** denebilir (0,0006 hedef payı → 8e-6 olasılık tutarlı).

**Önerilen düzeltme**
- Boundary oranını ~0,9'a çıkar veya EOS hedeflerine ağırlık ver (`cross_entropy(..., weight=...)` yerine EOS pozisyonlarını ayrı bir terimle ekle).
- Validation'ı iki alt kümeye ayır: doğal pencereler + EOS-sonu pencereler; her ikisini de raporla.
- Erken durdurma metriğine `EOS prob/rank` ve `EOS-sonu val loss` ekle.
- Üretimde `min_new_tokens`/`no_repeat` ile 128 tokena kadar rakam üretimini engelle (semptom tedavisi, F-01/F-02'nin yerine geçmez).

**Öncelik:** **P1.**

---

### F-06 — 151.669 kelime dağarcığı 1,59M token için çok büyük · **P2**

**Kanıt**

| Ölçüm | Değer |
|---|---|
| Vocab | 151.669 |
| En az 1 kez görülen id | **33.765 (%22,26)** |
| Hiç görülmeyen id | **117.904 (%77,74)** |
| 10'dan az görülen id | 24.457 (%16,1) |
| En sık tokenlar | `,` 44.045 · `.` 32.387 · `Ġthe` 19.878 · `Ġ` 19.735 · `1` 15.321 · `0` 13.103 |
| Tied embeddings | `lm_head.weight = embedding.weight` → **True** |

**İlgili dosya/fonksiyon**
`config.VOCAB_SIZE = 151669`, `model/model.py` (`self.embedding`, `lm_head.weight = embedding.weight`), `tokenizer/tokenizer_config.json` (Qwen2, 151.643 taban + özel tokenlar).

**Etki**
- Softmax paydası 117.904 hiç eğitilmemiş satır içeriyor; bunlar başlangıç değerinde kalıyor, loss'a taban gürültüsü ekliyor (val 4,75 ≈ ppl 115).
- `top_k=40` örneklemede hiç görülmemiş id'lerin seçilme riski var; çıktıda anlamsız parçalar oluşabiliyor.
- Gömme matrisi 151.669×512 = ~77,7M parametre; toplam 96,6M'in %80'i. Veri 1,59M token → **~16 token/parametre**, ciddi undertraining.

**Kesin hata mı?**
Ölçüm **kesin**; "vocab çok büyük" bir tasarım tercihi, ancak bu veri hacmiyle **uyumsuz**. Etkisi **olası neden** (loss tabanı ve örnekleme gürültüsü kesin, sohbet başarısızlığının tek nedeni değil).

**Önerilen düzeltme**
K4 için Türkçe + kod + matematik üzerinde 32k–48k'lık bir BPE eğit; ya da mevcut tokenizer'da en az 10 kez görülen 33.765 id'ye indirgeyip embedding'i yeniden boyutlandır (mimari değişikliği sayılır, K4 sıfırdan başlamalı). Ara çözüm: üretimde görülmemiş id'leri maskele ve `top_k`'yı 20'ye düşür.

**Öncelik:** **P2.**

---

### F-07 — Değerlendirme, en iyi checkpoint üzerinde yapılmamış · **P2**

**Kanıt**
`training/k3_prep/k3_refined_train.log`:

```
[BEST MODEL] Saved: training\checkpoints\equinoxai_k3_refined_best.pt (macro=4.7928)
[CHECKPOINT] Saved before early stop: training\checkpoints\equinoxai_k3_refined.pt
Early stopping triggered.
```

Checkpoint metadatası:

| Dosya | Adım | best_val | best_macro |
|---|---|---|---|
| `equinoxai_k3_refined_best.pt` | **100** | 4,7329 | **4,7928** |
| `equinoxai_k3_refined.pt` | **900** | 4,7329 | **4,8371** |

`final_quality_evaluation.json` → `"checkpoint": "…equinoxai_k3_refined.pt"`, `"step": 900`.

**İlgili dosya/fonksiyon**
`training/train.py` satır ~1078–1138: en iyi model `macro` ile `_best.pt`'ye, erken durmada güncel model `_refined.pt`'ye yazılıyor. Değerlendirme betiği sabit olarak `_refined.pt`'yi yüklüyor.

**Etki**
Raporlanan 60 test sonucu, macro loss'u 0,044 daha kötü (ve train loss'u 2,94→2,67 ile daha overfit) bir checkpoint'e ait. Sohbet çöküşü her iki checkpoint'te de var (F-01), yani ana sonuç değişmiyor; ancak "en iyi model" rakamları yanlış dosyadan geliyor.

**Kesin hata mı?**
**Kesin süreç hatası.**

**Önerilen düzeltme**
Değerlendirmeyi `_best.pt` üzerinde yap veya erken durmada `_best.pt`'yi kanonik ada kopyala. Her iki checkpoint'i de raporla.

**Öncelik:** **P2.**

---

### F-08 — Refinement fayda sağlamıyor; belirgin overfitting · **P2**

**Kanıt**

| Aşama | Adım | Train loss | Val loss |
|---|---|---|---|
| K1 | 0→1000 | 7,6876 | 7,6235 |
| K2 | 0→600 | 3,2455 | 4,8174 |
| K3 | 500→1000 | 2,8642 | 4,7740 |
| Refined | 0→900 | **3,0615** (aşama ort.) → **2,6654** (son adım) | **4,7464** |

Refinement validation eğrisi:

| Adım | Train | Val | Macro |
|---|---|---|---|
| 100 | 2,9363 | 4,7329 | **4,7928** |
| 200 | 3,4927 | **4,7286** | 4,7957 |
| 300 | 3,5266 | 4,7216 | 4,7943 |
| 400 | 2,8717 | 4,7302 | 4,8090 |
| 500 | 3,3677 | 4,7353 | 4,8199 |
| 600 | 2,8559 | 4,7383 | 4,8228 |
| 700 | 2,7784 | 4,7481 | 4,8384 |
| 800 | 2,8485 | 4,7468 | 4,8360 |
| 900 | 2,6654 | 4,7464 | **4,8371** |

Train–val açığı ~2,08 nat; macro loss 100. adımdan sonra **genel eğilim olarak kötüleşiyor** (4,7928 → 4,8371; ara adımlarda küçük dalgalanmalar var). LR 2e-4 ile 900 adım, 1,41M train token ve 96,6M parametre için fazla.

**İlgili dosya/fonksiyon**
`training/train.py` (early stopping `macro`), `config.LEARNING_RATE`, `config.SCHEDULER_TOTAL_STEPS`.

**Etki**
Refinement, K3'ün üzerine ölçülebilir bir genelleme kazancı eklemiyor; aksine kategori dengesini bozuyor (macro kötüleşiyor). Değerlendirilen checkpoint de bu overfit aşamanın sonu (F-07).

**Kesin hata mı?**
Ölçüm **kesin**; "refinement gereksizdi" yorumu **güçlü çıkarım**.

**Önerilen düzeltme**
K4'te refinement'ı daha düşük LR (≤5e-5), daha az adım ve gerçek veri artışıyla yap; erken durdurmayı `macro` yerine `val + macro` bileşik metriğe bağla; her 100 adımda generation benchmark'ı zorunlu tut (zaten var).

**Öncelik:** **P2.**

---

### F-09 — Kategori dengesizliği · **P2**

**Kanıt**

| Kategori | Token | Pay | Rakam token payı | Türkçe harf payı | Val loss (K3) |
|---|---|---|---|---|---|
| turkish_general_knowledge | 457.213 | **28,76%** | 5,38% | 11,16% | 4,092 |
| science_technology | 411.272 | **25,87%** | 3,00% | 9,96% | 4,372 |
| english_other_languages | 400.022 | **25,16%** | 5,37% | 0,04% | **6,315** |
| technical_explanations | 183.959 | 11,57% | 3,17% | 10,01% | 4,498 |
| coding_programming | 94.355 | 5,93% | 6,67% | 0,00% | **6,066** |
| qa_chat | 28.181 | **1,77%** | 1,57% | 10,57% | 4,380 |
| mathematics_logic | 14.973 | **0,94%** | **15,01%** | 13,55% | 4,294 |

Train örnekleme ağırlıkları: TR 0,2279 · science 0,2147 · English 0,2145 · technical 0,1416 · coding 0,1028 · qa_chat 0,0573 · math 0,0411.

**İlgili dosya/fonksiyon**
`config.TRAIN_CATEGORY_WEIGHTS`, `training/dataset.py::sample_batch`.

**Etki**
- Türkçe + İngilizce + kod = korpusun **%59,8'i**; sohbet %1,77.
- İngilizce ve kod, en yüksek val loss'a sahip (6,32 / 6,07); buna karşın örneklemede %31,7 ağırlık alıyorlar. Model kapasitesinin büyük kısmını sohbet dışına harcıyor.
- qa_chat ağırlığı %5,7; gerçek pay %1,77. Görece iyi ama mutlak olarak çok küçük.

**Kesin hata mı?**
Ölçüm **kesin**; dengesizliğin sohbet başarısızlığına katkısı **olası neden** (F-02 ile aynı kök).

**Önerilen düzeltme**
K4'te sohbet payını en az %10'a çıkar; İngilizce + kodu %15–20 bandına çek; math'ı %3–5'e; sıcaklık tabanlı örnekleme (T≈0,7) kullan. Ağırlıkları elle değil, hedef paylardan türet.

**Öncelik:** **P2.**

---

### F-10 — Tokenizer Türkçeyi ve sayıları verimsiz parçalıyor · **P2**

**Kanıt**

| Metin | Token sayısı | Parçalar |
|---|---|---|
| `Merhaba` | 3 | `Mer` `hab` `a` |
| `nasılsın` | 4 | `nas` `ı` `ls` `ın` |
| `bilgisayar` | 3 | `bil` `gis` `ayar` |
| `yapay zekâ` | 6 | `y` `ap` `ay` `Ġz` `ek` `â` |
| `Kullanıcı` | 3 | `K` `ullan` `ıcı` |
| `EquinoxAI` | 4 | `Equ` `ino` `xA` `I` |
| `25` | 2 | `2` `5` |
| `144` | 3 | `1` `4` `4` |
| `2026` | 4 | `2` `0` `2` `6` |
| `1234567890` | 10 | tek tek rakamlar |
| `Kullanıcı: ` | 5 | `K` `ullan` `ıcı` `:` `Ġ` |
| `EquinoxAI: ` | 6 | `Equ` `ino` `xA` `I` `:` `Ġ` |

Rakam tokenlarının toplam payı **%4,60** (math %15,01, coding %6,67). `" 2026"` → `[220, 17, 15, 17, 21]`: boşluk + 4 ayrı rakam.

**İlgili dosya/fonksiyon**
`tokenizer/tokenizer_config.json` (Qwen2Tokenizer), `tokenizer.py`.

**Etki**
- Türkçe kelime başına 2–4 token: aynı içerik için ~2–3 kat daha fazla token, dolayısıyla daha az efektif öğrenme.
- Sayıların tek tek rakama ayrılması, **220 → rakam** istatistiğini yaratıyor (F-01'in altyapısı). Sayı grupları tek token olsaydı (`" 2026"` tek token), 220'nin devamı %92,6 rakam olmazdı.
- Uzun rakam dizileri 10+ token üretiyor; "rakam yığını" çıktısının (raw 29/60) doğrudan kaynağı.

**Kesin hata mı?**
Tokenizasyon davranışı **kesin**; bu bir "hata" değil, tokenizer seçimi. Ancak F-01 ile etkileşimi **kesin ve kritik**.

**Önerilen düzeltme**
K4'te Türkçe ağırlıklı tokenizer eğit; en azından sayıları 3'lü gruplar hâlinde tokenlaştır (`"2026"`, `"1.234"`). Geçiş maliyeti yüksek (embedding yeniden başlar) — bu yüzden K4 planında yer almalı, K3 üzerinde yama yapılmamalı.

**Öncelik:** **P2.**

---

### F-11 — Mimari doğrulaması: LayerNorm, tied embeddings, maske yok · **P3**

**Kanıt**

| Öğe | Durum |
|---|---|
| Parametre | 96.569.856 |
| Tied embeddings | **True** (`lm_head.weight = embedding.weight`) |
| Normalizasyon | **LayerNorm** (RMSNorm değil) |
| Attention | `F.scaled_dot_product_attention(..., is_causal=True)` |
| Attention maskesi | Yok — padding olmadığı için **doğru** |
| Residual | Var (attention ve FFN sonrası) |
| FFN | 512→2048→512, GELU |
| LM head | Tied, bias yok |
| Logit dağılımı | mean −6,75 · std 2,20 · min −9,48 · max 12,67 |
| Entropi | **2,12 nat** (uniform 11,93) — aşırı sivri |
| EOS | prob 8,4e-06 · sıra 419 |

**İlgili dosya/fonksiyon**
`model/model.py::EquinoxAI.forward`, `TransformerBlock`, `generate`.

**Etki**
Mimari çalışıyor; NaN/Inf yok, logitler sonlu, residual ve maske doğru. Ancak çıkış dağılımı neredeyse tek boyutlu: entropi 2,12 nat, ilk 5 token toplamı %92. Bu, F-01'in mimaride değil, girdide olduğunu doğruluyor. LayerNorm kullanımı sayısal olarak sorun değil; yalnızca belirtilen RMSNorm tercihinden sapma.

**Kesin hata mı?**
LayerNorm: **hata değil, spec sapması**. Maske yokluğu: **doğru** (padding yok). Tied weights: **doğru**.
Logit çöküşü: **kesin gözlem**, nedeni F-01.

**Önerilen düzeltme**
RMSNorm isteniyorsa K4'te değiştir (tek başına sohbet sorununu çözmez). Attention maskesi eklemeye gerek yok; padding kullanılmıyor. Tied embeddings korunabilir.

**Öncelik:** **P3.**

---

### F-12 — Üretim parametreleri çalışıyor ama çöküşü telafi edemiyor · **P3**

**Kanıt**
`model/model.py::generate` imzası: `temperature`, `top_k`, `top_p`, `repetition_penalty`, `no_repeat_ngram_size`, `eos_token_id`. Hepsi uygulanıyor; non-finite logit kontrolü var; satır bazında `finished` maskesi var.

60 testte kullanılan ayarlar (`final_quality_evaluation.json → generation`):

| Varyant | Ayar |
|---|---|
| raw | temperature 1,0 · top_k 1 (argmax) |
| sampling | temperature 0,7 · top_k 40 |
| — | **repetition_penalty kullanılmadı** |
| — | **top_p kullanılmadı** |
| — | max_new_tokens 128 · seed 1234 |

**Etki**
`top_k=1` ile rakam çöküşü deterministik hale geliyor; `top_k=40` ile de ilk token %93–96 rakam olduğu için sonuç değişmiyor. Repetition penalty yokluğu, raw'da tekrar oranını 0,78'e çıkarıyor (54/60 > 0,3). Sampling'de tekrar 0,13'e düşüyor ama içerik yine madde metni.

**Kesin hata mı?**
Üretim kodu **doğru**; değerlendirme konfigürasyonu **eksik** (rep penalty yok). Bu bir semptom, neden değil.

**Önerilen düzeltme**
Değerlendirmede `repetition_penalty=1,1–1,2`, `no_repeat_ngram_size=3`, `top_p=0,9` da raporla. F-01 düzeltildikten sonra bu ayarlar anlamlı olur.

**Öncelik:** **P3.**

---

## 5. İlk 30 tokenın olasılık dağılımı

İstem: `Kullanıcı: Merhaba, nasılsın?\nEquinoxAI: ` (19 token, son token 220)

| # | Token | p | Entropi |
|---|---|---|---|
| 1 | `2` | 0,2208 | 2,12 |
| 2 | `.` | 0,8001 | 1,19 |
| 3 | `Ġyü` | 0,5282 | 3,41 |
| 4 | `ze` | 0,4470 | 1,76 |
| 5 | `,` | 0,5214 | 3,17 |
| 6 | `Ġbir` | 0,0524 | 6,25 |
| 7 | `az` | 0,1395 | 5,08 |
| 8 | `dan` | 0,0983 | 5,02 |
| 9 | `Ġgit` | 0,3999 | 3,23 |
| 10 | `mek` | 0,4234 | 3,44 |
| 11 | `Ġi` | 0,1129 | 4,44 |
| 12 | `yi` | 0,5630 | 1,07 |
| 13 | `Ġkullan` | 0,1133 | 5,07 |
| 14 | `.` | 0,4777 | 2,96 |
| 15 | `ĠA` | 0,0854 | 4,99 |
| 16 | `ma` | 0,8345 | 1,04 |
| 17 | `:` | 0,4157 | 3,51 |
| 18 | `Ġ"` | 0,1122 | 5,43 |
| 19 | `D` | 0,3246 | 4,29 |
| 20 | `ün` | 0,4149 | 2,29 |

Metin: `"2. yüze, birazdan gitmek iyi kullan. Ama: \"Dün gece sesi ne kadar açıkça yazım"`

Yorum: 1. adımda entropi 2,12 (rakam priorı), 2. adımda `"."` %80 — model **"2. yüzyıl"** kalıbına girmiş görünüyor (yorum; kesin değil). 6–13. adımlarda entropi 5–6'ya çıkıyor; bu, bağlamın zayıf olduğu ve modelin rastgele Türkçe parçalar dizdiği bölge. Yani ilk token hatası, sonraki 30 tokenın tamamının semantiğini belirliyor.

Farklı istemlerde de aynı tablo:

| İstem | Rakam kütlesi | İlk token |
|---|---|---|
| `Merhaba, nasılsın?` | 0,9608 | `2` (0,221) |
| `Türkiye'nin başkenti neresidir?` | 0,9962 | `1` (0,510) |
| `25 × 16 kaçtır?` | 0,9989 | `2` (0,472) |
| `Python'da liste nedir?` | 0,9780 | `2` (0,268) |
| Boş kullanıcı turu | 0,9923 | `2` (0,454) |
| `…Merhaba!<|im_end|>` (EOS sonrası) | 0,0010 | `Ġ(` (0,103) |

EOS sonrası dağılımın tamamen farklı olması, modelin EOS'u "cevap bitti" değil "yeni belge başlıyor" olarak öğrendiğini gösteriyor. Bu, F-05 ile tutarlı.

---

## 6. Dataset ve loss doğrulamaları

| Kontrol | Sonuç |
|---|---|
| Input–target kaydırması | **Doğru**: `x = batch[:, :-1]`, `y = batch[:, 1:]`, `shift_correct=True` |
| Causal maske | **Doğru**: SDPA `is_causal=True` |
| Padding maskesi | **Yok, gerekmiyor**: belgeler birleştiriliyor, padding kullanılmıyor |
| EOS loss'a katılıyor mu? | **Evet**, ama hedef payı yalnızca 0,000605 |
| Boundary sampling | **Var**, yalnızca train; pencerelerin %48,4'ü EOS-sonu |
| Train/val işleme farkı | **Var**: train'de boundary + kategori ağırlığı; val'de doğal dağılım, boundary yok, val pencerelerinin %0'ı EOS-sonu |
| Kullanıcı tokenları loss'ta | **Evet** (maske yok) — %32,5 sohbet tokenı |
| Başlık tokenları loss'ta | **Evet** (36.069 token) |
| Kısa belgeler | 209 belge birleştiriliyor; kayıp yok (train+val = 1.590.910) |

---

## 7. Öncelik sırasına göre sorun listesi

| # | Sorun | Tip | Öncelik |
|---|---|---|---|
| **1** | **İstem sonundaki boşluk (id 220) → %92,6 rakam devamı; ilk token %96 rakam** | **Kesin hata** | **P0** |
| **2** | **Sohbet verisi %0,447; 132 cevap; qa_chat'ın %74,8'i yanlış formatta** | **Kesin veri sorunu** | **P0** |
| 3 | `Kaynak/Lisans/URL` başlıkları hedef metin (827 belge, %2,27) | Kesin veri kirliliği | P1 |
| 4 | Loss maskelemesi yok: kullanıcı satırları + başlıklar hedef; rol echo'su | Kesin tasarım hatası | P1 |
| 5 | EOS hedef payı 0,0006; val'de EOS-sonu pencere yok; EOS prob 8e-6 | Kesin ölçüm | P1 |
| 6 | 151k vocab, %77,7 hiç görülmemiş; 96,6M parametrenin %80'i embedding | Tasarım uyumsuzluğu | P2 |
| 7 | Değerlendirme step 900'de (macro 4,8371), best step 100 (4,7928) | Kesin süreç hatası | P2 |
| 8 | Refinement genelleme eklemiyor; train 2,94→2,67, macro kötüleşiyor | Kesin ölçüm | P2 |
| 9 | Kategori dengesizliği: sohbet %1,77, math %0,94, İngilizce %25 | Kesin ölçüm | P2 |
| 10 | Türkçe 2–4 token/kelime; sayılar tek tek rakam | Tokenizer verimsizliği | P2 |
| 11 | LayerNorm (RMSNorm değil); attention maskesi yok (doğru) | Spec sapması | P3 |
| 12 | Değerlendirmede repetition_penalty/top_p yok | Konfig eksikliği | P3 |

---

## 8. K4 için minimum düzeltme seti (öneri — eğitim başlatılmadı)

Sırayla, her adım ölçülebilir:

1. **İstem düzeltmesi (1 satır):** `ASSISTANT_PREFIX = "EquinoxAI:"`; istem sonunda boşluk yok. Regresyon testi: `encode(build_prompt(...))[-1] != 220`.
2. **Veri temizliği:** `Kaynak:` başlıklarını at; `qa_chat_01..08`'i formatına dönüştür veya çıkar; URL/Wayback gürültüsünü temizle.
3. **Veri genişletme:** ≥80k sohbet tokenı, ≥3.000 asistan cevabı; format tek (`Kullanıcı:/EquinoxAI:`).
4. **Loss maskesi:** yalnızca asistan tokenları + EOS hedef; kullanıcı ve başlık `-100`.
5. **EOS:** boundary oranı 0,9; EOS-sonu validation seti; EOS prob/rank metriği.
6. **Checkpoint politikası:** değerlendirme her zaman `_best.pt`; kanonik yol `_best`'e bağlanır.
7. **Tokenizer/vocab (K4 sıfırdan):** 32k–48k Türkçe+code BPE; sayılar 3'lü grup.
8. **Denge:** sohbet ≥%10, İngilizce+kod ≤%20, math %3–5.

**Kabul kriteri (K4 öncesi/sonrası):** aynı 60 testte ilk-token rakam oranı **< %2**; `Kullanıcı:` echo **< %5**; EOS ile biten cevap **> %80**; macro val loss **< 4,60**.

---

## 9. Sınırlar

- Bu analiz **tek checkpoint** (step 900) ve **tek değerlendirme seti** (60 test) üzerinedir; istatistiksel güven aralığı dardır.
- "Model küçük/veri az" açıklaması elenmedi; ancak F-01 düzeltilmeden bu faktörlerin etkisi ölçülemez, çünkü ilk token hatası tüm çıktıyı domine ediyor.
- F-04'ün echo'ya katkısı nedensel olarak izole edilmedi (A/B eğitimi yapılmadı; kural gereği eğitim başlatılmadı).
- Tokenizer değişikliğinin (F-10) kazancı ölçülmedi; yalnızca mevcut parçalanma nicelendi.
- K4 eğitimi **başlatılmadı**; bu rapor yalnızca teşhis ve öneri içerir.
