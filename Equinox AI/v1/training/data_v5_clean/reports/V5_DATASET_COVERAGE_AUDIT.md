# EquinoxAI V5 — Veri Seti Kapsam ve Kalite Denetimi

Tarih: 2026-12-09
Kapsam: yalnızca denetim ve raporlama. Veri toplanmadı, silinmedi, değiştirilmedi; eğitim başlatılmadı.
Çalışma dizini: `Equinox AI/v1`
Rapor dosyası: `training/data_v5_clean/reports/V5_DATASET_COVERAGE_AUDIT.md`

> **ÖNEMLİ:** Bu rapordaki kapsam puanları otomatik, nesnel gerçekler değildir. Puanlar, aşağıda açıklanan denetim ölçüm modeliyle (hacim + alt konu genişliği + benzersizlik + uzunluk çeşitliliği + dil biçimi) hesaplanmış göreli göstergelerdir. Her puanın bileşenleri ve dayandığı ölçümler tablolarda verilmiştir.

---

## 1. Yönetici özeti

**Kısa cevap:** Temiz veri seti 9.738 belgeden ve 8 kategoriden oluşmaktadır. Tam metin tekrarı yoktur. Train-validation tam metin sızıntısı yoktur. Buna rağmen veri seti, hedef kapsamlara göre eksiktir. En büyük eksik, hacim, alt konu çeşitliliği ve doğal dil çeşitliliğindedir. Matematik hacim olarak büyüktür. Fakat matematik içeriği neredeyse tamamen tek adımlı aritmetik şablonlarından oluşur. Bu, Generation Collapse Analysis raporundaki bulguyu doğrular.

Ölçülen başlıca sonuçlar:

1. **Genel veri seti:** 9.738 belge; 8.768 train; 970 validation; 351.292 token (kayıtlardaki `tokens` alanlarının toplamı; metin tokenizasyonuyla doğrulandı, uyumsuzluk 0).
2. **Kategori token payları:** Matematik 284.710 token = **%81,05**. Geri kalan 7 kategorinin toplamı %18,95'tir.
3. **Benzersizlik (tam/normalize):** Tüm belgelerin normalize metni benzersizdir (9.738/9.738). Kullanıcı sorusu da benzersizdir. Asistan cevapları da çoğunlukla benzersizdir; tek istisna talimat takibidir (283 benzersiz cevap / 401 belge) ve matematiktir (8.224/8.234).
4. **Şablon yoğunluğu:** Rakam maskeleme sonrası yalnızca 31 farklı matematik şablonu vardır. Belgelerin çoğu bu 31 şablondan birinin sayı değiştirilmiş hâlidir. Kodlamada da 160 parametrik görev 4 aileye iner.
5. **Sızıntı:** Tam metin sızıntısı 0/970; aynı soruyu iki tarafta 0/970. Rakam-maskeli şablon sızıntısı 845/970 (%87,1). Matematikte 823/823 validation belgesinin şablonu train'de vardır. Kodlamada 18/26, talimatta 4/40.
6. **Kapsam puanları (ölçüm modeli, bkz. Bölüm 2):** qa_chat 65,4/98; general_knowledge 62,8/95; coding 53,9/92; science 62,5/85; technical 58,2/90; instruction 54,7/95; mathematics 43,9/98; english 54,0/20 (hedef aşıldı — hedef %20 bağımsız tamamlama oranıdır, toplam dağılım değildir).
7. **Boyut eksikliği:** Hedeflere ulaşmak için özellikle sohbet, genel bilgi, bilim, teknik açıklama, kodlama ve talimat kategorilerinde yeni benzersiz, çeşitli, doğal dil örnekleri gerekir. Matematikte hacim artışı değil çeşitlendirme gerekir.

**Karar:** Önce veri bileşimi ve çeşitliliği düzeltilmelidir. Sadece belge sayısı artırmak, özellikle matematikte ve kodlamadaki parametrik ailelerde, sorunu çözmez. Eğitim dağılımı bu aşamada değiştirilmedi.

---

## 2. Denetim yöntemi

### 2.1 Kaynaklar (salt okunur)

- `training/dataset_v5_clean.json` (manifest, 351.292 token, 9.738 belge)
- `training/data_v5_clean/train.jsonl` (8.768 satır), `val.jsonl` (970 satır)
- `training/data_v5_clean/{qa_chat,general_knowledge,mathematics_logic,coding_programming,science_technology,instruction_following,english_translation,technical_explanations}.jsonl`
- `training/data_v5_clean/build_stats.json`
- `training/data_v5_clean/reports/V5_DATASET_REBUILD_REPORT.md`, `V5_GENERATION_COLLAPSE_ANALYSIS.md`, `verification.json`
- `tokenizer/tokenizer.py`, `training/chat_format.py` (tur ayrıştırma ve token doğrulama için salt okunur kullanıldı)

Dosya adları tahmin edilmedi; dizin listelendi. Tüm ölçümler gerçek dosyalardan hesaplandı. Geçici ölçüm betikleri proje dışında çalıştırıldı ve rapor sonunda silindi.

### 2.2 Ölçüm tanımları

- **Token sayısı:** Kayıtlardaki `tokens` alanı. Doğrulama: qa_chat (96/96), mathematics_logic (8.234/8.234) ve instruction_following (401/401) belgelerinde gerçek tokenizer ile `len(encode(text))` karşılaştırıldı; uyumsuzluk 0.
- **Normalize metin:** Unicode NFC, BOM kaldırma, satır sonu birleştirme, çoklu boşluk tek boşluğa indirme, küçük harfe çevirme.
- **Benzersiz metin/soru/cevap:** Normalize tam metin, kullanıcı gövdesi ve asistan gövdesi üzerinden sayıldı.
- **Şablon (rakam maskeli):** Normalize metinde `\d+` → `#` değiştirilerek sayıldı. Bu, aynı soru kalıbının farklı sayılarla tekrarını yakalar.
- **Yakın tekrar:** 5 kelimelik shingle kümeleri, Jaccard ≥ 0,80. 500'den küçük kategorilerde tüm çiftler; matematikte maskeli şablon üzerinden (boyut nedeniyle).
- **Uzunluk çeşitliliği:** Asistan cevabı karakter uzunluğu bantları (0, 1–30, 31–60, 61–120, 121–250, 251–500, 500+) ve belge token uzunluklarının çeyrekler arası farkı/medyanı.
- **Dil dağılımı:** Kural tabanlı sınıflandırma (Türkçe karakter/kelime, İngilizce kelime, kod). Otomatik tahmin değildir; çeviri kategorisinde yön, metindeki "İngilizceye çevir / Türkçeye çevir" ifadesinden ölçüldü.
- **Alt konu:** Kural tabanlı anahtar sözcük sınıflandırması (Bölüm 5). Sınıflandırıcı tek başına gerçek konu etiketi değildir; eksik/çok sayıda "diğer" etiketi, alt konu çeşitliliğinin zayıflığına işaret eder.

### 2.3 Kapsam puanı modeli (0–100)

Puan, kategori hedefiyle karşılaştırmak için kullanılan denetim ölçüm modelidir. Nesnel gerçek değildir.

| Bileşen | Ağırlık | Ölçüm |
|---|---:|---|
| Hacim (benzersiz metin sayısı) | 30 | `30 × min(1, benzersiz_metin / 1500)` |
| Alt konu genişliği | 25 | `25 × (en az 3 örneği olan alt konular / beklenen alt konular)` |
| Benzersizlik (şablon tekrar cezası) | 20 | `20 × (1 − (belge − maskeli_benzersiz_metin) / belge)` |
| Uzunluk çeşitliliği | 15 | `15 × (0,6 × dolu cevap-uzunluk bantları/5 + 0,4 × min(1, IQR/token_medyanı))` |
| Dil ve anlatım biçimi | 10 | Kategoriye göre doğal dil/kod/çeviri biçimi oranı |

Hedef yüzdeler (kullanıcı tarafından verildi; normalize edilmedi): qa %98, gk %95, coding %92, science %85, technical %90, instruction %95, mathematics %98, english %20. Bunlar **toplam eğitim token dağılımı değildir**; kategori bazında bağımsız tamamlama hedefleridir. Eğitim örnekleme ağırlıkları bu raporda belirlenmedi.

Örnek gerekçesi: 1.500 benzersiz metin, hacim bileşeninde tam puan için eşik kabul edildi. Bu eşik, 146M parametreli modelde anlamlı çeşitlilik için alt sınır olarak seçilen denetim varsayımıdır; kesin gereklilik değildir.

---

## 3. Mevcut veri setinin genel istatistikleri

| Ölçüm | Değer |
|---|---:|
| Toplam belge | 9.738 |
| Train belge | 8.768 (%90,0) |
| Validation belge | 970 (%10,0) |
| Toplam token (`tokens` alanı) | 351.292 |
| Train token | 316.482 (%90,1) |
| Validation token | 34.810 (%9,9) |
| Benzersiz normalize metin | 9.738 (tekrar %0) |
| Benzersiz kullanıcı sorusu | 9.738 |
| Benzersiz asistan cevabı | 9.728* |
| Kategori sayısı | 8 |
| Tur yapısı | Tüm belgeler tek turlu (1 kullanıcı + 1 asistan) |

\* Matematikte 8.224 + talimatta 283 + diğerlerinde tam benzersizlik; toplam kategori içi benzersiz cevapların birleşimi. Kategoriler arası aynı cevaplar ayrıca tarandı (Bölüm 10).

| Kategori | Belge | Train/Val belge | Token | Token payı | Benzersiz metin | Benzersiz soru | Benzersiz cevap | Ort. token/belge | Medyan token | En kısa–en uzun |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qa_chat | 96 | 87 / 9 | 4.500 | %1,28 | 96 | 96 | 96 | 46,9 | 47,5 | 27–66 |
| general_knowledge | 249 | 225 / 24 | 9.113 | %2,59 | 249 | 249 | 249 | 36,6 | 36 | 24–66 |
| mathematics_logic | 8.234 | 7.411 / 823 | 284.710 | **%81,05** | 8.234 | 8.234 | 8.224 | 34,6 | 32 | 27–68 |
| coding_programming | 264 | 238 / 26 | 14.179 | %4,04 | 264 | 264 | 264 | 53,7 | 55 | 32–100 |
| science_technology | 130 | 117 / 13 | 5.311 | %1,51 | 130 | 130 | 130 | 40,9 | 40 | 28–62 |
| instruction_following | 401 | 361 / 40 | 19.454 | %5,54 | 401 | 401 | 283 | 48,5 | 47 | 29–82 |
| english_translation | 256 | 231 / 25 | 9.722 | %2,77 | 256 | 256 | 256 | 38,0 | 38 | 30–47 |
| technical_explanations | 108 | 98 / 10 | 4.303 | %1,23 | 108 | 108 | 108 | 39,8 | 38 | 26–59 |
| **Toplam** | **9.738** | **8.768 / 970** | **351.292** | **%100** | **9.738** | **9.738** | — | — | — | — |

Kaynak/bileşim (build_stats ve dosya alanlarından ölçüldü):

- qa_chat, general_knowledge, science, technical, english: %100 elle yazılmış (`curated`/`authored`).
- mathematics_logic: 6.117 doğrulanmış eski aritmetik (`v5-verified-arithmetic`) + 2.117 programatik üretim (`generated`); doğrulama `computed`.
- coding: 104 elle yazılmış + 160 programatik; instruction: 401 programatik.

---

## 4. Sekiz kategorinin ayrı ayrı analizi ve alt konu kapsam tabloları

Her tablo: ölçülen etiket, belge sayısı, durum. "Beklenen" listesi Bölüm 5'teki alt konulardan oluşur.

### 4.1 qa_chat — Türkçe sohbet ve doğal dil (hedef %98, puan 65,4)

| Alt konu (ölçülen) | Belge | Durum |
|---|---:|---|
| soru-cevap | 40 | Var, ancak tek turlu |
| diğer sohbet | 25 | Sınıflandırılamayan; çeşitlilik kanıtı zayıf |
| günlük yaşam senaryosu | 11 | Var |
| duygu ve düşünce | 6 | Az |
| neden-sonuç/anlatım | 6 | Az |
| günlük yaşam/tarif | 5 | Az |
| selamlama/günlük sohbet | 3 | Çok az |

- 96 belge, 4.072 train token, 428 validation token. Tüm cevaplar benzersizdir.
- Asistan cevap uzunluğu: 1–30 karakter 1; 31–60: 9; 61–120: 67; 121–250: 19; 251+: 0. Uzun, çok cümleli doğal sohbet yoktur.
- Çok turlu belge: 0/96. Bağlam taşıma, açık uçlu konuşma ve duygu ifadesi ölçümlenemez düzeydedir.
- Şablon/maskeli tekrar: 0. Near-duplicate (Jaccard ≥0,80) çifti: 0.
- Hacim bileşeni en zayıftır (1,9/30). Genişlik yüksek görünse de her alt konuda çok az örnek vardır.

### 4.2 general_knowledge — Genel bilgi (hedef %95, puan 62,8)

| Alt konu | Belge | Durum |
|---|---:|---|
| diğer genel olgu | 121 | Baskın, etiketsiz çeşitlilik |
| coğrafya | 50 | Var |
| elementler/temel fen olgusu | 48 | Var |
| birim/ölçü | 14 | Az |
| tarih | 5 | Çok az |
| zaman/takvim | 5 | Çok az |
| kültür/sanat | 4 | Çok az |
| toplum | 2 | Çok az |

- 249 belge; 225 train, 24 validation. Benzersiz metin/soru/cevap: 249/249/249.
- Cevap uzunluğu: 1–30: 23; 31–60: 184; 61–120: 42; 121+: 0. Cevaplar çoğunlukla tek kısa cümledir.
- Tarih, kültür/sanat ve toplum alt konuları hedef kapsama göre yetersizdir (2–5 belge).
- Şablon ve yakın tekrar: 0. Sızıntı: 0.

### 4.3 mathematics_logic — Matematik ve mantık (hedef %98, puan 43,9)

Ayrıntılı analiz Bölüm 7'dedir.

| Alt konu | Belge | Durum |
|---|---:|---|
| çarpma (tek adım) | 2.697 | Baskın |
| toplama (tek adım) | 2.659 | Baskın |
| çıkarma (tek adım) | 1.461 | Baskın |
| diğer matematik | 538 | Kuralca ayrılamayan |
| sözel problem | 250 | Tek şablon ailesi |
| cebir/denklem | 250 | Tek şablon ailesi |
| yüzde | 94 | Az |
| kesir (etiketlenen) | 38 | Az |

- 8.234 belge; 7.411 train, 823 validation; 284.710 token.
- Benzersiz cevap: 8.224 (10 tekrar; örn. "41 × 48 = 1968 lira eder." iki kez).
- Cevap uzunluğu: 1–30 karakter 7.694 (%93,4); 121+ karakter 0. Çok adımlı çözüm yoktur.
- Maskeli şablon: 31 farklı. En sık şablonlar: `# * # kaç eder?` (2.445), `# + # kaç eder?` (2.431), `# - # kaç eder?` (1.241).

### 4.4 coding_programming — Kodlama ve programlama (hedef %92, puan 53,9)

| Dil / tür | Belge | Durum |
|---|---:|---|
| Python / parametrik fonksiyon görevi | 148 | 4 ailede yoğunlaşmış |
| JavaScript / parametrik fonksiyon görevi | 43 | Aileler benzer |
| Python / veri yapıları | 12 | Az |
| HTML/CSS / diğer | 9 | Az |
| Python / hata ayıklama | 7 | Az |
| Diğer diller/türler (anda <10) | 45 | Dağınık, az |

- 264 belge; token medyanı 55 (en uzun kategori ortalamalarından biri).
- 4 parametrik aile her biri 40 belge: Python toplam/fark/çarpma ve JavaScript çarpma (`topla_#_#`, `cikar_#_#`, `carp_#_#`, `carp#_#`). Toplam 160 belge = kategorinin %60,6'sı.
- OOP, dosya işlemleri, algoritmalar, hata ayıklama ve kod açıklama her biri çok azdır. Java/C++/HTML/CSS gömülü örnekleri çalıştırılarak doğrulanmadı (rebuild raporu).
- Maskeli şablon sızıntısı: validation 18/26.

### 4.5 science_technology — Bilim ve teknoloji (hedef %85, puan 62,5)

| Alt konu | Belge | Durum |
|---|---:|---|
| diğer bilim | 43 | Etiketsiz baskın |
| fizik | 28 | Var |
| kimya/biyokimya | 18 | Az-orta |
| astronomi/uzay | 15 | Az |
| biyoloji/ekoloji | 12 | Az |
| bilgisayar bilimi | 12 | Az |
| yer/yasam bilimleri | 2 | Çok az |

- 130 belge; tamamı elle yazılmış. Benzersizlik tamdır.
- Cevaplar 31–120 karakter aralığında yoğunlaşır; uzun açıklama yoktur.
- Hacim en zayıf bileşendir (2,6/30).

### 4.6 technical_explanations — Teknik açıklamalar (hedef %90, puan 58,2)

| Alt konu | Belge | Durum |
|---|---:|---|
| diğer teknik kavram | 69 | Baskın |
| işletim sistemleri/bellek | 11 | Az |
| bilgisayar donanımı | 10 | Az |
| ağ teknolojileri | 8 | Az |
| veri yapıları | 4 | Çok az |
| sorun/kavram açıklama | 3 | Çok az |
| yapay zekâ | 2 | Çok az |
| yazılım mimarisi | 1 | Çok az |

- 108 belge (en küçük ikinci kategori). Cevaplar görece uzun ve çeşitlidir (61–120 karakter: 70).
- Donanım sorun giderme, ağ sorun giderme ve mimari neredeyse yoktur.

### 4.7 instruction_following — Talimat takip etme (hedef %95, puan 54,7)

| Alt konu | Belge | Durum |
|---|---:|---|
| diğer talimat | 350 | Kuralca ayrılamayan baskın |
| sınıflandırma/sıralama | 18 | Az |
| liste biçimi | 18 | Az |
| JSON/kısıtlı format | 10 | Az |
| bilgi çıkarma | 4 | Çok az |
| çok aşamalı görev | 1 | Neredeyse yok |

- 401 belge; 283 benzersiz cevap. En sık cevaplar: "Evet." (31), "Cümlede 4 kelime var." (23), "Cümlede 3 kelime var." (14).
- Cevap uzunluğu: 1–30 karakter 291 (%72,6). Uzun, çok adımlı veya koşullu talimat neredeyse yoktur.
- Özetleme, metin dönüştürme, sayma ve koşullu talimat alt konuları kural sınıflandırmasında ayrıca doğrulanamadı (etiketler "diğer" altında toplandı); üst sınır olarak "diğer" içindeki çeşitlilik bile bu üç alt konunun her birine 350 belgeyi ayrı ayrı garanti etmez.

### 4.8 english_translation — İngilizce ve çeviri (hedef %20, puan 54,0)

| Alt konu | Belge | Durum |
|---|---:|---|
| TR→EN çeviri | 128 | Var |
| EN→TR çeviri | 128 | Var |

- 256 belge = 128 çeviri çiftinin iki yönü. İki yön eşit dengededir.
- İngilizce konuşma, İngilizce soru-cevap, İngilizce dil bilgisi ve kelime açıklamaları yoktur.
- Hedef %20 bağımsız tamamlama hedefi olduğundan, 54,0 puan hedefi aşar. Bu, kategorinin diğer kategorilerden daha kapsayıcı olduğu anlamına gelmez; hedefin düşük olmasından kaynaklanır.

---

## 5. Kategori hedef tamamlama puanları

| Kategori | Hedef | Puan (ölçüm modeli) | Fark (hedef − puan) | Hacim/30 | Genişlik/25 | Benzersizlik/20 | Uzunluk/15 | Dil/10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qa_chat | %98 | 65,4 | 32,6 | 1,9 | 25,0 | 20,0 | 8,5 | 10,0 |
| general_knowledge | %95 | 62,8 | 32,2 | 5,0 | 21,9 | 20,0 | 6,4 | 9,6 |
| mathematics_logic | %98 | 43,9 | 54,1 | 30,0 | 7,7 | 0,1 | 6,1 | 0,0 |
| coding_programming | %92 | 53,9 | 38,1 | 5,3 | 22,9 | 8,2 | 7,7 | 9,8 |
| science_technology | %85 | 62,5 | 22,5 | 2,6 | 21,4 | 20,0 | 8,5 | 9,9 |
| technical_explanations | %90 | 58,2 | 31,8 | 2,2 | 18,8 | 20,0 | 7,3 | 10,0 |
| instruction_following | %95 | 54,7 | 40,3 | 8,0 | 11,4 | 18,4 | 6,9 | 10,0 |
| english_translation | %20 | 54,0 | 0 (aşıldı) | 5,1 | 16,7 | 20,0 | 4,2 | 8,0 |

Yorum:

- En büyük puan farkı matematiktir (54,1). Fark hacimden değil, benzersizlik ve genişlik bileşenlerinin çöküşünden gelir.
- qa_chat, science ve technical'de farkın ana nedeni hacimdir (1,9–2,6/30). Bu kategorilerde benzersizlik tamdır; sorun sadece miktardır.
- english_translation hedefi aştığı için fark 0 yazıldı. Puanın kendisi (54,0) düşük bileşenlerden oluşur; "tamamlandı" anlamına gelmez.

---

## 6. Eksik veri ve çeşitlilik ihtiyaçları

Aşağıdaki sayılar **gerekçeli tahminlerdir**, kesin gereklilikler değildir. Gerekçe: her bileşen için tam puana yaklaşmak için gereken benzersiz belge sayısı ve alt konu başına en az 3–20 örnek hedefi. Token tahminleri, kategorinin mevcut ortalama belge token sayısı kullanılarak bulundu.

| Kategori | Hedef | Puan | Eksik alt konular / türler | Önerilen yeni benzersiz belge (tahmin) | Önerilen yeni token (tahmin, gerekçe) |
|---|---:|---:|---|---:|---:|
| qa_chat | %98 | 65,4 | Çok turlu sohbet; duygu/düşünce; neden-sonuç; uzun açık uçlu konuşma; selamlaşma | 700–1.000 | 33.000–47.000 (≈47 token/belge) |
| general_knowledge | %95 | 62,8 | Tarih; kültür/sanat; toplum; zaman; birim; coğrafya çeşitliliği | 800–1.200 | 29.000–44.000 (≈37 token/belge) |
| mathematics_logic | %98 | 43,9 | Geometri; olasılık; istatistik; çok adımlı; us/kök; sözel çeşitlilik; doğal dil çözümü | 1.500–2.500 yeni çeşitli (hacim artışı değil) | 55.000–90.000 (≈35–45 token/belge, çözüm uzunluğu arttıkça) |
| coding_programming | %92 | 53,9 | Algoritmalar; veri yapıları; hata ayıklama; kod açıklama; OOP; dosya işlemleri; JS/Java/C++ çeşitliliği | 600–900 | 32.000–48.000 (≈54 token/belge) |
| science_technology | %85 | 62,5 | Fizik; kimya; biyoloji; astronomi; yer bilimleri; bilgisayar bilimi derinliği | 600–900 | 25.000–37.000 (≈41 token/belge) |
| technical_explanations | %90 | 58,2 | Donanım; işletim sistemleri; ağ; mimari; yapay zekâ; sorun giderme | 600–900 | 24.000–36.000 (≈40 token/belge) |
| instruction_following | %95 | 54,7 | Çok aşamalı; koşullu; özetleme; sınıflandırma; metin dönüştürme; kısıtlı format çeşitliliği | 800–1.200 | 39.000–58.000 (≈49 token/belge) |
| english_translation | %20 | 54,0 | İngilizce konuşma/soru-cevap/gramer (yalnızca hedef yükseltilirse) | 0 (hedef aşıldı); istenirse 300–500 | 0; istenirse 11.000–19.000 |

Toplam tahmin (english hariç): **5.400–8.400 yeni benzersiz belge, yaklaşık 223.000–350.000 yeni token.** Bu, mevcut 351.292 tokenın %63–%100'ü kadar yeni, çeşitli içerik demektir. Sayıların alt sınırı bileşken puanlarını yükseltir; üst sınırı alt konu başına daha derin örnek sağlar. Kesin sayı, veri toplama kalitesi ve çeşitlilik ölçümlerine göre ayarlanmalıdır.

Kalite notu: belge sayısını yalnızca parametrik şablonlarla artırmak önerilmez. Matematikte ve kodlamada yeni belgeler, şablon ailesi başına sınır ve yeni problem türü zorunluluğu ile toplanmalıdır (Bölüm 7 ve 8).

---

## 7. Matematik kategorisi özel analizi

### 7.1 %81 bulgusunun yeniden doğrulanması

- Matematik tokenı: 284.710. Toplam token: 351.292. Pay: **%81,05**.
- Generation Collapse Analysis raporundaki %81,13 değeri, eğitim token sayımına (tur sonu EOS dahil, 325.250 train tokenı üzerinden) dayanır. Bu rapordaki %81,05, tüm belgelerin `tokens` alanı toplamı üzerinden hesaplandı. Küçük fark, sayım kapsamından kaynaklanır; sonuç aynıdır.
- Matematikteki 8.234 belgenin 7.411'i train'dedir. Train token payı: 256.480 / 316.482 = **%81,04**.

### 7.2 Aynı soru kalıbının farklı sayılarla tekrarı

Rakam-maskeli şablon sayısı yalnızca **31**'dir. En sık şablonlar:

| Maskeli şablon (özet) | Belge |
|---|---:|
| `# * # kaç eder?` → `# * # = #.` | 2.445 |
| `# + # kaç eder?` → `# + # = #.` | 2.431 |
| `# - # kaç eder?` → `# - # = #.` | 1.241 |
| `# * # kaçtır?` | 252 |
| `#x + # = # ise x kaçtır?` | 250 |

`split_group` alanlarından ölçülen aileler: doğrulanmış eski aritmetik 6.117; sözel 334; çarpma 252; denklem 250; bölme 248; kesir 247; toplama 228; çıkarma 220; örüntü 145; mantık 99; yüzde 94.

### 7.3 Aynı cevap yapısının sürekli kullanılması

- Tek adımlı aritmetik cevapları `a op b = c.` biçimindedir. 7.694 cevabın uzunluğu 1–30 karakterdir (%93,4).
- "= içeren" cevaplar baskındır; adım adım çözüm, açıklama veya doğrulama cümlesi yoktur.
- Basit aritmetik cevaplarının bağımsız yeniden kontrolünde **36 şüpheli** bulundu. Bunlar kesir işlemleridir ve otomatik kural kesirleri yanlış işaretlemiş olabilir; bu nedenle "36 yanlış cevap kanıtlandı" denmez. Örnekler (dosya: `mathematics_logic.jsonl`):
  - `v5c_05a712cc2754f59f`: "2/5 * 3/3 kaçtır?" → "2/5 * 3/3 = 2/5."
  - `v5c_143321bab52bb8df`: "7/2 - 6/3 kaçtır?" → "7/2 - 6/3 = 3/2."
  - `v5c_1998b6524bed7390`: "7/4 * 9/9 kaçtır?" → "7/4 * 9/9 = 7/4."
  Kesir toplamları/çıkarma ayrıca elle doğrulanmalıdır; bu raporda kesin yanlış sayısı iddia edilmez.

### 7.4 Tek adımlı aritmetiğin baskınlığı

Ölçülen işlem dağılımı (soru metninden):

- Çarpma: 2.697 belge
- Toplama: 2.659 belge
- Çıkarma: 1.461 belge
- Bölme içeren: yaklaşık 327 belge (karmaşık ifadeler dahil)

Tek adımlı aritmetik, belgelerin yaklaşık %85'ini oluşturur. Cebir (250), sözel problem (250), yüzde (94) ve kesir (38 etiketlenen) azınlıktır. Geometri, olasılık, istatistik, çok adımlı problem ve üs/kök için kural tabanlı etikette anlamlı küme bulunmadı; bunlar ya yoktur ya da "diğer matematik" (538) içinde saklıdır. Her iki durumda da ölçülebilir çeşitlilik yoktur.

### 7.5 Matematik dışı doğal dil içeriğinin yetersizliği

- Matematik cevapları semboliktir; doğal dil açıklaması yoktur. Cevap medyanı 13 karakterdir.
- Model bu kategoriden yalnızca "boşluk → rakam → operatör → rakam → `=`" dizisini öğrenir. Bu, Collapse Analysis Bölüm 7'deki greedy döngü davranışıyla tutarlıdır.

### 7.6 Benzersiz problem türleri ve token dağılımına etki

- Benzersiz problem türü (maskeli şablon): 31.
- Benzersiz metin: 8.234. Yani metinler sayısal olarak benzersizdir; problem türü olarak değildir.
- Token etkisi: matematik, train tokenının %81,0'ını oluşturur. Ağırlık formülü `sqrt(token)` matematiği %44,8 örnekleme oranına indirse bile, kategorinin kendi içindeki çeşitlilik yetersizliği nedeniyle model matematiği şablon olarak öğrenir.
- Matematik hedefi %98 olarak kalır. Öneri, matematiği silmek veya hacmini azaltmak değildir. Öneri, yeni belgelerin en az %40'ının tek adımlı aritmetik dışında olmasını ve her yeni şablon ailesinin belge payının sınırlandırılmasını sağlamaktır.

---

## 8. Eğitim dağılımı için ileride dikkate alınacak sorunlar

Bu bölümde yeni örnekleme ağırlığı belirlenmedi ve eğitim kodu değiştirilmedi. Yalnızca tasarım sırasında dikkate alınması gereken sorunlar listelendi.

1. **Kategori hedefleri ile örnekleme oranları karıştırılmamalıdır.** Hedef %98, "eğitimde %98 matematik" demek değildir. Örnekleme oranı ayrı bir tasarım kararıdır.
2. **Token payı ile belge payı farklıdır.** Matematik belgelerin %84,6'sıdır (8.234/9.738) ve tokenların %81,1'idir. Doğal dağılım korunursa matematik baskın kalır.
3. **Karekök ağırlığı küçük kategorileri çok tekrarlatır.** Önceki koşuda qa ~59 geçiş, matematik ~8 geçiş gördü (Collapse Analysis Bölüm 6.6). Ağırlık, token payına göre matematiği azaltır; ancak küçük kategorilerin aşırı tekrarı ezberi artırır.
4. **Validation planı kategori-eşit örnekleme yapar** (`validation_plan`, kategorileri eşit olasılıkla seçer). Overall loss, doğal dağılımı temsil etmez. Bu durum ileride raporda açıkça adlandırılmalıdır.
5. **Best kriteri şablon ağırlıklı kategorileri ödüllendirebilir.** `assistant_answer_macro_loss`, şablon ezberinin yüksek olduğu kategorilerde düşük loss üretir. Kriter değişikliği tek başına generation'ı düzeltmez; veri ile birlikte düşünülmelidir.
6. **Şablon-dışı validation gerekir.** Mevcut validation, train şablonlarının yeniden örneklemesidir (%87,1 maskeli örtüşme). Gerçek genelleme ancak şablon-dışı validation ile ölçülebilir.
7. **Adım sayısı veri hacmine göre seçilmelidir.** 300 adımda 4,8M token işlendi; bu, 145,9M parametre için 0,033 token/parametredir. Veri büyütülmeden adım artırmak ezberi artırır.

---

## 9. Veri kalitesi sorunları

Örnekler dosya adı ve kayıt kimliği ile verilmiştir. Hiçbir kayıt değiştirilmedi veya silinmedi.

### 9.1 Tam ve normalize tekrarlar

- Tam metin tekrarı: **0 belge** (9.738/9.738 benzersiz).
- Normalize kullanıcı tekrarı: **0**.
- Normalize cevap tekrarı: matematikte 10 fazla belge; talimatta 118 fazla belge (401 belge, 283 benzersiz cevap). Talimat örnekleri: "Evet." 31 kez; "Cümlede 4 kelime var." 23 kez; "Cümlede 3 kelime var." 14 kez. Bunlar kısa cevaplar nedeniyle benzerdir; yine de cevap çeşitliliği sınırlıdır.

### 9.2 Yakın tekrarlar

Kural tabanlı 5-gram Jaccard ≥ 0,80 taramasında 500'den küçük kategorilerde yakın çift bulunmadı (qa, gk, science, technical, english, instruction, coding için 0 çift). Kodlamada parametrik aileler 5-gram taramasında yakın çift üretmedi; ancak rakam maskeleme ile 4 ailede 40'ar belge olduğu doğrudan ölçüldü. Bu, yakın tekrarın gizli biçimidir: metinler farklı sayılar içerdiği için Jaccard düşer, fakat problem türü aynıdır.

### 9.3 Yapay şablon yoğunluğu

- Matematik: 31 şablon, 8.234 belge.
- Kodlama: 160 parametrik belge, 4 aile.
- Talimat: cevap çeşitliliği 283/401 (%70,6).
- Diğer elle yazılmış kategorilerde şablon yoğunluğu ölçülmedi (maskeli benzersizlik tamdır).

### 9.4 Yanlış veya şüpheli cevaplar

- Basit aritmetik: yeniden hesaplamada çelişki bulunmadı (36 kesir kaydı otomatik kural nedeniyle şüpheli işaretlendi; kesin yanlış olarak sunulmaz, bkz. Bölüm 7.3).
- Çeviri doğruluğu bu denetimde bağımsız kaynakla doğrulanmadı.
- Kod cevapları: Python parametrik görevleri rebuild raporunda çalıştırılarak doğrulandı (160/160). Java/C++/HTML/CSS ve elle yazılmış kodlar çalıştırılarak doğrulanmadı.

### 9.5 Anlamsız veya bozuk örnekler

- Boş asistan cevabı: 0 belge (tüm kategorilerde).
- Bozuk JSON veya geçersiz UTF-8: build_stats ve rebuild raporunda 0 olarak ölçüldü; bu denetimde JSONL satırları sorunsuz okundu.
- Çok kısa cevaplar (<10 karakter) talimat ve matematikte yoğundur; bunlar bozuk değildir, fakat öğrenme sinyalini sınırlar.

---

## 10. Train-validation sızıntısı denetimi

| Test | Sonuç |
|---|---|
| Tam metin (normalize) validation ∩ train | **0 / 970** |
| Aynı kullanıcı sorusu iki tarafta | **0 / 970** |
| Rakam-maskeli şablon validation ∩ train | **845 / 970 (%87,1)** |
| Kategoriler arası aynı metin | **0** |

Kategori bazında maskeli şablon örtüşmesi:

| Kategori | Validation belge | Maskeli şablonu train'de olan | Oran |
|---|---:|---:|---:|
| mathematics_logic | 823 | 823 | %100 |
| coding_programming | 26 | 18 | %69,2 |
| instruction_following | 40 | 4 | %10,0 |
| Diğer 5 kategori | 81 | 0 | %0 |

Yorum: Split, tam metin düzeyinde temizdir. Ancak şablon düzeyinde validation, train şablonlarının yeniden örneklemesidir. Bu, validation loss'un iyimser görünmesine neden olur. İleride şablon-dışı validation grubunun ayrılması önerilir; mevcut split bu raporda değiştirilmedi.

---

## 11. Önerilen veri toplama hedefleri

Aşağıdaki hedefler, Bölüm 6'daki tahminlerin gerekçeli karşılığıdır. Kesin gereklilik değildir.

1. **Sıra:** Önce çeşitlilik ve doğal dil, sonra hacim. Matematikte yeni tek adımlı aritmetik eklenmez.
2. **Alt konu başına taban:** Her alt konu için en az 50–100 benzersiz, doğal örnek hedeflenmelidir.
3. **Şablon sınırı:** Her maskeli şablon ailesi, kategori belgelerinin en fazla %10'unu oluşturmalıdır.
4. **Uzunluk çeşitliliği:** Her kategoride kısa (1–30), orta (31–120) ve uzun (121+ karakter) cevap bantlarının her biri temsil edilmelidir.
5. **Çok turluluk:** qa_chat'te çok turlu ve açık uçlu konuşmalar eklenmelidir.
6. **Doğrulama:** Matematik cevapları bağımsız hesapla; kod cevaplarını çalıştır; çevirileri çift yönlü kontrol et.
7. **Validation:** Şablon-dışı ayrı bir validation grubu oluşturulmalıdır.
8. **Kaynak çeşitliliği:** Elle yazılmış tek yazar üslubu, farklı yazar/anlatım biçimleriyle genişletilmelidir.

Onay olmadan veri toplama, silme veya dosya değiştirme yapılmayacak.

---

## 12. Sonraki aşama önerileri

Bu bölüm öneridir; uygulanmadı.

1. Kullanıcı onayı ile Bölüm 11'deki hedeflere göre yeni veri toplama planı hazırlanmalıdır.
2. Yeni veri, şablon sınırı ve alt konu tabanları ile kabul edilmelidir.
3. Eğitim dinişimi bu aşamada tasarlanmamalıdır.
4. Veri büyütülüp çeşitlendirildikten sonra aynı benchmark ile generation ölçülmelidir.
5. Repetition penalty gibi decoding düzeltmeleri, veri ve bütçe düzeltildikten sonra ayrı deney olarak değerlendirilmelidir.

---

## 13. Analizin bütünlüğü

| Koşul | Durum |
|---|---|
| Sekiz kategori ayrı ayrı incelendi | Evet |
| Veriler gerçek dosyalardan hesaplandı | Evet |
| Kategori hedefleri doğru uygulandı | Evet (normalize edilmedi) |
| Kapsam puanı yöntemi açıklandı | Evet (Bölüm 2.3) |
| Eksik veri gerekçelendirildi | Evet (Bölüm 6) |
| Matematik özel olarak incelendi | Evet (Bölüm 7) |
| Mevcut dosyalar değiştirilmedi | Evet; yalnızca yeni rapor oluşturuldu |
| Checkpoint SHA-256 öncesi/sonrası aynı | Bkz. aşağıdaki tablo |
| Gerçek eğitim başlatılmadı | Evet |

Analiz öncesi hash kontrolü çalıştırıldı. Analiz sonrası hash kontrolü rapor yazımından sonra yeniden çalıştırılacak ve sonuç bu tablonun altına eklenecektir.

