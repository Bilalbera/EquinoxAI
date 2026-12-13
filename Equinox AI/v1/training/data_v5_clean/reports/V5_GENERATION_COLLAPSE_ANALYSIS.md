# EquinoxAI V5 — Generation Collapse Analysis

Tarih: 2026-12-09
Kapsam: yalnızca teşhis. Eğitim başlatılmadı, optimizer/scheduler çalıştırılmadı,
checkpoint yazılmadı, veri ve kod değiştirilmedi.
Çalışma dizini: `Equinox AI/v1`

Ölçüm betikleri proje dışında (`%TEMP%\eq_v5_analysis`) çalıştı, checkpoint'ler
`map_location="cpu"` ile salt okunur yüklendi ve analiz sonunda silindi.

---

## 1. Yönetici özeti

**Kısa cevap:** Modelin çökmesinin ana nedeni tokenizer uyumsuzluğu veya
generation kodu hatası değildir. Ana neden, eğitim verisinin neredeyse tamamının
(`%81,1`) tek şablonlu aritmetik olması ve modelin bu veride yalnızca
"`EquinoxAI:` sonrası boşluk → rakam → `=` → rakam" dizisini öğrenmiş olmasıdır.
300 adım / 4,8M token, 145,9M parametreli model için dil öğrenmeye yetmedi.
Validation loss'un düşmesi gerçek bir dil becerisi değil, **şablon ezberidir**:
validation belgelerinin `%87,1`'inin rakam maskelenmiş şablonu train'de birebir var;
matematikte bu oran `%100`.

Ölçülen başlıca kanıtlar:

1. **Veri:** Train 325.250 token. Matematik 263.891 token = **%81,13**. Tüm
   rakam token'ları corpus'un **%24,78**'i; tek başına boşluk token'ı (`Ġ`, id 220)
   **%11,82**. En sık 4 token: `Ġ` (%11,82), `:` (%5,63), `1` (%3,79), `2` (%3,62).
2. **İlk hedef token:** Asistan turu başladıktan sonraki ilk token, train'de
   **%82,3** oranında tek başına boşluktur (matematikte **%97,0**). Yani model
   "cevabın ilk token'ı" olarak neredeyse her zaman boşluk görür.
3. **İlk token olasılıkları (yeni 300):** Matematik prompt'unda boşluk olasılığı
   **0,950–0,960**; matematik dışı 17 prompt'ta en yüksek olasılık yalnızca
   **0,047–0,214** ve entropi **7,0–8,0 nat**. 20 prompt'ta yalnızca 3 farklı
   top-1 token var: `Ġ` (9), `ĠC` (9), `Ġdef` (2).
4. **Tekrar:** Yeni 300 greedy modda 12 prompt'un 5'inde EOS üretti; ortalama en
   uzun aynı-token dizisi **59**, ortalama 4-gram tekrar oranı **0,792**, ortalama
   benzersiz token oranı **0,176**. En uzun dizi 95 token (`1111…`).
5. **Eski model:** 12 prompt'un 12'sinde de aynı ezber cümleyi üretti
   ("Tabii, bunu yapabilirim. İşlem tamamlandı."), top-1 `ĠTab` 20 prompt'un
   13'ünde ve olasılık 0,96'ya kadar çıkıyor. Yani eski model de dil üretmiyor;
   başka bir sabit moda kilitlenmiş.
6. **Uyumluluk:** Checkpoint vocab 248.077 = tokenizer vocab; PAD 248.044,
   BOS 248.045, EOS 248.046; `load_state_dict(strict=True)` eksik/fazla anahtar
   vermedi; logits `(1, 3, 248077)` ve tamamen sonlu; 6 checkpoint'te NaN/Inf yok.
7. **Maskesi:** Assistant kaybı ile all-token kaybı ayrı ve doğru hesaplanıyor.
   Validation'da korunan (loss'a giren) pozisyon oranı **%48,2**; yani kullanıcı
   turları gerçekten maskeleniyor. Bu bir maskeleme hatası değil.

**Karar:** Önce veri bileşimi ve hacmi düzeltilmeli, sonra eğitim uzatılmalı.
Decoding düzeltmeleri (repetition penalty vb.) semptomu gizler, nedeni çözmez.

---

## 2. İncelenen dosyalar ve checkpoint'ler

### 2.1 Raporlar ve kod (okundu, değiştirilmedi)

| Dosya | Ne için |
|---|---|
| `training/data_v5_clean/reports/V5_TRAINING_300_REPORT.md` | Eğitim eğrisi, kategori ağırlıkları, validation tabloları |
| `training/data_v5_clean/reports/V5_GENERATION_BENCHMARK.md` | 21 test, ilk token dağılımı, örnek çıktılar |
| `training/data_v5_clean/reports/V5_CHECKPOINT_COMPARISON.md` | Hash'ler, eski/yeni karşılaştırma |
| `training/data_v5_clean/reports/V5_TRAINING_METRICS.json` | Ham metrikler |
| `training/data_v5_clean/reports/V5_GENERATION_RESULTS.json` | Ham benchmark sonuçları |
| `training/data_v5_clean/reports/train_300_console_partial_100.log` | 100. adımda duran ilk koşu |
| `training/data_v5_clean/reports/train_300_console.log` | Tamamlanan 300 adım |
| `config.py` | `VOCAB_SIZE`, `MAX_SEQ_LEN`, `TRAIN_CATEGORY_WEIGHTS_V5_CLEAN` |
| `model/model.py` | `generate`, `_apply_repetition_penalty`, `_ban_repeated_ngrams` |
| `training/chat_format.py` | Eğitim/inference prompt biçimi, loss maskesi, EOS ekleme |
| `training/dataset.py` | Pencere örnekleme, kategori ağırlıkları, validation planı |
| `training/evaluate.py` | `batch_metrics`, `validation_metrics`, `category_macro_metrics` |
| `generate.py` | CLI üretim yolu |
| `training/data_v5_build/benchmark_v5_clean.py` | Benchmark'ın gerçek üretim ayarları |
| `tokenizer/tokenizer.py`, `tokenizer/tokenizer_config.json` | Özel token'lar, decode |

### 2.2 Checkpoint'ler (salt okunur)

Dosya adları tahmin edilmedi; `training/checkpoints/` dizini listelendi.

| Dosya | Boyut (bayt) | SHA-256 (ilk/son 8) | Adım |
|---|---:|---|---:|
| `equinoxai_v5.pt` | 1.751.285.635 | `b9513750…6b5fd4d6` | 1000 |
| `equinoxai_v5_best.pt` | 1.751.287.175 | `ccbdc70b…036849d3` | 1000 |
| `equinoxai_v5_clean_100.pt` | 1.751.288.907 | `8b9135f0…59912da6` | 100 |
| `equinoxai_v5_clean_200.pt` | 1.751.288.907 | `acea78e6…432ad5ea5`* | 200 |
| `equinoxai_v5_clean_300.pt` | 1.751.288.843 | `6db424cd…c5b80bb`* | 300 |
| `equinoxai_v5_clean_300_best.pt` | 1.751.290.383 | `637ce2d9…9df7758c` | 300 |

\* Kısaltılmış gösterim; tam değerler Bölüm 3'te.

Analiz öncesi ve sonrası hash'ler aynıdır (Bölüm 13).

---

## 3. Checkpoint karşılaştırması

| Checkpoint | Adım | Parametre (state_dict) | Tekil parametre | NaN/Inf | Optimizer | Scheduler | Kayıtlı LR |
|---|---:|---:|---:|---:|---|---|---:|
| `equinoxai_v5.pt` | 1000 | 272.946.176 | 145.930.752 | 0 | var | var, `last_epoch=1000`, `total_steps=10000` | 7,83797e-5 |
| `equinoxai_v5_best.pt` | 1000 | 272.946.176 | 145.930.752 | 0 | var | aynı | 7,83797e-5 |
| `equinoxai_v5_clean_100.pt` | 100 | 272.946.176 | 145.930.752 | 0 | var | `last_epoch=100` | 8e-5 |
| `equinoxai_v5_clean_200.pt` | 200 | 272.946.176 | 145.930.752 | 0 | var | `last_epoch=200` | 7,997986e-5 |
| `equinoxai_v5_clean_300.pt` | 300 | 272.946.176 | 145.930.752 | 0 | var | `last_epoch=300` | 7,991947e-5 |
| `equinoxai_v5_clean_300_best.pt` | 300 | 272.946.176 | 145.930.752 | 0 | var | `last_epoch=300` | 7,991947e-5 |

**Parametre sayısı farkı açıklaması:** `state_dict` içinde `embedding.weight` ve
`lm_head.weight` ayrı anahtar olarak durur; `TIE_EMBEDDINGS = True` olduğu için
bellekte tek tensördür (`data_ptr` eşit: ölçüldü `True`). `248.077 × 512 =
127.015.424` çift sayılan kısımdır: `272.946.176 − 127.015.424 = 145.930.752`.
Yani rapordaki 145.930.752 doğrudur; 272.946.176 yalnızca anahtar toplamıdır.

**Tekil parametre doğrulaması:** `EquinoxAI()` üzerinde `sum(p.numel() for p in
model.parameters())` = **145.930.752** (ölçüldü).

**`_300` ile `_300_best` ağırlıkları birebir aynı:** 300'ün tüm tensörleri
karşılaştırıldı; farklı tensör sayısı **0**, maksimum mutlak fark **0,0**. Dosya
hash'leri farklı, çünkü dosyalar ayrı yazıldı; ağırlıklar aynı.

**Metadata tutarsızlığı (küçük, ölçüldü):** `equinoxai_v5_clean_300.pt` içinde
`assistant_answer_macro_loss` ve `all_token_macro_loss` alanları **`None`**;
`_300_best.pt` içinde 4,7849957 ve 6,2002595. `macro_val_loss` iki dosyada da
4,7849957. Bu, normal checkpoint kaydının best güncellemesinden önce yapılmasından
kaynaklanır. Ağırlıklar aynı olduğu için davranışı etkilemez; yalnızca metadata
eksiktir.

**Eski modelin 1000 adımda validation loss'u 0,1114 / makro 0,1938.** Bu değer
`assistant_answer` kaybı değildir (eski koşunun metriği farklı adla kaydedilmiş);
bu yüzden eski modelle "aynı metriğe göre" eğitim karşılaştırması yapılamaz.
Karşılaştırma yalnızca aynı validation pencerelerinde yeniden ölçümle yapıldı.

---

## 4. İlk token olasılıkları

Yöntem: `chat_format.encode_prompt` ile üretim biçiminde prompt; modelin son
pozisyon logitleri; float32 softmax (float64'te normalize edildi). Top-k veya
temperature uygulanmadı; ham dağılım ölçüldü. 20 prompt, 8 konu türü.

### 4.1 Özet

| Model | Farklı top-1 token | Ortalama entropi | Top-1 aralığı | Top-5 kütle aralığı |
|---|---:|---:|---|---|
| Eski 1000 Step | 4 | 1,29 nat (0,04–3,41) | 0,2285–0,9938 | 0,597–0,995 |
| Yeni 300 Step | 3 | 6,28 nat (0,45–7,96) | 0,0467–0,9598 | 0,168–0,977 |
| Yeni 100 Step | 1 | 9,07 nat (5,91–9,37) | 0,2724–0,5718 | 0,277–0,572 |

Yeni 100 modeli 20 prompt'un **20'sinde** aynı top-1 token'ı seçti: `Ġ` (boşluk).
Yeni 300 modeli 20 prompt'un **18'inde** iki token'dan birini seçti: `Ġ` veya `ĠC`.

### 4.2 Prompt bazında (yeni 300 ve eski 1000)

`Ġ` = tek başına boşluk (id 220). Değerler top-1 olasılığıdır.

| Prompt | Eski top-1 | p | Yeni 300 top-1 | p | Yeni entropi |
|---|---|---:|---|---:|---:|
| Merhaba, nasılsın? | `ĠTab` | 0,960 | `ĠC` | 0,050 | 7,74 |
| Bana günün nasıl geçtiğini anlat. | `ĠTab` | 0,903 | `Ġ` | 0,072 | 7,29 |
| Türkiye'nin başkenti neresidir? | `ĠTab` | 0,229 | `Ġ` | 0,119 | 7,57 |
| 17 + 26 kaçtır? | `Ġ` | 0,994 | `Ġ` | 0,957 | 0,47 |
| 12 × 8 kaçtır? | `Ġ` | 0,993 | `Ġ` | 0,957 | 0,47 |
| 3x + 5 = 20 denkleminde x kaçtır? | `Ġ` | 0,972 | `Ġ` | 0,960 | 0,45 |
| Python'da toplam fonksiyonu yaz. | `Ġdef` | 0,982 | `Ġdef` | 0,214 | 7,03 |
| JavaScript'te toplam fonksiyonu yaz. | `Ġdef` | 0,976 | `Ġdef` | 0,200 | 7,10 |
| `print('Merhaba'` neden hata veriyor? | `ĠTab` | 0,851 | `ĠC` | 0,070 | 7,20 |
| Suyun kimyasal formülü nedir? | `ĠTab` | 0,730 | `Ġ` | 0,060 | 7,78 |
| Newton'un ikinci yasası nedir? | `ĠTab` | 0,769 | `ĠC` | 0,049 | 7,79 |
| Fotosentez nedir? | `ĠTab` | 0,684 | `Ġ` | 0,061 | 7,90 |
| Çeviri: The cat is sleeping… | `ĠTab` | 0,553 | `ĠC` | 0,057 | 7,88 |
| Çeviri: Bugün hava çok güzel. | `ĠTab` | 0,821 | `ĠC` | 0,053 | 7,96 |
| Sadece tek kelimeyle cevap ver… | `ĠTab` | 0,560 | `ĠC` | 0,055 | 7,77 |
| Şu metni özetle: Ankara… | `ĠTab` | 0,828 | `ĠC` | 0,060 | 7,67 |
| JSON nedir? | `ĠTab` | 0,567 | `Ġ` | 0,102 | 7,53 |
| Bana bir hikâye başlangıcı yaz. | `ĠTab` | 0,674 | `ĠC` | 0,047 | 7,68 |
| Hello, how are you? | `Ġhow` | 0,959 | `ĠC` | 0,054 | 7,87 |
| What is 17 plus 26? | `Ġ` | 0,993 | `Ġ` | 0,950 | 0,53 |

### 4.3 İlk 20 token (tam liste, seçili prompt'lar)

Format: `token:olasılık`. `Ġ` = boşluk.

**Merhaba, nasılsın? — yeni 300:** `ĠC:0.050  Ġ:0.043  ĠBir:0.040  ĠBu:0.025  Ġı:0.023
Ġdef:0.022  ĠI:0.019  ĠS:0.011  ĠB:0.011  ĠK:0.011` (11–20 arası < 0,01; tam liste
`model_stats.json` çıktısında kayıtlıydı, geçici klasörle silindi).

**17 + 26 kaçtır? — yeni 300:** `Ġ:0.957  Ġğr:0.010  ĠDaha:0.008  Ġx:0.0002
Ġ-:0.0001  Ġbu:0.0001  ĠC:0.0001  Ġ':0.0001  Ġdef:0.0001  ĠGü:0.0001`
(11–20 arası ≈ 0; kalan kütle 0,023).

**Python fonksiyonu — yeni 300:** `Ġdef:0.214  Ġfunction:0.039  Ċ:0.025
ĠBir:0.020  ĠBu:0.020  ĠC:0.020  Ġı:0.016  ĠI:0.013  ĠK:0.007  ĠB:0.007`
(11–20 arası < 0,007).

**Merhaba, nasılsın? — eski 1000:** `ĠTab:0.960  ĠMikro:0.006  Ġwhere:0.005
Ġdef:0.002  Ġi:0.001  ĠTürkiye:0.001  ĠAtat:0.001  ĠDü:0.001  ĠYap:0.001  Ġİ:0.0004`

**17 + 26 kaçtır? — eski 1000:** `Ġ:0.994` ve 2.–10. token'ların her biri < 0,001.
Top-5 kütle 0,995. Yani eski model de matematikte tek bir "boşluk" kararı veriyor.

### 4.4 Yorum

- Yeni 300 modeli **içerikten bağımsız** değil: rakam içeren prompt'ta boşluk
  olasılığı 0,95'e çıkıyor, diğerlerinde 0,05–0,12. Ancak bu tek bir özelliktir
  ("rakam gördüm"), dil üretimi değildir.
- Matematik dışında dağılım neredeyse düzgündür: entropi 7–8 nat, sözlük entropisi
  `ln(248077) = 12,42`. Top-5 kütle 0,17–0,23. Bu, "öğrenilmiş bir cevap başlangıcı"
  değil, "öğrenilmemiş bir dağılım" demektir.
- Eski modelin tam tersi vardır: aşırı güvenli, tek bir ezber cevaba kilitli
  (`ĠTab`, p 0,96). İki model de prompt'u anlamıyor; biri ezberliyor, diğeri
  öğrenmemiş.

---

## 5. Prompt'lar arası dağılım analizi

20 prompt'un tüm 248.077 boyutlu ilk-token dağılımı karşılaştırıldı (190 çift).

| Model | Cosine ort. | Cosine min | Cosine maks | JS ort. | JS min | JS maks | Ortalama top-5 Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eski 1000 | 0,4407 | 0,00009 | 1,0000 | 0,3858 | 0,00006 | 0,6876 | 0,423 |
| Yeni 300 | 0,6763 | 0,0196 | 1,0000 | 0,2016 | 0,000003 | 0,6284 | 0,466 |
| Yeni 100 | 0,99996 | 0,99974 | 1,0000 | 0,0150 | 0,000002 | 0,0665 | 0,670 |

- **Yeni 100:** Bütün prompt'lar için dağılım pratikte aynı (cosine 0,99996).
  Model istemi tamamen yok sayıyor. Bu, benchmark'taki "21/21 `<220>` ile başladı"
  gözlemiyle birebir uyumlu.
- **Yeni 300:** Cosine ortalaması yükseldi ama JS düştü; ikisi birlikte
  "dağılımlar birbirine benziyor çünkü hepsi düzgün" anlamına gelir. En yüksek
  benzerlik `matematik_topla` ↔ `matematik_carpma` (cosine 1,0, JS 0,000003) —
  model iki farklı işlemi ayırt etmiyor, yalnızca "rakam var" diyor.
- **Eski 1000:** En yüksek benzerlik yine iki matematik prompt'u arasında
  (cosine 1,0). 13 prompt'ta aynı `ĠTab` seçildiği için dağılımlar birbirine
  yakın, ama matematik/kod prompt'ları ayrışıyor (JS 0,69'a kadar).
- **Sonuç:** Hiçbir modelde "içeriğe göre farklılaşan, düşük entropili" bir
  dağılım yok. Yeni 300'de farklılaşma yalnızca "rakam var / yok" düzeyinde.

---

## 6. Token frekansı ve veri seti analizi

Kaynak: `training/data_v5_clean/*.jsonl`,
`training/dataset_v5_clean.json`. Her belge `chat_format.document_token_labels`
ile (eğitimdeki gibi, tur sonu EOS dahil) tokenize edildi.

### 6.1 Toplam

| Ölçüm | Değer |
|---|---:|
| Train belge | 8.768 |
| Train token (EOS dahil) | 325.250 |
| Loss'a giren (assistant) token | 138.168 (**%42,5**) |
| Validation belge | 970 |
| Validation token | 35.780 (rapordaki 34.810, EOS'suz metadata sayımıdır) |
| Validation assistant token | 15.228 (%42,6) |

### 6.2 En sık 20 token (train)

| # | ID | Parça | Adet | Oran |
|---:|---:|---|---:|---:|
| 1 | 220 | `Ġ` (boşluk) | 38.448 | %11,82 |
| 2 | 25 | `:` | 18.317 | %5,63 |
| 3 | 16 | `1` | 12.333 | %3,79 |
| 4 | 17 | `2` | 11.782 | %3,62 |
| 5 | 19 | `4` | 11.043 | %3,40 |
| 6 | 18 | `3` | 10.980 | %3,38 |
| 7 | 13 | `.` | 9.404 | %2,89 |
| 8 | 198 | `Ċ` (satır sonu) | 9.138 | %2,81 |
| 9 | 82599 | `ıcı` | 8.783 | %2,70 |
| 10 | 40 | `I` | 8.782 | %2,70 |
| 11 | 42 | `K` | 8.775 | %2,70 |
| 12 | 3204 | `ino` | 8.770 | %2,70 |
| 13 | 14252 | `xA` | 8.770 | %2,70 |
| 14 | 39763 | `ullan` | 8.768 | %2,70 |
| 15 | 23734 | `Equ` | 8.768 | %2,70 |
| 16 | 248046 | `<\|im_end\|>` | 8.768 | %2,70 |
| 17 | 30 | `?` | 8.110 | %2,49 |
| 18 | 283 | `Ġ=` | 7.588 | %2,33 |
| 19 | 189025 | `Ġkaç` | 7.465 | %2,30 |
| 20 | 20 | `5` | 6.830 | %2,10 |

Devamı (21–30): `Ġeder` 5.958, `6` 5.949, `0` 5.868, `8` 5.415, `Ġ+` 5.400,
`7` 5.309, `Ġ*` 5.102, `9` 5.100, `Ġ-` 2.981, `,` 1.603.

Not: 9–15. satırlar Türkçe `ıcı`, `Kullanıcı`, `EquinoxAI` parçalarıdır. Yani en
sık token'ların çoğu sabit şablon metnidir, dil değildir. `<|im_end|>` sayısı
8.768 = train belge sayısı: her belgede tam bir belge-sonu EOS var (ayrıca her
asistan turunda tur-sonu EOS eklenir).

### 6.3 Oranlar

| Ölçüm | Oran |
|---|---:|
| Tek başına boşluk token'ı (`Ġ`, 220) | %11,82 |
| Tüm saf-rakam token'ları (0–9) | **%24,78** |
| `1` token'ı (id 16) | %3,79 |
| `:` | %5,63 |
| `=` içeren token'lar (`Ġ=`) | %2,33 |
| `?` | %2,49 |

**`1` ve `C` tokenizer kontrolü:** `1` tek tokendır: id 16. `C` tek tokendır:
id 34. Çok karakterli metin (`Cümlede`) 4 tokendır: `C`(34), `üm`(46905),
`le`(273), `de`(442). Yani "C" bir "kelime başı" değil, tek harf token'ıdır.
`C` harfinin corpus payı **0,0003** (neredeyse yok). Buna karşın `ĠC` (id 351,
boşluk+C) 118 kez asistan cevabının ilk token'ıdır. Benchmark'ta görülen "C"
çıktısı, bu düşük frekanslı harfin eğitilmemiş dağılımda rastgele seçilmesidir.

### 6.4 Kategori bazında

| Kategori | Belge | Token | Corpus payı | Rakam payı | Boşluk payı | `1` payı |
|---|---:|---:|---:|---:|---:|---:|
| mathematics_logic | 7.411 | 263.891 | **%81,13** | **%29,48** | %16,92 | **%14,11** |
| instruction_following | 361 | 17.906 | %5,51 | %4,75 | %4,86 | %2,56 |
| coding_programming | 238 | 12.999 | %4,00 | %13,34 | %9,10 | %4,82 |
| english_translation | 231 | 9.029 | %2,78 | %0,00 | %2,60 | %0,04 |
| general_knowledge | 225 | 8.456 | %2,60 | %2,28 | %3,75 | %1,09 |
| science_technology | 117 | 4.853 | %1,49 | %0,43 | %2,76 | %0,35 |
| qa_chat | 87 | 4.159 | %1,28 | %0,10 | %2,16 | %0,07 |
| technical_explanations | 98 | 3.957 | %1,22 | %0,05 | %2,53 | %0,05 |

**Asistan cevabının ilk token'ı (kategori bazında):**

| Kategori | En sık ilk token | Oran |
|---|---|---:|
| mathematics_logic | `Ġ` (boşluk) | **%97,0** |
| instruction_following | `ĠC` | %31,9 |
| coding_programming | `Ġdef` | %57,6 |
| english_translation | `ĠI` | %13,4 |
| general_knowledge | `Ġ` | %5,8 |

Tüm kategorilerde birleşik: `Ġ` **%82,3**. Eğitimde "cevabın ilk token'ı" neredeyse
her zaman boşluktur. Bu, `EquinoxAI: ` biçimindeki sonda boşluk + tokenizer'ın
`\s+(?!\S)` kuralından kaynaklanır (bkz. 9.2).

### 6.5 Matematik verisinin yapısı

- 8.234 matematik belgesinin 7.896'sında (`%95,9`) ` = ` vardır.
- Medyan cevap uzunluğu 14 karakter, p90 = 25, en uzun 70.
- İşlem dağılımı (train): `*` 2.442, `+` 2.380, `-` 1.302, `×` 268, diğer 1.019.
- Belge başına ortalama 59,5 *karakterlik* cevap; token olarak ~32 token/belge.
- Rakam-maskeli şablon sayısı train'de yalnızca **31**; validation'da **26**.
  Validation'ın **823/823** matematik belgesinin şablonu train'de var.

### 6.6 `%44,8` ağırlığın kaynağı ve anlamı

`config.py` içindeki `TRAIN_CATEGORY_WEIGHTS_V5_CLEAN["mathematics_logic"] =
0,448427544`. Formül `sqrt(token)/Σsqrt(token)`; 263.891 matematik token'ından
hesaplandı (doğrulandı: `sqrt(263891)=513,70`; toplam `1145,86`; oran 0,44843).

Kritik ayrım:

- **Ağırlık** = örnekleme olasılığı = %44,8.
- **Gerçek token payı** = %81,13.

Yani ağırlık, matematiği *token payına göre azaltır*, artırmaz. Ama ters yönde
küçük kategorileri çok fazla tekrarlatır: 300 adım × 16 dizi = 4.800 dizi.
- Matematik: ~0,45 × 4.800 = ~2.160 dizi → 2,16M token / 263.891 = **~8,2 geçiş**.
- qa_chat: ~0,051 × 4.800 = ~245 dizi → 245K token / 4.159 = **~59 geçiş**.
- science_technology: ~0,066 × 4.800 = ~316 dizi → **~44 geçiş**.
- technical_explanations: ~0,051 × 4.800 = ~246 dizi → **~43 geçiş**.

(Bu sayılar 1.000 token'lık pencerelerin belgeleri birleştirdiği gerçeğine göre
üst sınırdır; belge görülme sayısı daha yüksektir.)

**Sonuç:** "Matematik ağırlığı diğer kategorileri bastırdı" iddiası, token payı
açısından **yanlıştır**. Asıl sorun, verinin kendisinin %81 matematik olmasıdır;
küçük kategoriler ise az veriyle onlarca kez tekrarlanır.

---

## 7. Tekrarlama davranışı

Yöntem: 12 prompt, 96 token sınırı, seed 1234, `model.generate` ile aynı kod
yolu. Greedy = argmax; sampling = T 0,7, top-k 40, repetition penalty yok.

### 7.1 Toplu ölçüm

| Model | Mod | Ort. token | EOS | Ort. en uzun aynı dizi | Ort. 4-gram tekrar | Ort. benzersiz |
|---|---|---:|---:|---:|---:|---:|
| Eski 1000 | greedy | 14,6 | 12/12 | 1,0 | 0,000 | 0,865 |
| Eski 1000 | sampling | 15,9 | 12/12 | 1,2 | 0,000 | 0,870 |
| Yeni 300 | greedy | 67,1 | 5/12 | **59,0** | **0,792** | **0,176** |
| Yeni 300 | sampling | 9,1 | 12/12 | 1,8 | 0,000 | 0,708 |

Eski model 12/12 EOS ile 13 token'lık aynı cümleyi bitiriyor: tekrar yok, ama
tek bir ezber cümle var. Yeni modelde tam tersi: döngü var, bitirme yok.

### 7.2 Örnek çıktılar (gerçek, greedy)

| Model | Prompt | Çıktı | Token | EOS | En uzun dizi | 4-gram tekrar |
|---|---|---|---:|---|---:|---:|
| Eski | Merhaba, nasılsın? | `Tabii, bunu yapabilirim. İşlem tamamlandı.` | 13 | var | 1 | 0,00 |
| Eski | 17 + 26 kaçtır? | `48 + 10 = 1.` | 12 | var | 1 | 0,00 |
| Eski | Python fonksiyonu | `def bubble_sort(n):\n    return n\nBu fonksiyon, verilen giriş üzerinde işlem yapar.` | 24 | var | 1 | 0,00 |
| Yeni 300 | Merhaba, nasılsın? | `Cümlede 111111111111111111110.` | 28 | var | 20 | 0,68 |
| Yeni 300 | Bana günün nasıl geçtiğini anlat. | `1111…` (96 token) | 96 | yok | 95 | 0,99 |
| Yeni 300 | Türkiye'nin başkenti neresidir? | `1111…` (96 token) | 96 | yok | 95 | 0,99 |
| Yeni 300 | 17 + 26 kaçtır? | `1 = 1 = 33333333333 = 3 = 3 = 3 = 1 = 3.` | 35 | var | 11 | 0,75 |
| Yeni 300 | Python fonksiyonu | `def carp_2222…` (96 token) | 96 | yok | 93 | 0,97 |
| Yeni 300 | Fotosentez nedir? | `1111…` (96 token) | 96 | yok | 95 | 0,99 |

Sampling (yeni 300) örnekleri: `I I` (3 token, EOS), `212 yaşındadır ve 3.`,
`def topla_25_33 * 5(): return 1_32_7_45`. Sampling tekrarı kırıyor ama anlamlı
metin üretmiyor.

### 7.3 Tekrar nerede başlıyor?

Greedy adım adım izlendi (`f_probe.py`):

| Model | Prompt | Üretilen ilk 8 token | İlk token olasılığı |
|---|---|---|---:|
| Eski | Merhaba | `ĠTab ii , Ġbunu Ġyapabil irim . Ġİş` | 0,96 |
| Eski | 17 + 26 | `Ġ 4 8 Ġ+ Ġ 1 0 Ġ=` | 0,994 |
| Yeni 300 | Merhaba | `ĠC üm le de Ġ 1 1 1` | 0,050 |
| Yeni 300 | Başkent | `Ġ 1 1 1 1 1 1 1` | 0,119 |
| Yeni 300 | 17 + 26 | `Ġ 1 Ġ= Ġ 1 Ġ= Ġ 3` | 0,957 |
| Yeni 300 | Python | `Ġdef Ġcarp _ 2 2 2 2 2` | 0,214 |

**Tekrar ilk token'da başlamıyor.** İlk karar (boşluk) doğru; ikinci token'da
rakam seçiliyor ve sonra her adımda en olası devam yine bir rakam olduğu için
döngü kilitleniyor. Yani sorun "ilk token çökmesi" değil, "rakam sonrası dağılımın
öğrenilmemiş olması"dır. `1` rakamının corpus payı %3,79 ile tüm rakamların en
yükseği olduğu için greedy döngüsü `1`'e oturuyor.

---

## 8. Eğitim ve validation davranışının incelenmesi

### 8.1 Gerçek eğitim bütçesi

| Ölçüm | Değer | Kaynak |
|---|---:|---|
| Optimizer step | 300 | `V5_TRAINING_METRICS.json` |
| Batch × grad_accum | 2 × 8 = 16 dizi | aynı |
| Dizi uzunluğu | 1.000 | `config.MAX_SEQ_LEN` |
| İşlenen token | 4.800.000 | 300 × 16.000 |
| Train token | 325.250 | ölçüldü |
| **Token üzerinden geçiş** | **14,76** | 4.800.000 / 325.250 |
| Loss'a giren token üzerinden geçiş | 34,74 | 4.800.000 / 138.168 |
| Model parametresi | 145,93M | ölçüldü |
| Parametre başına görülen token | 0,033 | 4,8M / 145,9M |

Kıyas: aynı boyutta bir modelde anlamlı dil öğrenimi için tipik olarak
parametre başına en az 20 token (Chinchilla) gerekir; burada 0,033'tür. Yani
**600 kat** eksik. Bu, "300 adım az" demenin ölçülmüş halidir.

### 8.2 Train loss neden düşüyor?

Train loss 9,78 → 3,50 (son 100 ort.). Model 4,8M token'da en sık dizileri
öğrendi: `EquinoxAI:`, boşluk, rakam, `=`, `.` ve EOS. Matematik verisi corpus'un
%81'i ve şablonu 31 çeşit olduğu için bu diziler hızla öğrenilir. Train loss'un
düşmesi dil öğrendiğini göstermez; **şablonu öğrendiğini** gösterir.

### 8.3 Assistant ve all-token loss farkı

| Metrik (300. adım) | Değer | PPL |
|---|---:|---:|
| assistant_answer loss | 5,5257 | 251,1 |
| assistant_answer makro | 4,7850 | 119,7 |
| all_token loss | 6,4531 | 634,6 |
| all_token makro | 6,2003 | 492,9 |

Fark beklenen yöndedir: all-token, maskelenmiş kullanıcı turlarını da içerir ve
kullanıcı metni daha çeşitlidir. `assistant_answer` 96.577 token, `all_token`
200.000 pozisyon üzerinden hesaplandı. **Not:** `windows: 100` görünmesine karşın
`category_macro_metrics` `batch_size=2` ile çağrıldığı için 100 pencere × 2 dizi =
200 dizi değerlendirilir; 200.000 pozisyon buradan gelir. Loss değerleri doğrudur,
yalnızca etiket yanıltıcıdır. Benchmark `batch_size=1` kullandığı için aynı
pencerelerde küçük farklar oluşur (ör. general_knowledge 4,5192 vs 4,5307).

### 8.4 Validation gerçekten "doğal dağılım" mı?

Hayır, ölçüldü: `dataset.validation_plan` kategori adlarını **eşit olasılıkla**
seçer (`rng.choices(names, k=1)`, `training/dataset.py:1006`). Yani overall
validation'da matematik payı ~%12,5'tir, gerçek token payı %81 değil. Validation
"doğal token dağılımını" değil, "kategori başına eşit ağırlığı" temsil eder.
Bu, raporda "doğal dağılım korunur" ifadesiyle çelişir. Sonucu: overall loss 5,53
matematik dışı kategorilerin yüksek loss'ları tarafından yukarı çekilir; makro
loss ise 4,79'a iner çünkü matematik (1,65) ve kodlama (2,77) düşüktür.

### 8.5 Validation neden generation'dan bu kadar farklı?

| Kanıt | Değer |
|---|---:|
| Validation belgelerinde rakam-maskeli şablonu train'de olan oran | **%87,1** (845/970) |
| Matematik validation'da aynı oran | **%100** (823/823) |
| Matematik validation'ın farklı şablon sayısı | 26 |
| Matematik train'in farklı şablon sayısı | 31 |
| Validation belgelerinin matematik payı | %84,8 (823/970) |

Validation, train şablonlarının yeniden örneklenmesidir. Model teacher forcing
altında "boşluk, sonra sayı, sonra `=`, sonra sayı" dizisini doğru tahmin eder;
loss düşer. Serbest üretimde ise aynı dağılımdan **her adımda** örneklemek
gerekir ve 300 adımda öğrenilmemiş uzun-vade yapısı (Türkçe cümle) çöker.
Ayrıca `assistant_answer_macro_loss` best kriteri, en düşük loss'lu kategorileri
(matematik, kodlama) ödüllendirir; bu kategoriler şablon ağırlıklıdır.

### 8.6 Aşırı öğrenme var mı?

İki farklı olgu birlikte var:
- **Şablon ezberi:** Küçük kategoriler 43–59 kez, matematik ~8 kez görüldü;
  validation şablon örtüşmesi %87. Eski modelin sabit cümlesi bunun kanıtı.
- **Genel yetersizlik:** Train loss 3,50, validation PPL 251. Model hâlâ
  yakınsamadı; early stopping tetiklenmedi, loss düşmeye devam ediyordu.

Yani "aşırı öğrenme" tek başına açıklama değildir; **ezber + yetersiz bütçe**
aynı anda doğrudur.

---

## 9. Tokenizer ve generation kodu kontrolü

### 9.1 Uyumluluk (hepsi geçti)

| Kontrol | Sonuç |
|---|---|
| Checkpoint vocab | 248.077 |
| Tokenizer vocab | 248.077 |
| `config.VOCAB_SIZE` | 248.077 |
| PAD / BOS / EOS | 248.044 / 248.045 / 248.046 |
| Checkpoint `config` bloğu | `vocab_size 248077, d_model 512, n_layers 6, n_heads 8, ffn 2048, seq 1000, tied True` — güncel `config.py` ile aynı |
| `load_state_dict(strict=True)` | Eksik/fazla anahtar yok (istisna atılmadı) |
| Logits şekli | `(1, 3, 248077)`, tamamen sonlu |
| Ağırlıklarda NaN/Inf | 6 checkpoint'te 0 |
| `decode([220])` | `' '` (boşluk) |
| `decode([16])` / `decode([34])` / `decode([351])` | `'1'` / `'C'` / `' C'` |
| `decode([248046])` | `''` — özel token metne çevrilmiyor |
| `decode([16, 248046, 17])` | `'12'` — EOS metinden **düşürülür** |
| `encode("EquinoxAI:")` son 4 token | `ino, xA, I, :` (id 3204, 14252, 40, 25) |
| `encode("EquinoxAI: ")` son 5 token | `…, I, :, Ġ` (id 220 eklenir) |

`decode` özel token'ları attığı için üretim metninde EOS/PAD görünmez; benchmark
EOS'u ID üzerinden saydığı için bu doğru çalışır. Ancak elle `decode` eden bir
kullanıcı EOS'un varlığını göremez.

### 9.2 Biçim farkı (bulgu, hata değil)

Eğitimde asistan turu `EquinoxAI: ` (sonda **boşluk**) ile yazılır
(`chat_format.py:33`, `ASSISTANT_TURN_PREFIX`). Bu yüzden eğitimde o bağlamdan
sonraki ilk hedef token, vakaların %82,3'ünde tek başına boşluk token'ıdır (id 220).

Inference prompt'u `build_prompt` ile `EquinoxAI:` (sonda boşluk **yok**) biter
(`chat_format.py:121`). Bu kasıtlıdır: eski bir raporda sonda boşluğun rakam
üretimini tetiklediği yazıyor. Sonuç: modelin ilk üretim adımı zorunlu olarak
"boşluk" kararıdır. Bu bir tutarsızlık gibi görünse de, eğitimdeki ilk hedef
token da boşluk olduğu için **teknik olarak tutarlıdır**. Boşluk token'ı
`decode` sonrası `strip()` ile kaybolur.

Ölçülen biçim duyarlılığı (aynı prompt, yeni 300):

| Prompt biçimi | Token | top-1 | p | Entropi |
|---|---:|---|---:|---:|
| `…EquinoxAI:` (üretim) | 20 | `Ġ` | 0,119 | 7,57 |
| `…EquinoxAI: ` (sonda boşluk) | 21 | `1` | 0,228 | 2,58 |
| Ham metin, şablon yok | 12 | `Ċ` (satır sonu) | 0,946 | 0,54 |
| `…EquinoxAI:` + "Merhaba" | 13 | `Ġ` | 0,170 | 6,50 |

Bu, modelin biçime aşırı duyarlı olduğunu gösterir: şablon bozulunca dağılım
tamamen değişiyor. Üretim yolu şablonu doğru kullandığı için bu bir hata değil,
ama modelin kırılganlığının kanıtıdır.

### 9.3 `model.generate` kod incelemesi

| Kontrol | Sonuç |
|---|---|
| `model.eval()` | Evet, `generate` içinde `self.eval()` ve `finally` ile geri alınıyor |
| `torch.inference_mode` | Evet, dekoratör |
| Temperature | Evet: `logits / temperature`, top-k'tan **önce** |
| Top-k | Evet: `topk` eşiği, `< cutoff` → `-inf` |
| Top-p | Doğru sıralama/`-inf` dağıtımı; benchmark'ta `None` |
| Sampling gerçek mi | Evet: `torch.multinomial(probs, 1)` |
| Greedy | `top_k=1` ile tüm diğer token'lar `-inf` → argmax ile eşdeğer (ölçüldü: çıktılar argmax ile aynı) |
| EOS kontrolü | Evet: `finished` maskesi, biten satırlara EOS yazılır, hepsi bitince döngü kırılır |
| PAD üretimi | PAD (248044) üretim metinlerinde görülmedi; kod PAD'i yasaklamıyor (risk, hata değil) |
| BOS tekrar ekleme | Hayır; tokenizer `add_bos_token=false` |
| Attention/padding maskesi | Gerekmiyor: tek dizi, padding yok; causal mask `is_causal=True` |
| Softmax | `float()` sonrası; sonlu kontrolü var |
| Token sırası | Korunuyor: `cat` ile ekleme, `decode(new_ids)` sırayla |
| Logits NaN kontrolü | Var (`Non-finite logits detected`) |

**Generation kodunda çöküşe yol açan bir hata bulunmadı.** Tek gözlem: `top_k=1`
"greedy" olarak adlandırılıyor ama kod yolu multinomial'dir; top_k=1 ile
matematiksel olarak argmax'a eşittir, bu yüzden davranış doğrudur.

---

## 10. Olası nedenlerin önem sırasına göre değerlendirilmesi

| # | İhtimal | Sınıf | Kanıt |
|---:|---|---|---|
| 1 | Tokenizer / checkpoint uyumsuzluğu | **ELENDİ** | Vocab 248.077 = 248.077; PAD/BOS/EOS 248044/248045/248046; `strict=True` yükleme hatasız; logits 248.077 ve sonlu; checkpoint `config` güncel config ile aynı |
| 2 | Generation kodu hatası | **ELENDİ** (küçük notlarla) | Bölüm 9.3: eval/inference_mode, temperature→top-k sırası, multinomial, EOS maskesi, decode sırası doğru. Tek not: `decode` özel token'ları atar; PAD yasak değil |
| 3 | İlk token olasılıklarının çökmesi | **KISMEN DOĞRULANDI** | Matematik dışı 17 prompt'ta entropi 7,0–8,0 nat, top-1 0,047–0,214 → öğrenilmemiş dağılım. Matematikte ise top-1 0,95–0,96 (aşırı güvenli). "Tek token'a çökme" 100. adımda var (20/20 `Ġ`), 300'de 3 farklı top-1 |
| 4 | Eğitim verisindeki token dağılımı dengesizliği | **DOĞRULANDI** | Matematik %81,13 token; rakamlar %24,78; boşluk %11,82; asistan ilk hedefi %82,3 boşluk; en sık 15 token'ın çoğu şablon parçası |
| 5 | Matematik kategorisinin aşırı ağırlığı | **ELENDİ (token payına göre) / GÜÇLÜ İHTİMAL (şablon baskınlığı)** | Ağırlık %44,8 < token payı %81,1. Matematik ~8,2 kez, qa ~59 kez görüldü. Ağırlık matematiği bastırmıyor; veri setinin kendisi matematik |
| 6 | Veri setinin küçük olması | **DOĞRULANDI** | 325.250 train token; 4 kategoride 87–117 belge; 146M parametre için 0,033 token/parametre |
| 7 | Aşırı öğrenme | **KISMEN DOĞRULANDI** | Validation şablon örtüşmesi %87,1; küçük kategoriler 43–59 geçiş; eski modelin sabit cümlesi. Ancak train loss 3,50 (0'a yakın değil) ve PPL 251 → saf aşırı öğrenme değil |
| 8 | Modelin henüz yeterince eğitilmemiş olması | **DOĞRULANDI (ana neden)** | 4,8M token; parametre başına 0,033 token; validation loss hâlâ düşüyor; early stopping yok; en iyi adım 300 (son adım) |
| 9 | Loss masking veya hedef token hatası | **ELENDİ** | Korunan pozisyon oranı %48,2 (kullanıcı turları gerçekten maskeli); `mask[1:]` hizası doğru; assistant 96.577 vs all-token 200.000 ayrı ve tutarlı; kategori bazında loss'lar farklı |
| 10 | Modelin dil üretimi için gerekli örüntüleri henüz öğrenememesi | **GÜÇLÜ İHTİMAL** (8 ile aynı kök) | Prompt'a göre değişen düşük entropili dağılım yok; greedy döngü ikinci token'da başlıyor; sampling anlamlı cümle üretmiyor |

**Öncelik sırası (kanıta göre):** 8 (bütçe) → 4 (veri bileşimi) → 6 (veri hacmi)
→ 7 (şablon ezberi) → 3 (öğrenilmemiş ilk token dağılımı).

---

## 11. Kanıtlanmış problemler

1. **Model dil üretmiyor; iki checkpoint da kullanılamaz.** Eski 12/12 aynı
   ezber cümle; yeni greedy 5/12 EOS, ortalama 59 aynı-token dizisi.
2. **Eğitim verisi neredeyse tamamen tek şablonlu aritmetik.** Matematik
   %81,13 token; rakamlar %24,78; matematik belgelerinin %95,9'unda ` = ` var;
   yalnızca 31 farklı şablon.
3. **Asistan cevabının ilk hedef token'ı %82,3 oranında tek başına boşluktur.**
   Bu, `EquinoxAI: ` biçiminin ve tokenizer'ın boşluk kuralının doğrudan sonucudur.
4. **Modelin ilk token dağılımı matematik dışında öğrenilmemiştir.** 17 prompt'ta
   top-1 ≤ 0,214, entropi ≥ 7,0 nat; 20 prompt'ta yalnızca 3 farklı top-1.
5. **Validation, train şablonlarının yeniden örneklemesidir.** Belgelerin %87,1'i,
   matematiğin %100'ü aynı şablonu paylaşıyor; matematik validation'da yalnızca
   26 farklı şablon var.
6. **Eğitim bütçesi yetersizdir.** 4,8M token / 145,93M parametre = 0,033
   token/parametre; loss eğrisi hâlâ düşüyor, best = son adım.
7. **Küçük kategoriler aşırı tekrarlanmıştır.** 300 adımda qa_chat ~59, science
   ~44, technical ~43 geçiş; matematik ~8,2 geçiş.
8. **Validation "doğal dağılım" değildir.** `validation_plan` kategorileri eşit
   olasılıkla seçiyor; matematik payı ~%12,5 (gerçek token payı %81,1).
9. **Checkpoint metadata eksikliği:** `_300.pt` içinde `assistant_answer_macro_loss`
   ve `all_token_macro_loss` `None`; `_300_best.pt` içinde dolu. Ağırlıklar aynı.
10. **`decode` özel token'ları atar.** EOS/PAD metinde görünmez; EOS sayımı yalnızca
    ID üzerinden doğru yapılabilir.

---

## 12. Henüz kanıtlanamayan problemler

1. **Eski modelin eğitim reçetesi.** Eski checkpoint'in sürümü/step sayısı
   (1000) dışında veri, LR ve step başına token bilinmiyor; bu yüzden iki model
   arasında "aynı reçete" karşılaştırması yapılamaz.
2. **Aşırı öğrenmenin miktarı.** Şablon ezberi kanıtlandı, ancak train/validation
   ayrımı aynı şablon ailesini paylaştığı için gerçek genelleme açığı
   ölçülemedi. Şablon-dışı bir validation seti gerekir.
3. **Matematik ağırlığının tek başına etkisi.** Ağırlık değiştirilmeden yapılmış
   kontrollü bir deney yok; ağırlığın etkisi ancak aynı veriyle farklı ağırlık
   koşularak ölçülebilir.
4. **PAD token'ının üretilme riski.** Ölçülen 12 prompt'ta görülmedi; 21 testin
   tamamında ID düzeyinde taranmadı.
5. **Chat şablonu dışındaki girdiler.** Modelin şablonsuz prompt'a verdiği
   dağılım ölçüldü (`Ċ` %94,6) ama bu davranışın nedeni (pretraining yok, sadece
   8.768 belge) ayrı bir deneyle ayrıştırılmadı.
6. **Sampling'in neden 3 token'da bittiği.** `I I` + EOS pattern'i 7/12 prompt'ta
   görüldü; EOS olasılığının neden bu kadar yüksek olduğu adım adım ölçülmedi.

---

## 13. Önerilen sonraki adımlar

Bunlar öneridir; **uygulanmadı** ve onay bekler.

### 13.1 İlk çözülmesi gereken problem: veri bileşimi

**Teknik gerekçe:** Modelin ilk token dağılımı matematik dışında öğrenilmemiş
(top-1 ≤ 0,214; entropi ≥ 7 nat). Bunun nedeni eğitim sinyalinin %81'inin tek
şablonlu aritmetikten gelmesidir; matematikte ilk token 0,957 güvenle "boşluk"
seçiliyor, yani model orada bile yalnızca şablonu öğrenmiş. Veri değişmeden
eğitimi uzatmak, aynı şablonu daha iyi ezberletir; dil üretimini getirmez.

Sıra:

1. **Veri hacmini ve çeşitliliğini artır.** Hedef: matematik payı %81'den
   %20–30'a insin; her kategoride en az 2.000–5.000 belge olsun; serbest metin
   (açıklama, sohbet, çeviri) çoğunluk olsun. Aritmetiği tek şablon yerine
   farklı cümle kalıplarıyla yaz.
2. **Şablon-dışı validation kur.** Validation'da rakam-maskeli şablon örtüşmesi
   %87,1 → hedef %0. Aynı şablon ailesinden validation, loss'u iyimser gösterir.
3. **Eğitimi uzat.** En az 2.000–3.000 step (≈32–48M token) ve sabırlı early
   stopping. 300 step'te best = son adım; eğri kapanmadı.
4. **Sonra ölç:** aynı 21 testli benchmark, aynı greedy/sampling ayarları,
   aynı seed. repetition penalty'yi ancak bundan sonra, ayrı bir deney olarak dene.

### 13.2 Yapılmaması gerekenler (şimdilik)

- **Repetition penalty / no-repeat-ngram ile "düzeltme":** Döngüyü gizler;
  modelin öğrenmediğini öğrenmiş gibi gösterir. Önce veri ve bütçe.
- **Sadece matematik ağırlığını düşürmek:** Ağırlık zaten token payının altında
  (%44,8 < %81,1). Ağırlığı düşürmek küçük kategorileri daha da tekrarlatır.
- **Best kriterini değiştirmek:** `assistant_answer_macro_loss` şablon ağırlıklı
  kategorileri ödüllendiriyor; ama asıl sorun kriter değil, veri. Kriter
  değişikliği tek başına generation'ı düzeltmez.

### 13.3 Küçük, düşük riskli düzeltmeler (veri işiyle birlikte)

1. `_300.pt` metadata'sına eksik `assistant_answer_macro_loss` /
   `all_token_macro_loss` alanlarını yaz (yalnızca metadata).
2. Validation planını "kategori eşit" yerine gerçek token payına göre yap veya
   raporda "kategori-eşit" olarak adlandır.
3. `windows` alanını gerçek dizi sayısıyla (`windows × batch_size`) raporla.
4. PAD (248044) üretimini açıkça yasakla; `decode` çıktısında özel token'ları
   işaretle.
5. Eğitimde asistan cevabının ilk token'ı olan boşluğu kaldır: `EquinoxAI: `
   yerine cevabı boşluksuz başlat veya tokenizer'da `Ġ` + kelime birleştir.
   Bu, ilk token dağılımını tek bir boşluk kararından kurtarır.

---

## 14. Analizin bütünlüğü

| Koşul | Durum |
|---|---|
| En az 15 prompt analizi | 20 prompt (8 konu türü) |
| Eski/yeni checkpoint karşılaştırması | 6 checkpoint; 100/200/300/best dahil |
| İlk token olasılıkları | Her prompt için top-20, top-1/top-5, entropi, top1−top2 |
| Token frekansları | Top-100, rakam/boşluk/noktalama oranları, kategori bazında |
| Tekrar davranışı | 12 prompt × 2 mod × 3 checkpoint; dizi/ngram/benzersiz/EOS |
| Tokenizer + generation uyumu | Vocab, özel ID, decode, logits, strict yükleme, kod yolu |
| Tüm bulgular gerçek ölçüm | Evet; her sayı betik çıktısından alındı |
| Yeni rapor | `training/data_v5_clean/reports/V5_GENERATION_COLLAPSE_ANALYSIS.md` |
| Checkpoint SHA-256 önce/sonra aynı | Evet (aşağıdaki tablo) |
| Veri/config değişmedi | Evet; yalnızca okuma |
| Eğitim başlatılmadı | Evet; optimizer/scheduler çalıştırılmadı |

Analiz sonrası hash kontrolü:

```
b951375029003a3171882e2f5e26fe720e8d428cdb9e38cca33b427e6b5fd4d6  equinoxai_v5.pt
ccbdc70b465608ed3ddcabd46b0dbcabbca4dde13d43f8f4df6018e8035849d3  equinoxai_v5_best.pt
8b9135f0f53b86d6e5f1b29d2ab830bca4e6276c8fc14b0a2df0ac6059912da6  equinoxai_v5_clean_100.pt
acea78e69f813d1ccfb46100a82077342b19a240543a6bdbffeed88432ad5ea5  equinoxai_v5_clean_200.pt
6db424cd1bff734202a760557c4f829506b763b8766dca47592a0d319c5b80bb  equinoxai_v5_clean_300.pt
637ce2d9df8ef4bb567c1d4592927e138818feba6192b066c5c53afb9df7758c  equinoxai_v5_clean_300_best.pt
```

Bu değerler `V5_CHECKPOINT_COMPARISON.md` ve `checkpoint_baseline.json` ile
aynıdır. Analiz sırasında hiçbir checkpoint'e yazılmadı.
