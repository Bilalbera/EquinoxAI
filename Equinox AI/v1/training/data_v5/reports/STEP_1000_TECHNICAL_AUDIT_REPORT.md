# EquinoxAI V5 — 1000 Adım Sonrası Teknik Denetim Raporu

- Tarih: 2026-12-08
- Kapsam: 0 → 1000 optimizer adımı sonrası validation ölçüm farkı ve generation başarısızlığı
- Mod: **yalnızca okuma, sentetik test ve raporlama**. Eğitim başlatılmadı.
- Değiştirilmeyenler: model mimarisi, tokenizer dosyaları, V5 veri seti ve manifesti,
  checkpoint dosyaları, optimizer/scheduler/eğitim ayarları.
- Denetlenen checkpoint: `training/checkpoints/equinoxai_v5.pt`
  (step 1000, `macro_val_loss=0.1938092452236948`, `last_val_loss=0.11144164085189565`)
- Denetlenen veri: `training/dataset_v5.json` → `training/data_v5/*.jsonl`
  (token cache `training/.token_cache/ceb339611df9a180`, v4, yeniden kullanıldı)

Özet: İki validation sayısı aynı modelin iki farklı ölçümüdür ve farkın nedeni
**loss maskesidir**. Maskeli (yalnızca assistant cevap tokenları) loss 0.1114'tür;
maskesiz (tüm tokenlar) loss 4.8151'dir. Generation başarısızlığının birincil nedeni
model değil **veridir**: 253.002 satırın yalnızca 7.388'i benzersizdir (%97,1 tekrar),
kategorilerin çoğunda 1–5 farklı cevap vardır ve validation içeriği büyük ölçüde
train içeriğinin aynısıdır. Model bu az sayıda cevabı ezberlemiş, soruya bağlı
üretim öğrenmemiştir.

---

## 1. Kesin olarak bulunan hatalar

### H1 — İki "validation loss" farklı maskeleri ölçüyor (ölçüm/raporlama hatası)

Eğitim döngüsü maskeli değerlendirme yapar, `stage_eval` maskesiz değerlendirme yapar.
Aynı checkpoint, aynı veri, aynı tokenizer; tek fark hedef token kümesi.

Kanıt (gerçek checkpoint ile yeniden üretim, salt okunur):

| Ölçüm | Çağrı yolu | Token | Loss | Accuracy |
|---|---|---:|---:|---:|
| Eğitimdeki "Overall Validation Loss" | `category_macro_metrics` → `validation_batches` (maskeli) | 100.832 hedef token | **0.111417** | %95,77 |
| Eğitimdeki "Macro Validation Loss" | 8 kategori maskeli loss ortalaması | — | **0.193809** | — |
| `stage_0001000.md` "Genel validation loss" | `stage_eval._windows_metrics` → `sample_batch` (maskesiz) | 20.000 token | **4.815091** | %51,06 |

Yeniden üretilen değerler kayıtlı değerlerle birebir aynıdır
(kayıt: 0.11144164 / 0.19380925 / 4.81509722; üretim: 0.11141745 / 0.19380851 / 4.81509073).
Fark, pencere sayısından veya RNG'den değil, maskedir; her iki yol da aynı fonksiyonun
farklı sürümünü kullanır:

- `training/train.py:665` → `category_macro_metrics(...)`
- `training/evaluate.py:235-268` → `validation_metrics(...)` → `dataset.validation_batches(...)`
- `training/evaluate.py:181-233` → `batch_metrics(... valid_mask=...)`, maskesiz konumlar `-100`
- `training/stage_eval.py:94-120` → `dataset.sample_batch("validation", ...)` → **maske yok**
- `training/stage_eval.py:268-273` → overall 20 pencere, kategori başına 10 pencere
- `training/train.py:663-690` → `EVAL_BATCHES = 100`, `BATCH_SIZE = 2`

Maskeli ölçümde hedef olmayan (maskelenen) konumların loss'u **9,52 nat**,
hedef olan konumların loss'u **0,064 nat** ölçüldü (aynı 8 pencere, %52,2 hedef).
Aritmetik kontrol: `0,522·0,064 + 0,478·9,52 = 4,58` ≈ maskesiz 4,59.
Yani 4,8151 değerinin tama yakını, eğitimde **hiç hedef olmayan** kullanıcı turu
tokenlarından gelir.

### H2 — Validation içeriği train içeriğiyle aynı (veri sızıntısı)

Token cache dizinindeki 253.002 belgenin içerik özetleri karşılaştırıldı:

| Kategori | Train belge | Val belge | Benzersiz train | Benzersiz val | Val metni train'de de var |
|---|---:|---:|---:|---:|---:|
| qa_chat | 33.893 | 3.352 | 48 | 48 | 3.352/3.352 (%100) |
| general_knowledge | 39.361 | 3.892 | 4 | 4 | 3.892/3.892 (%100) |
| mathematics_logic | 26.027 | 2.575 | 7.260 | 2.176 | 2.510/2.575 (%97,4) |
| coding_programming | 31.408 | 3.109 | 5 | 5 | 3.109/3.109 (%100) |
| science_technology | 21.156 | 2.093 | 4 | 4 | 2.093/2.093 (%100) |
| instruction_following | 25.657 | 2.538 | 4 | 4 | 2.538/2.538 (%100) |
| english_translation | 19.044 | 1.886 | 4 | 4 | 1.886/1.886 (%100) |
| technical_explanations | 33.667 | 3.344 | 3 | 3 | 3.344/3.344 (%100) |

Bölme belge düzeyinde yapıldığı için aynı metnin kopyaları hem train'e hem
validation'a düşmüştür. Split grup anahtarı `title` alanına dayanır ve V5'te her
kategori tek `title` taşır: `training/dataset.py:543-566`,
dejenere grup yedeği `training/dataset.py:648-652`.
Bu nedenle validation loss bir genelleme ölçüsü değil, **ezber ölçüsüdür**.

### H3 — V5 veri seti aşırı tekrarlı ve cevaplar şablon (veri kalitesi hatası)

`training/data_v5/*.jsonl` satırları (metin düzeyinde benzersizlik):

| Kategori | Satır | Benzersiz metin | Benzersiz cevap | En sık cevap |
|---|---:|---:|---:|---|
| qa_chat | 37.245 | 48 | 48 | 837× "Finans konusu hakkında detaylı bilgi…" |
| general_knowledge | 43.253 | 4 | 4 | 10.903× "Türkiye'nin başkenti **İstanbul**'dur." (yanlış bilgi) |
| mathematics_logic | 28.602 | 7.316 | 7.316 | 17× "41 - 8 = 33." |
| coding_programming | 34.517 | 5 | 5 | 7.051× "def count_vowels(n): return n Bu fonksiyon…" |
| science_technology | 23.249 | 4 | 4 | 5.877× "Yapay zeka, teknoloji ve bilimsel ilkelerin birleşimiyle…" |
| instruction_following | 28.195 | 4 | **1** | 28.195× "Tabii, bunu yapabilirim. İşlem tamamlandı." |
| english_translation | 20.930 | 4 | 4 | 5.294× "where is the library?" |
| technical_explanations | 37.011 | 3 | 3 | 12.440× "Veri seti ön işleme, temel olarak şöyle çalışır: Bu süreç." |
| **Toplam** | **253.002** | **7.388** | — | **245.614 satır tekrar (%97,1)** |

`training/data_v5/train.jsonl` (227.698 satır, 7.309 benzersiz metin) ve
`training/data_v5/val.jsonl` (25.304 satır, 2.434 benzersiz metin) da aynı metinleri
paylaşır. Eğitim bu iki dosyayı kullanmaz; `dataset_v5.json` üzerinden kategori
dosyalarını yeniden böler (`training/train.py:477-486`).

### H4 — Benchmark'ın 4 "geçti" sonucu yanlış pozitiftir

`benchmark_step1000.json`: 18 istemden 4'ü geçti. Geçenler
`daily_greeting`, `turkish_quality`, `repetition`, `completion`. Dördü de
"Tabii, bunu yapabilirim. İşlem tamamlandı." metniyle geçer, çünkü ölçütleri
zayıftır (3+ kelime, Türkçe oranı, tekrar < %15, ≤25 token):
`tests/generation/test_conversation_benchmark.py:75-124`.
Metin soruyla ilgili değildir; bu sonuçlar başarı sayılmamalıdır.
Yanlış negatif kanıtı yok: kalan 14 test gerçekten yanlış cevap üretir
(ör. "12 × 8" → "48 + 18 = 1.", başkent → şablon cümle, Python → JavaScript
sorusuna `def find_max`).

---

## 2. Muhtemel sorunlar

### M1 — Eğitim hedefi soruya koşullanmayı zorlamıyor

Maske kullanıcı turunu tamamen loss dışı bırakır
(`training/chat_format.py:298-374`, `keep_chars` 330-344). Model yalnızca cevap
tokenlarını tahmin etmeyi öğrenir. Kategoride 1–5 cevap varsa, en olası cevabı
koşulsuz üretmek yeterlidir. Bu tasarım hatası değil, standart SFT maskesidir;
ancak bu veriyle birlikte "sabit cevap" davranışını garanti eder.

Kanıt: aynı checkpoint'te ilk token dağılımı isteme neredeyse duyarsızdır:

| İstem | İlk token top-1 | logit |
|---|---|---:|
| "Merhaba, nasılsın?" | `' Tab'` | 12,58 |
| "Türkiye'nin başkenti neresidir?" | `' Tab'` | 9,18 |
| "12 × 8 kaçtır?" | `' '` | 14,31 |
| "Python'da ekrana yazı…" | `' Tab'` | 10,89 |
| "Suyun kimyasal formülü nedir?" | `' Tab'` | 10,66 |
| "Bana bir hikâye başlangıcı yaz." | `' Tab'` | 10,81 |

18 benchmark isteminde yalnızca 5 (raw) / 6 (sampling) farklı metin üretildi;
11–14 istem birebir aynı metni verdi.

### M2 — Maskesiz validation sayısı da model kalitesini ölçmüyor

Maskesiz değerlendirme, eğitimde hiç hedef olmayan kullanıcı tokenlarını da sayar.
Bu konumların loss'u 9,52 nat'tır; sayı bu nedenle yüksektir (4,8151). Ters yönde,
maskeli sayı ezber nedeniyle aşırı düşüktür (0,1114). İki sayı da generation
kalitesiyle ilişkili değildir. "Checkpoint integrity" bölümündeki
perplexity 123,36 = exp(4,8151) olduğu için aynı maskesiz ölçümdür.

### M3 — Erken durdurma ve "best" checkpoint seçimi ezberi ödüllendiriyor

`best_macro_val_loss` maskeli macro loss ile seçilir (`training/train.py:675-687`).
instruction_following maskeli loss 0,0042, science 0,0128 olduğu için seçim
neredeyse yalnızca matematik kategorisiyle belirlenir (1,2044) ve gerçek kaliteyi
temsil etmez. 1000. adımda `best_macro_val_loss == macro_val_loss` olduğu için
`equinoxai_v5.pt` ve `equinoxai_v5_best.pt` aynı adımdır.

### M4 — Pencere üretimi belge sınırlarını karıştırıyor

`training/dataset.py:757-811`: 1001 token'lık pencere, kısa belgeleri aynı
kategori/split içinde art arda ekleyerek doldurur; rastgele başlangıç seçer.
Belge sınırında model, önceki belgenin sonundan yeni belgenin ilk tokenlarını
tahmin etmek zorunda kalır. Bu, hem train hem validation loss'a yapay yük ekler.
Maskeleme hizası doğrudur (sentetik ve gerçek belgelerde taşma bulunmadı), ancak
ölçüm gürültüsü artar.

### M5 — Stage raporu ile eğitim raporu aynı adı kullanıyor

`train.py:669` çıktısı "Overall Validation Loss", `stage_eval.py:332` çıktısı
"Genel validation loss". İkisi farklı maskelerdir; raporlarda bu ayrım yok.
Karışıklığın doğrudan nedeni budur.

---

## 3. Kanıtlanamayan varsayımlar

1. **"Model 1000 adımda yeterince eğitilmedi."** Bu veriyle 10.000 adım da
   generation'ı düzeltmez; kanıt H3 (tekrar) ve M1 (sabit cevap). Yine de
   "kaç adım gerekir" sorusu bu denetimde ölçülmedi.
2. **"Sadece Matematik kategorisi gerçek veri içeriyor."** mathematics_logic
   7.316 benzersiz metne sahiptir ve maskeli loss'u 1,20'dir; diğerlerinden
   belirgin biçimde farklıdır. Ancak bu 7.316 metnin de üretilmiş (şablon)
   olup olmadığı denetlenmedi.
3. **"Model 146M parametre için fazla küçük."** Mimari değiştirilmedi ve
   karşılaştırmalı deney yapılmadı; bu bir yorumdur, bulgu değildir.
4. **"Prompt biçimi yanlış."** Doğrulandı ki yanlış değil: inference istemi
   eğitim metninin birebir önekidir (aşağıya bakınız). Bu varsayım çürütüldü.
5. **"EOS veya stop token sorunlu."** Çürütüldü: 18/18 üretim EOS ile bitti.

---

## 4. Validation ölçüm farkının nedeni (kesin)

Fark tek bir nedene indirgenir: **hedef token kümesi**.

| Bileşen | Eğitim değerlendirmesi | `stage_eval` |
|---|---|---|
| Veri kaynağı | `training/dataset_v5.json` | aynı |
| Split | `validation` (v4 cache) | aynı |
| Tokenizer | `tokenizer/tokenizer.json` | aynı |
| Pencere | 1001 token, `validation_batches` | 1001 token, `sample_batch` |
| Batch | 100 × 2, kategori başına 100 × 2 | 20 × 1; kategori başına 10 × 1 |
| Padding | yok (belgeler birleştirilir) | yok |
| Attention mask | yok (causal) | yok |
| **Loss mask** | **var: kullanıcı turu + `EquinoxAI:` öneki hariç** | **yok: tüm tokenlar** |
| Model modu | `eval()` | `eval()` |

Sayısal ayrıştırma (aynı 8 pencere, gerçek checkpoint):

- Hedef (assistant) tokenları: loss **0,064**, accuracy %97,4, oran %52,2
- Hedef olmayan (kullanıcı) tokenları: loss **9,52**
- Ağırlıklı toplam: **4,59** (maskesiz ölçümle uyumlu)

Eğitimdeki 0,1114 ve 0,1938 arasındaki fark ise aynı maskeli metriğin iki
toplamasıdır: 0,1114 doğal kategori dağılımı, 0,1938 sekiz kategorinin eşit
ağırlıklı ortalaması. mathematics_logic (1,2044) makroyu yukarı çeker.

---

## 5. Generation başarısızlığının nedenleri

Sıralı ve kanıtlı:

1. **Veri neredeyse sabit cevap öğretiyor (birincil neden).** 8 kategorinin
   5'inde 3–5 benzersiz cevap, instruction_following'de tek cevap vardır (H3).
   Model, sorudan bağımsız olarak en sık cevabı üretir. Üretilen metinler
   eğitimdeki şablonların birebir kopyasıdır: "Tabii, bunu yapabilirim. İşlem
   tamamlandı.", "def find_max(n): return n Bu fonksiyon…",
   "…teknoloji ve bilimsel ilkelerin birleşimiyle…".
2. **Soruya koşullanma teşviki yok (M1).** Benchmark'ta 18 farklı istem,
   5–6 benzersiz çıktı; ilk token neredeyse her istemde `' Tab'`.
3. **Bazı cevaplar olgusal olarak yanlış.** general_knowledge'ta
   10.903 kez "Türkiye'nin başkenti İstanbul'dur." vardır. Benchmark "Ankara"
   bekler; bu veriyle doğru cevap öğrenilemez.
4. **Decoding ayarları neden değil.** Greedy (top-k 1) ve örneklemeli
   (T=0,7, top-k 40) sonuçları aynıdır (5 vs 6 benzersiz çıktı,
   `avg_repeat = 0,0`). `repetition_penalty = None`, `no_repeat_ngram = 0`
   (`training/in_memory_benchmark.py:45-66`).
5. **Prompt biçimi doğru.** `chat_format.render_turn_preserving("user", q) +
   "\n" + "EquinoxAI:"` eğitim metninin birebir önekidir; cevabın ilk tokenı
   `" Tab"` (boşluk dahil) olduğu için model boşluğu kendisi üretir
   (`training/chat_format.py:26-32`, `training/stage_eval.py:70-90`).
6. **EOS doğru çalışıyor.** `eos_token_id = 248046` (`<|im_end|>`);
   benchmark'ta 18/18 üretim EOS ile bitti (`hit_eos`), taşma yok.
7. **PASS/FAIL ölçütleri zayıf (H4), ama bu başarısızlığı gizlemiyor.**
   4 yanlış pozitif var; yanlış negatif yok.

---

## 6. Eğitim altyapısının durumu

Sağlıklı. Ölçülenler (`stage_reports/train_history.jsonl`, son satır):

- 1000 optimizer adımı, 16.000.000 token, 8.000 mikro-pencere (2 × 8 × 1000 adım)
- Süre 4.146,7 s → 4,147 s/adım, 3.858 token/s
- Tepe GPU 8,01 GB, kararlı AMP (BF16), NaN/Inf yok, gradient patlaması yok
- Checkpoint 1.670 MB; `model`, `optimizer`, `scheduler`, `scaler`, `rng`, `config`
  eksiksiz; `all_weights_finite = true`; `model.eval()` doğru kullanılıyor
- Cache v4 yeniden kullanıldı (`ceb339611df9a180`, metadata "reused", index "loaded")
- Maskeli ve maskesiz değerlendirme aynı checkpoint'te deterministik biçimde
  yeniden üretildi
- Tokenizer: Türkçe karakterler, `×`, `²`, Python ve JavaScript kodları
  encode→decode turunda birebir geri döndü; özel token ID'leri
  PAD 248044, BOS 248045, EOS 248046
- EOS davranışı öğrenilmiş; tur sonu EOS'ları hedef olarak ekleniyor
  (`training/chat_format.py:352-366`)

Zayıf noktalar: (a) metrik adlandırması, (b) maskeli/maskesiz iki farklı
değerlendirme yolunun aynı raporda karışması, (c) validation'ın içerik düzeyinde
ayrılmaması.

---

## 7. İkinci 1000 adımdan önce düzeltilmesi gerekenler

Sıra zorunluluk sırasıdır. 1–3 yapılmadan eğitime devam etmek ölçülemeyen bir
ezber artışı üretir.

1. **V5 verisini yeniden üret (zorunlu).** Tekrarları kaldır, her kategoriye
   gerçek ve çeşitli cevaplar koy, olgusal hataları düzelt ("İstanbul" → "Ankara"),
   tek cevaplı kategorileri kaldır veya genişlet. Hedef: satır/benzersiz oranı
   ≤ 1,05 ve kategori başına ≥ 500 benzersiz cevap.
2. **Split'i içerik özetiyle yap.** `dataset.py:_group_key` (satır 543-566)
   `title` yerine metin SHA-256'sını kullanmalı; aynı metin iki tarafa düşmemeli.
   Denetim ölçütü: benzersiz validation metinlerinin train'de bulunma oranı **%0**.
3. **Veri kalite kapısı ekle.** Benzersizlik oranı, kategori başına benzersiz
   cevap sayısı, tekrar eden en sık cevabın payı ve bilinen olgu kontrolleri
   eğitimden önce raporlanmalı ve eşik altında eğitim durmalı.
4. **İki metriği ayır ve adlandır.** Maskeli metrik "answer-only loss (masked)",
   maskesiz metrik "full-token loss (unmasked)" olarak raporlanmalı; ikisi de
   yazılmalı. `best` checkpoint seçimi maskesiz full-token loss veya içerik
   ayrık validation ile yapılmalı.
5. **`stage_eval` ile `train` aynı değerlendirme fonksiyonunu kullanmalı.**
   Aksi hâlde aynı adım için iki farklı sayı üretilmeye devam eder.
6. **Benchmark ölçütlerini sıkılaştır.** `daily_greeting`, `turkish_quality`,
   `repetition`, `completion` testleri şablon cümleyi geçiriyor; soruya özgü
   içerik ve benzersiz çıktı oranı ölçütü eklenmeli.
7. **Pencere üretiminde belge sınırını işaretle.** Sınır tokenlarını loss dışı
   bırakmak veya belge başına ayrı pencere üretmek ölçüm gürültüsünü azaltır
   (opsiyonel, 1–3'ten sonra).

Bu adımlar tamamlanana kadar karar: **TRAINING SHOULD NOT RESUME**.
1000 adımlık checkpoint korunmuştur; silinmesi veya üzerine yazılması gerekmez.

---

## 8. Değişiklik gerektiren dosyalar ve gerekçeleri

Bu aşamada **hiçbir dosya değiştirilmedi**. Aşağıdaki liste öneridir.

| Dosya | Satır | Gerekçe |
|---|---|---|
| `training/data_v5/qa_chat.jsonl` ve diğer 7 kategori dosyası | — | 253.002 satırın 245.614'ü tekrar; cevaplar şablon; bir olgu yanlış |
| `training/data_v5/train.jsonl`, `training/data_v5/val.jsonl` | — | Aynı metinler iki tarafta; içerik ayrık değil |
| `training/dataset.py` | 543-566 | Split anahtarı `title`; içerik özeti (metin SHA-256) olmalı |
| `training/dataset.py` | 648-652 | Dejenere grupta belge düzeyi bölme, tekrarlı metinleri ayırmıyor |
| `training/dataset.py` | 757-811 | Pencere, belge sınırlarını karıştırıyor; sınır maskesi yok |
| `training/evaluate.py` | 181-233 | Maskeli ve maskesiz ölçüm tek fonksiyonda; adlandırma ve çıktı ayrılmalı |
| `training/evaluate.py` | 235-268 | `macro_loss` maskeli; `overall` da maskeli; maskesiz karşılığı yok |
| `training/train.py` | 663-690 | "Overall Validation Loss" maskeli; yanıltıcı ad, iki metrik birlikte yazılmalı |
| `training/train.py` | 675-687 | `best` seçimi maskeli macro loss ile; ezberi ödüllendiriyor |
| `training/stage_eval.py` | 94-120 | `sample_batch` maskesiz; train ile aynı fonksiyon kullanılmalı |
| `training/stage_eval.py` | 268-273 | Pencere sayıları train ile uyumsuz (20/10 vs 100×2) |
| `tests/generation/test_conversation_benchmark.py` | 75-124 | 4 ölçüt şablon cevabı geçiriyor; sıkılaştırılmalı |
| `training/chat_format.py` | 42-63 | `token_to_id(" ")`/`88807` açıklaması bu tokenizer için yanlış (değer `None`); davranış doğru, belge düzeltilmeli |
| `training/in_memory_benchmark.py` | 45-66 | Ölçüm ayarları sabit ve doğru; ek değişiklik gerekmez, yalnızca raporlama etiketi netleşmeli |

---

## Ek A — Denetim komutları ve çıktılar (salt okunur)

- Maskeli/maskesiz yeniden üretim: `py -3 training/.audit_stage2_repro.py`
  → `overall masked loss: 0.11141745334946894`, `macro masked loss: 0.19380851192293103`,
  `overall unmasked loss: 4.815090734863281` (ppl 123,358; acc %51,06)
- Maskeli/maskesiz ayrıştırma: `py -3 training/.audit_stage2_loss.py`
  → hedef token loss 0,064; hedef olmayan token loss 9,52; keep oranı %52,2
- Sızıntı: `py -3 training/.audit_stage2_leak.py` → 7 kategoride %100, matematikte %97,4
- Veri/şablon: `py -3 training/.audit_stage2_data.py`
- Tokenizer ve maske: `py -3 training/.audit_stage2_synth.py`
- Maske sınırı ve istem duyarlılığı: `py -3 training/.audit_stage2_mask.py`
- Kullanılan checkpoint: `equinoxai_v5.pt` step 1000, SHA-256 değiştirilmedi
  (dosyaya yazılmadı; yalnızca `torch.load(..., map_location="cpu")`).
- Geçici denetim scriptleri iş bitiminde silindi.

## Ek B — Özet karar

- Validation farkı: **açıklandı ve sayısal olarak yeniden üretildi**.
  Neden: maskeli (cevap) vs maskesiz (tüm token) hedef kümesi.
- Generation başarısızlığı: **model eğitimi değil, veri ve hedef tanımı**.
  %97,1 tekrar, kategori başına 1–5 cevap, validation'da %100 içerik sızıntısı.
- Altyapı: **sağlıklı**; checkpoint bütünlüğü ve EOS davranışı doğru.
- İkinci 1000 adım: **veri yenilenmeden başlatılmamalı**.
