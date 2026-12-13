# EquinoxAI — K2 Inference Pipeline Audit

**Tarih:** 3 Aralık 2026
**Kapsam:** K1/K2 checkpoint'leriyle prompt biçimi, tokenizer, decoding ve generation benchmark zinciri.
**Eğitim:** Başlatılmadı. Optimizer adımı yok, ağırlık değişimi yok, checkpoint yazımı yok.

**Son karar: INFERENCE ISSUES FOUND** — generation motoru doğrulandı, ancak benchmark/prompt
altyapısında **iki kanıtlanmış hata** bulundu ve düzeltildi. 0/5'in asıl nedeni bu hatalar
değil, modelin kalitesidir (bkz. Bölüm 9).

---

## 1. İncelenen gerçek dosyalar

`inference/` diye bir dizin yok; inference giriş noktaları ve ilgili modüller:

| Dosya | Rol |
| --- | --- |
| `model/model.py` | `EquinoxAI.forward`, `generate`, repetition penalty, no-repeat-ngram, EOS |
| `tokenizer/tokenizer.py` | encode/decode, `file_sha256`, `fingerprint`, özel token id'leri |
| `training/chat_format.py` | Tek kaynak sohbet biçimi: `Kullanıcı:` / `EquinoxAI:`, `build_prompt`, `encode_prompt`, yapısal maskeleme |
| `chat.py` | Terminal sohbeti (yükleme + prompt + üretim) |
| `generate.py` | Ham metin üretimi (chat biçimi kullanmaz) |
| `training/stage_eval.py` | K1/K2 raporlarındaki 5 istemlik generation testi (düzeltildi) |
| `training/in_memory_benchmark.py` | Eğitim içi 18 istemlik benchmark sarmalayıcısı |
| `tests/generation/test_conversation_benchmark.py` | 18 istemlik resmî benchmark (düzeltildi) |
| `tests/generation/test_k1_k2_generation.py` | Eski (vocab 151669) checkpoint'lere sabitlenmiş karşılaştırma |
| `training/evaluate.py` | `load_model_checkpoint` (strict yükleme + config kontrolü) |

---

## 2. Checkpoint doğrulaması

| | K1 | K2 |
| --- | --- | --- |
| Dosya | `equinoxai_k1_v2_best.pt` | `equinoxai_k2_v2_best.pt` |
| SHA-256 (başlangıç) | `1d0df096fad4ed303b7a90950af234bc6bd26ffed3fe682d7ad678dc5357c0d7` | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| SHA-256 (bitiş) | **aynı** | **aynı** |
| Step | 1000 | 200 |
| Parametre | 145.930.752 | 145.930.752 |
| Yükleme | `strict=True` başarılı | `strict=True` başarılı |
| Config | vocab 248077, 512/6/8/2048/1000 | aynı |

Tokenizer `2495c99f…8f8e`, vocab 248.077 — iki checkpoint ile de uyumlu. Dosyalar
yalnızca `map_location="cpu"` ile okundu; hiçbir yazma yapılmadı.

---

## 3. Prompt biçimi

### 3.1 Eğitimde gerçekten olan biçim

934 eğitim belgesinin ilk satırına göre:

| Biçim | Belge |
| --- | ---: |
| `Kaynak: ...` (düz metin) | 795 |
| `Kullanıcı: ...` (sohbet) | 139 |
| `Soru:` içeren belge | **0** |
| `Cevap:` içeren belge | **0** |

Sohbet belgeleri `Kullanıcı: <soru>\nEquinoxAI: <cevap>` biçiminde; 476 assistant turu
var, **0 boş assistant turu**, `EquinoxAI:` ile biten belge yok.

### 3.2 Inference prompt'unun birebir uyumu

`chat_format.build_prompt([], "Türkiye'nin başkenti neresidir?")`:

```
Kullanıcı: Türkiye'nin başkenti neresidir?
EquinoxAI:
```

| Alan | Değer |
| --- | --- |
| Token ID'leri | `[42, 39763, 82599, 25, 173695, 42336, 258, 45000, 74, 21698, 307, 12547, 159582, 30, 198, 23734, 3204, 14252, 40, 25]` |
| Son 4 token | `[3204, 14252, 40, 25]` → `inoxAI:` |
| Prompt sonu | `EquinoxAI:` — **sonda boşluk yok** (doğru) |

**Trailing space doğrulaması:** `"EquinoxAI:"` → `[23734, 3204, 14252, 40, 25]`;
`"EquinoxAI: "` → aynı dizi + **220** (`"Ġ"`, tek başına boşluk). Eğitimde boşluk
her zaman gövdeye yapışık (`"EquinoxAI: Merhaba"` → `…, 8490 ("ĠMerhaba"), 10259, 64`),
yani tek başına 220 tokenı eğitimde hiç görülmüyor. `chat.py`'nin boşluksuz bitirme
kararı bu nedenle **doğru** ve kanıtla uyumlu.

### 3.3 Rapordaki 0/5'in kaynağı

K1/K2 raporlarındaki 5 istem, `training/stage_eval.py` içindeki
`"Soru: …\nCevap:"` metniyle çalıştırılmıştı:

```
Soru: Türkiye'nin başkenti neresidir?
Cevap:
```

Bu biçim eğitim korpusunda **hiç yok** (0/934). Yani o benchmark, modelin hiç görmediği
bir istem şablonu kullanıyordu. Bu bir inference/prompt hazırlama hatasıdır (Bölüm 8, Hata 2).

---

## 4. Tokenizer kontrolü

| Test | Token | Roundtrip |
| --- | ---: | --- |
| Türkçe (`Türkiye'nin başkenti Ankara'dır. Öğrenciler çok mutlu.`) | 19 | **birebir** |
| İngilizce | 7 | **birebir** |
| Noktalama (`Merhaba, dünya! (test) — noktalama; iki nokta: evet.`) | 21 | **birebir** |
| Sayılar (`12 x 8 = 96; 1.234,56 ve -42`) | 23 | **birebir** |
| Python kodu | 14 | **birebir** |
| Özel token dizisi | 3 | `decode` **özel tokenları atar** → `""` (beklenen davranış) |

- `Kullanıcı` / `EquinoxAI` tek token **değil** (`token_to_id` → `None`); alt-kelime
  olarak sorunsuz kodlanıyor. Uydurma özel token yok.
- Özel tokenlar: PAD `<|endoftext|>` 248.044, BOS `<|im_start|>` 248.045,
  EOS `<|im_end|>` 248.046. `decode()` varsayılan olarak bunları gizler; üretimde EOS
  metne sızmaz (istenen).
- Token kaybı, yanlış ID veya hatalı decode **tespit edilmedi**.

---

## 5. Generation motoru kontrolleri

| Kontrol | Sonuç |
| --- | --- |
| Causal attention — gelecek token'ı değiştirmek önceki logitleri etkiliyor mu | **Etkilemiyor** (doğru) |
| Causal — prompt'u kısaltmak önceki logitleri etkiliyor mu | **Etkilemiyor** (doğru) |
| Token dizisini ters çevirmek logitleri değiştiriyor mu | **Değiştiriyor** (pozisyon/PE çalışıyor) |
| Logit dtype / sonluluk | `float32`, tümü finite |
| Pozisyon | Sabit sinusoidal PE, `MAX_SEQ_LEN=1000`; ayrı position ID girdisi yok (tasarım) |
| KV cache | **Yok** — her adımda tüm bağlam yeniden hesaplanıyor (yalnızca performans; doğruluk etkisi yok) |
| EOS | Satır bazında `finished` maskesi; EOS üretilince satır durur |
| Repetition penalty / no-repeat-ngram | Uygulanıyor (varsayılan kapalı) |
| Temperature / top-k / top-p | Uygulanıyor; varsayılan T=1,0, top-k None |
| Greedy | top-k=1 ile aynı kod yolu (ayrı `argmax` yolu yok) |
| Stop sequence | Yalnızca EOS; ek metin stop dizisi yok (eksik özellik, hata değil) |

`generate` autocast kullanmıyor; ağırlıklar fp32 olduğu için üretim fp32'de hesaplanıyor
(eğitimdeki BF16 autocast ile küçük sayısal fark olabilir; bu bir hata değil).

---

## 6. İlk token dağılımı ve ilk 20 token

### 6.1 Eğitim biçimli prompt, ilk pozisyon top-10

| # | K1 token | Olasılık | K2 token | Olasılık |
| ---: | --- | ---: | --- | ---: |
| 1 | 248046 (EOS) | 0,0809 | 248046 (EOS) | 0,0732 |
| 2 | 271 (`\n\n`) | 0,0355 | 35599 (` Bir`) | 0,0294 |
| 3 | 35599 (` Bir`) | 0,0280 | 271 (`\n\n`) | 0,0243 |
| 4 | 198 (`\n`) | 0,0183 | 10114 (` Ev`) | 0,0229 |
| 5 | 32909 (` Ö`) | 0,0153 | 32909 (` Ö`) | 0,0180 |
| 6 | 10114 (` Ev`) | 0,0153 | 198 (`\n`) | 0,0137 |
| 7 | 26349 (` Bu`) | 0,0105 | 783 (` Y`) | 0,0105 |
| 8 | 783 (` Y`) | 0,0085 | 26349 (` Bu`) | 0,0084 |
| 9 | 220 (` `) | 0,0082 | 37146 (` İ`) | 0,0076 |
| 10 | 37146 (` İ`) | 0,0075 | 710 (` K`) | 0,0075 |

Dağılım son derece düz: en yüksek token %7,3–8,1. Bu, modelin cevap başlatma konusunda
güveninin olmadığını gösterir (rastgele model ln(248077)=12,42 loss; K2 5,94).

### 6.2 İlk 20 token (başkent sorusu, T=0,8, top-k 40, seed 1234)

**K2 — sampling** (16 token, EOS ile bitti):

| # | ID | Metin | P | Rank |
| ---: | ---: | --- | ---: | ---: |
| 1 | 198 | `\n` | 0,0137 | 5 |
| 2 | 42 | `K` | 0,0504 | 0 |
| 3 | 322 | `ur` | 0,0070 | 7 |
| 4 | 13 | `.` | 0,8093 | 0 |
| 5 | 35599 | ` Bir` | 0,0103 | 5 |
| 6 | 155666 | `leş` | 0,1591 | 0 |
| 7 | 1524 | `ik` | 0,2317 | 0 |
| 8 | 26 | `;` | 0,0056 | 12 |
| 9 | 14804 | ` bir` | 0,0228 | 0 |
| 10 | 580 | ` k` | 0,0080 | 4 |
| 11 | 5032 | `uz` | 0,0285 | 4 |
| 12 | 11 | `,` | 0,0439 | 1 |
| 13 | 174127 | ` büyük` | 0,0050 | 7 |
| 14 | 177473 | ` önemli` | 0,0023 | 24 |
| 15 | 13 | `.` | 0,1802 | 0 |
| 16 | 248046 | EOS | 0,3998 | 0 |

**K1 — sampling** (4 token): `10114 ' Ev'` (0,0153, rank 5) → `294 'et'` (0,1676, rank 0)
→ `13 '.'` (0,2668, rank 0) → `248046 EOS` (0,3852, rank 0). Metin: `" Evet."`

**Greedy (iki model):** ilk token doğrudan **EOS** (K1 P=0,0809; K2 P=0,0732), yani
greedy çıktı boş. Sampling'de K1 " Evet." üretip duruyor; K2 "Kur. Birleşik; bir kuz,
büyük önemli." gibi dilbilgisel ama anlamsız bir cümle kuruyor.

---

## 7. K1 / K2 karşılaştırması

Aynı 5 istem, aynı ayarlar (T=0,8, top-k 40, seed 1234, 60 token), eğitim biçimli prompt:

| İstem | K1 (sampling) | K2 (sampling) |
| --- | --- | --- |
| Başkent | ` Evet.` (4 tok, EOS) | `Kur. Birleşik; bir kuz, büyük önemli.` (16 tok, EOS) |
| Su formülü | ` Evet.` (4 tok, EOS) | `Kış. Birleşiği, daha fazla ve 86.13) 17-15-2000 yılında 2…` (60 tok) |
| 12 x 8 | `Problem 3) Çözüm: 014.240 = 200: …` (60 tok) | `Problem 3) Çözüm: 0 × 25 + 3 = 1)…` (60 tok) |
| Python | `The \`1. Çözüm: Kk (194)…` (60 tok) | `... >>> [1960) 247, 672…` (60 tok) |
| JavaScript | `The \`` (4 tok, EOS) | `... >>> f ... A list of the…` (60 tok) |

Greedy:

| İstem | K1 | K2 |
| --- | --- | --- |
| Başkent / Su | EOS (boş) | EOS (boş) |
| 12 x 8 | ` 1900000000…0` | ` 1000000000…0` |
| Python | `\n\nTür.\nÇözüm:\n\nProblem 19…` | `\n\nAyrıca bak.\nÇözüm:\n\nProblem 19…` |
| JavaScript | `\n\nProblem 19000…` | `\n\nAyrıca bak.\nÇözüm:…` |

**Doğru cevap: K1 0/5, K2 0/5.** Hiçbir istemde beklenen içerik (Ankara / H2O / 96 /
`print` / geçerli kod) yok. K2 daha uzun ve daha akıcı cümle kuruyor (ortalama 28,7 vs
15,3 token), ancak bilgi doğruluğu yok.

### Ham `Soru:/Cevap:` biçimi (eski benchmark) vs eğitim biçimi

Aynı sorular iki biçimde çalıştırıldığında çıktılar **farklı** (örn. K2 başkent:
ham `" Örneğin bir, bir bir en büyük ve yazıtlar."` vs chat `"Kur. Birleşik; …"`),
ama ikisi de yanlış. Yani biçim hatası sonucu değiştiriyor, düzeltmiyor: 0/5'in nedeni
tek başına biçim değil.

---

## 8. Resmî 18-istem benchmark'ı

`tests/generation/test_conversation_benchmark.py`, eğitim biçimli prompt, 60 token,
T=0,8, top-k 40 (otomatik ölçütler):

| | K1 | K2 |
| --- | ---: | ---: |
| Geçen test | **4/18** | **3/18** |
| Anlamlı (boş değil, finite, yankı yok) | 18/18 | 18/18 |
| EOS ile biten | 15/18 | 15/18 |
| Ortalama token | 15,3 | 28,7 |
| Ortalama 4-gram tekrarı | 0,0219 | 0,0180 |
| Bütçeyi tüketen | 3 | 3 |

K1'in geçtiği 4 test (`turkish_quality`, `instruction`, `repetition`, `completion`)
"Kı." gibi 3 tokenlık çıktılarla **yanlışlıkla** geçiyor; bilgi, matematik, kod, çeviri,
özet, bağlam testlerinin **tamamı başarısız**. K2'de de durum aynı.

---

## 9. Kök neden

Kanıtlar üçe ayrılıyor:

1. **Benchmark prompt hatası (düzeltildi):** K1/K2 raporlarındaki 5 istem, eğitimde
   hiç bulunmayan `Soru:/Cevap:` biçimini kullanıyordu (0/934 belge).
2. **Windows konsol hatası (düzeltildi):** 18 istemlik benchmark, `⏎` karakterini
   cp1254 konsoluna yazamayıp **hiç test çalıştırmadan** `UnicodeEncodeError` ile
   çöküyordu.
3. **Model kalitesi (hata değil):** Eğitim biçimli promptla bile ilk token dağılımı
   düz (top-1 %7–8), greedy ilk adımda EOS seçiyor, bilgi sorularına doğru yanıt yok.
   K2 validation kaybını düşürdü (6,18 → 6,03) ama üretim doğruluğu kazanmadı.
   1000 + 200 adım / ~2,5M token gören 145,9M parametreli bir model için beklenen sonuç.

Generation motorunda (attention maskesi, pozisyon, EOS, sampling, tokenizer) **hata
bulunmadı**.

---

## 10. Bulunan hatalar ve yapılan düzeltmeler

| # | Hata | Kanıt | Düzeltme | Doğrulama |
| ---: | --- | --- | --- | --- |
| 1 | `test_conversation_benchmark.py` Windows konsolunda çöküyor | `UnicodeEncodeError: 'charmap' codec can't encode character '\u23ce'` — testler hiç çalışmadı | `sys.stdout`/`sys.stderr` → `reconfigure(encoding="utf-8", errors="replace")` | Env değişkeni olmadan çalıştı: K1 4/18 |
| 2 | `stage_eval._generation_tests` eğitim dışı `Soru:/Cevap:` istemi kullanıyor | 934 belgede `Soru:`/`Cevap:` = 0; prompt token'ları `[50, 62808, 25, …]` (`Soru:`) | `build_generation_prompt()` → `chat_format.render_turn_preserving` + `ASSISTANT_PREFIX`; `PROMPTS` düz sorulara çevrildi, prompt metni kayda eklendi | Yeniden çalıştırıldı: K1 0/5, K2 0/5 (çıktılar değişti) |

Değişen dosyalar: `tests/generation/test_conversation_benchmark.py`, `training/stage_eval.py`.
Sampling ayarları (T=0,8, top-k 40, 60 token, seed 1234), model mimarisi, tokenizer
sözlüğü, eğitim verisi ve checkpoint ağırlıkları **değiştirilmedi**.

### Düzeltilmeyen, raporlanan gözlemler

| Gözlem | Durum |
| --- | --- |
| `chat.py` varsayılan checkpoint'i `equinoxai_k2_best.pt` (eski, vocab 151669) | Bu dosya `strict=True` ile yüklenemez; güncel kullanım için `--checkpoint` gerekir |
| `generate.py` ham metin üretir, chat biçimi kullanmaz | Tasarım; bilgi amaçlı |
| `test_k1_k2_generation.py` eski checkpoint adlarına sabit | Güncel K1/K2 ile çalışmaz |
| KV cache yok | Yalnızca hız; doğruluk etkisi yok |
| `decode()` özel tokenları gizler | Beklenen; üretimde EOS sızmasını önler |

---

## 11. Sonuç

- **Generation motoru doğrulandı:** causal mask, pozisyon, EOS, sampling, tokenizer
  roundtrip ve checkpoint uyumluluğu doğru; NaN/Inf yok; seed deterministik.
- **İki harness hatası bulundu ve düzeltildi:** benchmark'ın Windows konsol çökmesi ve
  `stage_eval`'in eğitim dışı prompt biçimi.
- **0/5'in kök nedeni model kalitesidir.** Eğitim biçimli promptla da (5 istem 0/5,
  18 istem 4/18 ve 3/18) doğru cevap üretilmiyor; yalnızca önemsiz ölçütler geçiyor.
- K3 eğitimi **başlatılmadı**.

**Son karar: INFERENCE ISSUES FOUND** — pipeline hataları giderildi; kalan sorun
inference değil, modelin öğrenme düzeyidir.
