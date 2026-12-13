# P0-1 — Assistant İstemi Sonundaki Boşluk (Token 220) Düzeltmesi

Tarih: 2026-11-30
Kapsam: yalnızca P0-1 (K3 Failure Analysis → F-01). Eğitim başlatılmadı, K4
oluşturulmadı, checkpoint/dataset/model mimarisi değiştirilmedi.

---

## 1. Özet

`training/chat_format.py` inference istemini `"...EquinoxAI: "` (sonda boşluk)
üretiyordu. Tokenizer bu boşluğu tek başına **id 220 (`Ġ`)** yapıyor ve model bu
tokenın ardından ezici çoğunlukla rakam üretiyordu. İstem artık `"EquinoxAI:"`
ile bitiyor; son token **25 (`:`)**.

Üç checkpointin hiçbiri değiştirilmedi (SHA-256 önce = sonra). Rakam kütlesi:

| Checkpoint | Eski istem | Yeni istem |
|---|---|---|
| K3 best (step 200) | %95,43 | **%0,18** |
| K3 Refined final (step 900) | %96,08 | **%0,02** |
| K3 Refined best (step 100) | %93,05 | **%0,20** |

Eğitim biçimi (`EquinoxAI: ` + cevap) bilinçli olarak korundu: yalnızca
*üretim isteminin sonundaki* boşluk kaldırıldı.

---

## 2. Değiştirilen dosyalar

| Dosya | Değişiklik |
|---|---|
| `training/chat_format.py` | `ASSISTANT_PREFIX = "EquinoxAI:"`; eğitim ayırıcısı için yeni `ASSISTANT_TURN_PREFIX = "EquinoxAI: "`; `render_turn` assistant için bunu kullanıyor |
| `tests/integration/test_k3_chat_pipeline.py` | `test_prompt_ends_with_assistant_prefix` güncellendi + 5 yeni P0-1 regresyon testi |
| `training/k3_prep/k3_best_ckpt_probe.py` | Üç checkpoint için eski/yeni istem, top-10, rakam kütlesi, greedy 10 token ve SHA-256 doğrulaması |
| `training/k3_prep/p0_1_checkpoint_probe.json` | Ölçüm çıktısı (yeni) |
| `training/k3_prep/P0_1_FIX_REPORT.md` | Bu rapor (yeni) |

Değişmeyenler: `training/data/**`, `training/dataset.json`, `model/**`,
`config.py`, `chat.py`, tüm `.pt` checkpointleri.

---

## 3. Kod değişikliği

```python
# önce
USER_PREFIX = f"{USER_TAG}: "
ASSISTANT_PREFIX = f"{ASSISTANT_TAG}: "        # istem burada bitiyordu

# sonra
USER_PREFIX = f"{USER_TAG}: "
# P0-1: inference istemi burada biter; sonuna boşluk EKLENMEZ.
ASSISTANT_PREFIX = f"{ASSISTANT_TAG}:"
# Eğitimde cevap metni bu ayırıcıdan sonra gelir; boşluk korunur.
ASSISTANT_TURN_PREFIX = f"{ASSISTANT_PREFIX} "
```

```python
# render_turn (eğitim metni) — çıktı değişmiyor: "EquinoxAI: Merhaba"
prefix = USER_PREFIX if role == "user" else ASSISTANT_TURN_PREFIX
return prefix + text
```

`build_prompt` son satırı `"\n".join(parts) + "\n" + ASSISTANT_PREFIX` olduğu
için prompt artık sonda boşluksuz biter; fonksiyona ayrıca boşluk eklenmediği
doğrulandı (`"\n".join(parts) + "\n" + ASSISTANT_PREFIX` tek ekleme noktası).
`encode_prompt` kırpma yolundaki `tail = tokenizer.encode(ASSISTANT_PREFIX)`
de aynı sabiti kullandığından otomatik olarak düzeldi.

Neden tek sabit değişikliği yetmedi: `render_turn` eğitim belgelerini üretiyor.
`ASSISTANT_PREFIX` boşluksuz yapılıp `render_turn` olduğu gibi bırakılsaydı
eğitim metni `EquinoxAI:Merhaba` olur, yani veri setindeki biçim bozulurdu
(yasak). Bu yüzden tag ile eğitim ayırıcısı ayrıldı; **eğitim metni bayt bayt
aynı kaldı** (mevcut `test_renders_training_format` ve
`test_training_chat_documents_round_trip` bunu doğruluyor).

---

## 4. Önceki ve yeni tokenizasyon

Prompt: `Kullanıcı: Merhaba, nasılsın?\nEquinoxAI:` (+ eski sürümde `" "`).

| | Eski | Yeni |
|---|---|---|
| Prompt sonu (repr) | `'...\nEquinoxAI: '` | `'...\nEquinoxAI:'` |
| Token sayısı | 19 | 18 |
| Son token | **220** (`Ġ`) | **25** (`:`) |
| Son 4 token | `[14673, 40, 25, 220]` | `[14673, 40, 25]` |

Tam ID dizileri:

```
ESKİ (19): [42, 41120, 85554, 25, 8755, 10573, 64, 11, 17141, 3777,
            4730, 16116, 5267, 24509, 3313, 14673, 40, 25, 220]
YENİ (18): [42, 41120, 85554, 25, 8755, 10573, 64, 11, 17141, 3777,
            4730, 16116, 5267, 24509, 3313, 14673, 40, 25]
```

Okunabilir karşılıkları (ilk 10 ve son 6):

```
[42 'K', 41120 'ullan', 85554 'Ä±cÄ±', 25 ':', 8755 'ĠMer',
 10573 'hab', 64 'a', 11 ',', 17141 'Ġnas', 3777 'Ä±', ...]
son 6: 24509 'Equ', 3313 'ino', 14673 'xA', 40 'I', 25 ':'
eski sonda ek: 220 'Ġ'
```

Eğitim tarafı (değişmedi): `"Kullanıcı: Merhaba, nasılsın?\nEquinoxAI: Merhaba!"`
→ `[... 40, 25, 8755 'ĠMer', ...]`. Yani boşluk cevabın ilk kelimesine yapışıyor,
ayrı bir 220 üretilmiyor. Artık **prompt dizisi, eğitim dizisinin birebir
önekidir**; önceki durumda prompt sonunda fazladan bir 220 vardı ve eğitimde
böyle bir konum hiç görülmemişti.

Korpus kanıtı (K3_FAILURE_ANALYSIS): 220 toplam 19.735 kez geçiyor ve
devamı %92,55 rakam; `" 1"` → `[220, 16]`, `" 2026"` → `[220, 17, 15, 17, 21]`.
Bu yüzden eski istem modeli doğrudan rakam dağılımına sokuyordu.

---

## 5. Üç checkpoint — rakam olasılığı

Ölçüm: aynı prompt, son konum logitleri → softmax; rakam kütlesi = 10 rakam
tokenının (`'0'..'9'` = id 15..24) toplam olasılığı. Checkpointler yalnızca
`torch.load` ile okundu, `strict=True` ile yüklendi.

| Checkpoint | step | Eski son token | Eski rakam | Yeni son token | Yeni rakam | Düşüş |
|---|---|---|---|---|---|---|
| `equinoxai_k3_best.pt` | 200 | 220 `Ġ` | **0,95426** | 25 `:` | **0,001842** | −%99,81 |
| `equinoxai_k3_refined.pt` | 900 | 220 `Ġ` | **0,960846** | 25 `:` | **0,000201** | −%99,98 |
| `equinoxai_k3_refined_best.pt` | 100 | 220 `Ġ` | **0,930476** | 25 `:` | **0,002041** | −%99,78 |

`p(boşluk)` yeni istemde %0,75–1,65 aralığında (eski istemde son tokenın
kendisi olduğu için karşılaştırılabilir değil).

### 5.1 K3 best (step 200)

| # | Eski ID / parça / p | Yeni ID / parça / p |
|---|---|---|
| 1 | 17 `2` 0,2697 | 8755 `ĠMer` 0,1301 |
| 2 | 16 `1` 0,2256 | 13534 `ĠCC` 0,0379 |
| 3 | 18 `3` 0,2138 | 330 `Ġ"` 0,0296 |
| 4 | 19 `4` 0,0976 | 393 `ĠP` 0,0288 |
| 5 | 20 `5` 0,0754 | 3703 `Ġhttps` 0,0276 |
| 6 | 23 `8` 0,0228 | 362 `ĠA` 0,0221 |
| 7 | 22 `7` 0,0212 | 136373 `ĠSaÄŁ` 0,0169 |
| 8 | 21 `6` 0,0156 | 30512 `ĠÃľ` 0,0137 |
| 9 | 24 `9` 0,0098 | 1818 `ĠPl` 0,0134 |
| 10 | 1571 `ister` 0,0064 | 3393 `ĠTest` 0,0130 |

### 5.2 K3 Refined final (step 900)

| # | Eski ID / parça / p | Yeni ID / parça / p |
|---|---|---|
| 1 | 17 `2` 0,2208 | 330 `Ġ"` 0,1283 |
| 2 | 16 `1` 0,1982 | 8755 `ĠMer` 0,0883 |
| 3 | 18 `3` 0,1945 | 362 `ĠA` 0,0725 |
| 4 | 19 `4` 0,1911 | 393 `ĠP` 0,0387 |
| 5 | 20 `5` 0,0929 | 7355 `ĠBen` 0,0269 |
| 6 | 23 `8` 0,0237 | 7543 `ĠIl` 0,0238 |
| 7 | 21 `6` 0,0166 | 5227 `ĠHar` 0,0138 |
| 8 | 22 `7` 0,0118 | 468 `ĠE` 0,0131 |
| 9 | 24 `9` 0,0100 | 13534 `ĠCC` 0,0126 |
| 10 | 3777 `Ä±` 0,0044 | 576 `ĠThe` 0,0120 |

### 5.3 K3 Refined best (step 100)

| # | Eski ID / parça / p | Yeni ID / parça / p |
|---|---|---|
| 1 | 17 `2` 0,3443 | 8755 `ĠMer` 0,1072 |
| 2 | 16 `1` 0,1976 | 330 `Ġ"` 0,0438 |
| 3 | 18 `3` 0,1452 | 362 `ĠA` 0,0395 |
| 4 | 19 `4` 0,1294 | 393 `ĠP` 0,0343 |
| 5 | 20 `5` 0,0575 | 3703 `Ġhttps` 0,0271 |
| 6 | 3777 `Ä±` 0,0209 | 3393 `ĠTest` 0,0189 |
| 7 | 23 `8` 0,0153 | 1527 `ĠAn` 0,0173 |
| 8 | 21 `6` 0,0144 | 30512 `ĠÃľ` 0,0169 |
| 9 | 22 `7` 0,0126 | 220 `Ġ` 0,0165 |
| 10 | 24 `9` 0,0104 | 1818 `ĠPl` 0,0151 |

### 5.4 Greedy ilk 10 token (top_k=1, temperature=1.0, EOS kapalı)

| Checkpoint | Eski istem | Yeni istem |
|---|---|---|
| K3 best | `2.00000000` | ` Merhaba, geçmiş olsun. A` |
| K3 Refined final | `2. yüze, birazdan gitmek` | ` "Dün gece sesi neye yazılı` |
| K3 Refined best | `2. yüze, 2, 2` | ` Merhaba, geçmiş olsun. Bu` |

Tam ID dizileri ve tüm alanlar: `p0_1_checkpoint_probe.json`.

**Yorum:** rakam çöküşü tamamen kalktı. K3 best ve refined-best artık doğal bir
karşılama cümlesiyle başlıyor. Refined final (step 900) hâlâ tırnak/saçma metin
üretiyor; bu P0-1'in değil, aşırı-uyum (step 900) ve P0-2 veri sorunlarının
sonucu — bu raporda düzeltilmedi. Üç checkpointte de yeni dağılım hâlâ dağınık
(top-1 ≈ %9–13), yani "boşluk→rakam" kilidi açıldı ama akıcılık garantisi yok.

---

## 6. Regresyon testleri

`tests/integration/test_k3_chat_pipeline.py::ChatFormat` içine eklendi/güncellendi:

1. `test_prompt_last_token_is_not_bare_space` — `encode(build_prompt(...))[-1] != 220`;
   son token `encode("EquinoxAI:")[-1] == 25` ile aynı. (Gerçek tokenizer.)
2. `test_prompt_ends_with_assistant_prefix` — prompt `"EquinoxAI:"` ile biter;
   `" "` veya `"\n"` ile bitmez; geçmiş turlar `EquinoxAI: Selam!` biçimini korur.
3. `test_prompt_ids_are_prefix_of_training_ids` — eğitim metni token dizisi,
   prompt dizisini birebir önek olarak içerir (eğitim/çıkarım tutarlılığı).
4. `test_training_render_keeps_separator_space` — `ASSISTANT_PREFIX == "EquinoxAI:"`,
   `ASSISTANT_TURN_PREFIX == "EquinoxAI: "`, `render_turn("assistant", ...)` çıktısı
   `"EquinoxAI: Merhaba!"` (eğitim ayırıcısı korunuyor).
5. `test_prompt_preserves_turkish_and_message` — Türkçe karakterler ve mesaj
   metni bozulmuyor; `decode(encode(prompt)) == prompt` (round-trip).
6. `test_multi_turn_prompt_format` — çok turlu konuşmada 3 `Kullanıcı:` /
   3 `EquinoxAI:` etiketi, satır düzeni ve boşluksuz son korunuyor.

Mevcut testlerden `test_renders_training_format`,
`test_training_chat_documents_round_trip`, `test_prompt_equals_training_render_plus_prefix`
değiştirilmeden geçti; yani eğitim belgelerinin biçimi korunmuş durumda.

### Çalıştırma sonuçları

```
python tests/integration/test_k3_chat_pipeline.py
Ran 38 tests in 17.759s — OK

python tests/integration/test_k3_refinement.py
Ran 16 tests in 6.068s — OK
```

Toplam **54/54 test geçti** (0 başarısız). Testler gerçek
`EquinoxaiTokenizer` (`tokenizer/tokenizer.json`) ile çalışıyor.

---

## 7. Checkpoint bütünlüğü (SHA-256)

Ölçüm betiği her checkpoint için yükleme öncesi ve sonrası SHA-256 hesaplıyor.

| Dosya | SHA-256 (önce = sonra) |
|---|---|
| `equinoxai_k3_best.pt` | `659e4e6ecea82494ed6733358e2354630d37b0ae5c34ad4dbc2a342669f642e7` |
| `equinoxai_k3_refined.pt` | `ee3c5e3a1839f440092f94696535d2c1d02c6eecf5a87563b1bff780dae5be98` |
| `equinoxai_k3_refined_best.pt` | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` |

`all_unchanged: true`. Checkpointler hiçbir aşamada yazılmadı; yalnızca
`torch.load(..., map_location="cpu")` ile okundu.

---

## 8. Başarısız testler ve çözülemeyen sorunlar

Başarısız test yok. Kalan, bu kapsamda **bilinçli olarak** çözülmeyen noktalar:

1. **Model çıktı kalitesi hâlâ düşük.** Rakam kilidi açıldı ama refined-final
   (step 900) tırnak/saçma metin üretiyor; top-1 olasılıklar %9–13. Bu P0-1'in
   kapsamı dışında (P0-2 veri seti, P1 değerlendirme/seçim).
2. **Yeni istem bazen baştaki boşluğu (220) üretiyor** — top-10'da %1,6'ya kadar,
   greedy çıktılarda `" Merhaba"` biçiminde. Cevap metnini bozmuyor; ayrı bir
   kalibrasyon konusu.
3. **Kırpma (truncation) dalında hâlâ bir 220 var.** `encode_prompt`, tek mesaj
   bütçeye sığmadığında `USER_PREFIX`'i ("Kullanıcı: ") tek başına encode edip
   gövdeyi ayrı encode ediyor; bu 220 istemin *sonunda* değil ortasında kalıyor
   ve raporlanan patolojiyi tetiklemiyor. Kapsam dışı bırakıldı.
4. **Yeniden eğitim yapılmadı** (yasak). Mevcut checkpointler eski veriyle
   eğitildiği için `"EquinoxAI:"` bağlamını hiç görmemiş olabilir; bu yüzden
   dağılım dağınık. P0-1 düzeltmesi yeni K4/K5 eğitiminde tam etkisini gösterir.
5. Değerlendirme betikleri (`final_quality_evaluation.py`,
   `test_conversation_benchmark.py`) `chat_format.build_prompt`/`encode_prompt`
   kullandığı için düzeltmeyi otomatik alır; bu betikler yeniden çalıştırılmadı.

---

## 9. Tamamlanma durumu

P0-1 gerçek tokenizer ile doğrulandı:

- prompt `"EquinoxAI:"` ile bitiyor, son token **25**, 220 üretilmiyor;
- eğitim metni bayt bayt korunuyor; prompt eğitim dizisinin birebir öneki;
- üç checkpointte rakam kütlesi %93–96 → %0,02–0,20;
- 54/54 test geçti; checkpoint SHA-256'ları değişmedi.

Eğitim başlatılmadı, P0-2'ye geçilmedi. Onay bekleniyor.
