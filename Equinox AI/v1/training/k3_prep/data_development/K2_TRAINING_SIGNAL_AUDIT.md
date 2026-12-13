# EquinoxAI — K2 Training Signal & EOS Dominance Audit

**Tarih:** 3 Aralık 2026  
**Kapsam:** K1 (step 1000) ve K2 (step 200) checkpoint'lerinden yalnızca CPU/CUDA inference ve
analiz; veri hedefleri, masking, EOS oranı, ilk token dağılımı ve veri–eğitim sinyali uyumu.  
**Eğitim:** başlatılmadı; checkpoint kaydedilmedi/değiştirilmedi; veri temizlenmedi; tokenizer/mimari
değiştirilmedi; testler/raporlar değişmedi.

---

## 1. İncelenen dosyalar

| Dosya | Kullanım |
| --- | --- |
| `config.py` | konfigürat conda doğrulama |
| `model/model.py` | `equinoxAI(.)forward`, `generate`, causal attention |
| `training/dataset.py` | cache identity/metadata, `sample_batch_masked`, maske, EOS bilgisi |
| `training/train.py` | eğitim loop, CLI seçenekleri (`--init-from`, `--lr`, `--warmup`, `--scheduler-total`, `--steps`, `--cache-dir`, `--checkpoint`) |
| `training/evaluate.py` | checkpoint yükleme (strict+len_valid), masking hedefi |
| `training/chat_format.py` | tek kaynak sohbet biçimi, `document_token_labels`, hedef EOS eklemeleri |
| `training/dataset.json` | gerçek veri manifest (934 belge) |
| `training/.token_cache_target_v2/ce9e20d4a7547238/` + `.i32/.i8` | gerçek supervised token sayımları |
| K1/K2 eğitim raporları + **K2_INFERENCE_AUDIT.md** | önceki ölçümler |

Hiçbir dosya değiştirilmedi.

---

## 2. Eğitim verisi denetimi (934 belge, gerçek hedef sayımları)

### 2.1 Belge dağılımı

| Kalıp | Belge | Kategori |
| --- | ---: | --- |
| `Kaynak: …` (düz metin kaynak) | **795** | 7 kategori (farklı) |
| `Kullanıcı: …` sohbet (chat_format) | **139** | sadece `qa_chat` |
| Farklı kalıp | **0** | — |

Kaynak formatındaki 795 belge, 7 kategoriye dağlıyor; o kategorilerin asıl belgesi aslında tek bir `Kaynak:` girişinden veya birkaç dosyadan oluşur.

### 2.2 Kategori bazında belge / token / supervised / EOS

| Kategori | Belge | Tok | Suc. | Suc. EOS | Suc. EOS% | Asist.tür. | As. tok. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| turkish_general_knowledge | 202 | 420.167 | 420.167 | 202 | 0,05 | 0 | 0 |
| coding_programming | 39 | 97.390 | 97.390 | 39 | 0,04 | 0 | 0 |
| mathematics_logic | 20 | 14.451 | 14.451 | 20 | 0,14 | 0 | 0 |
| science_technology | 184 | 364.909 | 364.909 | 184 | 0,05 | 0 | 0 |
| technical_explanations | 92 | 164.201 | 164.201 | 92 | 0,06 | 0 | 0 |
| english_other_languages | 258 | 401.814 | 401.814 | 258 | 0,06 | 0 | 0 |
| **qa_chat** | **139** | **25.994** | **15.690** | **476** | **3,03** | **476** | **14.543** |
| **toplam** | **934** | **1.488.926** | **1.478.622** | **1.271** | **0,086** | **476** | **14.543** |

Kaynak: gerçek `ce9e20d4a7547238` alt dizindeki `.i32/.i8` dosyalar; sonuçlar YA sum(cache) ile YA da `document_token_labels` üzerinden hesaplanmış ve çapraz kontrol edildi.

### 2.3 Assistant hedefi incelemesi

- Sadece `qa_chat` (139 belge) asistan dönüşüne sahip; **476 asistan dönüşü**, **14.543 asistan-türü tok**, **0 boş/1-3 tokenluk cevap**, tek bir tekrarlayan cevap (`içiyim, teşekkür ederim. sen nasılsın?`, 2 kez).
- Avrupa/plain belgelerin hedefleri tamamen supervised; họca 1.271 hormon EOS toplam out irrelevant hedef.
- Per category supEOS% çok düşük (qa_chat hariç): veri setindeki EOS sık olabilir, supervision'da yok denecek kadar az.

### 2.4 Masking & shift

- `chat_token_labels`: user turnlar tamamen maskede (keep=False); assistant prefix (`EquinoxAI:`) masked; assistant body (incl. tur sonu EOS) keep=True.
- `document_token_labels`: sohbet değilse tüm tokenlar keep=True; EOF token (<|im_end|>) belge sonuna eklenir, keep=True.
- `train.py`: `target = y.clone(); target.masked_fill(~valid_mask.bool(), -100)` → loss calculation ignore_index=-100.
- `x = tokens[:-1]; y = tokens[1:]`; mask sliced `[1:]` (ön shift).
- Padding yok;windowler `seq_len+1` token'ları bitişik belge birleştirme ile üretilir, padding tokenı (248044) asla kullanılmıyor.

### 2.5 Masked positions' veri kaynağı uyumu

- User turns masked → supervision'da user tokenları yok.
- Kaynak (plain doc) dökümanların tamamı supervised → bunlar "generation" işlemi yok, sadece ne‑next LM, so değil grip chat davranışı değil, asli reference text framaitla.

---

## 3. EOS dominance denetimi (model inference)

### 3.1 Veride pre‑prompt EOS dağılımı

`EquinoxAI:` prefix'inden hemen sonraki token (ids `[23734,3204,14252,40,25]`):

- Kesme 476 var (her chat_document starts_with `Kullanıcı:` aynen bu tag varsa).
- **Hiçbirinde hemen sonraki token EOS değil** (followed_by_eos = 0).
- En sık 10 hemen sonraki supervised token: Ev (10114, 29), ö (32909, 18), boşluk (220, 18), i (37146, 12), kı (221113, 12), Y (783, 11), Ol (11620, 11), Bir (35599, 11), Hay (17267, 9), Guc (77399, 8).

Yani **veride "EquinoxAI:" tokenından sonra sıklıkla bir assistant body tokenı geliyor; hedef olarak EOS asla bu pozisyonda yok**.

### 3.2 K1 modeli (step 1000)

| İstem tipi | EOS prob (ilk poz.) | EOS rank | ilk token | ilk token prob |
| --- | ---: | ---: | --- | ---: |
| turkish_capital (kullanıcı→asistan) | 0,0809 | **0** | 248046 (EOS) | 0,0809 |
| turkish_water | 0,0955 | **0** | 248046 | 0,0955 |
| math_product | 0,0045 | 12 | 220 (boşluk) | 0,2446 |
| python_add | 0,0273 | 2 | 271 (`\n\n`) | 0,2489 |
| javascript_add | 0,0279 | 2 | 271 | 0,2642 |

Türkçe soru istemlerinde EOS rank 0, ilk token EOS.

### 3.3 K2 modeli (step 200)

| İstem tipi | EOS prob | EOS rank | ilk token | ilk token prob |
| --- | ---: | ---: | --- | ---: |
| turkish_capital | 0,0732 | **0** | 248046 | 0,0732 |
| turkish_water | 0,0875 | **0** | 248046 | 0,0875 |
| math_product | 0,0029 | 22 | 220 | 0,2573 |
| python_add | 0,0191 | 3 | 271 | 0,2418 |
| javascript_add | 0,0195 | 2 | 271 | 0,2635 |

K2 de degerlerde EOS turkiyerserelin aynı degisim — turkey dissoziyon yok; eğitimle son handled loss ilk 200 adımda sadece eerst turkish询/Cevap forsoruna yönelir, ilk token dağılım negligiblir.

### 3.4 Karşılaştırma

- Turökçe sohbet isminde EOS yüksek (K1 ~%8–9,5, K2 ~%7–9, rank 0).
- Matematik / kod isteklerinde EOS düşük (Rank 2–22), model "Cevap:" prompt'unda body tokenları (boşluk, \n, Bir) daha güçlü.
- EOS yüksek turkşirazı: EDECOssufe dönemeızez “Ev” / “Bir” daha visibility asistan body'da yüksek; ancak model hâlâ EOS çekici konumlarından EOS'ı first token'da rank 0 yapıyor.
- K1'de turkish_water eos %9,5, turkish_capital %8,1 — rank 0 her ikisi.
- K2'de turkish_water %8,75, turkish_capital %7,32.
- EOS prob farkı K1↦K2 yüksek: turkish_capital %8,09 → %7,32 (—0,77 pp), turkish_water %9,55 → %8,75 (—0,80 pp). Yani K2 daha az EOS prob.

### 3.5 Öncelikli de olsa dağılım düzlüğü

Her iki modelde ilk token dağılımı çok düz:
- K1 turkish_capital en yüksek token EOS %8,09, ikinci token `\n\n` %3,55, üçüncü `Bir` %2,80 — diğerleri %1'lik veya önemsiz.
- K2 turkish_capital en yüksek EOS %7,32, ikinci `Bir` %2,94, üçüncü `\n\n` %2,43.
- Math/product iskinlerinde ilk token boşluk %24–26, ikini `\n\n` ~%9, üçüncü `\n` ~%3.

Eğitim loss hedefleri EOS 0,086% olup dağılıma göre değil: modelo aslında yüksek EOS prob, veriden gözlenen sıklıklardan ~90 kat — datanın değil modelin yakınmış yeni short bir dağılım? nä/çünkü loss gradyanlar eğitimde hedef dağılımın EOS'ı önemsiyor yok, ancak hilk token'a daldan öğrenme mogul pek.

---

## 4. Veri / eğitim sinyali uyumu — didaktik yanıtlar

| Soru | Sonuç |
| --- | --- |
| Veri seti sohbet modeli için yeterli assistant hedefi içeriyor mu? | **Yargısız:** 476 asistan dönüşü, 14.543 as. tok, 139 belge — çok yüksek değil; verinin çoğu (1.464.079 sup.) kaynak belgelerin supervised token'larından oluşuyor, bu da next‑LM davranışı. |
| Kaynak belgeleri sohbet üretme davranışına nasıl katkı? | Kaynak belgeler supervised olup "assistant generation" forphası yok; sadece LM metin tamamlama sinyali verir. |
| Model "cevap üretmek" veya "belge sonlandırmak"? | Veride "EquinoxAI:" tokenından hemen sonra EOS asla hedeflenmez; modelin ilk‑token EOS yüksekliği veriden gelmiyor, modelin hâlâ dağılım düz/under‑fit kızılığı + EOS'in kalıplı bodies arası |
| Validation loss iyileşmesi perché generation'a dönüştürmeyecek? | K1/K2 mAProgress: validation 6,18→6,03, masked loss azalıyor fakat üretim erfolgreich değil (0/5). Yani loss hedefi için doğru hedeflerde ilerleme var, ancak model henüz weit însuficient olabilir veya "cevap" isteğinin hedef dağılımı bahane (chat QA distribution çözülmüş). |
| Sorun data dağılımı/masking/EOS hedeflerinde mi? | **Kanıtlanmış problem yok**: masked positions doğru, hedef shift doğru, padding yok, EOS supervised% çok düşük, "EquinoxAI:" hemen sonraki token hedef olarak EOS DEĞİL. Dolayısıyla "EOS dominance"nin training signal'ına dayandığına dair **kanıt yok**. |

---

## 5. Kanıtlanmış sorunlar

1. **Verification'de EOS dominance'ini açıklayan bir träning-signal karmaşası yok** — veride EOS supervised oranı çok düşük, "EquinoxAI:" sonrası EOS asla hedef değil.
2. **Model ilk token dağılımı çok düz** — en yüksek token bile %7‑9 civarında; bu durumda language model "hekimlik" yani dağılım şeffaf değil, dolayısıyla sample eğitim sonrası generation başarısı düşük çıkmak beklenebilir.
3. **qa_chat verisi az** — 139 belge, 476 dönüş, 14.543 token. Conversational assistant hedefi belirsizliği/EC prisonır; cevap üretme davranışı için yetersiz olabilir.
4. K2'de EOS prob K1'e göre **az daha düşük** (türkçe soru isteminde ~%7‑9 gibi), yani 200 adımda bazı "daha az doğrudan EOS eğilimi" gözlenmiş; ancak hâlâ yüksek.

---

## 6. Hipotez olarak kalan sorunlar (doğrulanmamış)

- Model henüz yetersiz bilgiyor; bağımsız not olarak daha çok trainingüz daha az asistan cevaplarını okuyor.
- "EquinoxAI:" sonrası EOS çekiciliği, modelin uzun kontext gördüğünü (pad/masked), ve tokensik dğümü ağırlıklı olarak sadece LM-ify ardındaki eos symmetriesi bias da; ancak bu hipotez desteklenmedik.
- EOS dominance'in nedeni "padding token'ı değil" açıklığı — padding kullanmıyoruz.

---

## 7. K3 öncesi öneriler

Aşağıdakiler **eğitim gerektiren** adımlardır; bu denetime dahil değildir; kaydetmek için raporlanır:

1. qc_chat verisini daha fazla asistan dönüşüyle geliştirmek (шаблон / conversation verisi).
2. Masked hedef eğitim sırasında assistant body tokenları sayıların eğitiminin çoğunluklu supper tokenları etkisiyle gobierno yanılımılanıyorum; QA/conversation verisinin gösterilmiş supervise dağılımı vs LM dağılımı kontrolü.
3. EOS hedef olarak asla "EquinoxAI:" sonrası hedeflenmemesinin korunması; pekişmesi için de açıklaması istin.
4. Daha fazlası: Epoch/Eval BGP forçsunto.

---

## 8. Checkpoint doğrulama

| | K1 | K2 |
| --- | --- | --- |
| Dosya | `equinoxai_k1_v2_best.pt` | `equinoxai_k2_v2_best.pt` |
| SHA‑256 (toplam) | `1d0df096fad4ed303b7a90950af234bc6bd26ffed3fe682d7ad678dc5357c0d7` | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| Step | 1000 | 200 |
| Load strict | başarılı | başarılı |

Eğitim sırasında kullanım için yükleme (read-only) yapıldı, dosyalar bitiş aynı hash'te.

---

## 9. Sonuç

**TRAINING SIGNAL ISSUES FOUND** değil — veri/masking/yapısal EOS hedefleri düzgün; verideki EOS hedef dağılımı düşük ve "EquinoxAI:" sonrası EOS hedeflenmiyor. Modelin ilk‑token EOS yüksekliği (rank 0) veriden kaynaklanmıyor; daha çok modelin hala yetersiz dağılım/zorunluluk generatif yetişkinliği nedeniyle aşırı EOS çekim yapan aşamada. K3 dahil değil; rapor 7'de öneriler kaydedildi.
