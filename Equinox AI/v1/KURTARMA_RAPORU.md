# EquinoxAI V2 — Checkpoint Kurtarma Analizi ve Kontrollü Deneme Raporu

Tarih: 2026-12-07 · Donanım: RTX 5060 Ti, CUDA 13.4, PyTorch 2.15, BF16
Orijinal checkpoint: `training/checkpoints/equinoxai_v2_best.pt` (değiştirilmedi, mtime 2026-12-05)
Deneme checkpoint'i: `training/checkpoints/rescue_v2_step200.pt` (yeni dosya)

---

## 1. Checkpoint analizi

| Alan | Değer |
|---|---|
| Üst düzey anahtarlar | `step`, `model_state_dict`, `best_val_loss` |
| Adım | 100 |
| best_val_loss | 9.1849 |
| Tensör sayısı | 76 |
| Tensör toplamı | 272.946.176 (embedding + lm_head ayrı kayıtlı) |
| Optimizer durumu | **YOK** |
| Scheduler durumu | **YOK** |
| Config / mimari meta verisi | **YOK** |
| `embedding.weight` ↔ `lm_head.weight` | **Birebir aynı** (max fark 0.0) |
| Model (tied sayımla) | 145.930.752 parametre |
| `load_state_dict(strict=True)` | Başarılı |

**Sonuç:** Checkpoint ağırlık-only bir anlık görüntüdür. `train.py --resume` bu dosyayla
çalışmaz (optimizer ve config yok; `_checkpoint_mismatches` config olmadığı için reddeder).
Devam eğitimi ancak **ağırlık başlatma** (`--init-from` eşdeğeri) olarak mümkündür.
Ağırlıklar sağlamdır: vocabulary (248077), d_model/n_layers ve tied embedding yapısı
mevcut tokenizer ve model koduyla tam uyumludur.

**Hangi EOS ile eğitildiği metadata'dan kanıtlanamıyor** — checkpoint EOS kimliği
kaydetmiyor, `training_v2_log.txt` boş. Kanıtlanabilen tek şey davranışsal sonuç:
orijinal ağırlıklar EOS'u hiç öğrenmemiş (aşağıdaki ölçüm).

> Not: Önceki özetlerde geçen "88807" kimliği mevcut tokenizer ile **yeniden üretilemedi**:
> `token_to_id(" ")` → `None`, `token_to_id("<|im_end|>")` → 248046,
> `token_to_id("<|endoftext|>")` → 248044. 88807 iddiası farklı bir tokenizer sürümüne
> ait olabilir; bu raporda yalnızca ölçülen değerler kullanılmıştır.

---

## 2. Eğitim uyumluluğu (gerçek örnekler)

Komut: `python training/rescue_audit.py` → `training/rescue_audit_output.txt` · **SONUÇ: PASS**

Gerçek `training/data_v2/chat.jsonl` belgeleri üzerinde:

| Kontrol | Sonuç |
|---|---|
| `eos_token_id(tokenizer)` | **248046** |
| `<|im_end|>` (tokenizer.json, special) | 248046 |
| `<|endoftext|>` (PAD) | 248044 |
| Asistan turu başına EOS | 3 tur → 3 EOS (55, 112, 145) |
| EOS'un loss maskesinde kalması | 3/3 `keep=True` |
| 88807'nin EOS olarak kullanımı | 0 |
| Son token EOS mu | Evet |
| Kullanıcı bölgesi maskeli mi | Evet (tümü `keep=False`) |
| Input/hedef kaydırması | `x=ids[:-1]`, `y=ids[1:]`, `mask=keep[1:]` — uzunluklar eşit |
| Assistant gövdesi loss'ta mı | Evet (`EquinoxAI:` prefix'i maskeli, gövde açık) |

Eğitim/çıkarım tek kaynağı: `train.py`, `evaluate.py`, `chat.py` ve `inference/__init__.py`
hepsi `chat_format.eos_token_id` kullanıyor. `generate.py` doğrudan `<|im_end|>` çözüyor
(o da 248046). Yalnızca **hiç çağrılmayan** `load_corpus()` eski `token_to_id(" ")`
aramasını taşıyor (ölü kod).

---

## 3. Kontrollü devam eğitimi (200 adım)

Komut: `python training/rescue_v2.py --steps 200`
Veri: `training/dataset.json` (7 kategori, 1.29M train token, 978 train / 116 validation belge)
Ayar: batch 2 × grad-accum 8, LR 8e-5 (warmup 10, cosine 200), BF16, grad-clip 1.0

| Adım | Validation loss | EOS top-1 | EOS ortalama sıra | 88807 top-1 |
|---|---|---|---|---|
| 0 (orijinal) | **11.2943** | 0.00% | 27.073 | 0 |
| 50 | 8.3906 | 0.00% | 172.8 | 0 |
| 100 | 7.7369 | 1.09% | 7.89 | 0 |
| 150 | 7.6084 | 17.39% | 4.82 | 0 |
| 200 | **7.5887** | **22.83%** | **4.47** | 0 |

Eğitim loss'u: 11.3053 → 7.3758 (son 20 ort. 7.5033) · 240.1 sn (1.20 sn/adım)
Gradient norm: 0.427 – 3.783 (patlama yok) · EOS hedef token: 13.010/13.010 loss'ta (%100)
Parametre değişimi (max |Δ|): embedding 1.02e-2, lm_head 1.02e-2, blocks.0.qkv 8.62e-3,
blocks.5.ffn 7.19e-3, final_ln 1.08e-2 → **ağırlıklar gerçekten güncellendi**.

Kaydedilen checkpoint (yeni ad): `rescue_v2_step200.pt` — optimizer/scheduler/config ve
`eos_token_id=248046` içerir; strict yükleme başarılı. Orijinal dosya değişmedi.

---

## 4. Önce / sonra üretim karşılaştırması

Örnekleme: temperature 0.7, top_k 40, repetition_penalty 1.1, max 40 token, sabit seed 1234.

### ÖNCE (orijinal `equinoxai_v2_best.pt`)

| İstem | Yeni token ID'leri | Decode | EOS |
|---|---|---|---|
| Selam! | 8490, 8490, 10259, 70954, 220, 16×8, 17×6, 18, 17, 11, 220, 16×14, 15, 198, 23734 | `' Mer Merhab ActionController 1111111122222232, 111111111111110\nEqu'` | Hayır |
| Türkiye'nin başkenti neresidir? | 8490, 8490, 21363, 82052×3, 45376×2, 220, 16, 16, 16, 17, 13, 198, 23734, 3204, 14252, 40, 25, 25, 25, 237888×3, 2773, … | `' Mer Mer/public Yad Yad Yad Yadneknek 1112.\nEquinoxAI::: Çev Çev Çevirection\nEquinoxAI:\nEquinoxAI: Çocuk'` | Hayır |
| Python nedir? | (Selam! ile aynı) | `' Mer Merhab ActionController 1111111122222232, 111111111111110\nEqu'` | Hayır |
| 2 + 2 kaç eder? | 8490, 8490, 21363×3, 75412×3, 198, 23734, 3204, 14252, 40, 25, 25, 16, 17, 304, 91645, 233548, 186277, 52451×6, … | `' Mer Mer/public/public/public disguised disguised disguised\nEquinoxAI::12 hTexto frustraeniu ``` ``` ``` ``` ``` ```\nEquinoxAI:\nEquinoxAI: Çocuk'` | Hayır |
| Yapay zekâ nedir? | 8490, 8490, 21363×3, 75412×3, 198, 23734, … , 8490, 113782, 233480 | `' Mer Mer/public/public/public disguised disguised disguised\nEquinoxAI::12 hTexto frustra违法和不良…\nEquinoxAI:\nEquinoxAI: Mer恶心 Çocuk'` | Hayır |

### SONRA (`rescue_v2_step200.pt`, 200 adım)

| İstem | Yeni token ID'leri | Decode | EOS |
|---|---|---|---|
| Selam! | 198, 275, 303, 11, 220, 16, 15, 13, 248046 | `'\nit in, 10.\nK.'` | **Evet** |
| Türkiye'nin başkenti neresidir? | 220, 17, 16, 13, 248046 | `' 21.'` | **Evet** |
| Python nedir? | 220, 17, 16, 13, 248046 | `' 21.'` | **Evet** |
| 2 + 2 kaç eder? | 220, 16, 16, 13, 248046 | `' 11.'` | **Evet** |
| Yapay zekâ nedir? | 198, 13, 248046 | `'\n.'` | **Evet** |

**Yorum:** Cevaplar hâlâ anlamsız (rakam/noktalama yığını). Değişen kritik nokta:
model artık cevabı **doğru token ile (248046) sonlandırıyor**; önce hiç bitmiyor,
rol etiketlerine (`EquinoxAI:`) devam ediyordu. İçerik kalitesi bu 200 adımla
düzelmez — bu deneme "öğrenme mekanizması doğru mu" sorusunu yanıtlar, "model hazır mı"
sorusunu değil.

---

## 5. Karar

**Kanıta dayalı sonuç: A — mevcut checkpoint ile (ağırlıkları koruyarak) eğitime devam etmek.**

- **A lehine:** Checkpoint mimari/tokenizer ile tam uyumlu (strict load, tied ağırlıklar
  birebir aynı). 200 adımda validation loss 11.29 → 7.59, EOS top-1 %0 → %22.8,
  EOS sırası ~27.000 → ~4.5. Yani ağırlıklar "ölü" değil; düzeltilmiş hedeflerle öğreniyor.
- **B (aynı ağırlıklarla yeni eğitim başlangıcı):** Teknik olarak A ile aynı kapıya çıkar;
  checkpoint'te optimizer/scheduler olmadığı için zaten her yeni aşama ağırlık-başlatmalı
  olmak zorunda. Ayrı bir "sıfır optimizer" kararı vermeye gerek yok.
- **C (sıfırdan eğitim):** **Gerekli değil.** Tokenizer, vocabulary (248077) ve mimari
  tam uyumlu; EOS maskesi gerçek örneklerde doğru. Sıfırdan eğitim yalnızca zaman kaybı olur.
- **Uyarı:** 200 adım sonunda üretim içeriği hâlâ bozuk; validation loss düşüşünün bir kısmı
  1.29M tokenlık küçük veri kümesine aşırı uyum olabilir. Tam ölçekli eğitim bu raporun
  kapsamı dışındadır ve otomatik başlatılmamıştır.

### Sınırlar / dürüst notlar
1. Orijinal checkpoint'in hangi EOS ID ile eğitildiği metadata'dan kanıtlanamıyor.
2. Eski "88807" kimliği mevcut tokenizer'da yok; iddia doğrulanamadı.
3. `chat_format.py` docstring'i hâlâ `<|im_end|>` için 151645 yazıyor (işlevsel değil, yanıltıcı).
4. `train.py:119` içindeki eski `token_to_id(" ")` araması yalnızca çağrılmayan `load_corpus()` içinde.
5. 200 adımlık deneme tek tohumla yapıldı; üretim metrikleri tek örneklemdir.

### Üretilen dosyalar
- `training/rescue_audit.py`, `training/rescue_audit_output.txt` — gerçek örnek denetimi
- `training/rescue_v2.py`, `training/rescue_v2_log.txt`, `training/rescue_v2_log_report.json` — 200 adım
- `training/checkpoints/rescue_v2_step200.pt` — yeni test checkpoint'i (orijinal korunmuştur)
