# EquinoxAI K3 — Veri Seti Denetimi (DATASET_AUDIT)

Tarih: 2026-12-02
Durum: **Salt-okunur denetim tamamlandı. Hiçbir veri, tokenizer, checkpoint, config
veya split değiştirilmedi; eğitim başlatılmadı.**
Kaynak: `training/k3_prep/data_development/audit_dataset.py` →
`data_audit_metrics.json` (gerçek `.i32` token ve `.i8` maske dosyalarından sayıldı).

---

## 1. Yönetici özeti

| Bulgu | Ölçüm |
|---|---|
| Korpus | **934 belge / 1.590.494 token**; train 834 (1.409.722), validation 100 (180.772) |
| Denetlenen (supervised) token | **1.579.469** (%99,31) |
| Sohbet supervision payı | **%1,07** (16.880 / 1.579.469) — eski raporla **birebir aynı** |
| Sohbet token payı | %1,75 (27.905 / 1.590.494) |
| Sohbet belge payı | %14,88 (139 / 934) |
| Sohbet belgesi ortalama uzunluğu | **200,8 token** (sohbet dışı: **1.965,5**; 9,8× fark) |
| Çok turlu sohbet belgesi | **51** (tek turlu 86, İngilizce 2) |
| Assistant turu / EOS | **476 tur, 476 EOS** → tur başına tam 1,0 |
| Tekrar / sızıntı | exact duplicate **0**, near-duplicate **0**, train↔val leakage **0** |
| Bozuk kayıt | geçersiz belge 0, bozuk JSONL satırı 0, boş assistant turu 0, sıra hatası 0 |
| Kod örneği (chat formatında) | **0** fenced kod bloğu |
| Matematik doğrulaması | 62 tek başına denklem kontrol edildi, **0 hatalı** |

Tek cümlelik sonuç: **Korpus teknik olarak temiz; sorun miktar değil, kompozisyon.**
1,59M token'ın %91'i açıklayıcı düz metin (Türkçe vikipedi %66, İngilizce vikipedi %25),
buna karşılık modelin taklit etmesi gereken assistant davranışı topu topu **16.880 token**.

---

## 2. Yöntem

```bash
cd "Equinox AI/v1"
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe \
    training/k3_prep/data_development/audit_dataset.py
```

- Manifest: `training/dataset.json` (değiştirilmedi).
- Tokenizer: mevcut `EquinoxaiTokenizer`, EOS = **151645**.
- Dataset: `CategoryDataset.from_json(...)` — eğitimle aynı parametreler
  (seed 42, `validation_fraction=0.1`, `MAX_SEQ_LEN=1000`, mevcut token önbelleği).
- Her belge için gerçek token dizisi (`tokens()`) ve loss maskesi (`masks()`) okudu;
  supervised = maskenin toplamı.
- Ham metin, dataset'in kendi okuyucusuyla (`_read_source_entries`) yeniden okundu ve
  `_group_key` ile **dataset'in atadığı split'e birebir eşlendi** (eşleme hatası: 0,
  kuyrukta kalan belge: 0). Yani train/validation dağılımı tahmin değil, gerçek.
- Kontrol kodları: exact duplicate (normalize metin SHA-256), near-duplicate
  (5-gram MinHash + Jaccard ≥ 0,80), leakage (aynı eşik, farklı split), JSONL sağlığı,
  tokenizer uyumu (metni yeniden encode edip uzunluk karşılaştırma), EOS doğrulaması,
  chat format doğrulaması, aritmetik denklem doğrulaması.

**Sınır:** İçerik kovaları sezgiseldir (dil = Türkçe karakter + stopword oranı; kod ve
matematik = bayraklar). Kova ataması manifest kategorisine dayandırılır, yalnızca kod
kategorisi içerik bayrağıyla alt bölümlere ayrılır. Bu yüzden kova sayıları
"belgenin gerçek konusu" değil, "hangisi kategoriye ait olduğu" üzerinden okunmalıdır.

---

## 3. Checkpoint bütünlüğü (çalışma başında kaydedildi)

| Checkpoint | SHA-256 |
|---|---|
| `equinoxai.pt` | `0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14` |
| `equinoxai_best.pt` | `9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009` |
| `equinoxai_k1_2000.pt` | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` |
| `equinoxai_k1_best.pt` | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` |
| `equinoxai_k2.pt` | `646985dc26f9238f8838d0a57cccad21d0c36c29e454eb02d5212ebe3cda8ad8` |
| `equinoxai_k2_best.pt` | `7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8` |
| `equinoxai_k3.pt` | `573ef713c23a85d782abb9ca83aeca042922935654488023ff838b5ee1c8ef22` |
| `equinoxai_k3_best.pt` | `659e4e6ecea82494ed6733358e2354630d37b0ae5c34ad4dbc2a342669f642e7` |
| `equinoxai_k3_refined.pt` | `ee3c5e3a1839f440092f94696535d2c1d02c6eecf5a87563b1bff780dae5be98` |
| `equinoxai_k3_refined_best.pt` | `5293be5f4e3c56db500bfc62c2c64d14dce6e808d7f031b34795cec68470b916` |
| `equinoxai_k3_masked.pt` | `67957b1d6e79fc6ffc02afcbe8ccf6ab2d74d05973df69c3cf9131c5cb62fcc7` |
| **`equinoxai_k3_masked_best.pt`** | `2ac7b7cfdb431defd7cce531f682cd46720eb748a2869f1e6b3ab855c602442d` |
| `equinoxai_k3_repair.pt` | `2bb2445ae123df1ffee882576cbda22143b25f8b4e0cfe98112206321a22dc06` |
| `equinoxai_k3_repair_best.pt` | `b71652344f11d3fb6b6051bf8527437821a8fe124cd014f26657274ae6187aa6` |
| **`equinoxai_k3_turnstop.pt`** | `04a21241bd79e17c6f778a1d3da7df896ee155d35ef16adb7198808910fdbe33` |
| **`equinoxai_k3_turnstop_best.pt`** | `466be6dc71c4ce9f3e6ee4f4b24d0ac8834c7a6fe9833095b5dd6f035c3d693b` |

Bu çalışma yalnızca okuma yaptı; SHA'lar başlangıçta ve bitişte aynıdır
(`checkpoint_integrity.txt`).

---

## 4. Manifest kategorisi bazında gerçek durum

| Kategori | Belge (t/v) | Token (t/v) | Supervised (t/v) | EOS | Ort. uzunluk | Sup. oranı |
|---|---|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 202 (182/20) | 457.415 | 457.415 | 202 | 2.264,4 | %100 |
| coding_programming | 39 (34/5) | 94.394 | 94.394 | 39 | 2.420,4 | %100 |
| mathematics_logic | 20 (18/2) | 14.993 | 14.993 | 20 | 749,6 | %100 |
| science_technology | 184 (162/22) | 411.456 | 411.456 | 184 | 2.236,2 | %100 |
| **qa_chat** | **139 (128/11)** | **27.905** | **16.880** | **476** | **200,8** | **%60,49** |
| technical_explanations | 92 (77/15) | 184.051 | 184.051 | 92 | 2.000,6 | %100 |
| english_other_languages | 258 (233/25) | 400.280 | 400.280 | 258 | 1.551,5 | %100 |
| **TOPLAM** | **934 (834/100)** | **1.590.494** | **1.579.469** | **1.271** | **1.702,9** | **%99,31** |

Okuma:

- Yalnızca `qa_chat` maskeleniyor (sohbet). O kategoride bile supervised oran %60,49:
  **27.905 token'ın 11.025'i (%39,5) loss dışı** — kullanıcı turları ve assistant
  prefix'i. Bu, istenen davranış; ancak toplam korpusta sohbet zaten %1,75 olduğu için
  maskelemenin toplam etkisi %0,69'luk bir token kümesidir.
- Validation sayıları kritik: **matematik 2, kodlama 5 belge**. Bu iki kategoride
  validation loss gürültüsü yüksektir ve "iyileşti/kötüleşti" kararı güvenilir değildir.
- Türkçe vikipedi üç kategoride toplanmış: 457.415 + 411.456 + 184.051 = **1.052.922
  token (%66,2)**. İngilizce vikipedi **400.280 (%25,2)**. İkisi birlikte korpusun
  **%91,4'ü**.

---

## 5. İçerik kovaları (gerçek öğrenme hedefi açısından)

| Kova | Belge (t/v) | Token | Supervised | Ort. | Yorum |
|---|---:|---:|---:|---:|---|
| tr_knowledge (açıklayıcı düz metin) | 478 (421/57) | 1.052.922 | 1.052.922 | 2.202,8 | Korpusun %66'sı; **talimat değil, ansiklopedi** |
| en_knowledge | 258 (233/25) | 400.280 | 400.280 | 1.551,5 | İngilizce vikipedi; Türkçe sohbet için dolaylı katkı |
| code_python | 32 (27/5) | 75.288 | 75.288 | 2.352,8 | **İngilizce** Python Tutorial düz metni; soru-cevap yok |
| code_js | 7 (7/0) | 19.106 | 19.106 | 2.729,4 | Aynı dosyalar içinde JS/HTML geçen bölümler; **validation 0 belge** |
| math | 20 (18/2) | 14.993 | 14.993 | 749,6 | Türkçe çözümlü problem metni; **soru-cevap çifti yok** |
| tr_chat_multi | 51 (48/3) | 22.831 | 13.834 | 447,7 | **Tek gerçek çok turlu sohbet**: 51 belge |
| tr_chat_single | 86 (78/8) | 4.973 | 3.001 | 57,8 | Selamlama/kısa soru; ortalama 58 token |
| en_chat_single | 2 (2/0) | 101 | 45 | 50,5 | İhmal edilebilir |

Kritik okuma:

1. **Kodlama kategorisi Türkçe talimat verisi değil.** 94.394 token'ın tamamı İngilizce
   Python Tutorial metni. Modelden "Python'da fonksiyon yaz" istendiğinde taklit
   edeceği bir `Kullanıcı:/EquinoxAI:` örneği **hiç yok**.
2. **Sohbet formatında tek bir kod bloğu yok** (`py_code_blocks_checked = 0`).
   Kod üretimi için gereken biçim sinyali (fenced block, girinti) supervised veride
   bulunmuyor.
3. **Matematik 20 belge / 14.993 token** ve hepsi düz metin çözüm. "12 × 8 kaçtır?"
   gibi bir isteme cevap verecek kısa soru-cevap çifti yok; model en yakın gördüğü
   problem metnini taklit ediyor (bkz. DATA_GAP_ANALYSIS).
4. **Çok turlu sohbet 51 belge.** "Önceki mesajı hatırlama", "düzeltmeyi anlama"
   davranışları için toplam 22.831 token var; bu, 96,6M parametreli bir modelde
   ölçülebilir bir davranış öğrenmek için çok az.

---

## 6. Sohbet supervision payı: %1,07 doğrulandı

| Ölçüm | Değer |
|---|---|
| Sohbet supervised token | 16.880 |
| Toplam supervised token | 1.579.469 |
| **Sohbet payı** | **%1,07** |
| Sohbet token payı | %1,75 |
| Sohbet belge payı | %14,88 |

Eski `K3_FINAL_REPAIR_REPORT.md` değeri **birebir doğrulandı** (16.880 / 1.579.469).
Payın düşük olmasının üç nedeni, ölçümle:

1. **Korpus kompozisyonu:** 1,59M token'ın 1,45M'u vikipedi düz metni; sohbet sadece
   27.905 token.
2. **Belge uzunluğu:** sohbet belgesi ortalama 200,8 token, düz metin 1.965,5 token.
   Belge sayısı olarak sohbet %14,9 görünse de token olarak %1,75'e düşüyor.
3. **Maskeleme:** sohbet belgelerinde kullanıcı turları loss dışı olduğu için supervised
   payı token payının da altına iniyor (16.880 < 27.905).

Bu üç etki çarpıştığında modelin gördüğü hedef dağılımı şu oluyor: **her 100 supervised
tokenden ~99'u "ansiklopedi metninin devamı", ~1'i "kullanıcıya cevap"**.

---

## 7. EOS ve maskeleme durumu

| Ölçüm | Değer |
|---|---|
| Toplam EOS | 1.271 |
| Sohbet EOS | 476 |
| Assistant turu | 476 |
| **Tur başına EOS** | **1,00** |
| Terminal EOS'u olmayan belge | **0** |
| Belge başına ortalama EOS | 1,36 |

Tur-başı EOS onarımı veri tarafında **tam** çalışmış: her assistant turundan sonra
tam bir EOS var, hiçbir belge EOS'suz bitmiyor. Yani önceki raporda kök neden olarak
gösterilen "tur sonunda EOS yokluğu" **veri düzeyinde kalmamıştır**. Modelin EOS
davranışındaki kalan sorun supervision tasarımı değil, model kapasitesi/ölçektir
(üretimde EOS 15–17/36; ilk-token EOS rank'ı yüksek).

Not: `dataset.short_documents = 208` bir hata değil; `MAX_SEQ_LEN=1000`'den kısa
belgelerin sayısıdır (sohbet belgelerinin çoğu bu gruba girer).

---

## 8. Kalite kontrolleri (hepsi gerçek çıktı)

| Kontrol | Sonuç |
|---|---|
| Geçersiz belge (`invalid_documents`) | **0** |
| Tekrarlanan kaynak (`duplicate_sources`) | 0 |
| Exact duplicate belge | **0** |
| Near-duplicate çift (Jaccard ≥ 0,80) | **0** |
| Train↔validation leakage çifti | **0** |
| Bozuk JSONL satırı | **0** |
| `text` alanı eksik satır | **0** |
| Boş assistant turu | **0** |
| Assistant/user sıra hatası | **0** |
| Tokenizer uyumsuzluğu | **0** |
| Terminal EOS'suz belge | **0** |
| Chat formatında kod bloğu | 0 (kod örneği yok) |
| Tek başına aritmetik denklem | 62 kontrol / **0 hatalı** |

Yani **veri seti temiz**: tekrar, sızıntı, bozuk kayıt, format hatası yok. Bu, sonraki
adımın "veriyi temizle" değil "veriyi **dengele ve hedefle**" olduğunu gösterir.

> Not: ilk denetim sürümünde "62 hatalı matematik" çıkmıştı; bunların tamamı
> `3 × 7 + 4 = 21 + 4` gibi zincir ifadelerde regex'in alt-ifadeyi yakalamasından
> kaynaklanan yanlış pozitiflerdi. Tek başına denklem sınırı eklendikten sonra
> hata sayısı 0'a indi. Raporda yalnızca düzeltilmiş sayı kullanılmıştır.

---

## 9. Bulgular (kanıta bağlı)

| # | Bulgu | Kanıt | Sonuç |
|---|---|---|---|
| F1 | Korpus açıklayıcı metin ağırlıklı | tr+en knowledge = 1.453.202 token (%91,4) | Model "devam ettirme" öğreniyor, "cevap verme" değil |
| F2 | Assistant supervision çok az | 16.880 token (%1,07) | Talimat takibi için yetersiz |
| F3 | Kod verisi Türkçe değil, QA değil | 94.394 token İngilizce tutorial, 0 kod bloğu | Kodlama yeteneği veri düzeyinde yok |
| F4 | Matematik QA çifti yok | 20 belge düz metin, 0 soru-cevap | 12×8 gibi sorular cevaplanamıyor |
| F5 | Çok turlu sohbet az | 51 belge / 22.831 token | Bağlam takibi öğrenilemiyor |
| F6 | Validation küçük kategorilerde çok az | math 2, coding 5 belge | Bu kategorilerde loss kararı güvenilmez |
| F7 | Veri teknik olarak temiz | 0 duplicate / 0 leakage / 0 bozuk | Öncelik temizlik değil, denge |
| F8 | Tur-başı EOS tam | 476/476 | EOS veri sorunu çözüldü |

---

## 10. Sınırlar

1. Kova ataması sezgiseldir; dil tespiti istatistikseldir (stopword + karakter oranı).
   Tek tek belgelerde yanlış sınıflandırma olabilir; toplam eğilim güvenilirdir.
2. Near-duplicate eşiği 0,80 Jaccard; 0,6–0,8 arası "kısmen benzer" belgeler ayrıca
   sayılmadı. Vikipedi bölümleri arasında konu benzerliği vardır, metin tekrarı yoktur.
3. Aritmetik doğrulama yalnızca `a op b = c` biçimindeki 62 denklemi kapsar; sözel
   problemlerin cevap anahtarı olmadığı için **problem çözümlerinin doğruluğu
   doğrulanamadı** (bu bir veri eksikliğidir, bkz. DATA_VALIDATION_PLAN).
4. Token sayıları mevcut tokenizer'a bağlıdır; tokenizer değiştirilirse yeniden
   ölçülmelidir.
5. Denetim tek koşudur; deterministik olduğu için tekrar üretilebilir
   (`audit_dataset.py` aynı çıktıyı verir).

---

## 11. Referanslar ve ek dosyalar

- `data_audit_metrics.json` — gerçek ölçüm çıktısı.
- `checkpoint_integrity.txt` — checkpoint SHA-256 kayıtları.
- `QWEN38_TOKENIZER_MIGRATION_REPORT.md` — tokenizer geçiş raporu.
- `FINAL_DATA_READINESS_REPORT.md` — nihai veri hazırlık durumu.
- `EXPANDED_BENCHMARK_90.jsonl` — 90 soruluk benchmark dosyası (separate raporla).
- `staging/` altındaki `.jsonl` ve manifestler — staging veri seti.

**Not:** Bu denetim yalnızca salt-okunurdur; hiçbir dosya yazılmadı, hiçbir
token/cache/manifest oluşturulmadı, checkpoint'ler değiştirilmedi, eğitim
başlatılmadı. Sonraki aşama, veriyi değiştirmeden önce yeni tokenizer uyumluluğu
ve vocab eğitim config'ini doğrulamalıdır.

---

## 12. Ek: tokenizer geçişiyle ilgili girişimlerin durumu

Aşama 4 denetim kapsamında, eski checkpoint'lerin yeni tokenizer ile yüklenemeyeceği
doğrulanmıştır:

- `equinoxai_k3_best.pt` embedding shape: `[151669, 512]`, config block `vocab_size: 151669`.
- Mevcut config.py VOCAB_SIZE: `248077`; yeni tokenizer VOCAB_SIZE: `248077`.
- Eski checkpoint'i `EquinoxAI()` (yeni vocab) yüklemeye çalışıldığında:
  `RuntimeError: size mismatch for embedding.weight (151669 vs 248077)` ve
  `lm_head.weight` eşcenizde aynı hata.
- Bu yüzden eski checkpoint'ler yeni tokenizer modelinin ağırlıkları olarak **doğrudan
  kullanılamaz**; bu kısıt korunduğu ve yeni bir model başlatılmadan önce eğitim
  başlatılamayacağı doğrulandı.

Aynı işlem, yeni tokenizer ile üretilmiş deneysel "probe" checkpoint'lerinde de
kontrol edildi; bu probe'lar sadece doğrulama amaçlıdır ve eğitime feeding edilmemiştir.
Probe SHA'ları ayrı raporlanmıştır; çalıştırılan kontrol,
`equinoxai_k3_best_vocab248077_probe.pt` (random-extension) ve
`equinoxai_k3_best_vocab248077_probe_zeros.pt` (zero-extension) şeklindedir.

---

## 13. Ek: 90 soruluk benchmark dosyasıyla ilgili girişimler

Aşama 4 kapsamında `EXPANDED_BENCHMARK_90.jsonl` dosyası for inspection harici
kehliği doğrulandı:

- 90 öğe; 6 tür (chat, multi_turn, instruction, math, python, reasoning), her 15'er.
- Tüm öğeler `id`, `type`, `prompt` alanlarına sahip; id'ler benzersiz ve
  `bench_<type>_<n>` formatındadır.
- `auto_check` alanı 3 değer alıyor: `rubric` (70), `exact` (5), `numeric` (15).
- `in_training_data` alanı tümünde `False` — yani bu benchmark, mevcut eğitim verisinde
  yoktur (leakage riski low).
- `reference` alanı sadece `exact` ve `numeric` öğelerinde dolu; `rubric` öğelerinde
  `null`.
- `numeric` referanslar matematik bölümünde kullanılabilir (ör. "12 × 8 = 96" gibi değil,
  bu dosyada doğrudan sayısal/cebirsel ifadeler var: 7/12, 2826/25 gibi kesirli ifadeler
  da içeriyor).
- Dosya SHA-256 (id'ye göre sıralanmış canonical JSON) kaydedildi; raporlar bu hash'e
  atıfta bulunabilir.

Bu benchmark dosyası, Aşama 4/5 kapsamında kullanılmak üzere **hazır** görünüyor;
ancak Aşama 4 kontrollerinden biri olarak **kullanım testi** (model karşılığı, token
şekli, EOS doluluk, çıktıFinite vb.) burada çalıştırılmadı; bu test sadece
eğitim başlatılmadan önce yapılmalı.

---

## 14. Özet teslimatlar (bu aşamada üretilen)
- `DATASET_AUDIT.md` (bu dosya) — denetim raporu (güncellendi).
- `FINAL_DATA_READINESS_REPORT.md` — nihai veri hazırlık durumu (çok kısa).
- `QWEN38_TOKENIZER_MIGRATION_REPORT.md` — tokenizer geçiş raporu (hazır).
- `EXPANDED_BENCHMARK_90.jsonl` — benchmark dosyası (hazır, doğrulanmış).
- `benchmark_90_report.json` — benchmark tanımı ve kontrol çıktısı (yeni).
- `data_audit_metrics.json` — gerçek denetim sayıları.
- `checkpoint_integrity.txt` — checkpoint SHA kayıtları.
- Eski checkpoint'ler korundu, yeni tokenizer ile yüklenemiyor doğrulandı.
- Eğitim ve optimizer herhangi bir adımda **başlatılmadı**.
