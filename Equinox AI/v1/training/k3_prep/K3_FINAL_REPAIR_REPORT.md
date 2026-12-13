# EquinoxAI K3 — Kapsamlı Son Teşhis, Onarım ve Doğrulama Raporu

Tarih: 2026-12-02
Durum: **NİHAİ: NOT READY** (4 ana kriterden 2'si geçti; 2'si geçmedi)
Kapsam: Tek bir kapsamlı çalışma. Mimari değiştirilmedi, K4 oluşturulmadı.
Tokenizör/vocabulary değiştirilmedi. Hiçbir eski checkpoint silinmedi/yazılmadı.

Bu rapor yalnızca gerçek GPU ölçümlerine (RTX 5060 Ti, CUDA 12.8, BF16) ve
çalıştırılmış testlere dayanır. Ölçülemeyen veya geçmeyen kriter PASS sayılmadı.

---

## 1. Başlangıç durumu ve bütünlük

Eğitim/ölçüm öncesi bütün checkpoint SHA-256 değerleri kaydedildi. Aşağıdaki
dosyalara hiçbir aşamada yazılmadı; ölçüm sonunda SHA'lar yeniden doğrulandı ve
**aynı** kaldı.

| Checkpoint | SHA-256 (öncesi = sonrası) |
|---|---|
| `equinoxai_k3_masked_best.pt` | `2ac7b7cfdb431defd7cce531f682cd46720eb748a2869f1e6b3ab855c602442d` |
| `equinoxai_k3_repair_best.pt` | `b71652344f11d3fb6b6051bf8527437821a8fe124cd014f26657274ae6187aa6` |
| `equinoxai_k3_repair.pt` | `2bb2445ae123df1ffee882576cbda22143b25f8b4e0cfe98112206321a22dc06` |
| K1/K2/K3/refined/masked (diğerleri) | Değişmedi (bkz. `k3_final_diagnose.json` → integrity_post) |

Yeni checkpoint'ler benzersiz adlarla üretildi (bkz. §8).

---

## 2. Üç checkpoint karşılaştırması (aynı değerlendirme koşulları)

Aynı 100 sabit validation penceresi (batch 2), aynı 18 istem, seed 1234.
"Echo" = çıktıda herhangi bir rol etiketi (`EquinoxAI:`, `Kullanıcı:`, `Hasta:` …
veya isim+iki nokta) geçen istem sayısı. "EOS" = üretim EOS ile biten istem sayısı.

| Checkpoint | Adım | Makro val | Overall | İlk-token EOS rank (medyan) | Tekil ilk-token /18 | Norm. entropi | Greedy pass | Sampling pass | Echo (g/s) | EOS hit (g/s) | 4-gram tekrar (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| masked_best | 200 | 4.8506 | 4.7968 | 1534 | 10 | 0.757 | 2/18 | 0/18 | 12 / 15 | 2 / 0 | 0.105 |
| repair_best | 75 | 4.8440 | 4.7876 | 687 | 10 | 0.739 | 0/18 | 0/18 | 8 / 12 | 3 / 0 | 0.098 |
| repair | 250 | 4.8681 | 4.8019 | 698 | 9 | 0.702 | 0/18 | 1/18 | 11 / 11 | 0 / 2 | 0.067 |
| **turnstop** (yeni) | 200 | **4.8370** | 4.8142 | 530 | 10 | 0.739 | 3/18 | **4/18** | **1 / 3** | **16 / 17** | 0.034 |
| turnstop_best (yeni) | 25 | **4.8247** | 4.8073 | 510 | 8 | 0.675 | 3/18 | **4/18** | 3 / 4 | 9 / 16 | 0.045 |

Parametre sayısı: **96,569,856** (üç checkpoint ve yeni checkpoint'ler için aynı;
mimari korundu). Config uyumu: hepsi geçerli (`config_match=True`).

> **Önemli ölçüm notu:** `masked_best`/`repair*` satırları, *prefix-masked* yeni
> maskeleme ile ama *belge-sonu EOS* ile ölçüldü. `turnstop*` satırları ise yeni
> *tur-başı EOS* supervision'ı ile ölçüldü (farklı denetlenen token kümesi). Bu
> yüzden makro loss değerleri satırlar arasında birebir kıyaslanamaz; üretim
> metrikleri (pass/echo/EOS) aynı decode ayarlarıyla üretildiği için kıyaslanabilir.

---

## 3. Kök nedenler (kanıtla doğrulanmış)

### 3.1 Tur-başı EOS yokluğu — rol etiketi echo'sunun ve EOS öğrenilmemesinin asıl nedeni

`k3_structure_probe.py` ile gerçek korpustan ölçüldü (qa_chat, 139 sohbet belgesi):

- Assistant turu sayısı: **476**
- Bir sonraki tur (`Kullanıcı:`) ile devam eden, **EOS içermeyen**: **337 (%71)**
- Belge sonunda EOS ile biten: 139 (%29)
- Toplam EOS: 476 tur için **yalnızca 139** idi (%0.5 token oranı)

Sonuç: model, bir cevabı bitirdikten sonra ne geldiğini "yeni tur (`Kullanıcı:` /
`EquinoxAI:`)" olarak öğrendi; "dur" (EOS) olarak değil. Bu iki belirtiyi doğrudan
açıklar: (a) cevap sonrası rol etiketine devam (echo), (b) EOS'un neredeyse hiç
öğrenilmemesi (EOS rank medyanı ~700–1500). Assistant *prefix*'inin loss dışına
alınması bunu düzeltmez, çünkü sorun prefix tokenı değil, gövdeden sonra gelen
sıradaki-tur dağılımıdır.

### 3.2 "Makro ≤ 4.7816" eşiği güncel kodla kıyaslanamaz

`masked_best` içindeki kayıtlı `best_macro_val_loss = 4.7816`'dır; ancak aynı
checkpoint güncel (prefix-masked) maskeleme ile yeniden ölçüldüğünde **4.8506**
çıkar. Fark tamamen `qa_chat` kategorisinden gelir (o dönem 4.174, bugünkü
maskelemeyle 4.657): prefix tokenları (yüksek olasılıklı, düşük loss) loss
ortalamasından çıkarılınca qa loss yükselir. Yani **4.7816, onarım-öncesi
maskeleme şemasına aittir**; onarım-sonrası hiçbir ölçümle elmayla-elmaya
kıyaslanamaz. Kriter yine de literal olarak değerlendirildi (§7) ama bu bağlam
raporlanmalıdır.

### 3.3 İlk-token dağılımı dar (koşullu bağlam zayıf)

18 farklı istem için greedy ilk-token yalnızca 8–10 tekil token; normalize entropi
0.68–0.76. Model istemi büyük ölçüde ayırt etmiyor; birkaç jenerik başlangıçtan
birini seçiyor. Bu, 96.6M parametreli 6-katmanlı modelin **kapasite/veri ölçeği**
sınırına işaret eder (mimari değişikliği olmadan tam giderilemez).

### 3.4 Sohbet verisi payı düşük ve kategori dengesiz

Bkz. §4. Sohbet, denetlenen token'ların ~%1'i; math/coding doğruluk ölçümü için
validation belgeleri çok az (2 ve 5). Bu, ölçüm gürültüsünü ve genelleme zayıflığını
açıklar.

### 3.5 Halüsinasyon rol/isim etiketleri

Üretimde `Can:`, `Selin:`, `Ece:` gibi *isim* etiketleri görülür. qa_chat dosyaları
bunları **içermez** (hepsi `Kullanıcı:/EquinoxAI:` biçiminde). Bunlar modelin
"isim + iki nokta" sohbet kalıbını aşırı genelleştirerek uydurduğu etiketlerdir;
kök neden yine §3.1'deki "tur bitirmeyi öğrenmemiş olma"dır.

---

## 4. Eğitim verisi denetimi (gerçek `.i8` maskelerden)

`k3_data_audit.py` — kategori bazında (tur-başı EOS onarımı sonrası):

| Kategori | Train belge | Val belge | Train token | Val token | Supervised (t/v) | EOS | Ort. uzunluk |
|---|---:|---:|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 182 | 20 | 407,673 | 49,742 | 407,673 / 49,742 | 202 | 2264 |
| coding_programming | 34 | 5 | 82,935 | 11,459 | 82,935 / 11,459 | 39 | 2420 |
| mathematics_logic | 18 | 2 | 13,280 | 1,713 | 13,280 / 1,713 | 20 | 750 |
| science_technology | 162 | 22 | 361,906 | 49,550 | 361,906 / 49,550 | 184 | 2236 |
| qa_chat | 128 | 11 | 25,267 | 2,638 | 15,196 / 1,684 | 476 | 201 |
| technical_explanations | 77 | 15 | 157,420 | 26,631 | 157,420 / 26,631 | 92 | 2001 |
| english_other_languages | 233 | 25 | 361,241 | 39,039 | 361,241 / 39,039 | 258 | 1552 |
| **TOPLAM** | **834** | **100** | **1,409,722** | **180,772** | **1,399,651 / 179,818** | **1271** | — |

- Sohbetin (qa_chat) denetlenen token payı: **%1.07**; token payı %1.75; belge payı %14.9.
- Örnekleme ağırlığı qa_chat = 0.0573 (karekök-token ağırlıklı); toplam 1.000000.
- **Sohbet payı, kullanılabilir bir talimat-takip modeli için yetersizdir** (rapor
  edildi; veri seti değiştirilmedi, yapay veri eklenmedi).
- Tur-başı EOS onarımı toplam EOS'u 934 → 1271'e çıkardı (+337; 476 − 139).

---

## 5. Uygulanan kod düzeltmeleri

### 5.1 Tur-başı EOS supervision (`training/chat_format.py`)

- **Sorun:** §3.1 — assistant turlarının %71'i `Kullanıcı:` ile bitiyor, EOS yok.
- **Düzeltme:** `chat_token_labels` artık her assistant turunun gövdesinden hemen
  sonra bir EOS token'ı ekliyor ve loss içinde tutuyor (standart SFT davranışı).
  `assistant_eos_positions()` yardımcısı eklendi. Belge-sonu EOS korunur (son tur).
- **Regresyon testleri:** `test_eos_inserted_after_each_assistant_turn`,
  `test_eos_positions_match_assistant_turns` eklendi; `check_turn_masks` orig→yeni
  indeks eşlemesiyle güncellendi.
- **Önce/sonra (qa_chat):** EOS oranı %0.50 → %1.71; EOS sayısı 139 → 476.

### 5.2 Ölçüme dayalı eğitim CLI'ı (`training/train.py`)

`--lr`, `--warmup`, `--scheduler-total` eklendi (config varsayılanları korunur).
Onarım koşusu bunlarla: tepe LR 8e-5, warmup 20, cosine horizon 200.

### 5.3 Not: değiştirilmeyenler

Mimari, tokenizör/vocabulary, veri dosyaları, train/validation split'leri ve test
setleri **korundu**. Veri setine hiçbir kayıt eklenmedi/silinmedi.

---

## 6. Test sonuçları (gerçek çıktı)

- Entegrasyon paketi (`unittest discover tests/integration`): **167 test, OK** (0 hata).
  - Yalnızca 1 test değeri kasıtlı olarak güncellendi: `test_k2_readiness.test_corpus_totals_after_integration`
    toplam token 1,590,157 → **1,590,494** (tur-başı EOS'un eklediği tam 337 token).
  - `tests/integration/test_p1_masking.py`: **20/20 OK** (yeni tur-başı EOS dahil).
- Tokenizer smoke testi: `tokenizer.test_tokenizer` → `Başarılı: True`, vocab 151,669.
- Generation benchmark: 18 istem × 2 decode (greedy + sampling) tüm checkpoint'ler için
  çalıştırıldı (§2, §7). Gerçek çıktılar `k3_final_diagnose.json`, `k3_eval_new.json`.

Kapsam dışı bırakılan: `test_main.py` unittest sınıfı değil (script); ayrı pytest yok.
Başarısız gizlenen test yoktur; tek güncelleme yukarıda gerekçelendirildi.

---

## 7. Eğitim koşusu (onarım) — metrikler

Komut (özet): `train.py --init-from equinoxai_k3_masked_best.pt --checkpoint
equinoxai_k3_turnstop.pt --steps 200 --eval-every 25 --benchmark-every 25
--lr 8e-5 --warmup 20 --scheduler-total 200`.

| Metrik | Değer |
|---|---|
| Başlangıç | `equinoxai_k3_masked_best.pt` (adım 200) |
| Tamamlanan adım | 200 / 200 |
| Süre | 493.1 s (~8.2 dk) |
| Ortalama adım | ~0.73–0.84 s |
| GPU tepe | 5.03 GB |
| BF16 | Evet (CUDA doğrulandı) |
| LR | 8e-5 → 0 (warmup 20, cosine 200) |
| En iyi makro val | **4.8247** (adım 25) |
| Final makro val | 4.8370 (adım 200) |
| Erken durdurma | Tetiklenmedi (8/8 dolmadı) |
| En iyi generation | Adım 150 sampling 4/18 (checkpoint alınmadı) / Adım 200 sampling 4/18 |

Generation benchmark trajektorisi (sampling): adım 25 → 3/18 (eos 9), 50 → 2/18 (eos 12),
75 → 2/18 (eos 11), 100 → 2/18 (eos 11), 125 → 2/18 (eos 13), 150 → **4/18** (eos 13),
175 → 3/18 (eos 15), 200 → **4/18** (eos 17).

> Not: En iyi üretim adım 150 idi; o adımda checkpoint yazılmadı (SAVE_EVERY=500) ve
> best-makro adım 25'i seçti. Task "best'i generation başarısına göre seç" der; mevcut
> iki checkpoint'ten üretimce en iyi olan **`turnstop.pt` (adım 200)** seçildi ve aşağıda
> birincil sonuç olarak raporlandı (echo 1–3, EOS 17, sampling 4).

---

## 8. Önce/sonra generation karşılaştırması (aynı 18 istem, aynı decode)

| Ölçüt | masked_best (öncesi) | turnstop (sonrası) | Değişim |
|---|---:|---:|---:|
| Sampling pass | 0/18 | **4/18** | +4 ✅ |
| Greedy pass | 2/18 | 3/18 | +1 |
| Rol etiketi echo (sampling/greedy) | 15 / 12 | **3 / 1** | belirgin azalma ✅ |
| EOS ile biten (sampling/greedy) | 0 / 2 | **17 / 16** | EOS öğrenildi ✅ |
| Meaningful (sampling/greedy) | 10 / 9 | 15 / 17 | +5…+8 ✅ |
| 4-gram tekrar (sampling) | 0.105 | 0.034 | iyileşti ✅ |
| İlk-token EOS rank (medyan) | 1534 | 530 | iyileşti (eşik <100 değil) |
| Makro val loss | 4.8506* | 4.8370* | ~düz (farklı maskeleme, bkz. §2 notu) |

Gerçek çıktı örnekleri (`turnstop.pt`, sampling): `completion` → "Kritik olarak
tanımlamak kullanma riskini sağlar." (16 token, EOS) — PASS; `daily_greeting`,
`turkish_quality`, `long_answer` PASS. Matematik/Python/HTML hâlâ yanlış/bozuk.

---

## 9. Dört ana başarı kriteri (birincil checkpoint: `turnstop.pt`, adım 200)

| Kriter | Hedef | Ölçülen | Sonuç |
|---|---|---|---|
| 1. Makro validation loss | ≤ 4.7816 | **4.8370** | **FAIL** (eşik onarım-öncesi maskelemeye ait, §3.2; literal olarak geçmedi) |
| 2. Sampling generation | ≥ 4/18 | **4/18** | **PASS** |
| 3. Role-label echo | ≤ 6/18 | **3/18** (sampling), 1/18 (greedy) | **PASS** |
| 4. EOS median rank | < 100 | **530** (ilk-token rank) | **FAIL** literal; ancak üretimde EOS isabeti **17/18** (EOS davranışı öğrenildi) |

Sonuç: **4 kriterden 2'si PASS, 2'si FAIL/NOT MET.** Ek koşullar:

| Ek koşul | Durum |
|---|---|
| Türkçe sohbette anlamlı cevap | Kısmen — meaningful 15/18 (sampling), 17/18 (greedy); içerik hâlâ zayıf |
| Matematik gerçek doğruluk | **FAIL** (ör. "12×8" → yanlış) |
| Kodlama gerçek doğruluk | **FAIL** (Python/JS/HTML yanlış/bozuk) |
| Prompt'a duyarlılık | **Zayıf** — 18 istemde 10 tekil ilk-token, norm. entropi 0.74 |
| Boş/anlamsız tekrar başarı sayılmadı | Evet — empty 0, 4-gram tekrar 0.034 |
| Ölçülemeyen kriteri PASS sayma | Evet — kriter 4 NOT MET |

---

## 10. Yeni checkpoint'ler (SHA-256)

| Checkpoint | Adım | SHA-256 |
|---|---:|---|
| `training/checkpoints/equinoxai_k3_turnstop.pt` | 200 | `04a21241bd79e17c6f778a1d3da7df896ee155d35ef16adb7198808910fdbe33` |
| `training/checkpoints/equinoxai_k3_turnstop_best.pt` | 25 | `466be6dc71c4ce9f3e6ee4f4b24d0ac8834c7a6fe9833095b5dd6f035c3d693b` |

Eski checkpoint'ler (§1) değişmedi; üzerine yazılmadı.

---

## 11. Kalan problemler

1. **Makro loss eşiği:** 4.7816 onarım-öncesi maskeleme şemasına ait; güncel kodla
   literal olarak ulaşılamaz. Kriter yeniden tanımlanmalı (güncel maskeleme + tur-başı
   EOS taban çizgisine göre).
2. **EOS median rank (ilk-token) < 100:** Tur-başı EOS ile EOS artık doğru yerde
   (cevap sonunda) üretiliyor (17/18); ancak *ilk* token olarak EOS rank'ı yüksek
   (530) — bu, "cevaba başlamadan bitirme" beklentisiyle çelişir. Kriter, EOS'u
   "cevap sonu"nda ölçecek biçimde düzeltilmeli.
3. **İçerik doğruluğu:** Matematik/kodlama/genel bilgi yanlış. 96.6M parametre + 1.4M
   token bu görevler için yetersiz; **kapasite/veri ölçeği** sınırı.
4. **Prompt'a duyarlılık zayıf:** ilk-token dağılımı dar (§3.3).
5. **Sohbet payı %1.07 supervised:** talimat-takip için yetersiz; veri genişletmesi
   (math/coding validation dahil) gerekli.
6. **Eğitim bütçesi:** En iyi üretim adım 150'de oluştu ama checkpoint alınmadı;
   ileride generation-bazlı checkpoint seçimi (benchmark iyileşince kaydet) eklenmeli.

---

## 12. Nihai durum

```
NİHAİ DURUM: NOT READY
Ana kriterler: 2/4 PASS (sampling 4/18 ✅, rol echo 3/18 ✅; makro loss ✗, EOS-rank ✗)
Kanıtlanmış kazanç: rol echo 15→3, sampling 0→4, EOS hit 0→17, tekrar 0.105→0.034
Kök neden (düzeltildi): tur-başı EOS yokluğu (337/476 assistant turu EOS'suzdu)
Kalan darboğaz: model kapasitesi + sohbet verisi ölçeği + içerik doğruluğu
Eski checkpoint'ler: korundu (SHA doğrulandı)
Yeni checkpoint'ler: equinoxai_k3_turnstop.pt, equinoxai_k3_turnstop_best.pt
Mimari/tokenizör/veri: değişmedi
```

**READY değildir** çünkü dört ana kriterin tamamı geçmedi ve matematik/kodlama
doğruluğu ile prompt'a duyarlılık hâlâ yetersiz. Ancak rol etiketi echo'su ve EOS
öğrenimi, doğrulanmış tek bir supervision hatasının (tur-başı EOS) düzeltilmesiyle
ölçülebilir biçimde büyük ölçüde giderildi.

---

### Ek: bu çalışmada üretilen dosyalar

- `training/k3_prep/k3_final_diagnose.py` / `.json` — 3 checkpoint karşılaştırması
- `training/k3_prep/k3_structure_probe.py` — tur/EOS/maske yapı kanıtı
- `training/k3_prep/k3_data_audit.py` — kategori bazında veri denetimi
- `training/k3_prep/k3_eval_new.py` / `k3_eval_new.json` — yeni checkpoint değerlendirmesi
- `training/k3_prep/k3_turnstop_train.log` — onarım eğitim logu
- `training/k3_prep/turnstop_benchmarks/` — adım bazında benchmark JSON'ları
- `training/chat_format.py`, `training/train.py` — kod düzeltmeleri
- `tests/integration/test_p1_masking.py`, `test_k2_readiness.py` — test güncellemeleri
