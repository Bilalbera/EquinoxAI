# EquinoxAI 1.0 — Çekirdek Zeka İyileştirme Raporu

Tarih: 2026-12-05
Kapsam: mevcut 1.0 modelinin kendi mimarisi ve ağırlık hattı içinde iyileştirilmesi.
Yeni sürüm/klasör oluşturulmadı; eski checkpoint'ler değiştirilmedi.

---

## 0. Kısa sonuç (dürüst özet)

Ölçülebilir iyileşme sağlandı:

| Metrik | Stage B (başlangıç) | Yeni model (1000 adım) | Değişim |
|---|---|---|---|
| Overall validation loss | 5.9403 | **5.5526** | −0.3877 |
| Macro validation loss | 5.8494 | **5.4548** | −0.3946 |
| Perplexity | 380.06 | **257.92** | −122.1 |
| Token accuracy | 17.26% | **19.01%** | +1.75 puan |
| 18'lik benchmark (sampling) | 4/18 | **6/18** | +2 |
| EOS isabeti (18) | 15 | **16–17** | +1…+2 |
| Sayısal gürültü (digits) | 0.112 | **0.062** | azaldı |
| 6 gerçek sohbet testi | 0/6 | **1/6** | +1 |

**Ancak semantik sohbet yeteneği hâlâ yetersizdir.** Yeni modelde kazanılan
benchmark testleri biçim/uzunluk/EOS ölçütleridir (selamlama, Türkçe oran,
talimat uzunluğu, uzun cevap, tekrar, EOS). Başkent, matematik, mantık, Python,
JavaScript, HTML/CSS, bilim, özetleme, çeviri, kısa cevap ve dürüstlük testleri
**hâlâ başarısızdır**. Bu gizlenmemiştir; ayrıntılar §5–§6'dadır.

---

## 1. Kritik bulgu: başlangıç checkpoint'i görevde yazandan farklı

Görevde verilen kimlik ile diskteki dosya uyuşmuyor:

| | Görevde belirtilen | Diskte gerçek |
|---|---|---|
| Dosya | `equinoxai_k3_chat_b_best.pt` | aynı dosya |
| SHA-256 | `8241cbcc5f1365f81adfc94794988960ae33bd760e99d245a826bf33eeec876c` | **`6db31d0a60e055a9da8ed592fb3e674e17c771351f7fc3a6d4d9d7ebee5734a7`** |
| Boyut | — | 1.751.289.523 bayt |
| Adım | (raporlarda 200) | **50 / 200** |

`training/k3_prep/k3_training/stage_b_eval.json` dosyası `8241cbcc…` ve
1.751.289.395 bayt diyor; bu boyuta sahip tek dosya `equinoxai_k3_chat_a_best.pt`
(SHA `a6155719…`). Depodaki hiçbir checkpoint `8241cbcc…` SHA'sını vermiyor.
Sonuç: **1000 adımlık Stage B'nin "step 200" sürümü diskte yok**; mevcut B
dosyası 50 adımlık, kesintiden kalan sürümüdür.

Bu durum eğitimi engellemedi (strict `state_dict` yüklemesi, config ve tokenizer
uyumu doğrulandı) ama başlangıç modelinin neden bu kadar zayıf olduğunu açıklar.
Dosya değiştirilmedi.

---

## 2. Teşhis: gerçek tensor/kod kanıtları

### 2.1 Loss maskeleme — DOĞRU
`chat_format.chat_token_labels` örneği:

```
Metin : Kullanıcı: Merhaba.\nEquinoxAI: Merhaba! Nasılsın?
keep  : 11 / 24 token
loss'a giren   : "\n Merhaba! Nasılsın?"      (yalnız assistant gövdesi + EOS)
loss dışı      : "Kullanıcı: Merhaba.EquinoxAI:" (kullanıcı turu + assistant prefix)
```

Dataset örneklemesi: `sample_batch_masked` → mask şekli hedefle aynı (aligned=True),
pencere içinde 604/1000 konum denetimli. Kullanıcı tokenları hiçbir yerde hedef değil.

### 2.2 Eğitim ↔ inference biçimi — AYNI
`build_prompt([], "Merhaba.")` çıktısı, eğitim metninin **birebir öneki**:
`inference_is_prefix_of_training = True`. Sondaki boşluk yok (boşluk→rakam
sorununu önleyen mevcut tasarım korunmuştur).

### 2.3 Tokenizer — DOĞRU
- SHA `2495c99f…`, vocab 248.077, PAD 248044, BOS 248045, EOS 248046.
- Türkçe roundtrip: `decode(encode(s)) == s` → **True**, `U+FFFD` yok.
- (Konsolda görülen bozukluk yalnızca cp1254 terminal kodlamasıdır, tokenizer hatası değildir.)

### 2.4 Veri dengesi — ASIL SORUN
Mevcut korpus (train): 1.340.070 token, 978 belge.

| Kategori | Train token | Pay |
|---|---:|---:|
| turkish_general_knowledge | 374.240 | 27,9% |
| science_technology | 321.021 | 24,0% |
| english_other_languages | 362.656 | 27,1% |
| technical_explanations | 140.547 | 10,5% |
| coding_programming | 85.565 | 6,4% |
| **qa_chat** | **43.251** | **3,2%** |
| mathematics_logic | 12.790 | 1,0% |

Sohbet verisi toplamın yalnızca %3,2'siydi; eski örnekleme ağırlığı da 0,075 idi.
Modelin sayı/sembol üretmesinin başlıca nedeni buydu (wiki/teknik metin baskın).

Assistant token oranı: sohbet belgelerinde 0,68; tüm korpusta 0,99 (düz metin
belgelerinin tamamı denetimli olduğu için). Sayı yoğunluğu denetimi: assistant
cevaplarının yalnızca **%5,0**'i %30'dan fazla sayısal kelime içeriyor →
sayı taşması veriden değil, eğitim dengesinden kaynaklanıyor.

### 2.5 Soruya koşullama — ZAYIF (ölçüldü)
Prompt sonrası ilk-token logitleri:

| Checkpoint | cos(Selam, Başkent) | cos(Selam, Matematik) | İlk sıradaki token |
|---|---:|---:|---|
| Stage A | 0,9999 | 0,9988 | " Ev" |
| Stage B | 0,9999 | 0,9987 | " Ev" |
| Yeni model | 0,9999 | 0,9988 | " Ev" |

Üç tamamen farklı soru için dağılım neredeyse aynı. Model, cevabı soruya göre
koşullamak yerine **bağlamdan bağımsız bir cevap önseli** öğrenmiş. 1000 adım
bunu değiştirmedi. Bu, mimarinin etkin kapasitesiyle (aşağıda) tutarlıdır.
Sabit seed 1234 ile örnekleme yapıldığında bu yüzden her soruda aynı metin çıkar;
chat.py'de seed sabit olmadığı için çıktılar çeşitlenir ama yine de soruyla
ilişkisizdir.

### 2.6 Etkin kapasite
Toplam 145.930.752 parametrenin **127,0M'u** 248.077 × 512 gömme matrisidir
(tied embeddings). Transformer gövdesine kalan: **~19M**. 1,35M tokenlik korpus
ve 48K tokenlik sohbet verisiyle bilgi hatırlama/kod sentezi beklenemez.
Ayrıca 248K sözlük, çıktı dağılımını çok yayvan yapar.

Not: Daha iyi kayıplı eski K3 checkpoint'leri (`k3_refined_best`, `k3_best` vb.)
**vocab 151.669** kullanıyor ve mevcut 248.077 tokenizer'la uyumsuz; bu yüzden
temel alınamazlar (strict load `size mismatch` verir). Doğrulandı.

---

## 3. Yapılan düzeltmeler

1. **Veri**: `training/data_core/` altında 107 yeni, proje içi özgün belge
   (62 sohbet + 71 matematik + 56 kodlama + 15 teknoloji; 90/10 train/validation).
   Lisans: "Proje içi özgün içerik"; provenance alanı her satırda kayıtlı.
   Benchmark ve 6 gerçek test sorusu **veriye eklenmedi**; `BANNED` listesiyle
   derleme zamanında reddedilir. Kopya belge yok (assert).
2. **Manifest**: `training/dataset_core.json` = mevcut `dataset_k3.json` + yeni
   dosyalar. Yeni cache kimliği `c793ade1bde3e28a` (eski K3 cache'i korunur).
3. **Örnekleme ağırlıkları** (`config.py`, yalnızca eğitim): sohbet 0,20;
   kodlama 0,16; matematik 0,08; Türkçe 0,18; bilim 0,16; teknik 0,10; İngilizce 0,12.
4. **Eğitim betiği hatası**: `train.py` benchmark logunda `sampling` yerine
   `raw` yazdırılıyordu; düzeltildi (JSON zaten doğruydu).
5. **inference/__init__.py**: ham prompt yerine `chat_format.encode_prompt`
   kullanacak şekilde eğitimle hizalandı; checkpoint yolu proje köküne göre
   çözülüyor; cihaz seçimi eklendi; imzalar korundu.
6. **chat.py**: varsayılan checkpoint yeni modele alındı
   (`equinoxai_core_chat_best.pt`); eski dosyalar `--checkpoint` ile kullanılabilir.

Model mimarisi, tokenizer ve mevcut checkpoint'ler değiştirilmedi.

---

## 4. Eğitim

İki aşama, ikisi de Stage B ağırlıklarından türetildi; yeni optimizer/scheduler.

| | Aşama 1 | Aşama 2 (sohbet ağırlıklı) |
|---|---|---|
| Başlangıç | `equinoxai_k3_chat_b_best.pt` (ağırlıklar) | `equinoxai_core_chat_best.pt` |
| Adım | 1000 | 400 |
| LR / warmup / cosine | 5e-5 / 100 / 1000 | 3e-5 / 40 / 400 |
| Batch × accum | 2 × 8 | 2 × 8 |
| Precision | BF16 (autocast) | BF16 |
| Grad clip | 1.0 | 1.0 |
| Değerlendirme | her 200 adım (100 pencere/kategori) | her 200 |
| Benchmark | her 200 | her 200 |
| Checkpoint | her 200 (`equinoxai_core_chat.pt` + `_best`) | her 200 (`equinoxai_core_chat2…`) |
| Donanım | RTX 5060 Ti 16 GB, CUDA 13.4 | aynı |
| Tepe VRAM | 8,00 GB | 8,00 GB |
| Süre | 1542 sn (~25,7 dk) | ~590 sn |
| Çıkış | 0 | 0 |

Yeniden başlatma: `train.py --resume` aynı dosya üzerinde optimizer/scheduler/
scaler/RNG durumunu geri yükler; aşama başına `SAVE_EVERY=200` ile düzenli kayıt
yapıldı. Eğitim kesilseydi `--resume` ile devam edilebilirdi.

Checkpoint kimlikleri (orijinaller korunmuştur):

| Checkpoint | Adım | Macro | SHA-256 (ilk 16) |
|---|---:|---:|---|
| `equinoxai_k3_chat_a_best.pt` (değişmedi) | 200 | 5,8648 | `a6155719499ef2a4` |
| `equinoxai_k3_chat_b_best.pt` (değişmedi) | 50 | 5,8448 | `6db31d0a60e055a9` |
| `equinoxai_core_chat.pt` | 1000 | 5,4548 | `189c47e883363840` |
| `equinoxai_core_chat_best.pt` | 1000 | 5,4548 | `db452aa643f26c59` |
| `equinoxai_core_chat2.pt` | 400 | 5,4480 | `9bb2d86b6bb44226` |
| `equinoxai_core_chat2_best.pt` | 400 | 5,4480 | `e2fc772ee219239c` |

---

## 5. Sonuçlar (aynı protokol, aynı validation manifesti)

### 5.1 Validation

| Metrik | Stage A | Stage B | Yeni (1000) | Yeni2 (400) |
|---|---:|---:|---:|---:|
| Overall loss | 5,9606 | 5,9403 | **5,5526** | 5,5520 |
| Macro loss | 5,8693 | 5,8494 | 5,4548 | **5,4480** |
| Perplexity | 387,85 | 380,06 | 257,92 | **257,75** |
| Token accuracy | 17,14% | 17,26% | **19,01%** | 18,99% |

Kategori bazlı (yeni 1000 adım): Türkçe 5,2371 (ppl 188,1 / acc %19,46);
kodlama 5,9886 (398,8 / %20,05); matematik 3,9075 (49,8 / %29,84);
bilim 5,4595 (235,0 / %18,22); **qa_chat 5,0488 (155,8 / %23,20)**;
teknik 5,7418 (311,6 / %17,44); İngilizce 6,8002 (898,0 / %13,28).

### 5.2 18 soruluk generation benchmark

| Varyant | Stage A | Stage B | Yeni (1000) | Yeni2 (400) |
|---|---:|---:|---:|---:|
| chat varsayılanı (T0.8, k40) | 3/18 | 1/18 | **6/18** | 4/18 |
| bench varsayılanı (T0.7, k40) | 2/18 | 4/18 | **6/18** | 5/18 |
| rep-penalty + top-p + ngram | 4/18 | 4/18 | 4/18 | 4/18 |
| düşük sıcaklık | 2/18 | 2/18 | 3/18 | 5/18 |

Yeni modelin geçtiği testler: `daily_greeting`, `turkish_quality`,
`instruction`, `long_answer`, `repetition`, `completion`.
EOS 16–17/18, ortalama tekrar 0,006–0,052, digits 0,062.

### 5.3 6 gerçek sohbet testi (sabit protokol)

| Test | Stage B | Yeni (1000) |
|---|---|---|
| Selam, nasılsın? | FAIL | **PASS** (zayıf: "Kısa bir alışkanlık önemli. Özel olur.") |
| Bana kendini tanıtır mısın? | FAIL | FAIL |
| 25 × 48 kaçtır? İşlemini açıkla. | FAIL | FAIL |
| Türkiye'nin başkenti neresidir? | FAIL | FAIL |
| Python'da iki sayıyı toplayan fonksiyon yaz. | FAIL | FAIL |
| Önceki cevaptaki programlama dili | FAIL | FAIL |

chat.py ile (seed'siz) örnek çıktı: `"Evet, şifretilen ve dinlenme, özellikle
yavaş yedek, yani üçü en azaltır..."` — dilbilgisel olarak zayıf, soruyla
ilişkisi sınırlı. EOS ile düzgün bitiyor.

---

## 6. Başarısız testler (gizlenmedi)

Semantik olarak başarısız: context, knowledge (Ankara), math (12×8),
logic, python, javascript, html_css, science (H2O), summary, translation,
short_answer, honesty (18'lik set); ayrıca 6 gerçek testten 5'i.

Nedenleri:
1. Temel checkpoint 50 adımlık ve soruya koşullaması zayıf (cos ≈ 0,9999).
2. Etkin transformer kapasitesi ~19M; bilgi/kod sentezi için yetersiz.
3. Sohbet SFT verisi 48K token (korpusun %3,6'sı); 1000+400 adım bu açığı kapatmıyor.
4. Benchmark'ın semantik testleri eğitimde **bilinçli olarak yok** (sızıntı yasağı),
   bu yüzden ezberle değil genellemeyle geçilmeleri gerekir; model bunu başaramadı.

---

## 7. Yeniden üretim

```
cd "Equinox AI/v1"

# Teşhis
python training/core_fix/diagnose.py

# Veri + manifest
python training/core_fix/build_data.py
python training/core_fix/audit_core.py

# Aşama 1 (1000 adım)
python training/core_fix/train_core.py \
  --data training/dataset_core.json --cache-dir training/.token_cache_core \
  --checkpoint training/checkpoints/equinoxai_core_chat.pt \
  --init-from training/checkpoints/equinoxai_k3_chat_b_best.pt \
  --steps 1000 --lr 5e-5 --warmup 100 --scheduler-total 1000 \
  --eval-every 200 --eval-batches 100 --batch-size 2 --grad-accum 8 \
  --patience 6 --benchmark-every 200 --benchmark-dir training/core_fix/benchmarks

# Aşama 2 (sohbet ağırlıklı, 400 adım)
python training/core_fix/train_core_chat.py \
  --data training/dataset_core.json --cache-dir training/.token_cache_core \
  --checkpoint training/checkpoints/equinoxai_core_chat2.pt \
  --init-from training/checkpoints/equinoxai_core_chat_best.pt \
  --steps 400 --lr 3e-5 --warmup 40 --scheduler-total 400 \
  --eval-every 200 --eval-batches 100 --batch-size 2 --grad-accum 8 \
  --patience 6 --benchmark-every 200 --benchmark-dir training/core_fix/benchmarks2

# Değerlendirme
python training/core_fix/eval_core.py \
  --checkpoint training/checkpoints/equinoxai_core_chat_best.pt \
  --label core1000 --out training/core_fix/reports/eval_core1000.json --variants
```

Ham kayıtlar: `training/core_fix/reports/` (diagnose_before, audit_core,
eval_stageA/B, eval_core1000, eval_core2, train_core.log, train_core2.log) ve
`training/core_fix/benchmarks*/`.

---

## 8. Değişen / eklenen dosyalar

Değişen:
- `config.py` — `TRAIN_CATEGORY_WEIGHTS` (yalnızca eğitim örneklemesi).
- `chat.py` — `DEFAULT_CHECKPOINT` yeni modele.
- `training/train.py` — benchmark log etiketi düzeltmesi (`sampling`).
- `inference/__init__.py` — chat formatı hizalaması + checkpoint yolu/cihaz.

Eklenen:
- `training/core_fix/{diagnose,audit_core,build_data,train_core,train_core_chat,eval_core}.py`
- `training/data_core/…` (yeni veri)
- `training/dataset_core.json`
- `training/core_fix/reports/…`, `training/core_fix/benchmarks*/…`
- `training/checkpoints/equinoxai_core_chat*.pt`

Dokunulmayan: model mimarisi (`model/model.py`), tokenizer dosyaları, tüm eski
checkpoint'ler, `training/dataset_k3.json`.

Not: `training/stage_reports/train_history.jsonl` dosyasına eğitim özeti
**eklendi** (mevcut satırlar silinmedi).

---

## 9. Sonraki adımlar (bu görevde uygulanmadı)

1. Gömme katmanını küçültmek (ör. 32K–64K vocab) veya gömme boyutunu düşürmek;
   böylece transformer kapasitesi 19M'dan ciddi biçimde artar.
2. Daha büyük ve dengeli sohbet SFT seti (≥500K token), çok turlu ve
   talimat çeşitliliği yüksek.
3. 1000 adımın üzerinde, düşük LR ile uzun SFT + erken durdurma.
4. Gerçek bilgi/kod yeteneği için taban modelin (pretraining) güçlendirilmesi.
5. Bu hattın üzerine kurulacak sürüm, ancak bu adımlardan sonra anlamlı olur.
