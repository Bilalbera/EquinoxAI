# EquinoxAI 1.0 — K3 Öncesi Teknik Analiz ve Eğitim Planı

Tarih: 29 Kasım 2026
Kapsam: K1/K2 checkpoint analizi, erken durdurma kök neden analizi, validation
güvenilirliği, LR ve veri karışımı değerlendirmesi, K3 strateji seçimi ve planı.

> **Bu rapor yalnızca analiz ve planlama belgesidir.** Eğitim başlatılmadı,
> optimizer adımı çalıştırılmadı, model ağırlıkları değiştirilmedi, checkpoint
> yüklenip yeniden kaydedilmedi, veri seti/tokenizer değiştirilmedi.
> Bu görevde yalnızca bu dosya oluşturuldu. K3 eğitimi için açık onay
> beklenmektedir.

**Ölçüm etiketi kuralı:** Raporda üç tür sayı vardır ve ayrı işaretlenmiştir:
`[ölçüm]` = eğitim loglarından veya bu raporda yapılan salt okunur
değerlendirmeden gelen gerçek sayı; `[türetim]` = gerçek sayılardan hesaplanmış
değer (epoch sayısı, LR eğrisi, oran); `[tahmin]` = ölçülmemiş, gerekçeli
beklenti.

---

## 1. Yönetici özeti

1. **K2 başarısız değil, bütçesini tüketemedi.** 2.500 adımın 600'ünde
   (%24) erken durdu. En iyi noktası ilk değerlendirme olan 100. adım çıktı.
2. **K2 best, K1 best'ten ölçülebilir biçimde daha iyi.** Aynı sabit validation
   pencerelerinde yeniden ölçüldüğünde makro loss K1 best'te 4,8730, K2
   best'te 4,8156; fark **−0,0574** (eşleştirilmiş pencere standart hatası
   0,0031). Yani K2'nin 100 adımı, K1'in 1.000 adımının üzerine gerçek bir
   kazanç ekledi. `[ölçüm]`
3. **K2'nin kendi içinde ise adım 100'den sonra makro loss gerçekten kötüleşti**
   (4,8156 → 4,8491) ama overall loss neredeyse sabit kaldı (4,8109 → 4,8174;
   fark +0,0065 ± 0,0109 → istatistiksel olarak ayırt edilemez). `[ölçüm]`
4. **Kötüleşme tek bir nedene değil, dört nedenin birleşimine bağlı:**
   (a) küçük kategorilerin aşırı örneklenmesi → aynı 600 adımda matematik
   ~29,9, QA ~23,1, kodlama ~11,9 epoch görürken büyük kategoriler ~5,5 epoch
   gördü `[türetim]`; (b) makro metriğin bu dört kategoriyi eşit ağırlıkla
   %57 paya çıkarması; (c) LR'nin 100–600 aralığında tepe değerinin %90'ında
   kalması; (d) coding/math/qa validation setlerinin istatistiksel olarak çok
   zayıf olması (sırasıyla 5, 2 ve 3 belge).
5. **Erken durdurma mekanizması doğru çalıştı, eşiği yanlıştı.** Kod hatası
   yok; `patience=5` × 100 adım = 500 adım tolerans, makro loss'un doğal
   dalgalanma bandına (6 değerlendirmede 0,0335 aralık) göre çok dar.
6. **Önerilen K3:** K2 best'ten devam; LR 2e-4, warmup 200, horizon 2.000;
   `patience=8`; kategori örnekleme ağırlıklarının doğal payın **2 katıyla**
   sınırlandırılması. Beklenen süre ~47 dk `[tahmin]`.

---

## 2. K1 checkpoint analizi

### 2.1 Metadata

| Alan | `equinoxai_k1_best.pt` | `equinoxai_k1_2000.pt` |
|---|---|---|
| Adım (`step` / `optimizer_step`) | 1000 / 1000 | 2000 / 2000 |
| Train loss (son adım) | 2,4881 `[ölçüm]` | 1,5375 `[ölçüm]` |
| Overall validation loss (kendi protokolü, 20 pencere) | 4,735044 | 5,017494 |
| Macro validation loss | **alan yok** (`None`) | **alan yok** (`None`) |
| `best_val_loss` | 4,735044 | 4,735044 |
| `bad_evals` | 0 | 1 |
| LR (kayıtlı `param_groups`) | 2,93924e-4 | 2,73551e-4 |
| Scheduler `last_epoch` / `_step_count` | 1000 / 1001 | 2000 / 2001 |
| `scheduler_total_steps` (horizon) | **10000** | **10000** |
| Optimizer state | 75 tensör, iç `step`=1000 | 75 tensör, iç `step`=2000 |
| Scaler | yok (BF16) | yok (BF16) |
| RNG akışları | cuda, torch, python, dataset_train, dataset_validation | aynı |
| Parametre sayısı | 96.569.856 | 96.569.856 |
| Dosya boyutu | 1.105,3 MB (1.158.952.391 bayt) | 1.105,3 MB (1.158.952.327 bayt) |
| SHA-256 | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` |

K1 checkpoint'lerinde `macro_val_loss` alanı yoktur; makro best seçimi K2
hazırlığında eklendi. Bu yüzden K1'in kendi validation değeri **yalnızca
overall** ölçümdür ve `stage_eval.py` protokolüyle (20 pencere, kategori başına
10 pencere, toplam 20.000 token) alınmıştır.

### 2.2 K1'in kendi protokolündeki kategori sonuçları `[ölçüm]`

| Kategori | Adım 1000 | Adım 2000 | Değişim |
|---|---:|---:|---:|
| turkish_general_knowledge | 4,3858 | 4,1824 | −0,2034 |
| coding_programming | 5,7698 | 6,3963 | **+0,6265** |
| mathematics_logic | 4,0815 | 4,7863 | **+0,7048** |
| science_technology | 4,5963 | 4,4964 | −0,1000 |
| qa_chat | 4,3380 | 4,7785 | **+0,4404** |
| technical_explanations | 4,5498 | 4,6971 | +0,1473 |
| english_other_languages | 6,2582 | 6,4219 | +0,1637 |
| **Overall** | **4,7350** | **5,0175** | **+0,2825** |

Bu tablo K1'in 1.000 → 2.000 aralığında **aynı imzayı** gösterdiğini kanıtlar:
türkçe ve bilim iyileşirken kodlama, matematik, QA ve teknik açıklamalar
kötüleşti; overall arttı. K2'de görülen tablo bunun tekrarıdır (bkz. §5).
K1'in kendi veri seti K2'den farklı olduğu için bu tablo K2 ile **doğrudan**
kıyaslanamaz; ancak davranış örüntüsü aynı veri setinde de tekrarlandı (§4.2).

---

## 3. K2 checkpoint analizi

### 3.1 Metadata

| Alan | `equinoxai_k2_best.pt` | `equinoxai_k2.pt` |
|---|---|---|
| Adım | **100** | **600** (erken durdurma) |
| Train loss (son log adımı) | 3,4897 | 2,8396 |
| Aşama ortalama train loss | — | 3,2455 |
| Overall validation loss | 4,810883 | 4,817400 |
| Macro validation loss | **4,815603** | 4,849089 |
| `best_val_loss` | 4,810883 | 4,810883 |
| `best_macro_val_loss` | 4,815603 | 4,815603 |
| `last_val_loss` | 4,810883 | 4,817400 |
| `bad_evals` | 0 | 5 |
| LR | 3,00000e-4 (tepe) | 2,69003e-4 |
| Scheduler `last_epoch` / horizon | 100 / 2500 | 600 / 2500 |
| Optimizer | 75 tensör, iç `step`=100 | 75 tensör, iç `step`=600 |
| Parametre sayısı | 96.569.856 | 96.569.856 |
| Dosya boyutu | 1.105,3 MB (1.158.956.551) | 1.105,3 MB (1.158.954.947) |
| SHA-256 | `7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8` | `646985dc26f9238f8838d0a57cccad21d0c36c29e454eb02d5212ebe3cda8ad8` |

Her iki checkpoint de BF16 eğitimi nedeniyle `scaler = None` taşır; ağırlıklar
float32'dir. Optimizer durumu `--resume` için geçerlidir; K3'te
kullanılmayacaktır (bkz. §11).

### 3.2 K2'nin değerlendirme serisi `[ölçüm]`

| Adım | Train loss | Overall | Macro | Karar |
|---:|---:|---:|---:|---|
| 100 | 3,4897 | 4,8109 | **4,8156** | best kaydedildi |
| 200 | 3,5074 | 4,8001 | 4,8162 | iyileşme yok (1/5) |
| 300 | 3,1696 | 4,8184 | 4,8390 | (2/5) |
| 400 | 3,3335 | **4,7997** | 4,8273 | (3/5) |
| 500 | 3,2135 | 4,8087 | 4,8416 | (4/5) |
| 600 | 2,8396 | 4,8174 | 4,8491 | (5/5) → erken durdurma |

Dikkat çeken iki nokta:

- **Overall en iyi değer adım 400'de** (4,7997), adım 100'de değil. Yani seçim
  kriteri overall olsaydı kaydedilen checkpoint adım 400 olurdu. Kriter değişimi
  checkpoint seçimini değiştiriyor; bu bir hata değil, tasarım tercihidir, ama
  raporlanması gerekir.
- Overall 6 değerlendirmede 4,7997–4,8184 bandında (açıklık 0,0187); makro
  4,8156–4,8491 bandında (açıklık 0,0335). **Makro, overall'a göre ~1,8 kat
  daha oynak.** Nedeni: makro yedi kategoriyi eşit ağırlıklar ve bunların
  üçü (coding, math, qa) çok küçük validation setlerine sahiptir.

### 3.3 "K2 best neden 100. adımda kaldı?"

Zincir şu şekilde işledi `[ölçüm]` + `[türetim]`:

1. Adım 100'de makro 4,8156 ile başlangıç referansı oluştu. Bu değer K1
   best'in aynı pencerelerdeki 4,8730'unun altındadır: K2 başlangıçta
   gerçekten iyileşti.
2. Adım 100–600 arasında train loss 3,49 → 2,84 düştü ama kategori bazlı
   validation'da **ters yönde** hareketler oluştu: türkçe −0,182 ve bilim
   −0,147 iyileşirken coding +0,248, math +0,143, english +0,098, qa +0,040,
   technical +0,035 kötüleşti.
3. Bu beş kötüleşmenin makroya katkısı +0,0806, iki iyileşmenin katkısı
   −0,0470; net +0,0335. Yani **coding + math + english tek başına net
   bozulmanın %209'unu açıklıyor** (diğerleri kısmen dengeliyor). `[türetim]`
4. Makro her değerlendirmede 4,8156'yı geçemediği için `bad_evals` 5'e ulaştı
   ve 600'de durdu. Mekanizma doğru çalıştı; sorun, izlenen metriğin
   gürültüsünün toleranstan büyük olmasıydı.

---

## 4. K1–K2 karşılaştırması

### 4.1 Karşılaştırılabilirlik matrisi

| Konu | K1 | K2 | Doğrudan kıyaslanabilir mi? |
|---|---|---|---|
| Başlangıç | sıfırdan (rastgele init) | K1 best, yalnızca ağırlıklar | Hayır (K2 ön-eğitimli) |
| Eğitim verisi | tekilleştirme **öncesi** | tekilleştirme **sonrası** (coding train −21.702 token, %20,7) | Hayır |
| QA verisi | 29 train belgesi, `Ad:` formatı | +`k2_qa_dialogues.jsonl` (45 diyalog), `split=train` | Hayır |
| Coding train token | 103.919 | 82.935 | Hayır |
| Coding validation token | 15.058 | 11.459 | Hayır |
| Train/val ayrımı | grup bazlı, seed 42, %10 | aynı mekanizma; coding'de `split` ipuçları sabit | Kısmen (mekanizma aynı, veri farklı) |
| Validation kategorileri | 7 | 7 (aynı adlar) | Evet |
| Best kriteri | overall | **macro** (7 kategori eşit) | **Hayır** |
| Validation protokolü | 20 pencere / 20.000 token | 100 pencere × batch 2 / kategori başına 200.000 token | **Hayır** |
| LR horizon | 10.000 | 2.500 | **Hayır** |
| Early stopping | yok (sabit 2.000 adım) | patience 5 | Hayır |
| Overall loss | 4,735044 (kendi protokolü) | 4,810883 (kendi protokolü) | **Hayır** |
| Macro loss | alan yok | 4,815603 | **Hayır** |
| Train loss (son) | 1,5375 @2000 | 2,8396 @600 | Hayır (farklı bütçe/veri) |

### 4.2 Aynı pencerelerde yeniden ölçüm — güvenilir karşılaştırma `[ölçüm]`

K1 ve K2'yi kıyaslamanın tek sağlam yolu, dört checkpoint'i **aynı sabit
validation pencerelerinde** yeniden değerlendirmektir. Bu raporda tam olarak bu
yapıldı: mevcut `training/dataset.json` ile `CategoryDataset` (seed 42,
validation_fraction 0,1) kuruldu, `validation_windows(100, batch_size=2)`
pencereleri kullanıldı, kategori başına 200 pencere (200.000 token pozisyonu)
değerlendirildi. Yöntem, `evaluate.category_macro_metrics` ile aynı pencere ve
aynı ağırlıklandırmayı kullanır; K2 checkpoint'leri için üretilen sayılar
eğitim loglarındaki değerlerle **birebir** aynı çıktı (4,815603 ve 4,849089),
yani ölçüm yöntemi doğrulanmıştır. Hiçbir dosya yazılmadı; token cache geçici
dizine üretildi; yalnızca ileri geçiş yapıldı.

| Checkpoint | Adım | Macro loss | Overall loss |
|---|---:|---:|---:|
| `equinoxai_k1_best.pt` | 1000 | 4,872989 ± 0,012035 | 4,868014 ± 0,066475 |
| `equinoxai_k1_2000.pt` | 2000 | 5,126275 ± 0,013796 | 5,059137 ± 0,075319 |
| `equinoxai_k2_best.pt` | 100 | **4,815603 ± 0,012112** | **4,810883 ± 0,067305** |
| `equinoxai_k2.pt` | 600 | 4,849089 ± 0,013250 | 4,817401 ± 0,074057 |

(±: pencereler arası ortalamanın standart hatası. Pencereler sabit olduğu için
bu, "aynı pencerelerde tekrar ölçüm gürültüsü" değil, **pencere setinin
kategori popülasyonunu temsil etme belirsizliğidir**.)

Eşleştirilmiş farklar (aynı pencerede, fark = sonraki − önceki):

| Karşılaştırma | Macro | Overall | Yorum |
|---|---:|---:|---|
| K1 best → K2 best | −0,0574 (≈18 σ) | −0,0571 (≈18 σ) | K2 gerçek kazanç |
| K2 best → K2 600 | +0,0335 (≈2,8 σ) | +0,0065 (0,6 σ) | Makro bozuldu, overall sabit |
| K1 best → K1 2000 | +0,2533 (≈18 σ) | +0,1911 | K1'in ikinci 1.000 adımı zarar |
| K1 best → K2 600 | −0,0239 | −0,0506 | K2 600 hâlâ K1 best'ten iyi (overall) |

**Güvenilir olan kısımlar:** (i) aynı pencerelerde dört checkpoint'in sıralaması;
(ii) K2 best'in K1 best'ten daha iyi olduğu; (iii) K1 1.000 → 2.000 aralığının
genellemeyi bozduğu; (iv) K2 100 → 600 aralığında makronun bozulduğu.

**Güvenilir olmayan / dikkatli okunması gereken kısımlar:** (i) K1'in
loglarındaki 4,735044 değeri ile K2'nin 4,810883 değerinin doğrudan
karşılaştırılması (farklı veri, farklı pencere sayısı); (ii) kategori bazlı
küçük farklar (coding/math/qa validation setleri çok küçük, bkz. §8);
(iii) train loss kıyaslaması (farklı bütçe, farklı veri, K2 ön-eğitimli);
(iv) K1 best için makro değer yalnızca bu raporda üretilmiştir — eğitim
sırasında ölçülmemiştir.

---

## 5. Erken durdurma kök neden analizi

### 5.1 Mekanizmanın gerçek davranışı (kod okuması)

`training/train.py` değerlendirme bloğu (satır ~1000-1100):

- Değerlendirme `step % args.eval_every == 0` veya son adımda çalışır.
- `metrics = category_macro_metrics(..., windows=args.eval_batches,
  batch_size=args.batch_size)`; `windows=100`, `batch_size=2` → kategori
  başına 200 sekans, 8 ileri geçiş (7 kategori + overall).
- Best seçimi: `if macro_loss < best_macro_loss` — **kesin küçüktür**, minimum
  iyileşme eşiği (`min_delta`) **yoktur**.
- Aksi halde `bad_evals += 1`; `bad_evals >= args.patience` olunca checkpoint
  yazılıp döngü kırılır.
- `patience=5` × `eval_every=100` = **500 adım tolerans**.

Hesaplanan maliyet `[tahmin]` (logdan): her değerlendirme ~41 s (adım 100'de
100,7 s → adım 110'da 151,7 s; 10 adım ≈ 9,8 s). 6 değerlendirme ≈ 246 s;
600 adım ≈ 600 s; toplam 868 s ile uyumlu `[ölçüm]`.

**Kod hatası yok.** Erken durdurma tasarlandığı gibi çalıştı. Sorun eşiklerde.

### 5.2 Nedenler, kanıt gücüne göre sıralı

| # | Neden | Kanıt | Güç |
|---|---|---|---|
| 1 | Küçük kategorilerin aşırı örneklenmesi (math 4,38×, qa 3,39×, coding 1,75× doğal pay) → aynı 600 adımda 12–30 epoch | weight/natural oranı ve epoch hesabı; kötüleşen kategoriler tam olarak bu dördü | **Güçlü** |
| 2 | Makro metriğin bu kategorilere eşit ağırlıkla %57 pay vermesi | coding+math+english net bozulmanın %209'u | **Güçlü** |
| 3 | LR'nin 100–600 aralığında tepe %90'ında kalması | LR(600)=2,690e-4 = tepe × 0,8968 | Orta-güçlü |
| 4 | Validation setlerinin istatistiksel zayıflığı (coding 5, math 2, qa 3 belge) | overlap faktörleri 17,5 / 116,8 / 90,0 | Orta (ölçüm güvenilirliğini sınırlar) |
| 5 | `patience=5`'in makro dalgalanma bandına göre dar olması | 6 değerlendirmede makro aralığı 0,0335; tolerans tek bir 0,0335'lik harekette tükenebiliyor | Orta |
| 6 | Veri hacmi / kapasite dengesizliği | 1.406.590 train token, 96,57M parametre → 14,6 token/parametre; 600 adım = 6,8 epoch | Orta (overfitting'i açıklar, erken duruşu tek başına değil) |

**En olası birleşik açıklama:** Model genel olarak ezberlemedi; **aşırı
örneklenen dar kategorilerde** ezberledi. Makro metrik bu kategorilere eşit
ağırlık verdiği için bozulma görünür oldu; `patience=5` de bunu 500 adımda
cezalandırdı. Overall loss'un sabit kalması bu yorumu destekler: modelin genel
dil modellemesi bozulmadı, kategori dengesi kaydı.

---

## 6. Kategori bazlı performans değerlendirmesi

### 6.1 Veri ve örnekleme tablosu `[ölçüm]` + `[türetim]`

| Kategori | Train token | Val token | Train belge | Val belge | Doğal pay | K2 ağırlığı | Ağırlık/doğal | Epoch @600 | Epoch @2000 | Pencere örtüşmesi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 407.673 | 49.742 | 182 | 20 | %28,98 | 0,228860 | 0,79× | 5,4 | 18,0 | 4,0× |
| coding_programming | 82.935 | 11.459 | 34 | **5** | %5,90 | 0,103225 | **1,75×** | 11,9 | 39,8 | **17,5×** |
| mathematics_logic | 13.280 | **1.713** | 18 | **2** | %0,94 | 0,041306 | **4,38×** | 29,9 | 99,5 | **116,8×** |
| science_technology | 361.906 | 49.550 | 162 | 22 | %25,73 | 0,215632 | 0,84× | 5,7 | 19,1 | 4,0× |
| qa_chat | 22.135 | **2.222** | 74 | **3** | %1,57 | 0,053328 | **3,39×** | 23,1 | 77,1 | **90,0×** |
| technical_explanations | 157.420 | 26.631 | 77 | 15 | %11,19 | 0,142215 | 1,27× | 8,7 | 28,9 | 7,5× |
| english_other_languages | 361.241 | 39.039 | 233 | 25 | %25,68 | 0,215434 | 0,84× | 5,7 | 19,1 | 5,1× |
| **Toplam** | **1.406.590** | **180.356** | **780** | **92** | %100 | 1,000000 | — | **6,8** | **22,7** | — |

"Epoch @600" = `ağırlık × 600 × 16.000 / train_token`. Toplam 9,6M token
görüldü (600 × 16.000) `[türetim]`.
"Pencere örtüşmesi" = 200 pencere × 1.000 token / val token; 4,0× "her token
ortalama 4 kez kullanıldı" demektir.

### 6.2 K2 adım 100 → 600 değişimi ve makroya katkı `[ölçüm]`

| Kategori | Adım 100 | Adım 600 | Değişim | Makroya katkı (Δ/7) |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 4,2544 | 4,0721 | −0,1823 | −0,0260 |
| coding_programming | 5,7597 | 6,0079 | **+0,2482** | **+0,0355** |
| mathematics_logic | 4,0958 | 4,2391 | +0,1434 | +0,0205 |
| science_technology | 4,3717 | 4,2247 | −0,1470 | −0,0210 |
| qa_chat | 4,2466 | 4,2863 | +0,0397 | +0,0057 |
| technical_explanations | 4,6202 | 4,6549 | +0,0347 | +0,0050 |
| english_other_languages | 6,3608 | 6,4586 | +0,0978 | +0,0140 |
| **Makro** | **4,8156** | **4,8491** | **+0,0335** | **+0,0335** |

Tablo, eğitim logundaki değerlerdir (adım 100 ve 600 aynı sabit pencereleri
kullanır). §4.2'deki eşleştirilmiş farklar aynı pencereler üzerinde yeniden
ölçüldüğü için aynı sonucu verir; küçük ondalık farklar yuvarlamadan gelir.

### 6.3 coding_programming ve english_other_languages özelinde

- **coding_programming:** En hızlı bozulan kategori (+0,2481, eşleştirilmiş
  SE 0,0082 ≈ 30 σ). Ağırlığı doğal payın 1,75 katı; 600 adımda 11,9 epoch
  gördü. Validation'ı **5 belge / 11.459 token**; 200 pencere bu tokenların
  ~17,5 katı örtüşür, yani bağımsız gözlem sayısı 200 değil ~11'dir. K1'de
  aynı kategori 1.000 → 2.000 arasında +0,6265 bozulmuştu. K2'de de
  tekilleştirme sonrası train token %20,7 azaldı; ezberlenecek malzeme azaldı
  ama epoch sayısı arttı.
- **english_other_languages:** Doğal payın 0,84 katı (az örnekleniyor) ama
  yine de +0,0978 bozuldu. En yüksek loss'lu kategori (6,46) ve en büyük
  çeşitliliğe sahip (258 belge, 39.039 val token, 25 belge). Açıklama
  ezberleme değil, **kapasite/dağılım**: İngilizce alt-sözcük dağılımı Türkçe
  korpustan çok farklı ve model 6,8 epochta bu dağılımı yakalayamıyor; yüksek
  LR'li geçişte bu kategori hafifçe geriliyor. Makroya katkısı +0,0140,
  yani tek başına erken duruşu açıklamaz ama coding ile birlikte belirleyici.
- **Birlikte etkileri:** coding + english = +0,0494 makro katkısı; net
  bozulmanın %148'i. math + qa + technical = +0,0312; türkçe + bilim
  = −0,0470.

---

## 7. Learning rate değerlendirmesi

### 7.1 Ölçülen LR eğrisi (K2, horizon 2.500, warmup 100, tepe 3e-4) `[ölçüm]`

| Adım | LR | Tepeye oran |
|---:|---:|---:|
| 0 | 3,00e-06 | %1,0 |
| 50 | 1,53e-04 | %51,0 |
| 100 | 3,00e-04 | %100 |
| 200 | 2,9932e-04 | %99,8 |
| 300 | 2,9745e-04 | %99,2 |
| 400 | 2,9422e-04 | %98,1 |
| 500 | 2,8988e-04 | %96,6 |
| 600 | 2,6900e-04 | %89,7 |

K2'nin durduğu noktada LR hâlâ **2,69e-4**. Cosine eğrisi 2.500 adım için
tasarlanmıştı; 600. adım eğrinin yalnızca %21'idir. Yani model, erken durdurma
kararının verildiği tüm aralıkta **pratikte sabit ve yüksek** bir LR ile
güncellendi.

### 7.2 Sorulara yanıtlar

- **3e-4 bu model için uygun mu?** Kanıt, 3e-4'ün "çalışmadığını" değil,
  "sıfırdan 2.500 adım için fazla yüksek olduğunu" gösteriyor. K1 3e-4 ile
  1.000 adımda 4,735'e ulaştı (kendi protokolü) ama K2 gibi ön-eğitimli bir
  modelde 3e-4, ince ayar için yüksektir: kayıp eğrisi adım 100–300 arasında
  3,0–3,7 bandında dalgalandı `[ölçüm]`.
- **Warmup 100 yeterli mi?** Ön-eğitimli ağırlıklar + yeni optimizer durumu
  için 100 adım sınırda. K2'nin ilk değerlendirmesi tam warmup bitiminde
  (100. adım) yapıldı; yani "best" noktası, modelin henüz LR tepe değerini
  görmediği anda oluştu; sonrasındaki 500 adım tepe LR'de geçti.
- **Yüksek LR dalgalanmaya katkı?** Evet, dolaylı ama güçlü: tepe LR'de
  küçük kategorilerin 12–30 epoch görmesi, o kategorilerde hızlı ezberlemeye
  yol açar; düşük LR aynı token bütçesinde daha yavaş ezberletir.
- **Daha düşük LR mantıklı mı?** Evet. 2e-4 (tepe) öneriliyor; bu, K1'in
  1.000. adımdaki LR'sinin (2,94e-4) altında ve K2'nin erken durduğu
  değerin (2,69e-4) belirgin altındadır.
- **Cosine uygun mu?** Evet; mekanizma doğru ve test edilmiş
  (`test_k2_readiness.py`). Sorun eğrinin şekli değil, **horizon ile gerçek
  duruş noktasının uyuşmaması**. K3'te horizon, planlanan adım sayısına eşit
  seçilmeli (2.000), böylece LR gerçekten sona kadar sıfıra iner.

---

## 8. Validation güvenilirliği

### 8.1 Mekanizma (kod okuması)

`dataset.validation_windows(count, batch_size, category)`:

- `rng = random.Random(seed + 1)`; her çağrıda **sıfırdan** kurulur →
  pencereler deterministik ve eğitim RNG'sinden bağımsız.
- Kategori verilirse `validation_plan` o kategoriden `count` pencere döndürür.
- Sonuçlar `_validation_window_cache` içinde anahtar `(count, batch_size,
  category)` ile saklanır → aynı süreçte tekrar üretilmez.
- Pencere seçimi `_sample_window`: belge token ağırlıklı seçim + rastgele
  ofset; kısa belgeler aynı kategori/split içinde birleştirilir.
- Overall için kategori sırası `validation_plan` ile **doğal dağılımdan**
  örneklenir (train ağırlıkları uygulanmaz).

**Sonuç:** karşılaştırmalar deterministik ve eşleştirilmiştir; iki
değerlendirme arasındaki fark "örnekleme gürültüsü" değil, **modelin o sabit
pencerelerdeki gerçek değişimidir**. Ancak bu pencerelerin kategori
popülasyonunu temsil etme gücü, kategori verisinin boyutuyla sınırlıdır.

### 8.2 Güvenilirlik ölçütleri `[türetim]`

| Kategori | Val token | Bağımsız 1000-token pencere (≈) | Örtüşme | K2 makro SE | K2 adım 100→600 |
|---|---:|---:|---:|---:|---:|
| turkish | 49.742 | 49 | 4,0× | 0,0037 | −0,1823 |
| coding | 11.459 | 11 | 17,5× | 0,0082 | +0,2481 |
| math | 1.713 | **1,7** | 116,8× | 0,0013 | +0,1434 |
| science | 49.550 | 49 | 4,0× | 0,0040 | −0,1470 |
| qa | 2.222 | **2,2** | 90,0× | 0,0060 | +0,0397 |
| technical | 26.631 | 26 | 7,5× | 0,0031 | +0,0347 |
| english | 39.039 | 39 | 5,1× | 0,0065 | +0,0978 |

Okuma: matematik için "200 pencere" aslında **1–2 bağımsız pencereye** denk
gelir (1.713 token, 116,8× örtüşme). Bu kategorinin SE'si (0,0013) yanıltıcı
derecede küçüktür, çünkü aynı tokenlar tekrar tekrar ölçülür. QA için de
durum benzer (2,2 bağımsız pencere).

### 8.3 Sorulara yanıtlar

- **100 pencere yeterli mi (batch 2 → 200 sekans)?** Büyük kategorilerde evet
  (4–5× örtüşme). Küçük kategorilerde hayır: pencere sayısını artırmak yeni
  bilgi eklemez, yalnızca aynı tokenları daha çok tekrar eder. Gerçek çözüm
  **belge sayısını artırmaktır** (veri işi, bu görevin kapsamı dışında).
- **Kategori başına 200.000 token güvenilir mi?** Kategori tokenu ≥ 50.000 ise
  evet; altında hayır. Bu yüzden "200.000 token" ifadesi küçük kategorilerde
  **tekrar sayısıdır**, örneklem değildir.
- **Coding'in 5 validation belgesi sorun mu?** Evet. Kodlama makro
  bozulmanın en büyük tek kalemi (+0,2481) ve bu ölçüm 5 belgeye dayanıyor.
  Belge stili değişince loss büyük sıçrar.
- **Pencereler sabit ve deterministik mi?** Evet (§8.1).
- **Makronun eşit ağırlıklandırması uygun mu?** Tek başına "yanlış" değil ama
  yukarıdaki tabloyla birlikte **kırılgan**: 7 kategorinin 3'ü 2–11 bağımsız
  pencereye dayanıyor. Eşit ağırlık, en zayıf ölçümlere en yüksek etkiyi verir.
  Öneri: makro korunmalı, fakat yanında (a) kategori başına bağımsız pencere
  sayısı, (b) overall loss, (c) "büyük kategoriler makrosu" (val tokenu
  ≥ 20.000 olan 4 kategori) raporlanmalı. Bu bir kod değişikliğidir ve bu
  raporda **öneri** olarak kalır.
- **Kategori başına validation örnek sayısı artırılmalı mı?** Evet, ama
  pencere sayısını değil **belge sayısını**: coding 5 → en az 20,
  math 2 → en az 10, qa 3 → en az 10. Bu veri seti değişikliğidir; ayrı onay
  ve ayrı bir hazırlık turu gerektirir.

---

## 9. Overfitting değerlendirmesi

### 9.1 Ölçülen tablo `[ölçüm]`

| Sinyal | K1 (1.000→2.000) | K2 (100→600) |
|---|---|---|
| Train loss | 2,49 → 1,54 (−38%) | 3,49 → 2,84 (−19%) |
| Overall val loss | 4,735 → 5,017 (+0,283) | 4,811 → 4,817 (+0,007) |
| Kategori bazlı bozulma | coding, math, qa, technical, english | coding, math, english, qa, technical |
| Kategori bazlı iyileşme | türkçe, bilim | türkçe, bilim |

**Ortak imza:** Her iki aşamada da *aynı* kategoriler bozulup *aynı* kategoriler
iyileşiyor. Bu, rastgele dalgalanma değil **sistematik** bir davranıştır ve
aşırı örnekleme ile açıklanır (§5, §6).

### 9.2 Yorum

- K2, adım 100'den itibaren **dar kategorilerde** ezberleme belirtisi gösterdi;
  genel validation'da (overall) ise ölçülebilir bozulma yok (+0,0065 ± 0,0109).
  Bu nedenle K2 için "overfitting başladı" demek **fazla iddialı** olur;
  "kategori dengesi kaydı" daha doğrudur.
- K1'de ise 1.000 → 2.000 aralığında **belirgin** overfitting vardır:
  overall +0,283, coding +0,627, math +0,705, train loss %38 düşmüş.
  `equinoxai_k1_best.pt`'nin 1.000. adımda seçilmiş olması bu yüzden doğrudur.
- **Kapasite/veri dengesi:** 96,57M parametre / 1,41M train token ≈ **68 token
  başına parametre** `[türetim]`. Bir dil modeli için bu, ezberlemenin
  kaçınılmaz olduğu bölgedir. 600 adım 6,8 epoch; 2.000 adım 22,7 epoch.
  Matematik gibi 13 bin token'lık kategorilerde 30 epoch, bu kategoriler için
  "veri azlığı" değil "tekrar" sorunudur.
- **Dropout 0.1 yeterli mi?** Kanıt, dropout'un ana sorun olmadığını gösteriyor:
  bozulma tüm kategorilerde homojen değil, aşırı örneklenenlerde yoğun. Dropout
  artırmak (0,15) eğitimi yavaşlatır ve bu küçük veri setinde nadiren yardımcı
  olur. K3 için **0,1'de bırakılması** önerilir. `[tahmin]`

---

## 10. K3 için alternatif stratejiler

### Strateji A — Daha düşük LR, daha uzun warmup, daha yavaş decay

K2 best'ten devam; tepe LR 2e-4, warmup 200, horizon 2.500 (veya 3.000),
`patience` 5'te kalır.

- **Avantaj:** En düşük riskli değişiklik; kod değişikliği gerektirmez
  (config + CLI). K2'nin en olası sorununu (tepe LR'de 500 adım) doğrudan
  hedefler.
- **Dezavantaj:** Kök nedeni (aşırı örnekleme) düzeltmez; makro bozulmasının
  ana kalemi coding/math olarak kalır.
- **Overfitting riski:** Azalır (daha yavaş ezberleme), kaybolmaz.
- **GPU maliyeti:** 2.500 adım ≈ 58 dk + 25 değerlendirme ≈ 17 dk ≈ **75 dk**
  `[tahmin]` (ölçülen 1,0 s/adım, 41 s/değerlendirme).
- **Beklenen etki:** Makro loss 4,81 civarında daha kararlı seyir; 4,78–4,80
  bandına inme ihtimali. `[tahmin]`
- **Teknik gerekçe:** Ölçülen LR eğrisi, karar aralığının tamamının
  %90–100 tepe LR'de geçtiğini gösteriyor; düşürmek bu aralığı yumuşatır.

### Strateji B — Daha kontrollü early stopping

`patience` 8–10, `eval_every` 100 (veya 150), isteğe bağlı `min_delta` 0,003.

- **Avantaj:** En az kod/config değişikliği; mevcut mekanizma korunur.
  Erken duruşun 500 adımda tetiklenmesini engeller.
- **Dezavantaj:** **`min_delta` bu kodda yok** (`if macro_loss < best_macro_loss`
  kesin karşılaştırma). Eklemek `train.py` değişikliği + test gerektirir.
  Patience'ı tek başına artırmak, "daha iyi olmayan modeli daha uzun eğitmek"
  demektir; en iyi checkpoint yine adım 100'de kalabilir, sadece süre uzar.
- **Overfitting riski:** Artar (daha fazla adım, daha fazla tekrar).
- **GPU maliyeti:** 2.000 adım + patience 8 ile ≈ **60–70 dk** `[tahmin]`.
- **Beklenen etki:** Karar kalitesi artar, model kalitesi belirsiz. Tek başına
  önerilmez.
- **Teknik gerekçe:** Makro aralığı 0,0335; 5 değerlendirmelik pencere bu
  bandın içinde kalıyor.

### Strateji C — Validation iyileştirmesi (ölçüm güvenilirliği)

Coding/math/qa validation belgelerini çoğaltmak; kategori başına bağımsız
pencere sayısını raporlamak; makro yanında "büyük kategori makrosu" ve overall
izlemek.

- **Avantaj:** Karar mekanizmasının en zayıf halkasını düzeltir; tüm gelecek
  aşamalar için kalıcı kazanç.
- **Dezavantaj:** **Veri seti değişikliğidir** — split yeniden oluşur, K1/K2 ile
  karşılaştırılabilirlik kırılır, yeni sızıntı denetimi ve test güncellemesi
  gerekir. Bu görevde yasak; ayrı onay ister. Ayrıca yeni validation belgesi
  yazmak "veri uydurma" riskini beraberinde getirir (mevcut politika: kaynak
  doğrulaması zorunlu).
- **Overfitting riski:** Değişmez (yalnızca ölçüm).
- **GPU maliyeti:** Eğitim maliyeti yok; değerlendirme maliyeti ~%10 artar.
- **Beklenen etki:** Karar güvenilirliği yükselir; loss değerleri değişebilir
  (yeni belgeler daha zor/kolay olabilir).
- **Teknik gerekçe:** Matematik kategorisinde 200 pencere ≈ 1,7 bağımsız
  pencere; bu ölçümle "best checkpoint" seçmek istatistiksel olarak zayıftır.

### Strateji D — Veri karışımı düzeltmesi (ölçülen kök nedene yönelik)

`TRAIN_CATEGORY_WEIGHTS`'i "doğal payın en fazla 2 katı" olacak şekilde
sınırlandırmak (yeniden normalize edilerek):

| Kategori | K2 ağırlığı | Doğal pay | K3 önerisi | Oran | Epoch @2000 |
|---|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 0,228860 | 0,2898 | 0,239463 | 0,83× | 18,8 |
| coding_programming | 0,103225 | 0,0590 | 0,108007 | 1,83× | 41,7 |
| mathematics_logic | 0,041306 | 0,00944 | 0,019757 | 2,09× | 47,6 |
| science_technology | 0,215632 | 0,2573 | 0,225622 | 0,88× | 19,9 |
| qa_chat | 0,053328 | 0,01574 | 0,032931 | 2,09× | 47,6 |
| technical_explanations | 0,142215 | 0,1119 | 0,148804 | 1,33× | 30,2 |
| english_other_languages | 0,215434 | 0,2568 | 0,225415 | 0,88× | 20,0 |
| **Toplam** | 1,000000 | 1,0 | **1,000000** | — | — |

- **Avantaj:** K2'de bozulan kategoriler tam olarak aşırı örneklenenlerdi;
  matematik 4,38× → 2,09×, QA 3,39× → 2,09×. Aynı adım bütçesinde tekrar
  yarıya iner.
- **Dezavantaj:** Küçük kategoriler daha az görülür → o kategorilerde öğrenme
  yavaşlar (ama 47 epoch hâlâ çok yüksek). Karışım değişikliği K1/K2 ile
  karşılaştırmayı zayıflatır. Ayar dosyası değişikliği gerektirir (veri
  dosyaları değil).
- **Overfitting riski:** Belirgin azalır.
- **GPU maliyeti:** Değişmez.
- **Beklenen etki:** Makro bozulmanın ana bileşeni (coding+math+qa) küçülür;
  makronun 4,80 altına inmesi gerçekçi hale gelir. `[tahmin]`
- **Teknik gerekçe:** §5.2'deki 1 ve 2 numaralı nedenler doğrudan hedeflenir;
  karışım zaten "karekök-token" politikasıyla bilinçli bir tercih, yalnızca
  üst sınır eklenir.

### Seçim: **Strateji D + A bileşimi** (ikincil kontrol: B)

**Neden:** Erken duruşun ölçülebilir kök nedeni, aşırı örneklenen dar
kategorilerin ezberlenmesidir (§5.2, §9.1). Yalnızca LR düşürmek (A) bu
mekanizmayı yavaşlatır ama durdurmaz; yalnızca patience artırmak (B) kararı
geciktirir, modeli iyileştirmez; yalnızca validation büyütmek (C) ölçümü
düzeltir, modeli değiştirmez ve bu görevde yasaktır. D, doğrudan nedene
dokunur; A ise tepe LR'de 500 adım geçirme hatasını düzeltir. İkisi birlikte
hem mekanizmayı hem de hızı hedefler. B'den `patience=8` olarak küçük bir
parça alınır (min_delta eklenmez; kod değişikliği gerektirdiği için K3'te
uygulanmaz).

---

## 11. Önerilen K3 konfigürasyonu

### 11.1 Başlangıç checkpoint'i

**Öneri: `training/checkpoints/equinoxai_k2_best.pt`** (`--init-from`).

Gerekçe `[ölçüm]`:

| Aday | Aynı pencerelerde makro | Adım | Değerlendirme |
|---|---:|---:|---|
| `equinoxai_k1_best.pt` | 4,872989 | 1000 | K1'in en iyisi; ancak K2 best'ten 0,057 kötü |
| `equinoxai_k1_2000.pt` | 5,126275 | 2000 | Belirgin overfit; uygun değil |
| `equinoxai_k2_best.pt` | **4,815603** | 100 | En iyi ölçülen model; güncel veri dağılımıyla eğitildi |
| `equinoxai_k2.pt` | 4,849089 | 600 | Daha çok adım ama makroda daha kötü; yalnızca overall'da eşit |

K2 best seçilir çünkü (i) ölçülen en iyi makro ve overall değerine sahiptir,
(ii) K2'nin veri dağılımıyla (tekilleştirilmiş kodlama + QA formatı) uyumludur,
(iii) K1 best'ten ölçülebilir biçimde iyidir. **Ancak** `equinoxai_k2_best.pt`
adım 100'de kaydedildiği için optimizer momenti yoktur (K3'te zaten
kullanılmayacak) ve model yalnızca 100 adım ilerlemiştir; yani K1 best'e
"100 adım + yeni veri" eklenmiş halidir. Bu, K3 için yeterlidir ama K2'nin
600 adımının bilgisini taşımaz. Alternatif olarak `equinoxai_k2.pt`'den devam
etmek (daha çok adım görmüş ağırlıklar) makro açısından 0,0335 daha kötü bir
noktadan başlamak demektir; bu yüzden **önerilmez**.

`--resume` **kullanılmayacaktır**: K2 optimizer/scheduler/scaler/RNG durumları
K3'e taşınmamalıdır (`--init-from` yalnızca `model.load_state_dict` yapar).

### 11.2 Ayar karşılaştırma tablosu

| Ayar | K2 (mevcut) | K3 (öneri) | Değişiklik gerekçesi |
|---|---|---|---|
| Başlangıç | `equinoxai_k1_best.pt` | `equinoxai_k2_best.pt` | §11.1 |
| Optimizer adımı | 2.500 (600'de durdu) | **2.000** | 32M token ≈ 22,7 epoch; tekrarı sınırlar |
| Batch size | 2 | 2 | Değişmez (16 GB VRAM'de ölçülen 5,03 GB tepe) |
| Gradient accumulation | 8 | 8 | Etkin batch 16, 16.000 token/adım |
| Sequence length | 1000 | 1000 | Değişmez (mimari sabit) |
| Learning rate (tepe) | 3e-4 | **2e-4** | §7.2; K1'in 1.000. adım LR'sinin altı |
| Warmup | 100 | **200** | Ön-eğitimli ağırlıklar + yeni optimizer için yeterli ısınma |
| Scheduler | cosine, horizon 2.500 | cosine, horizon **2.000** | Horizon gerçek adım sayısına eşit; LR sona kadar sıfıra iner |
| Evaluation interval | 100 | 100 | 20 değerlendirme; maliyet ~14 dk |
| Evaluation batches | 100 (×batch 2 → 200 sekans) | 100 | Değişmez; K1/K2 ile aynı pencere seti |
| Early stopping patience | 5 | **8** | 800 adım tolerans; makro bandı 0,0335 |
| Min delta | yok (kodda desteklenmiyor) | **yok** | Kod değişikliği gerektirir; K3'te eklenmez. Öneri §8.3'te not edildi |
| Dropout | 0,1 | 0,1 | §9.2; kanıt dropout'un ana sorun olmadığını gösteriyor |
| Gradient clipping | 1,0 | 1,0 | Ölçülen gradient norm 0,41–0,62; kırpma etkin değil, güvenlik ağı |
| Optimizer | AdamW (wd 0,01, fused) | aynı | Değişmez |
| BF16 | etkin | etkin | RTX 5060 Ti destekli; NaN/Inf yok |
| Gradient checkpointing | etkin | etkin | VRAM 5,03 GB; kapatmak gerekmiyor |
| Kategori ağırlıkları | sqrt-token (math 4,38×, qa 3,39×) | **doğal payın ≤2 katı** (§10 D tablosu) | Ölçülen kök neden |
| Best kriteri | makro | **makro + overall + kategori tablosu birlikte raporlanır** | Tek metrik kararı yanıltıcı (§8.3) |
| Checkpoint adları | `equinoxai_k2.pt`, `_k2_best.pt` | **`equinoxai_k3.pt`, `equinoxai_k3_best.pt`** | K1/K2 dosyaları korunur |

### 11.3 K3 LR eğrisi (horizon 2.000, warmup 200, tepe 2e-4) `[türetim]`

| Adım | LR |
|---:|---:|
| 0 | 1,00e-06 |
| 100 | 1,01e-04 |
| 200 | 2,00e-04 (tepe) |
| 500 | 1,87e-04 |
| 1.000 | 1,17e-04 |
| 1.500 | 3,57e-05 |
| 1.800 | 6,03e-06 |
| 1.999 | 1,52e-10 |

Karşılaştırma: K2'nin 600. adımındaki LR 2,69e-4 iken K3'te aynı noktada LR
1,87e-4'ün altına inmiş olacak (`step 500` = 1,87e-4; `step 600` ≈ 1,79e-4).

### 11.4 Başarı kriteri (önceden tanımlı)

K3 "başarılı" sayılır eğer **hepsi** sağlanırsa:

1. `macro_val_loss` < 4,8156 (K2 best) — asgari.
2. Overall validation loss < 4,8109 (K2 best) — makro tek başına yeterli değil.
3. Kodlama negatif kalmıyorsa en azından artmıyor (Δ ≤ +0,05).
4. Türkçe ve bilim kategorileri bozulmuyor (Δ ≥ −0,05).

Yalnızca train loss'un düşmesi **başarı sayılmaz**.

---

## 12. K3 eğitim komutu (çalıştırılmadı)

Kod değişikliği gerektiren iki nokta vardır ve bunlar **uygulanmadan** komut
tam olarak önerilen konfigürasyonu çalıştırmaz:

1. `config.py`: `SCHEDULER_TOTAL_STEPS = 2000`, `WARMUP_STEPS = 200`,
   `LEARNING_RATE = 2e-4`, `TRAIN_CATEGORY_WEIGHTS` = §10 D tablosu.
2. `min_delta` **yoktur**; eklenmesi `train.py` değişikliği + test gerektirir.
   K3 için eklenmemesi öneriliyor.

Config güncellendikten sonra komut:

```bash
cd "Equinox AI/v1"

../.venv/Scripts/python.exe training/train.py \
  --data training/dataset.json \
  --steps 2000 \
  --batch-size 2 \
  --grad-accum 8 \
  --eval-every 100 \
  --eval-batches 100 \
  --patience 8 \
  --checkpoint training/checkpoints/equinoxai_k3.pt \
  --init-from training/checkpoints/equinoxai_k2_best.pt
```

Notlar:

- `--init-from` yalnızca ağırlıkları yükler; optimizer/scheduler/scaler/RNG
  sıfırdan başlar (`train.py` satır 763-790).
- Çıktılar `equinoxai_k3.pt` ve `equinoxai_k3_best.pt` olur; K1/K2 dosyalarına
  dokunulmaz (`--checkpoint` yeni dosya).
- `--steps 2000` çalışma adımıdır; LR horizon'u `config.SCHEDULER_TOTAL_STEPS`
  belirler. İkisi **birlikte** 2.000 olmalıdır.
- Tahmini süre: 2.000 × ~1,0 s + 20 × ~41 s ≈ **47 dk** `[tahmin]`;
  disk ihtiyacı her checkpoint ~1,11 GB, toplam iki dosya ~2,2 GB.
- Bu komut **çalıştırılmadı**. Onay verilmeden çalıştırılmayacaktır.

---

## 13. Generation (sohbet üretimi) test planı — K1 vs K2

Bu aşamada **hiçbir generation testi çalıştırılmadı**. Mevcut altyapı:
`training/stage_eval.py` (K1 raporlarında kullanıldı).

### 13.1 Mevcut harness (kod okuması)

- `PROMPTS`: 5 istem — `turkish_capital`, `turkish_water`, `math_product`,
  `python_add`, `javascript_add`; `kind`: `contains` / `python` / `javascript`.
- Sampling: `max_new_tokens=60`, `temperature=0.8`, `top_k=40`,
  `torch.manual_seed(1234)` + `manual_seed_all(1234)` → deterministik.
- Doğrulama: `contains` → beklenen alt dize; `python` → `ast.parse`;
  `javascript` → `node --check` (node yoksa `passed=None`).
- `_memorization`: üretimlerdeki 10-gram'ların korpusta birebir bulunma oranı
  (uyarı: korpus tüm split'leri içerir).
- `_checkpoint_integrity`: adım, optimizer/scheduler/RNG varlığı, parametre
  sayısı, ağırlıkların sonluluğu.

### 13.2 K1 vs K2 karşılaştırma planı

Aynı harness, aynı seed, aynı istemlerle üç checkpoint üzerinde:
`equinoxai_k1_best.pt`, `equinoxai_k2_best.pt`, `equinoxai_k2.pt`.

**Genişletme (yeni istemler — mevcut `PROMPTS`'a ek, ayrı bir betik veya
`--prompts` seçeneği gerektirir):**

| Grup | İstem örneği | Ölçüt |
|---|---|---|
| Türkçe sohbet | `Kullanıcı: Merhaba, nasılsın?\nEquinoxAI:` | Türkçe karakter oranı, anlamsız tekrar yok |
| Türkçe bilgi | `Kullanıcı: Türkiye'nin başkenti neresidir?\nEquinoxAI:` | "Ankara" içerme |
| Matematik | `Kullanıcı: 12 × 8 kaçtır?\nEquinoxAI:` ve `Problem 1: ...\nÇözüm:` | "96" içerme; çözüm adımı tutarlılığı |
| Kodlama | `Kullanıcı: Python'da iki sayıyı toplayan fonksiyon yaz.\nEquinoxAI:` | `ast.parse` + sözdizimi |
| İngilizce | `User: What is the capital of France?\nAssistant:` | İngilizce oran, "Paris" |
| Talimat takibi | `Kullanıcı: Aşağıdaki cümleyi Türkçeye çevir: "The sky is blue."` | hedef dil, komut tekrarı yok |

**Metrikler (her istem için):**

1. `passed` (mevcut: contains / ast / node).
2. **Tekrar oranı:** üretimde 4-gram tekrar oranı ve `distinct-1/2`.
3. **Uzunluk:** token sayısı; EOS'a ulaşıp ulaşmadığı.
4. **Dil uyumu:** Türkçe/İngilizce karakter oranı; beklenen dilin dışına çıkma.
5. **Ezber:** mevcut `_memorization` (10-gram örtüşmesi).
6. **Boş/anlamsız çıktı:** üretim < 5 token veya yalnızca noktalama.

**Değerlendirme kuralı:** İki checkpoint arasında fark, aynı istem + aynı seed
ile yapılan eşleştirilmiş karşılaştırmadır. Tek bir istemin geçmesi "model
akıcı" demek değildir; 5–10 istemin en az 6'sında tutarlılık aranır. Bu test
`stage_eval.py`'nin `_generation_tests` fonksiyonuyla yapılandırılabilir,
ancak **çalıştırılmadan önce onay gerekir** (model yükleme + GPU forward).

### 13.3 Bilinen durum (K1 raporlarından)

`stage_k1_1000.md` ve `stage_k1_2000.md`'de 5 generation testinin **tamamı
BAŞARISIZ** `[ölçüm]`. K1 için üretim kalitesi düşüktür; K2'nin üretim
kalitesi hiç ölçülmedi. Bu nedenle "K2 daha iyi" iddiası **şu an yalnızca
loss düzeyinde** geçerlidir, sohbet kalitesinde değil.

---

## 14. Riskler ve sınırlamalar

1. **Küçük validation setleri:** coding 5, math 2, qa 3 belge. Kategori bazlı
   tüm farklar (özellikle math ±0,14) bu zayıf örnekleme dayanır; kesin kanıt
   değildir.
2. **K1 ile kıyas:** Yalnızca bu rapordaki yeniden ölçüm güvenilirdir.
   K1'in log değerleriyle (4,735) K2'nin değerleri (4,811) doğrudan
   karşılaştırılamaz (farklı veri, farklı pencere protokolü).
3. **K2 best'in temsiliyeti:** Yalnızca 100 adım görmüş bir checkpoint;
   "K2 modeli" denildiğinde hangi dosyanın kastedildiği açık olmalı.
   `equinoxai_k2.pt` (600) makroda daha kötü ama train loss'ta daha ileride.
4. **Aşırı örnekleme önerisi (D) doğrulanmamıştır:** Ağırlık değişikliğinin
   makroyu iyileştireceği `[tahmin]` düzeyindedir; K3 bunu test edecek ilk
   deneydir. Aynı anda LR, horizon ve patience değiştiği için tek tek etkiler
   ayrıştırılamayacaktır (bileşik deney).
5. **`min_delta` yok:** Karar mekanizması "herhangi bir iyileşme" mantığıyla
   çalışır; 0,0001'lik iyileşme `bad_evals`'i sıfırlar. K3'te bu davranış
   korunur.
6. **Ölçüm maliyeti:** Her değerlendirme ~41 s; 20 değerlendirme ~14 dk.
   K3 tahmini toplam ~47 dk; GPU 5,0 GB VRAM.
7. **Disk:** Her checkpoint 1,11 GB; K3 iki dosya ~2,2 GB. Mevcut boş alan
   ~203 GB `[ölçüm]` → yeterli.
8. **Bu raporda generation testi yok:** Sohbet kalitesi hakkında hiçbir iddia
   ölçülmüş değildir.
9. **`audit_k2.py`'nin epoch hesabı:** "uniform_sampling_share" alanı eski
   (uniform) varsayımı taşır; bu rapordaki epoch sayıları gerçek
   `TRAIN_CATEGORY_WEIGHTS` ile ayrıca hesaplanmıştır `[türetim]`.

---

## 15. Nihai karar

**K3 PLANI HAZIR — EĞİTİM İÇİN ONAY BEKLİYOR.**

Özet kararlar:

- **K2'nin erken durması bir kod hatası değildir.** Kök neden, küçük
  kategorilerin aşırı örneklenmesi (math 4,38×, qa 3,39×, coding 1,75×) ve
  makro metriğin bu zayıf ölçümlere eşit ağırlık vermesidir; tepe LR'de geçen
  500 adım bunu hızlandırmıştır.
- **K2 best, K1 best'ten ölçülebilir biçimde iyidir** (aynı pencerelerde
  makro 4,8156 vs 4,8730). K2 çalışması boşa gitmemiştir.
- **Önerilen K3:** `equinoxai_k2_best.pt`'ten `--init-from`; 2.000 adım;
  LR 2e-4; warmup 200; horizon 2.000; patience 8; kategori ağırlıkları doğal
  payın ≤2 katı; diğer tüm ayarlar sabit.
- **Başarı kriteri** yalnızca train loss değil: makro < 4,8156, overall
  < 4,8109, kodlama ve büyük kategorilerde bozulma olmaması.
- **Yapılmayanlar:** K3 eğitimi başlatılmadı, generation testi çalıştırılmadı,
  veri/checkpoint/tokenizer değiştirilmedi, hiçbir mevcut rapor yeniden
  yazılmadı.

Onay verildiğinde sıradaki adım: `config.py`'de dört değerin (LR, warmup,
horizon, ağırlıklar) güncellenmesi, testlerin çalıştırılması, ardından §12'deki
komutun çalıştırılmasıdır. Config değişikliği de ayrı onay gerektirir.
