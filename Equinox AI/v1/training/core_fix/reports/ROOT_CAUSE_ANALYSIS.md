# EquinoxAI 1.0 — Derin Kök Neden Analizi

Tarih: 2026-12-05
Kapsam: yalnızca teşhis. Eğitim başlatılmadı; checkpoint, model, tokenizer,
dataset ve config dosyaları **değiştirilmedi**.
Ölçüm betiği: `training/core_fix/root_cause.py` (salt-okunur)
Ham ölçümler: `training/core_fix/reports/root_cause.json`

---

## 1. Yönetici özeti

Modelin sorulara uygun cevap verememesinin nedeni tek bir hata değil, birbiriyle
çarpışan beş ölçülebilir kısıttır. En kritik olanı **soruya koşullamanın
çökmesidir**: beş farklı soru için ilk-token logitleri arasındaki kosinüs
benzerliği **0,99925–0,99995** (ortalama **0,99957**). Yani model soruyu
"okuyor" ama cevap dağılımını neredeyse hiç değiştirmiyor; her soruya aynı
"cevap biçimli" metni üretiyor.

Bunu üç yapısal kısıt besliyor:

1. **Kapasite**: 145,9M parametrenin **127,0M'u (%87,04)** yalnızca gömme
   tablosunda. 6 katmanlı Transformer gövdesine **18,9M** parametre kalıyor.
   248.077 sınıflı softmax, öğrenme sinyalini aşırı seyreltiyor.
2. **Veri**: sohbet korpusun 3,49'u; 912 assistant cevabının medyanı **15
   kelime**. SFT, "kısa ve genel" cevap üretmeyi öğretiyor; akıl yürütme izi yok.
3. **Aşırı tekrar**: 1000+400 adımda sohbet verisi **~126 kez** görülüyor.
   Model 912 cevabı ezberleyip genel bir açılış kalıbına çöküyor (mode collapse).

Tokenizer ve loss maskelemesi **bozuk değil**; ancak tokenizer sayıları rakam
rakam bölüyor ve Türkçeyi parçalıyor, bu da matematik ve dil kalitesini
doğrudan sınırlıyor. Eğitim/inference biçimi **birebir uyumlu**; biçim kayması
yok. Decoding ayarları tekrarı bastırıyor ama anlamı değiştirmiyor.

Somut kanıt: her beş soruya da "Kısa bir alışkanlık yapmak…" veya "Kısa bir
alışkanlık önemli. Özel olur." üretiliyor. Bu cümle **eğitim verisinde hiç
geçmiyor** (`grep` sonucu boş); yani ezber değil, modelin tek bir genel
"cevap önseli"ne çökmesidir.

---

## 2. Doğrulanmış teknik bulgular

### 2.1 Checkpoint kimliği ve durumu

`chat.py` varsayılanı `training/checkpoints/equinoxai_core_chat_best.pt`
dosyasını yükler (kodda `DEFAULT_CHECKPOINT`; yükleme `strict=True`).

| Alan | Değer |
|---|---|
| SHA-256 | `db452aa643f26c59…` (tam: root_cause.json) |
| Boyut | 1.751.289.395 bayt |
| step / optimizer_step | 1000 / 1000 |
| scheduler_total_steps | 1000 |
| best_macro_val_loss | 5,4548 |
| optimizer / scheduler / scaler / rng | **hepsi mevcut** (resume edilebilir) |
| config | vocab 248077, d_model 512, 6 katman, 8 kafa, ffn 2048, seq 1000, tied |
| embedding şekli | [248077, 512] |
| lm_head ↔ embedding | **tied** (aynı tensor) |
| tokenizer vocab | 248077 → **uyumlu** |

Diskteki 248K vocab checkpoint'lerin tamamı tokenizer ile uyumlu; 1,15 GB'lık
eski checkpoint'ler (`k3_best`, `k3_refined_best`, `k3_turnstop_best` vb.)
**151.669** vocab kullanır ve `strict=True` ile yüklenemez (`size mismatch`).
Bu, doğrulandı ve bu yüzden 248.077 hattı tek geçerli tabandır.

### 2.2 Rapor ↔ disk tutarsızlığı (kritik)

| Kaynak | Bildirilen SHA | Bildirilen boyut | Diskteki gerçek |
|---|---|---|---|
| `stage_b_eval.json` | `8241cbcc…` | 1.751.289.395 | `6db31d0a…`, 1.751.289.523, **step 50** |
| `eval_stageB.json` | `6db31d0a…` | — | aynı dosya, step 50 |
| core1000 / corebest / core2 | `189c47e8…` / `db452aa6…` / `e2fc772e…` | — | **birebir eşleşiyor** |

`8241cbcc…` SHA'sına sahip hiçbir dosya diskte yok. Bildirilen boyut
(1.751.289.395) ise `equinoxai_core_chat_best.pt` ve `k3_chat_a_best.pt` ile
aynı; ancak SHA'ları farklı. Sonuç: Stage B raporunun üretildiği dosya daha
sonra üzerine yazılmış veya taşınmıştır. **Eğitim raporlarındaki "step 200,
SHA 8241cbcc" kimliği bu makinede doğrulanamaz.** Eğitimde kullanılan gerçek
taban, step 50'lik `6db31d0a…` dosyasıdır.

### 2.3 Daha güncel checkpoint var mı?

Evet: `equinoxai_core_chat2.pt` / `_best.pt` (mtime 14:04) daha yenidir ve
step 400'tür. Ancak `chat.py` bunları **yüklemez**; varsayılan hâlâ
`core_chat_best` (step 1000). Fark küçüktür (macro 5,4480 vs 5,4548).

---

## 3. Dataset sorunları

Ham korpus: **1.524.543 token**, **1.341 belge** (795 düz metin + 546 sohbet).
Pencereleme kayıpsız: train 1.352.579 + validation 171.964 = 1.524.543.

### 3.1 Kategori dağılımı (ham token)

| Kategori | Belge | Token | Pay | Ort. / Medyan uzunluk |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 202 | 420.167 | **27,56%** | 2080 / 2280 |
| english_other_languages | 258 | 401.814 | **26,36%** | 1557 / 1615 |
| science_technology | 184 | 364.909 | **23,94%** | 1983 / 2111 |
| technical_explanations | 107 | 165.108 | 10,83% | 1543 / 1862 |
| coding_programming | 95 | 101.045 | 6,63% | 1064 / **74** |
| **qa_chat** | **404** | **53.249** | **3,49%** | 132 / **77** |
| mathematics_logic | 91 | 18.251 | **1,20%** | 201 / 53 |

- **Sohbet + matematik toplamı korpusun %4,69'u.** Modelin "sohbet etme" ve
  "işlem yapma" davranışını öğreneceği veri neredeyse yok.
- **qa_chat**: assistant 33.781 token, user 10.673 token → assistant payı
  **%76,0**. Maskeleme doğru: kullanıcı turu loss dışı.
- **912 assistant cevabı** var; ortalama **19,1 kelime**, medyan **15 kelime**.
  Yani model "3–4 cümlelik genel cevap" kalıbından başka bir şey görmüyor.
- **Kodlama sohbeti bastırıyor mu?** Ham token olarak kod %6,63, sohbet %3,49.
  Ama örnekleme ağırlıklarıyla: kod **16%** (doğal payının **2,41×**'i), sohbet
  **20%** (doğal payının **5,73×**'i). Yani bu aşamada kod sohbeti **bastırmıyor**;
  tersine sohbet fazla örnekleniyor. Kodun asıl etkisi, 95 belgenin 35'inin
  1000 tokenı aşan uzun, sayı ve sembol yoğun teknik metin olmasıdır.

### 3.2 Etkin örnekleme

| Kategori | Ağırlık | Doğal pay | Ağırlık/doğal |
|---|---:|---:|---:|
| qa_chat | 0,20 | 3,49% | **5,73×** |
| mathematics_logic | 0,08 | 1,20% | **6,68×** |
| coding_programming | 0,16 | 6,63% | 2,41× |
| turkish_general_knowledge | 0,18 | 27,56% | 0,65× |
| science_technology | 0,16 | 23,94% | 0,67× |
| technical_explanations | 0,10 | 10,83% | 0,92× |
| english_other_languages | 0,12 | 26,36% | 0,46× |

### 3.3 Tekrarlar, bozuk kayıtlar, biçim

- **Tam yinelenen belge: 0.**
- **Yakın yinelenen: 4** (Jaccard 1,0). Hepsi matematikte **değişmeli
  varyant** çiftleri: "3 kitap × 5 raf" ↔ "5 kitap × 3 raf"; "günde 3 sayfa 6
  gün" ↔ "günde 6 sayfa 3 gün". İkisi train↔train, **ikisi train↔validation**.
  Yani validation, train'in permütasyonunu içeriyor: hafif sızıntı ve düşük
  çeşitlilik. Bozuk kayıt değil, ama şablon çeşitliliği zayıf.
- **JSON/biçim hatası: 0**; boş metin: 0; ayrıştırılamayan sohbet: 0.
- 1000 tokenı aşan **718 belge** pencereye bölünüyor (kayıp yok).
- Kodlama belgelerinin medyanı **74 token**, ortalaması **1064**: dağılım iki
  modlu (kısa snippet'ler + uzun eğitim metinleri). Bu, kod verisinin "saf kod"
  değil çoğunlukla **düz metin anlatım** olduğunu gösterir.

---

## 4. Tokenizer sorunları

Fingerprint: `2495c99f…`, vocab **248.077**, PAD 248044, BOS 248045, EOS 248046.
Altı örneğin **tamamı roundtrip True**, `U+FFFD` yok. Yani tokenizer "bozuk"
değil. Ama ölçülen üç zayıflık var:

| Metin | Token | Parçalanma |
|---|---:|---|
| `Selam, nasılsın?` | 8 | `Sel am , nas ı ls ın ?` |
| `Türkiye'nin başkenti Ankara'dır.` | 12 | `T ür kiye 'n in baş k enti Ankara 'd ır .` |
| `25 × 48 = 1200` | **12** | `2 5 ␣×␣ 4 8 ␣=␣ 1 2 0 0` |
| `def topla(a, b): return a + b` | 11 | `def to pla (a , b ): return a + b` |
| `Su molekülünün formülü H2O'dur.` | 12 | `Su mole kül ünün form ülü H 2 O 'd ur .` |
| `The cat is sleeping under the table.` | 8 | tam kelimeler |

1. **Sayılar rakam rakam tokenize ediliyor.** `1200` = 4 token, `25` = 2 token.
   Her aritmetik işlemi 8–12 tokenlık sembol dizisi hâline geliyor; modelin
   basamak taşımasını öğrenmesi için gereken örüntü örnekleri çok seyrek.
2. **Türkçe parçalanma**: 2,25–3,0 bayt/token; İngilizce 4,5. Aynı içerik
   Türkçede ~1,5–2× daha fazla token ve daha az bağlam demek.
3. **248K sözlük israfı**: sözlük devasa ama sayılar ve Türkçe ekler için
   birleşik token yok. Maliyet ödeniyor, fayda alınmıyor.
4. `×` işareti `" ␣×"` olarak boşlukla birleşiyor; `=` de `" ␣=␣"`. Matematik
   ifadelerinde token sınırları kararsız.

Bunlar **bozukluk değil, tasarım zayıflığıdır**; ancak matematik başarısızlığının
doğrudan teknik nedenlerinden biridir.

---

## 5. Eğitim / inference uyumsuzlukları

**Biçim uyumsuzluğu bulunmadı.** Kanıtlar:

| Kontrol | Sonuç |
|---|---|
| `Kullanıcı: Merhaba.\nEquinoxAI:` öneki eğitim metninin prefix'i mi? | **True** |
| `chat.py`'nin ürettiği tokenlar = `encode_prompt` tokenları | **True** |
| Prompt sonda boşlukla bitiyor mu? | **Hayır** (boşluk→rakam sorunu önlenmiş) |
| Prompt'ta BOS / PAD var mı? | **Hayır** (eğitimde de yok) |
| Prompt'ta EOS var mı? | **Hayır**; EOS yalnızca hedef sonunda |
| Hedef kuyruğu | `… , 30, 248046` = `"."` + EOS |
| Loss maskesi | 24 tokenda **11 keep** |
| Korunan metin | `"\n Merhaba! Nasılsın?"` (tam assistant gövdesi) |
| Maskelenen metin | `"Kullanıcı: Merhaba.EquinoxAI:"` |

Maske, tur yapısına göre karakter offset'leriyle üretiliyor; kullanıcı turu ve
`EquinoxAI:` etiketi hiçbir koşulda loss'a girmiyor. Her assistant turundan
sonra EOS hedefe ekleniyor ve loss'a giriyor.

**Tek gerçek fark (hata değil, tasarım):** eğitim pencerelerinin bir kısmı belge
ortasında başlar; inference ise her zaman `Kullanıcı:` ile başlar. Bu, modelin
bağlam başlangıcına duyarlılığını zayıflatabilir ama biçim kayması değildir.

Sonuç: **sorun format değil.** Format düzeltmek bu modeli konuşturamaz.

---

## 6. Soruya koşullama sonuçları

Beş soru, aynı checkpoint (`core_chat_best`, step 1000), eval modu, aynı
generation ayarları. İlk token dağılımı:

| Soru | Entropy (nats) | max prob | İlk 5 token (olasılık) |
|---|---:|---:|---|
| Selam | 6,900 | 4,03% | `Ev` .040, `\n` .031, `␣ı` .029, `Bir` .024, `Y` .020 |
| Türkiye'nin başkenti neresidir? | 6,972 | 6,41% | `Ev` .064, `␣ı` .032, `Y` .023, `Bir` .023, `Ol` .022 |
| Bir yılda kaç ay vardır? | 6,885 | 6,07% | `Ev` .061, `␣ı` .035, `Bir` .028, `Ol` .025, `Y` .025 |
| Python'da iki sayıyı toplayan fonksiyon yaz. | 6,901 | 3,49% | `Ev` .035, `\n` .033, `␣ı` .027, `Bir` .024, `\n\n` .023 |
| Su molekülünün formülü nedir? | 6,981 | 6,16% | `Ev` .062, `␣ı` .033, `Bir` .027, `Kı` .023, `Ol` .023 |

**Kosinüs benzerliği matrisi (son konum logitleri):**

|  | S1 | S2 | S3 | S4 | S5 |
|---|---:|---:|---:|---:|---:|
| S1 Selam | 1,000 | 0,99949 | 0,99938 | 0,99982 | 0,99944 |
| S2 Başkent | 0,99949 | 1,000 | 0,99984 | 0,99934 | 0,99990 |
| S3 Ay sayısı | 0,99938 | 0,99984 | 1,000 | 0,99925 | 0,99995 |
| S4 Python | 0,99982 | 0,99934 | 0,99925 | 1,000 | 0,99931 |
| S5 H2O | 0,99944 | 0,99990 | 0,99995 | 0,99931 | 1,000 |

Ortalama **0,99957**, min **0,99925**, max **0,99995**. Önceki rapordaki
"≈0,9999" bulgusu **doğrulandı**, hatta bu prompt setinde biraz daha düşük ama
aynı sonuç: soru, dağılımı anlamlı biçimde değiştirmiyor.

Ek kanıtlar:

- Entropy ~6,9 nats; tekdüze dağılım `ln(248077)=12,42` nats. Yani dağılım
  "kesin" değil, **çok yayvan**: etkin olarak ~`e^6,9 ≈ 992` aday arasında
  seçim yapıyor.
- Beş sorunun **ilk 10 token listesi neredeyse aynı**: `Ev`, `␣ı`, `Bir`, `Ol`,
  `Y`, `Kı`. Hepsi "Evet / Bir / Olur" gibi **konuşma dolgusu**; bilgi yok.
- İlk sıradaki token her zaman `" Ev"` (yani `"Evet"`). Greedy decoding'de
  çıktının `"Evet, ..."` diye başlaması bunu doğruluyor.
- **"Kısa bir alışkanlık" eğitim verisinde yok** (grep: 0 eşleşme). Yani bu,
  ezberlenmiş bir cevap değil; modelin tüm sorulara yakınsadığı **tek bir
  genel cevap önseli**.

Bu, klasik "context collapse" tablosudur: model dil modeli olarak çalışıyor
ama **koşullu** dil modeli olarak çalışmıyor.

---

## 7. Mimari ve parametre analizi

| Bileşen | Parametre | Pay |
|---|---:|---:|
| Gömme (`248077 × 512`, tied head) | **127.015.424** | **87,04%** |
| Attention (6 katman: qkv + out) | 6.303.744 | 4,32% |
| Feed-forward (6 × 512→2048→512) | 12.598.272 | 8,63% |
| LayerNorm | 13.312 | 0,01% |
| Output head (tied) | 0 (paylaşımlı) | 0% |
| **Toplam** | **145.930.752** | 100% |

**Transformer gövdesi: 18.915.328 parametre = toplamın %12,96'sı.**

Değerlendirme:

- 6 katman / 512 boyut / 8 kafa, 18,9M gövdeli bir model **küçük** bir modeldir.
  Bilgi hatırlama, çok adımlı aritmetik ve kod sentezi için tipik olarak bu
  ölçeğin çok üzeri gerekir.
- Gömme tablosu toplamın %87'si: eğitim sinyalinin büyük kısmı **seyrek**
  gömme satırlarını güncellemeye gidiyor; her adımda 248.077 sınıf üzerinde
  softmax var.
- Tekdüze dağılım kaybı `ln(248077) = 12,42` nats. Ölçülen macro loss 5,4548
  nats; yani model tekdüzeye göre 2,28× iyi, ama 248K sınıfın yarattığı
  "seyrelme" nedeniyle her token için öğrenilebilir sinyal küçük.
- Sözlüğün **%99'u** pratikte nadir tokenlardır; sık kullanılan Türkçe
  kelimeler ve sayılar bile parçalı. 248K sözlük, 1,5M tokenlık korpusla
  orantısız: ortalama her token için ~6 eğitim örneği düşüyor.

**Sonuç:** mimari "bozuk" değil; ama sözlük/gövde oranı yüzünden **etkin
kapasitesi 19M**, iddia edilen 146M değil.

---

## 8. Generation ayarlarının etkisi

Aynı 5 soru, aynı checkpoint, seed 1234, 80 token:

| Varyant | Tekrar (4-gram) | Rakam payı | EOS | Örnek çıktı (başkent sorusu) |
|---|---:|---:|---:|---|
| Greedy | **0,927** | 0,127 | **0/5** | `Evet, sonra sonra sonra…` (80 token, döngü) |
| T=0,5, k=40 | 0,000 | 0,000 | 4/5 | `Kısa bir alışkanlık ve birim ve kopya…` |
| T=0,8, k=20 | **0,004** | 0,000 | **5/5** | `Kısa bir sınıflar ve bir işe yay.` |
| T=0,8, k=40 (mevcut) | 0,032 | 0,035 | **5/5** | `Kısa bir alışkanlık yapmak ve işe yay.` |
| T=1,0, k=40 | 0,008 | 0,000 | 5/5 | `Kısa bir alışkanlık önemli. Özel olur.` |
| T=0,8, top-k kapalı | 0,016 | 0,044 | 4/5 | `Kısa bir ama yaşlayabilir. www.` |

Kontrol: `current_T0.8_k40` ile `T0.8_k40` **birebir aynı** çıktıyı verdi →
ölçüm deterministik (seed etkili), yani farklar ayarlardan geliyor.

Yorum:

- **Greedy felaket**: 4-gram tekrarı %92,7, EOS hiç gelmiyor, çıktı
  "sonra sonra" / "2, 2, 2" döngüsüne kilitleniyor. Modelin argmax yörüngesi
  döngüsel; bu, dağılımın sivri olmadığının ve en olası yolun çürük olduğunun
  kanıtı.
- **Örnekleme tekrarı çözüyor** (0,004–0,032) ve EOS'u getiriyor (5/5).
  Mevcut varsayılan (T=0,8, k=40) bu açıdan makul.
- **Ama hiçbir ayar anlamı değiştirmiyor**: yedi varyantın altısında da cevap
  "Kısa bir alışkanlık…" veya eşdeğeri. Yani decoding bir semptom yönetimi;
  kök neden değil.
- T=0,5 daha akıcı ama daha klişe; T=1,0 daha çeşitli ama daha dağınık.
  İstatistiksel olarak en iyi denge **T=0,8, k=20** (tekrar 0,004, EOS 5/5).
  Yine de bu yalnızca kozmetik bir iyileşmedir.

---

## 9. En kritik 5 kök neden

1. **Soruya koşullama çökmesi (en kritik).**
   Beş farklı soru için ilk-token logit kosinüsü 0,99957; ilk 10 token listesi
   aynı; top-1 her zaman `" Ev"`. Model soruyu ayırt etmiyor. Bu tek başına,
   diğer her şey mükemmel olsa bile sohbeti imkânsız kılar.

2. **Etkin kapasite 19M; sözlük/gövde oranı 87/13.**
   145,9M'un 127,0M'u gömme. 6 katman × 512 boyut, bilgi ve aritmetik için
   yetersiz. 248K sınıflı softmax sinyali seyreltiyor.

3. **Sohbet verisinin yokluğu ve sığlığı.**
   Korpusun %3,49'u sohbet, %1,20'si matematik. 912 assistant cevabının
   medyanı 15 kelime. Akıl yürütme, işlem adımları, kod örnekleri ve çok turlu
   diyalog neredeyse yok; model "kısa genel cevap" öğreniyor.

4. **Aşırı tekrar → mod çökmesi.**
   1000+400 adım ≈ 22,4M token; sohbet ağırlığıyla 912 cevap **~126 kez**
   görülüyor (matematik ~79 kez). Model ezberliyor ve tek bir açılış kalıbına
   yakınsıyor ("Kısa bir alışkanlık…"). Bu, veride olmayan bir cümlenin her
   soruya gelmesiyle kanıtlanıyor.

5. **Tokenizer'ın sayı ve Türkçe davranışı.**
   Sayılar rakam rakam (`1200` = 4 token), Türkçe 2,25–3,0 bayt/token.
   Aritmetik ve dil için gereken örüntüler seyreltilmiş ve pahalı hâle gelmiş.
   Format ve maske doğru olduğu için bu, "eğitim hattı hatası" değil,
   **tasarım kısıtı**.

Yardımcı neden: gerçek taban checkpoint'in **50 adımda** kalmış olması ve
raporlardaki `8241cbcc…` kimliğinin diskte bulunmaması; yani model zaten
tamamlanmamış bir Stage B'den devralındı.

---

## 10. Önceliklendirilmiş çözüm önerileri

Bu aşamada **uygulanmadı**; yalnızca öneridir.

**P0 — koşullamayı düzeltmeden hiçbir şey düzelmez**
1. Koşullama ölçütünü eğitim döngüsüne koy: farklı sorular için ilk-token
   kosinüsü < 0,90 olana kadar eğitim "başarılı" sayılmasın.
2. Sohbet oranını en az %30'a çıkar; cevapların medyanını 60+ kelimeye taşı;
   işlem adımlı matematik ve çalışan kod örnekleri ekle.
3. Aşırı tekrarı kes: sohbet verisini ≥300K token'a çıkar veya adım sayısını
   düşür; her cevabın ~126 kez görülmesini engelle.
4. Taban checkpoint'i doğrula: `8241cbcc…` dosyasını bul veya Stage B'yi
   yeniden üret; 50 adımlık dosyadan devam etmeyi bırak.

**P1 — kapasiteyi gerçekten artır**
5. Sözlüğü 32K–64K'ya indir (veya gömme boyutunu ayrıştır). Böylece gövdeye
   ayrılan parametre 19M'dan 60–100M'a çıkar; softmax maliyeti 4–8× düşer.
6. Sayıları birleşik token'lara kavuştur (`1200`, `48`, `25` tek token) ve
   Türkçe ekleri için BPE eğit; bu, aritmetiği doğrudan kolaylaştırır.

**P2 — ölçüm ve ürünleştirme**
7. Benchmark'ı "biçim" ve "anlam" olarak ayır; anlam testleri (başkent,
   aritmetik, kod, bağlam) ayrı raporlansın.
8. Varsayılan decoding'i T=0,8 / k=20 yap (tekrar 0,004, EOS 5/5); greedy'yi
   üretimde kullanma.
9. Validation'daki train permütasyonlarını (2 eşleşme) ayır; değerlendirme
   sızıntısını gider.

**P3 — daha büyük hedef (yalnızca P0–P1'den sonra anlamlı)**
10. 150–350M gövdeli, 32K sözlüklü, 100M+ tokenlı bir taban model; ardından
    bu hattın üzerine SFT. Mevcut 19M gövdeli modelle anlamlı sohbet
    beklenmemelidir.

---

## Ek: bu analizde değişmeyenler

- Hiçbir checkpoint yazılmadı/silinmedi; eğitim başlatılmadı.
- `model/model.py`, `config.py`, tokenizer dosyaları, dataset ve manifest
  değiştirilmedi.
- Yalnızca iki yeni dosya eklendi: `training/core_fix/root_cause.py` (ölçüm
  betiği) ve `training/core_fix/reports/ROOT_CAUSE_ANALYSIS.md` (+ otomatik
  `root_cause.json`).
