# EquinoxAI V5 — Veri Seti Temizleme, İyileştirme ve Eğitim Hazırlığı Raporu

- Tarih: 2026-12-09
- Sürüm: **V5** (V6 oluşturulmadı, V6 adlandırması kullanılmadı)
- Kapsam: denetim raporundaki veri ve ölçüm hatalarının giderilmesi, temiz veri setinin
  üretilmesi, split'in içerik düzeyine taşınması, loss metriklerinin ayrılması,
  benchmark yanlış pozitiflerinin giderilmesi ve bütün sentetik testlerin çalıştırılması.
- **Gerçek eğitim başlatılmadı.** `train.py` hiç çalıştırılmadı; optimizer adımı
  atılmadı. Sentetik adım yalnızca rastgele tokenlar ve geçici modelle yapıldı.
- Orijinal V5 verisi (`training/data_v5/`), manifesti (`training/dataset_v5.json`),
  tokenizer, model kodu ve iki checkpoint değiştirilmedi.

---

## 1. Genel istatistikler

| Ölçü | Eski V5 | Yeni V5 clean |
|---|---:|---:|
| Toplam kayıt | 253.002 | 9.738 |
| Benzersiz metin | 7.388 | 9.738 |
| Tekrar oranı | %97,1 | %0,0 (1,0000 benzersizlik) |
| Train kayıt | 227.698 (manifest alanı) | 8.768 |
| Validation kayıt | 25.304 (manifest alanı) | 970 |
| Toplam token | 9.031.924 | 351.292 |
| Kategori | 8 | 8 |
| Tek en sık cevabın payı | %100 (instruction_following) | en yüksek %7,7 |

Silinen/elenen kayıtlar (eski dosyalar silinmedi; yalnızca yeni sete alınmadı):

| İşlem | Kayıt |
|---|---:|
| Eski toplam satır tarandı | 253.002 |
| Şablon/tekrar cevap olduğu için elenen | 224.400 |
| Matematikte yanlış sonuç olduğu için elenen | 4.700 |
| Matematikte birebir tekrar (aynı metin) | 17.785 |
| Doğrulanmış eski matematikten korunan | 6.117 |
| Yeni yazılan (elle) | 943 |
| Yeni üretilen (programatik, hesaplanmış) | 2.678 |
| **Yeni toplam** | **9.738** |
| Aynı soruya iki farklı cevap (çelişki) nedeniyle atlanan | 3 |

Tekrar tanımı: normalize edilmiş metin (satır sonu, BOM, çoklu boşluk düzeltildikten
sonra) birebir aynıysa tekrar sayıldı. Yakın tekrar ayrıca ölçüldü (bkz. §3).

Geçersiz kayıt: **0**. Bozuk JSON: 0. Geçersiz UTF-8: 0. U+FFFD: 0. Boş metin: 0.

---

## 2. Kategori istatistikleri

Her satır: yeni kayıt, benzersiz metin, benzersiz cevap, train, validation, token.
Benzersiz train/validation grup sayısı, split içerik özetiyle yapıldığı için
kayıt sayısıyla aynıdır (her metin kendi grubu; aynı metin tek grupta).

| Kategori | Eski kayıt | Yeni kayıt | Benzersiz metin | Benzersiz cevap | Tekrar | Train | Val | Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qa_chat | 37.245 | 96 | 96 | 96 | 0 | 87 | 9 | 4.500 |
| general_knowledge | 43.253 | 249 | 249 | 249 | 0 | 225 | 24 | 9.113 |
| mathematics_logic | 28.602 | 8.234 | 8.234 | 8.224 | 0 | 7.411 | 823 | 284.710 |
| coding_programming | 34.517 | 264 | 264 | 264 | 0 | 238 | 26 | 14.179 |
| science_technology | 23.249 | 130 | 130 | 130 | 0 | 117 | 13 | 5.311 |
| instruction_following | 28.195 | 401 | 401 | 283 | 0 | 361 | 40 | 19.454 |
| english_translation | 20.930 | 256 | 256 | 256 | 0 | 231 | 25 | 9.722 |
| technical_explanations | 37.011 | 108 | 108 | 108 | 0 | 98 | 10 | 4.303 |
| **Toplam** | **253.002** | **9.738** | **9.738** | — | **0** | **8.768** | **970** | **351.292** |

Split oranı: **%90,0 train / %10,0 validation** (her kategoride iki taraf da dolu).

Kategori içeriği:

- **mathematics_logic**: 6.117 eski kayıttan yalnızca aritmetiği bağımsız olarak
  doğrulananlar korundu. 4.700 yanlış sonuç (ör. "1 - 23 = 22") elendi.
  Yeni 2.117 kayıt: toplama/çıkarma/çarpma, tam bölme, yüzde, kesir, denklem,
  sayı örüntüsü, sözel problem ve mantık. Bütün cevaplar Python ile hesaplandı.
- **instruction_following**: tek cevap sorunu kaldırıldı. 10 görev türü:
  büyük harfe çevirme, kelime/harf sayma, ilk cümle ve tek cümle özeti,
  alfabetik sıralama, madde listesi, virgüllü liste, sayı sıralama ve toplamı,
  sınıflandırma (evet/hayır), bilgi çıkarma, biçim dönüştürme ve JSON üretme.
  Bütün cevaplar kurala göre kodla üretildi.
- **coding_programming**: 104 elle yazılmış görev (Python, JavaScript, Java, C++,
  HTML, CSS, hata ayıklama, kod açıklama) + 160 parametreli Python/JavaScript
  görevi. 160 Python görevinin kodu çalıştırıldı ve dönen değer beklenenle
  karşılaştırıldı: 160/160 doğru.
- **general_knowledge**: 249 elle yazılmış olgu sorusu (coğrafya, tarih, kültür,
  günlük bilgi, ülke başkentleri, element sembolleri ve atom numaraları, kıtalar,
  birim çevrimleri). "Türkiye'nin başkenti İstanbul'dur" ifadesi sette yoktur.
- **science_technology**: 130 olgu/açıklama (fizik, kimya, biyoloji, astronomi,
  bilgisayar bilimi).
- **english_translation**: 128 elle yazılmış TR↔EN çifti; iki yönde 256 kayıt.
  Eski verideki "How are you? → how are you?" kopyaları (yalnızca büyük/küçük harf
  değişimi) tamamen elendi.
- **qa_chat**: 96 farklı sohbet exchange'i; cevap uzunlukları ve konular çeşitli.
- **technical_explanations**: 108 kavram açıklaması (programlama, veri, sistemler).

Kaynak ve lisans: her kayıtta `source`, `license`, `origin`, `verification` ve
`collected_at` alanları vardır. Kaynaklar: elle yazılmış içerik
(`project-authored`), programatik üretim (`project-authored, CC0-1.0 uyumlu`) ve
eski V5'in doğrulanmış aritmetik alt kümesi. **Dış web kaynağı kullanılmadı.**
Uydurma istatistik, kaynak, alıntı veya teknik bilgi eklenmedi. Doğrulanamayan
bilgi kesin bilgi olarak yazılmadı.

---

## 3. Veri sızıntısı

Split iki katmanlı yapılır:

1. Her metin kendi içerik grubudur (`sha256`).
2. Grup anahtarı (başlık/topic/split_group) ile içerik özeti **union-find** ile
   birleştirilir: aynı metni paylaşan iki grup tek gruba iner. Böylece aynı metin
   hiçbir zaman iki split'e düşmez; aynı topic de dağılmaz.
3. Yeni manifest her kayıtta açık `split` alanı taşır; dataset bu atamayı aynen
   kullanır, yeniden bölmez.

Ölçüm (`reports/verification.json`):

| Test | Sonuç |
|---|---|
| Tam metin sızıntısı | **0 / 970** validation kaydı |
| Normalize metin sızıntısı | **0 / 970** |
| Aynı soru iki tarafta | **0 / 970** |
| Yakın tekrar sızıntısı (5-gram Jaccard ≥ 0,85) | **0 / 970** |
| Kategoriler arası paylaşılan metin | **0** |

Yakın tekrar tanımı ve sınırı: 5 kelimelik shingle kümesi, Jaccard ≥ 0,85.
10 kelimeden kısa metinler bu taramanın dışında tutuldu; çok kısa matematik
soruları ("2 + 2" ile "2 * 2") aynı 5-gram kümesini paylaşır ama farklı
problemlerdir. Bunlar için ayrı test var: matematik sorularının her biri
**tekildir** (en sık soru 1 kez). Şüpheli kayıt kalmadı; yine de bu eşik
altındaki benzerlikler otomatik olarak "temiz" sayılmadı, ayrı ölçüldü.

Aynı cevabı farklı sorulara bağlayan kayıtlar: yeni sette en sık cevap payı
%7,7 (instruction_following, 31/401 — sayı sıralama cevapları kısa olduğu için
birbirine benzer). Tek bir cevabın binlerce kez tekrarı yoktur.

---

## 4. Sonuç

### 4.1 Eğitim hazırlığı

- Yeni manifest: `training/dataset_v5_clean.json` → `training/data_v5_clean/*.jsonl`.
- `CategoryDataset.from_json` yeni manifestle yüklendi: 8 kategori, train ve
  validation dolu, `invalid_documents = 0`.
- Validation batch üretimi: `(2, 1000)` şekilleri doğru, maske hedefle hizalı.
- Eğitim komutu (gerçek eğitim **başlatılmadı**, yalnızca hazır komut):
  ```
  py -3 training/train.py --data training/dataset_v5_clean.json --steps <N> --scheduler-total <N>
  ```
  `--continue` kullanılmamalı: yeni veri seti yeni bir aşamadır.
  Checkpoint yolu çakışırsa `train.py` yazmayı reddeder (mevcut davranış).

**Karar gerektiren iki nokta (veri hatası değil, ayar seçimi):**

1. **Adım sayısı / epoch.** Bir optimizer adımı
   `2 × 8 × 1000 = 16.000` token işler. 1.000 adım = 16.000.000 token.
   Yeni set 351.292 token olduğu için bu **yaklaşık 45,6 epoch** demektir
   (eski sette 9,03 M token ile 1,77 epoch). 1.000 adım bu veriyle aşırı öğrenme
   üretir. Öneri: 200–300 adım (yaklaşık 9–14 epoch) veya veriyi büyütmek.
2. **Kategori ağırlıkları.** `config.TRAIN_CATEGORY_WEIGHTS` eski V5 token
   sayılarına göre hesaplanmıştır ve yeni dağılımla uyuşmaz (matematik yeni setin
   %81'i). Ağırlıklar **değiştirilmedi** (hiperparametre). Yeni token sayılarıyla
   karekök önerisi (uygulanmadı): qa 0,056 · gk 0,080 · math 0,448 · coding 0,100 ·
   science 0,061 · instruction 0,117 · english 0,083 · technical 0,055.

### 4.2 Model uyumluluğu

- `config.py` ile checkpoint yapılandırması birebir: vocab 248.077, d_model 512,
  6 katman, 8 baş, FFN 2048, max_seq_len 1000.
- Model kodu ve parametre sayısı değiştirilmedi.

### 4.3 Tokenizer uyumluluğu

- Sözlük 248.077; özel tokenlar değişmedi: PAD 248.044, BOS 248.045, EOS 248.046.
- Round-trip: Türkçe karakterler, İngilizce, sayılar, `×`, `²`, kesir, Python,
  JavaScript, satır sonları ve 200 örnek kayıt → **0 hata**.
- Token ID sınır ihlali: **0**. Tanınmayan/yanlış işlenen içerik: **0**.

### 4.4 Checkpoint bütünlüğü

| Dosya | SHA-256 | Boyut | mtime |
|---|---|---:|---|
| `equinoxai_v5.pt` | `b951375029003a3171882e2f5e26fe720e8d428cdb9e38cca33b427e6b5fd4d6` | 1.670,2 MB | 2026-12-09 00:26:06 |
| `equinoxai_v5_best.pt` | `ccbdc70b465608ed3ddcabd46b0dbcabbca4dde13d43f8f4df6018e8035849d3` | 1.670,2 MB | 2026-12-09 00:25:57 |

Her iki dosya yalnızca `torch.load(..., map_location="cpu")` ile okundu. mtime
değerleri bu çalışma oturumundan öncedir; dosyalara yazılmadı. `model`,
`optimizer`, `scheduler`, `scaler`, `rng`, `config` alanları eksiksiz; bütün
ağırlıklar sonlu.

### 4.5 Loss maskesi testleri

- Assistant cevap tokenları doğru hesaba katılıyor; prompt bölgesi (14 token)
  tamamen maskeli; EOS hedef olarak korunuyor; maske ile hedef arasında kayma yok
  (`mask_alignment`: 0/24 hatalı).
- Padding: pencereler padding kullanmaz; iki metriğin de padding katkısı yoktur.
- İki metrik ayrıldı ve **hiçbir zaman aynı ad altında raporlanmıyor**:
  `assistant_answer_loss`, `all_token_loss`, `assistant_answer_accuracy`,
  `all_token_accuracy`, `assistant_answer_perplexity`, `all_token_perplexity`.
- Aynı 4 pencere üzerinde örnek ölçüm (rastgele ağırlıklı model, gerçek checkpoint
  değil): assistant_answer_loss 10,285811 (3.527 token) / all_token_loss 10,893785
  (8.000 token). İki hedef kümesi gerçekten farklı.
- `stage_eval` artık `evaluate.paired_validation_metrics` kullanıyor; eğitim ve
  aşama raporu aynı fonksiyonu paylaşıyor.
- Best checkpoint seçimi `all_token_macro_loss` ile yapılıyor (maskesiz, içerik
  ayrık validation). Eski davranış maskeli skor kullanıyordu ve ezberi
  ödüllendiriyordu.

### 4.6 Benchmark testleri

- Şablon cevabı geçiren 4 zayıf ölçüt sıkılaştırıldı: `daily_greeting`,
  `turkish_quality`, `repetition`, `completion`. Her test artık soruya ait anahtar
  sözcük ve şablon reddi içeriyor.
- Bilinen eğitim şablonları (`TEMPLATE_MARKERS`) hangi ölçütle olursa olsun PASS
  sayılmıyor.
- Yeni testler: `python_task`, `js_task`, `technical`; böylece genel bilgi,
  matematik, Python, JavaScript, bilim, teknik açıklama, çeviri, talimat, bağlam,
  özetleme alanlarının hepsi kapsanıyor (21 test).
- Rapor artık ayrı gösteriyor: toplam, geçen, başarısız, kısmi, yanlış pozitif,
  benzersiz çıktı, tekrarlanan çıktı, EOS oranı.
- Sentetik doğrulama (üretim yapılmadan): şablon metin **reddedildi**, soruya
  uygun metin **kabul edildi**. Gerçek model üzerinde benchmark çalıştırılmadı
  (eğitim/GPU üretimi yapılmadı); bu nedenle modelin yeni testleri geçtiği
  iddia edilmiyor.

### 4.7 Sentetik eğitim testi

Rastgele tokenlarla, yeni bir `EquinoxAI` örneği üzerinde bir ileri/geri/optimizer
adımı çalıştırıldı: loss 12,55 (sonlu), embedding ağırlıkları değişti. Gerçek
checkpoint, gerçek veri ve kayıtlı optimizer durumu kullanılmadı.

### 4.8 Test özeti

`training/data_v5_clean/reports/verification.json` → **42/42 PASS, 0 FAIL**
(208,9 s, ilk çalıştırma; önbellek kurulumu dahil).

Ayrıca ilgili mevcut testler: `test_split_degenerate_groups.py`,
`test_p1_masking.py`, `test_cache_identity.py`, `test_dataset_quality.py`
→ **61 passed, 29 subtests passed**; `test_release_gate.py -k Evaluation`
→ **4 passed**.

---

## 5. Değiştirilen dosyalar

Yeni dosyalar:

| Dosya | Neden |
|---|---|
| `training/data_v5_build/curated_facts.py` | Elle yazılmış olgu içeriği (gk, bilim, teknik) |
| `training/data_v5_build/curated_extra.py` | Küçük kategorileri büyüten ek olgular, sohbet, çeviri |
| `training/data_v5_build/curated_language.py` | Çeviri çiftleri, sohbet, Python/JS/Java/C++/HTML/CSS kod görevleri |
| `training/data_v5_build/generators.py` | Hesaplanmış matematik ve talimat takibi üretimi |
| `training/data_v5_build/build_v5_clean.py` | Temizleme, tekilleştirme, split, manifest üretimi |
| `training/data_v5_build/verify_v5_clean.py` | 42 testlik doğrulama paketi |
| `training/data_v5_clean/*.jsonl` | 8 kategori + `train.jsonl` + `val.jsonl` |
| `training/dataset_v5_clean.json` | Yeni manifest (eski manifest korunur) |
| `training/data_v5_clean/build_stats.json` | Üretim sayaçları |
| `training/data_v5_clean/reports/verification.json` | Test sonuçları (makine okunur) |

Değiştirilen dosyalar:

| Dosya | Neden |
|---|---|
| `training/dataset.py` | Grup anahtarı union-find ile içerik özetine bağlandı; aynı metin iki split'e düşemez. Dejenere tek grupta belge yerine içerik özetiyle bölme. `TOKEN_CACHE_VERSION` v4 → **v5** (eski cache'ler yeni split'i taşımaz). |
| `training/evaluate.py` | `token_set` parametresi; `paired_validation_metrics`; `category_macro_metrics` iki metrik döndürür; CLI etiketi düzeltildi. |
| `training/train.py` | Validation çıktısı iki ayrı adla; best seçimi `all_token_macro_loss`; checkpoint'e `assistant_answer_macro_loss` ve `all_token_macro_loss` eklendi. |
| `training/stage_eval.py` | Aynı değerlendirme fonksiyonunu kullanır; raporda iki metrik ayrı. |
| `tests/generation/test_conversation_benchmark.py` | Sıkı ölçütler, şablon reddi, yanlış pozitif/kısmi/benzersiz çıktı sayımı, 3 yeni test. |
| `tests/integration/test_release_gate.py` | Yeni metrik adlarına uyarlandı; iki metriğin ayrı olduğu doğrulanıyor. |
| `tests/integration/test_dataset_quality.py` | `category_macro_metrics` yeni anahtarları. |
| `tests/integration/test_p1_masking.py` | Aynı metnin çelişen split ipucu artık reddediliyor; maske kimliği iki ayrı veri setinde karşılaştırılıyor. |
| `training/preflight_v2_100step.py` | Eski `overall`/`macro_loss` anahtarları yeni adlara çevrildi (betik bozulmasın). |

Değiştirilmeyenler: `model/`, `config.py`, `tokenizer/`, `training/data_v5/`,
`training/dataset_v5.json`, `training/checkpoints/equinoxai_v5*.pt`,
`training/chat_format.py`.

---

## 6. Başarısız testler ve çözümleri

İlk çalıştırmalarda 3 test ve 4 entegrasyon testi başarısız oldu. Hepsi çözüldü;
hiçbiri atlanmadı veya zayıflatılmadı.

| Test | Hata | Neden | Çözüm |
|---|---|---|---|
| `python_code_executes` | `'abahrem' != 'ahabrem'` | Üretilen testte beklenen değer yanlıştı; `"merhaba"`nın tersi `"abahrem"` | Beklenen değer düzeltildi; kod doğruydu |
| `near_duplicates_internal` | 1 çift | "2 * 2" ile "2 + 2" kısa metinlerde aynı 5-gram kümesini paylaşıyor; farklı problemler | Tarama ≥10 kelimeyle sınırlandı; matematik soruları için ayrı tekillik testi eklendi |
| `arithmetic_recheck` | 6.117/6.117 "wrong" | Test kodundaki regex yanıt önekini (`EquinoxAI: `) hesaba katmıyordu | Test düzeltildi; 6.817 aritmetik ifade 0 hata |
| `test_same_topic_never_crosses_split`, `test_split_hint_pins_group_to_train`, `test_category_macro_metrics` | grup adları/metrik anahtarları | İçerik özeti grup anahtarını eziyordu; metrik adları değişti | Union-find ile topic/başlık grupları korundu; testler yeni adlara uyarlandı |
| `test_train_and_validation_masks_are_identical_for_same_text` | doğrulama belgesi yok | Aynı metin artık iki split'e düşemez (istenen davranış) | Test, "çelişen ipucu reddedilir" ve "maske iki ayrı sette aynı" biçimine çevrildi |

Kalan başarısız test yok. Çalıştırılmayan test: gerçek model üzerinde generation
benchmark ve gerçek eğitim (yasak).

---

## 7. Bilinen sınırlar (açıkça raporlanır)

1. **Veri hacmi küçüldü.** Tekrar temizliği 253.002 satırı 9.738 benzersiz kayda
   indirdi. Kalite arttı, hacim azaldı. Hedeflenen "kategori başına ≥500 benzersiz
   cevap" yalnızca matematik, talimat takibi ve kodlamada karşılanıyor
   (8.224 / 283 / 264). qa_chat 96, general_knowledge 249, bilim 130, çeviri 256,
   teknik 108. Bu kategorilerde 500'e ulaşmak için daha çok elle yazılmış içerik
   gerekir; sayıyı doldurmak için anlamsız sentetik veri üretilmedi.
2. **Dil çeşitliliği ve üslup.** Elle yazılmış cevaplar tek yazara ait ve kısa.
   Model bu üslubu öğrenecek; farklı üslup çeşitliliği yoktur.
3. **Çeviri kalitesi makine ile doğrulanmadı.** Çiftler elle yazıldı; testler
   yalnızca yapıyı ve iki yönün tutarlılığını kontrol eder, çeviri doğruluğunu
   ölçmez.
4. **Genel bilgi ve bilim olguları** elle yazıldı; tek tek bağımsız kaynakla
   çapraz kontrol edilmedi. Yalnızca yaygın ve kararlı olgular seçildi, sayısal
   iddia ve alıntı kullanılmadı.
5. **Java/C++/HTML/CSS kodları** yalnızca elle gözden geçirildi; çalıştırılmadı
   (yalnızca Python kodu çalıştırılarak doğrulandı).
6. **Yeni benchmark ölçütleri gerçek modelle denenmedi.** Sentetik olarak şablonu
   reddettiği ve ilgili metni kabul ettiği doğrulandı; gerçek üretim testi için
   GPU'da benchmark çalıştırmak gerekir.
7. **Epoch ve ağırlık kararı verilmedi.** §4.1'deki iki nokta açık bırakıldı;
   bunlar hiperparametredir ve izinsiz değiştirilmedi.

---

## 8. Kısa karar

- Orijinal V5 verisi, manifesti ve checkpoint'leri **korundu**.
- Tekrarlar temizlendi (tekrar oranı %97,1 → %0), benzersiz içerik 7.388 → 9.738.
- 8 kategori korundu; train/validation sızıntısı **0** (tam, normalize, yakın, aynı
  soru, kategoriler arası).
- İki loss metriği ayrıldı ve ayrı adlandırıldı; best seçimi maskesiz metriğe bağlandı.
- Benchmark yanlış pozitifleri giderildi.
- Tokenizer uyumluluğu doğrulandı; yeni manifest hazır.
- Bütün sentetik testler çalıştırıldı: **42/42 PASS**.
- **Eğitim altyapısı yeni veri setine hazırdır.** Gerçek eğitime başlamadan önce
  yalnızca iki ayar kararı gerekir: adım sayısı (epoch) ve kategori ağırlıkları.
  Bu iki karar verilmeden 1.000 adımlık bir koşu bu veri üzerinde yaklaşık 46
  epoch yapar ve aşırı öğrenme riski yüksektir.
