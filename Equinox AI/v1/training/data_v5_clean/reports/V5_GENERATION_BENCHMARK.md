# V5 Clean — Gerçek Generation Benchmark

Tarih: 2026-12-09 18:26 (+0300)
Süre: 413,7 s
Betik: `training/data_v5_build/benchmark_v5_clean.py`
Ham sonuç: `training/data_v5_clean/reports/V5_GENERATION_RESULTS.json`
Konsol: `training/data_v5_clean/reports/benchmark_console.log`

---

## 1. Sonuç — Tek Cümle

**21 testin hiçbiri geçmedi. Beş checkpoint da 0/21 aldı.** Eski model sabit bir
şablon cümle üretiyor; yeni modeller ise tekrar eden rakam dizileri üretiyor.
Bu cevaplar anlamsız olduğu için başarı sayılmadı.

---

## 2. Yöntem

| Alan | Değer |
|---|---|
| Test sayısı | 21 (18 konu başlığı) |
| Mod | `greedy` (temperature 1.0, top_k 1) ve `sampling` (T 0.7, top_k 40) |
| Seed | 1234 (her model ve mod için aynı) |
| Maksimum yeni token | 96 |
| Model sayısı | 5 |
| Toplam üretim | 5 × 2 × 21 = 210 |
| Validation | Aynı 5 model, kategori başına 100 pencere (temiz validation) |

Doğrulama kategoriye özeldir; sadece kelime aramasına güvenmez:

- Matematik: cevaptaki sayı beklenen değere eşit mi (`check_number`).
- Python: kod `ast` ile ayrıştırılır, `exec` ile çalıştırılır, `f(2,3) == 5` aranır.
- JavaScript: kod `node` ile gerçekten çalıştırılır, `f(2,3) == 5` aranır.
- Çeviri: üç anlam grubu + dil oranı.
- Özet: konu var mı, 45 kelime sınırı, kaynağı kopyalamıyor mu.
- Ölçütler: boş cevap, sabit şablon, istemi yankılama → doğrudan `fail`.
- 4-gram tekrar oranı ve EOS durumu ayrıca kaydedilir.

Durumlar: `pass` = geçti, `partial` = kısmi, `fail` = kaldı.

---

## 3. Genel Tablo

| Model | Mod | Geçti | Kısmi | Kaldı | Benzersiz | Tekrarlı | EOS | Şablon | Geçersiz kod | Ort. token | Ort. süre |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eski 1000 Step | greedy | 0 | 4 | 17 | 7 | 14 | 21/21 | 14 | 1 | 13,8 | 0,136 s |
| Eski 1000 Step | sampling | 0 | 4 | 17 | 8 | 13 | 21/21 | 12 | 1 | 14,5 | 0,114 s |
| Yeni 100 Step | greedy | 0 | 0 | 21 | 4 | 17 | 19/21 | 0 | 1 | 12,8 | 0,122 s |
| Yeni 100 Step | sampling | 0 | 0 | 21 | 1 | 20 | 21/21 | 0 | 1 | 5,0 | 0,045 s |
| Yeni 200 Step | greedy | 0 | 1 | 20 | 3 | 18 | 0/21 | 0 | 1 | 96,0 | 0,828 s |
| Yeni 200 Step | sampling | 0 | 0 | 21 | 7 | 14 | 21/21 | 0 | 1 | 16,7 | 0,124 s |
| Yeni 300 Step | greedy | 0 | 4 | 17 | 14 | 7 | 9/21 | 0 | 2 | 72,6 | 0,621 s |
| Yeni 300 Step | sampling | 0 | 0 | 21 | 6 | 15 | 21/21 | 0 | 2 | 7,7 | 0,056 s |
| Yeni Best | greedy | 0 | 4 | 17 | 14 | 7 | 9/21 | 0 | 2 | 72,6 | 0,622 s |
| Yeni Best | sampling | 0 | 0 | 21 | 6 | 15 | 21/21 | 0 | 2 | 7,7 | 0,057 s |

`Yeni Best` ile `Yeni 300 Step` sayıları birebir aynı; iki dosya da step 300
ağırlıklarını taşır.

---

## 4. Greedy — Test Bazında

| # | Test | Eski 1000 | Yeni 100 | Yeni 200 | Yeni 300 | Yeni Best |
|---:|---|---|---|---|---|---|
| 1 | turkish_general | fail | fail | fail | fail | fail |
| 2 | capital | fail | fail | fail | fail | fail |
| 3 | math_add | partial | fail | fail | partial | partial |
| 4 | math_mul | partial | fail | fail | partial | partial |
| 5 | math_equation | partial | fail | fail | partial | partial |
| 6 | python_function | partial | fail | fail | fail (geçersiz kod) | fail (geçersiz kod) |
| 7 | python_debug | fail | fail | fail | fail | fail |
| 8 | javascript_function | fail (geçersiz kod) | fail | fail | fail (geçersiz kod) | fail (geçersiz kod) |
| 9 | science_water | fail | fail | fail | fail | fail |
| 10 | physics | fail | fail | fail | fail | fail |
| 11 | chemistry | fail | fail | fail | fail | fail |
| 12 | biology | fail | fail | fail | fail | fail |
| 13 | translation_en_tr | fail | fail | fail | fail | fail |
| 14 | translation_tr_en | fail | fail | fail | fail | fail |
| 15 | instruction | fail | fail | fail | fail | fail |
| 16 | summary | fail | fail | fail | fail | fail |
| 17 | technical | fail | fail | fail | fail | fail |
| 18 | context | fail | fail | fail | fail | fail |
| 19 | repetition | fail | fail | fail | fail | fail |
| 20 | completion | fail | partial | partial | partial | partial |
| 21 | honesty | fail | fail | fail | fail | fail |

Sampling modunda yalnızca **Eski 1000 Step** 4 kısmi sonuç aldı
(math_add, math_mul, math_equation, python_function); diğer tüm sonuçlar `fail`.

---

## 5. İlk Token Dağılımı (en sık 5)

| Model | Mod | İlk tokenlar |
|---|---|---|
| Eski 1000 Step | greedy | `Tab` 14, `<220>` 5, `def` 2 |
| Eski 1000 Step | sampling | `Tab` 13, `<220>` 5, `def` 3 |
| Yeni 100 Step | greedy | `<220>` 21 |
| Yeni 100 Step | sampling | `<220>` 21 |
| Yeni 200 Step | greedy | `<220>` 16, `def` 3, `<198>` 2 |
| Yeni 200 Step | sampling | `<220>` 11, `def` 8, `<198>` 2 |
| Yeni 300 Step | greedy | `C` 10, `<220>` 9, `def` 2 |
| Yeni 300 Step | sampling | `I` 14, `<220>` 5, `def` 2 |

`<220>` / `<198>` token'ları tek başına anlamlı metin üretmiyor. 100. step modeli
21 testin 21'inde aynı token ile başladı; bu, modelin istemi ayırt etmediğini gösterir.

---

## 6. Örnek Çıktılar (greedy, gerçek)

| Model | İstem | Çıktı |
|---|---|---|
| Eski 1000 | Türkiye'nin başkenti neresidir? | `Tabii, bunu yapabilirim. İşlem tamamlandı.` |
| Eski 1000 | 17 + 26 kaçtır? | `48 + 10 = 1.` |
| Eski 1000 | Python'da iki sayının toplamı... | `def bubble_sort(n):\n    return n\n...` |
| Yeni 100 | 17 + 26 kaçtır? | `111 1 1 1 111111 1 1 1 ...` (96 token) |
| Yeni 200 | Merhaba, nasılsın? | `111111...` (96 token) |
| Yeni 300 | Türkiye'nin başkenti neresidir? | `111111...` (96 token) |
| Yeni 300 | 17 + 26 kaçtır? | `1 = 1 = 33333333333 = 3 = 3 = 3 = 1 = 3.` |
| Yeni 300 | Python toplam fonksiyonu | `def carp_22222...` (geçersiz kod) |

Bu çıktılar hiçbir testte doğru cevap sayılmadı. Benchmark bunları `fail`
olarak işaretledi; sonuç gizlenmedi.

---

## 7. Validation — Aynı Koşullarda

| Model | Assistant answer loss | Assistant acc | Assistant makro loss | All-token makro loss |
|---|---:|---:|---:|---:|
| Eski 1000 Step | 10,6379 | 10,73% | 9,6375 | 10,5935 |
| Yeni 100 Step | 8,3850 | 12,89% | 7,9138 | 8,9053 |
| Yeni 200 Step | 6,1456 | 17,89% | 5,4704 | 6,8393 |
| Yeni 300 Step | 5,5253 | 26,00% | 4,7919 | 6,2006 |
| Yeni Best | 5,5253 | 26,00% | 4,7919 | 6,2006 |

Yeni 300 modeli, eski modele göre makro answer loss'ta %50,3 daha iyi
(9,6375 → 4,7919). Yine de bu iyi loss, iyi metin üretimine dönüşmedi.

**Uyarı:** Eski model V5 orijinal verisiyle eğitildi. O veri bu temiz validation
setinin bir bölümünü içerir. Bu yüzden eski modelin validation sonucu iyimser
olabilir; tablo mutlak karşılaştırma değildir. Buna rağmen eski model burada
daha kötü çıktı; bu, eski modelin gerçekten zayıf olduğunu gösterir.

---

## 8. Neden 0/21?

1. **Model çok az veri gördü.** 300 step × 16.000 token = 4,8M token. Bu ölçek,
   146M parametreli bir model için çok küçüktür.
2. **Dağılım dengesiz.** Matematik payı %44,8. Model sayı ve `=` kalıplarına
   aşırı uydu. Çıktıların çoğu rakam dizisi.
3. **Tekrar cezası yok.** Benchmark `repetition_penalty` ve `no_repeat_ngram_size`
   kullanmaz (adil karşılaştırma için). Model tekrarı kendi başına kırmayı
   öğrenmedi.
4. **EOS öğrenimi zayıf.** 300. step greedy modunda 21 testin yalnızca 9'unda EOS
   geldi; 12 cevap 96 token sınırında kesildi.
5. **Eski model şablon üretti.** 21 testin 14'ünde aynı cümle: "Tabii, bunu
   yapabilirim. İşlem tamamlandı." Bu, ezberlenmiş bir kalıptır.

---

## 9. Yorum ve Sınırlar

- Bu benchmark 21 testlidir. Küçük bir settir; yine de sonuç açıktır: hiçbir
  model kullanılabilir cevap üretmedi.
- `partial` sonuçlar başarı değildir; raporda ayrı tutuldu.
- Greedy ve sampling ayrı raporlandı; ikisi de aynı sonucu verdi.
- Benchmark gerçek kod çalıştırır (Python `exec`, JavaScript `node`). Bu yüzden
  "kod çalışıyor" iddiası ölçülmüştür, tahmin değildir.
