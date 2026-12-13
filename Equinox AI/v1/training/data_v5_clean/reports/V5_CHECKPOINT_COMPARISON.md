# V5 Checkpoint Karşılaştırması — Eski 1000 Step vs Yeni Clean 300

Tarih: 2026-12-09
Kaynaklar: `V5_TRAINING_METRICS.json`, `V5_GENERATION_RESULTS.json`,
`train_300_console.log`, `checkpoint_baseline.json`

---

## 1. Checkpoint Kimlikleri

| Model | Dosya | Step | Boyut (bayt) | SHA-256 | Eğitim verisi |
|---|---|---:|---:|---|---|
| Eski | `equinoxai_v5.pt` | 1000 | 1.751.285.635 | `b951375029003a3171882e2f5e26fe720e8d428cdb9e38cca33b427e6b5fd4d6` | V5 orijinal (ham) |
| Eski best | `equinoxai_v5_best.pt` | 1000 | 1.751.287.175 | `ccbdc70b465608ed3ddcabd46b0dbcabbca4dde13d43f8f4df6018e8035849d3` | V5 orijinal (ham) |
| Yeni 100 | `equinoxai_v5_clean_100.pt` | 100 | 1.751.288.907 | `8b9135f0f53b86d6e5f1b29d2ab830bca4e6276c8fc14b0a2df0ac6059912da6` | Temiz V5 |
| Yeni 200 | `equinoxai_v5_clean_200.pt` | 200 | 1.751.288.907 | `acea78e69f813d1ccfb46100a82077342b19a240543a6bdbffeed88432ad5ea5` | Temiz V5 |
| Yeni 300 | `equinoxai_v5_clean_300.pt` | 300 | 1.751.288.843 | `6db424cd1bff734202a760557c4f829506b763b8766dca47592a0d319c5b80bb` | Temiz V5 |
| Yeni best | `equinoxai_v5_clean_300_best.pt` | 300 | 1.751.290.383 | `637ce2d9df8ef4bb567c1d4592927e138818feba6192b066c5c53afb9df7758c` | Temiz V5 |

Tüm modeller aynı mimaridir: 145.930.752 parametre. Tokenizer, vocab (248.077)
ve özel token ID'leri değişmedi: PAD 248.044, BOS 248.045, EOS 248.046.
Dosya boyutları arasındaki küçük farklar checkpoint metadata'sından gelir.

Eski dosyaların mtime ve hash değerleri `checkpoint_baseline.json` ile aynı.
Eski checkpoint'lere yazılmadı, silinmedi.

---

## 2. Eğitim Ayarı Farkı

| Alan | Eski | Yeni |
|---|---|---|
| Veri | V5 orijinal (ham, sızıntı temizlenmemiş) | V5 clean (sızıntı denetiminden geçmiş) |
| Başlangıç | Önceki koşudan | Sıfırdan |
| Step | 1000 | 300 |
| Scheduler horizon | — (eski koşu) | 10.000 |
| LR | — | 8e-5, cosine |
| Kategori ağırlığı | — | `sqrt(token)` tabanlı, matematik %44,8 |
| Batch | — | 16 × 1000 token |
| Precision | — | BF16 |

Eski checkpoint'in eski hiperparametreleri tam kayıtlı değil; bu yüzden eğitim
ayarı birebir aynı değildir. Karşılaştırma "aynı validation + aynı generation
koşulları" üzerinden yapılır, aynı eğitim reçetesi üzerinden değil.

---

## 3. Validation Karşılaştırması (aynı temiz validation)

Kategori başına 100 pencere, doğal dağılım, ağırlık yok.

| Metrik | Eski 1000 | Yeni 100 | Yeni 200 | Yeni 300 | Yeni Best |
|---|---:|---:|---:|---:|---:|
| Assistant answer loss | 10,6379 | 8,3850 | 6,1456 | **5,5253** | **5,5253** |
| Assistant answer acc | 10,73% | 12,89% | 17,89% | **26,00%** | **26,00%** |
| Assistant makro loss | 9,6375 | 7,9138 | 5,4704 | **4,7919** | **4,7919** |
| Assistant makro ppl | 15.328,8 | 2.738 | 238,8 | **120,5** | **120,5** |
| All-token makro loss | 10,5935 | 8,9053 | 6,8393 | **6,2006** | **6,2006** |
| All-token makro ppl | 39.876,4 | 7.393 | 934,7 | **493,1** | **493,1** |

Değişim (Yeni 300 vs Eski):

- Assistant makro loss: 9,6375 → 4,7919 = **%50,3 azalma**
- Assistant genel loss: 10,6379 → 5,5253 = **%48,1 azalma**
- Assistant accuracy: %10,73 → %26,00 = **+15,3 puan**

Kategori bazında en büyük düşüşler:

| Kategori | Eski | Yeni 300 | Değişim |
|---|---:|---:|---:|
| instruction_following | 10,1323 | 3,8058 | −6,3265 |
| coding_programming | 7,8538 | 2,7879 | −5,0659 |
| qa_chat | 11,9115 | 6,6769 | −5,2345 |
| english_translation | 10,1673 | 6,0585 | −4,1089 |
| science_technology | 11,8609 | 6,4391 | −5,4218 |
| technical_explanations | 12,0162 | 6,3947 | −5,6216 |
| general_knowledge | 10,2242 | 4,5307 | −5,6935 |
| mathematics_logic | 2,9337 | 1,6414 | −1,2923 |

**Uyarı:** Eski model V5 orijinal verisiyle eğitildi ve o veri bu temiz
validation setinin bir bölümünü içerir. Eski modelin sonucu bu yüzden iyimser
olabilir. Buna rağmen eski model burada daha kötüdür; karşılaştırma eski modelin
aleyhine bir yanlılık taşımaz.

---

## 4. Generation Karşılaştırması (aynı 21 test, aynı ayar)

| Model | Greedy geçti | Greedy kısmi | Sampling geçti | Sampling kısmi | Benzersiz (greedy) | EOS (greedy) | Şablon |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eski 1000 | 0/21 | 4 | 0/21 | 4 | 7 | 21/21 | 14 |
| Yeni 100 | 0/21 | 0 | 0/21 | 0 | 4 | 19/21 | 0 |
| Yeni 200 | 0/21 | 1 | 0/21 | 0 | 3 | 0/21 | 0 |
| Yeni 300 | 0/21 | 4 | 0/21 | 0 | 14 | 9/21 | 0 |
| Yeni Best | 0/21 | 4 | 0/21 | 0 | 14 | 9/21 | 0 |

Sonuç: **Hiçbir model geçerli cevap üretmedi.** Bu yüzden "yeni model daha iyi
cevap veriyor" denemez.

- Eski model: 21 testin 14'ünde aynı şablon cümleyi verdi. Bu bir ezberdir.
- Yeni 100: neredeyse her zaman `<220>` ile başladı, 1 token'lık cevaplar verdi.
- Yeni 200: 96 token boyunca `1` tekrarı; EOS hiç gelmedi (0/21).
- Yeni 300: daha çeşitli (14 benzersiz) ama yine rakam dizisi; 2 testte geçersiz kod.

Yeni modelin gözlenen tek olumlu yönü: şablon cevap üretmiyor ve daha çeşitli
token dizileri üretiyor. Bu, kaliteli cevap anlamına gelmez.

---

## 5. Sonuç

1. **Validation'da yeni 300 modeli açık ara daha iyi.** Makro answer loss %50
   düştü, accuracy iki katından fazla arttı. Öğrenme gerçek; sayılar logdan.
2. **Generation'da iki model de kullanılamaz.** 0/21. Yeni modelin loss
   iyileşmesi henüz metne dönüşmedi.
3. **Eski checkpoint korunmuş durumda.** Hash ve mtime aynı.
4. **En iyi yeni checkpoint = step 300.** Best kriteri
   `assistant_answer_macro_loss`; 300. adımda 4,7850 ile en düşük değer.
5. **Sonraki adım:** daha uzun eğitim (en az 2.000–3.000 step), tekrar cezası
   veya farklı decoding, ve matematik payının yeniden dengelenmesi. Bunlar
   öneridir; onay olmadan uygulanmadı.

---

## 6. Dosya ve Hash Özeti

Korunan eski dosyalar (değişmedi):

```
b9513750...5fd4d6  equinoxai_v5.pt       2026-12-09 00:26
ccbdc70b...5849d3  equinoxai_v5_best.pt  2026-12-09 00:25
```

Yeni dosyalar:

```
8b9135f0...12da6  equinoxai_v5_clean_100.pt       2026-12-09 18:10
acea78e6...ad5ea5 equinoxai_v5_clean_200.pt       2026-12-09 18:14
6db424cd...5b80bb equinoxai_v5_clean_300.pt       2026-12-09 18:19
637ce2d9...f7758c equinoxai_v5_clean_300_best.pt  2026-12-09 18:18
```
