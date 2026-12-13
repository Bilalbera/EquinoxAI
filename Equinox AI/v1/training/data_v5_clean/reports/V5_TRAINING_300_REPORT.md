# V5 Clean — 300 Başarılı Step Eğitim Raporu

Tarih: 2026-12-09
Komut dizini: `Equinox AI/v1`
Durum: **Tamamlandı (exit 0, 300/300 başarılı optimizer step, 0 atlanan step)**

---

## 1. Özet

| Alan | Değer |
|---|---|
| Veri | `training/dataset_v5_clean.json` |
| Belge | 9.738 (8.768 train / 970 validation) |
| Train token | 325.250 (EOS dahil) |
| Validation token | 34.810 |
| Model | EquinoxAI V5, 145.930.752 parametre |
| Başlangıç | Sıfırdan (resume yok) |
| Optimizer step | 300 / 300 başarılı, 0 atlanan |
| Batch | 2 × grad_accum 8 = 16 dizi, seq_len 1000 |
| İşlenen token | 4.800.000 (300 × 16.000) |
| LR | 8e-5, cosine, horizon 10.000 |
| Precision | BF16 |
| Süre | 660,6 s (11,0 dk) |
| Hız | ~12.400 token/s |
| GPU peak | 8,00 GB |
| Son train loss | 3,9841 (son 100 step ortalaması 3,4955) |

Not: Bu rapor yalnızca tamamlanan koşuyu anlatır. Daha önce bağlantı kesintisiyle
100. adımda duran koşu `train_300_console_partial_100.log` dosyasında saklıdır ve
sayılmamıştır. O koşunun checkpoint'leri silinmiş, eğitim sıfırdan yeniden başlatılmıştır.

---

## 2. Kategori Ağırlıkları

Formül: `weight_i = sqrt(token_count_i) / Σ sqrt(token_count_j)`

| Kategori | Train token | sqrt(token) | Ağırlık | Örnekleme payı (300. step, kümülatif) |
|---|---:|---:|---:|---:|
| mathematics_logic | 263.891 | 513,70 | 0,448428 | 0,452500 |
| instruction_following | 17.906 | 133,81 | 0,116810 | 0,116667 |
| coding_programming | 12.999 | 114,02 | 0,099526 | 0,096458 |
| english_translation | 9.029 | 95,02 | 0,082947 | 0,086250 |
| general_knowledge | 8.456 | 91,96 | 0,080272 | 0,080000 |
| science_technology | 4.853 | 69,66 | 0,060811 | 0,065833 |
| qa_chat | 4.159 | 64,49 | 0,056296 | 0,051042 |
| technical_explanations | 3.957 | 62,90 | 0,054911 | 0,051250 |
| **Toplam** | **325.250** | — | **1,000000** | 1,000000 |

Ağırlıklar `CategoryDataset` gerçek train token sayılarından hesaplandı; her turun
sonundaki EOS token'ı da sayıya dahildir. Matematik payı %44,8'dir.
Örnekleme payları hedef ağırlıklara yakın çıktı (en büyük sapma ~0,006).

Validation seti doğal dağılımı korur: tüm validation pencereleri kullanıldı
(kategori başına 100 pencere), ağırlık uygulanmadı.

---

## 3. Eğitim Eğrisi

| Step | Train loss (son 100 ort.) | Assistant answer loss | Assistant macro loss | All-token loss | All-token macro loss | Ort. step süresi |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 9,7843 | 8,3880 | 7,9111 | 9,0862 | 8,9051 | 2,66 s |
| 200 | 4,7522 | 6,1525 | 5,4642 | 7,0852 | 6,8382 | 2,61 s |
| 300 | 3,4955 | 5,5257 | 4,7850 | 6,4531 | 6,2003 | 2,59 s |

Ortalama step süresi validation maliyetini içerir; saf step süresi ~1,25–1,30 s.

Ham log (seçili satırlar):

```
Step 100/300 | Loss: 6.6710 | LR: 0.00008000 | Grad norm: 2.9249 | 1.28s
Step 200/300 | Loss: 4.6134 | LR: 0.00007998 | Grad norm: 0.5799 | 1.25s
Step 300/300 | Loss: 3.9841 | LR: 0.00007992 | Grad norm: 0.5169 | 1.29s
skipped_optimizer_steps: 0
Peak GPU memory: 8.00 GB
```

---

## 4. Validation — Kategori Bazında

`assistant_answer` = yalnızca asistan cevap token'ları (maskeli).
`all_token` = tüm token'lar (maskesiz).

### 4.1 Assistant answer — loss / accuracy / perplexity

| Kategori | 100 loss | 100 acc | 200 loss | 200 acc | 300 loss | 300 acc | 300 ppl |
|---|---:|---:|---:|---:|---:|---:|---:|
| qa_chat | 8,9442 | 9,80% | 7,1385 | 9,77% | 6,6776 | 15,18% | 793 |
| general_knowledge | 8,2414 | 17,47% | 5,5630 | 26,41% | 4,5192 | 44,21% | 91,8 |
| mathematics_logic | 4,7384 | 40,08% | 1,8848 | 46,05% | 1,6458 | 48,73% | 5,18 |
| coding_programming | 7,4054 | 11,67% | 3,5553 | 38,84% | 2,7656 | 48,25% | 15,9 |
| science_technology | 8,9431 | 9,20% | 7,0501 | 10,87% | 6,4400 | 18,45% | 627 |
| instruction_following | 7,7333 | 17,53% | 4,9616 | 27,85% | 3,7639 | 42,15% | 43,1 |
| english_translation | 8,3918 | 16,58% | 6,5881 | 14,86% | 6,0679 | 19,79% | 431 |
| technical_explanations | 8,8914 | 9,87% | 6,9719 | 11,27% | 6,3999 | 19,96% | 601 |
| **Makro** | 7,9111 | — | 5,4642 | — | **4,7850** | — | 119,7* |
| **Genel (mikro)** | 8,3880 | 12,33% | 6,1525 | 17,89% | 5,5257 | 26,00% | 251,1* |

\* Makro perplexity = exp(makro loss); genel perplexity = exp(genel loss).
Toplam assistant token: 96.577.

### 4.2 All-token — loss

| Kategori | 100 | 200 | 300 |
|---|---:|---:|---:|
| qa_chat | 9,3920 | 7,6610 | 7,1947 |
| general_knowledge | 9,2137 | 6,7893 | 5,8107 |
| mathematics_logic | 6,8966 | 4,7171 | 4,4604 |
| coding_programming | 8,4220 | 5,8468 | 5,1694 |
| science_technology | 9,4635 | 7,6931 | 7,1007 |
| instruction_following | 9,0446 | 6,8993 | 6,0170 |
| english_translation | 9,3488 | 7,3813 | 6,6635 |
| technical_explanations | 9,4594 | 7,7175 | 7,1856 |
| **Makro** | 8,9051 | 6,8382 | **6,2003** |
| **Genel (mikro)** | 9,0862 | 7,0852 | 6,4531 |

Toplam all-token: 200.000.

---

## 5. Best Checkpoint Seçimi

Kriter: `assistant_answer_macro_loss` (düşük olan iyi).

| Step | Assistant macro loss | Sonuç |
|---:|---:|---|
| 100 | 7,9111 | Best güncellendi |
| 200 | 5,4642 | Best güncellendi |
| 300 | 4,7850 | **Best güncellendi (son)** |

Best = step 300. Bu yüzden `equinoxai_v5_clean_300.pt` ile
`equinoxai_v5_clean_300_best.pt` aynı ağırlıkları taşır (hash farkı yalnızca
kayıt zamanı/alan farkından değil, dosyalar ayrı yazıldığı için farklıdır;
sayısal olarak aynı adımın ağırlıklarıdır).

---

## 6. Checkpoint'ler

| Dosya | Boyut (bayt) | SHA-256 | Step |
|---|---:|---|---:|
| `equinoxai_v5_clean_100.pt` | 1.751.288.907 | `8b9135f0f53b86d6e5f1b29d2ab830bca4e6276c8fc14b0a2df0ac6059912da6` | 100 |
| `equinoxai_v5_clean_200.pt` | 1.751.288.907 | `acea78e69f813d1ccfb46100a82077342b19a240543a6bdbffeed88432ad5ea5` | 200 |
| `equinoxai_v5_clean_300.pt` | 1.751.288.843 | `6db424cd1bff734202a760557c4f829506b763b8766dca47592a0d319c5b80bb` | 300 |
| `equinoxai_v5_clean_300_best.pt` | 1.751.290.383 | `637ce2d9df8ef4bb567c1d4592927e138818feba6192b066c5c53afb9df7758c` | 300 |

---

## 7. Korunan Dosyalar

Eğitim öncesi ve sonrası hash aynı:

| Dosya | SHA-256 | Durum |
|---|---|---|
| `equinoxai_v5.pt` | `b951375029003a3171882e2f5e26fe720e8d428cdb9e38cca33b427e6b5fd4d6` | Değişmedi |
| `equinoxai_v5_best.pt` | `ccbdc70b465608ed3ddcabd46b0dbcabbca4dde13d43f8f4df6018e8035849d3` | Değişmedi |

Ham V5 verisi ve `training/dataset_v5.json` de yazılmadı; yeni eğitim yalnızca
`training/dataset_v5_clean.json` okudu.

---

## 8. Görev Doğrulama Soruları (10)

1. **Eğitim sıfırdan mı başladı?** Evet. `--resume` kullanılmadı; eski checkpoint yüklenmedi.
2. **300 başarılı optimizer step tamamlandı mı?** Evet. 300/300, atlanan step 0.
3. **Kategori ağırlıkları formüle uygun mu?** Evet. `sqrt(token)/Σsqrt(token)`; toplam 1,0.
4. **Validation doğal dağılımı koruyor mu?** Evet. Tüm validation pencereleri, ağırlıksız, kategori başına 100 pencere.
5. **Metrikler ayrı mı?** Evet. `assistant_answer_*` ve `all_token_*` her değerlendirmede ayrı yazıldı.
6. **Best hangi metrikle seçildi?** `assistant_answer_macro_loss`; son best step 300.
7. **Scheduler horizon 10.000 mi?** Evet. LR 8e-5, 300. adımda 7,992e-5.
8. **Korunan dosyalar değişti mi?** Hayır. İki checkpoint hash'i de baseline ile aynı.
9. **Checkpoint adları/adımları doğru mu?** Evet. 100, 200, 300 ve `_300_best`.
10. **Sonuçlar uydurma mı?** Hayır. Tüm sayılar `V5_TRAINING_METRICS.json` ve konsol logundan alındı; başarısız generation testleri gizlenmedi (bkz. `V5_GENERATION_BENCHMARK.md`, 0/21).

---

## 9. Yorum

- Train loss 9,78 → 3,50 düştü; validation da aynı yönde iyileşti.
- En hızlı iyileşme matematik ve kodlamada: matematik answer loss 4,74 → 1,65.
- En zayıf kategoriler science_technology (6,44), qa_chat (6,68) ve
  english_translation (6,07). Bu kategorilerin train token sayısı çok düşük.
- 300 step yalnızca 4,8M token gördü. Validation loss düşmeye devam ediyor;
  erken durma yok. Daha uzun eğitim gerekli.
- **Kritik:** Validation loss iyi görünse de generation kalitesi çok zayıf.
  Ayrıntı ve kanıt: `V5_GENERATION_BENCHMARK.md`.
