# EquinoxAI K3 — Veri Geliştirme Özeti (DATA_DEVELOPMENT_SUMMARY)

Tarih: 2026-12-02
Kapsam: Veri denetimi, yetenek ölçümü ve bağımsız geliştirme planı.
**Eğitim başlatılmadı. Hiçbir veri, tokenizer, mimari, config veya checkpoint
değiştirilmedi; hiçbir checkpoint silinmedi/üzerine yazılmadı.**

---

## Nihai durum

```
DATA AUDIT COMPLETE
Korpus: 934 belge / 1.590.494 token / 1.579.469 supervised
Sohbet supervision payı: %1,07 (doğrulandı)
Yetenek benchmark'ı: turnstop 3/36, turnstop_best 6/36
Veri kalitesi: 0 duplicate, 0 leakage, 0 bozuk kayıt, 0 EOS eksik
MODEL READY kararı: VERİLMEDİ (bu çalışmanın kapsamı değil)
```

---

## 1. EquinoxAI'nin mevcut en büyük veri problemi nedir?

**Kompozisyon, miktar değil.** Korpus 1,59M token ve teknik olarak temiz; ancak:

- **%91,4'ü açıklayıcı düz metin** (Türkçe vikipedi %66,2, İngilizce vikipedi %25,2).
- Assistant supervision'ı yalnızca **16.880 token (%1,07)**.
- Talimat takibi, matematik soru-cevap, kodlama soru-cevap ve genel bilgi soru-cevap
  için **tek bir eğitim örneği yok** (chat formatında 0 kod bloğu).

Sonuç: model "belgenin devamını yazmayı" öğreniyor; "kullanıcının sorusuna cevap
vermeyi" öğrenecek örnek sayısını görmüyor. 36 istemlik gerçek ölçümde bu, çok turlu
0/5, talimat 0/6, kodlama 0/6, genel bilgi 0/5 olarak görünüyor.

---

## 2. Sohbet supervision payı neden yetersiz?

Üç etki üst üste biniyor (her biri ölçülü):

| Neden | Ölçüm |
|---|---|
| Korpus vikipedi ağırlıklı | Sohbet 27.905 token / 1.590.494 = **%1,75** |
| Sohbet belgeleri çok kısa | 200,8 token vs 1.965,5 (düz metin) — **9,8× fark** |
| Maskeleme kullanıcı turunu çıkarıyor | 27.905 → 16.880 supervised (**%39,5 loss dışı**) |

Belge sayısı olarak sohbet %14,9 görünse de token olarak %1,75'e, supervised olarak
%1,07'ye düşüyor. Modelin gördüğü hedef dağılımı: her 100 supervised tokenden ~99'u
ansiklopedi devamı, ~1'i kullanıcıya cevap.

---

## 3. Hangi kategorilerde ne kadar veri eksik?

| Kategori | Mevcut supervised | Eksik (hedefe göre) | Durum |
|---|---:|---:|---|
| TR tek turlu sohbet | 3.001 | −37.000 | Var ama az |
| TR çok turlu sohbet | 13.834 | −216.000 | **Kritik az** (51 belge) |
| Talimat takibi | **0** | −110.000 | **Hiç yok** |
| TR açıklama/öğretici (QA) | **0** | −45.000 | Düz metin var, QA yok |
| Matematik soru-cevap | **0** | −150.000 | 14.993 token düz metin, QA yok |
| Python kodlama | **0** | −100.000 | 75.288 token **İngilizce** tutorial |
| JavaScript / HTML | **0** | −40.000 | 0 validation belgesi |
| Genel bilgi / muhakeme | **0** | −42.000 | Vikipedi var, QA yok |

Toplam eksik: **~740.000 supervised token / 3.150 belge**.

---

## 4. Yeni veri için hangi miktarlar öneriliyor?

Hedef: supervised toplam **1.579.469 → ~2.319.600** (+%47); korpus 1,59M → 2,32M token.

| Kategori | Eklenecek token | Belge | Ort./belge |
|---|---:|---:|---:|
| TR tek turlu sohbet | 37.000 | 700 | 53 |
| TR çok turlu sohbet | 216.000 | 600 | 360 |
| Talimat takibi | 110.000 | 500 | 220 |
| TR açıklama/öğretici | 45.000 | 200 | 225 |
| Matematik QA | 150.000 | 600 | 250 |
| Python QA | 100.000 | 250 | 400 |
| JS/HTML QA | 40.000 | 100 | 400 |
| Genel bilgi/muhakeme QA | 42.000 | 200 | 210 |
| **TOPLAM** | **740.000** | **3.150** | **240** |

Denge: saf sohbet payı %1,07 → **%11,6**; sohbet-formatı supervision (talimat+QA
dahil) %32,6. Matematik %6,5, kod %6,0, talimat %4,7 olarak ayrı korunur — sohbet
diğerlerini ezmez. Validation: %10 (~315 belge), kategori başına ≥20.

Gerekçe: 200 adımlık koşu 3,2M token yuvası görüyor. Bugün 1,59M korpusta 2,03 epoch;
740k eklenince 1,38 epoch. 2,3M, 96,6M parametreli model ve mevcut bütçeyle uyumlu
üst sınırdır.

---

## 5. Matematik ve kodlama doğruluğu nasıl artırılabilir?

**Matematik**
1. Düz metin çözüm yerine **kısa soru → doğrulanmış sonuç** çiftleri (600 belge).
2. Her sonuç makineyle yeniden hesaplanır; doğrulanamayan örnek veri setine girmez.
3. Zorluk sırası: tek işlem → iki işlem → yüzde/oran → sözel; her adımda "sadece
   sonucu yaz" ve "adımları göster" varyantları.
4. Aynı sayı/şablon tekrarı yasak (`template_id`), böylece model kalıbı değil işlemi
   öğrenir.

**Kodlama**
1. **Türkçe** talimat + çalışan kod çiftleri (bugün 0).
2. Chat formatında **fenced kod bloğu** (biçim sinyali hiç yok).
3. Her kod bloğu `compile()` + sınırlı `exec` ile çalıştırılır; beklenen çıktı
   karşılaştırılır.
4. "Açıkla → yaz → hata ver → düzelt" çok turlu diyaloglar (gerçek kullanım biçimi).
5. Kapsam: döngü, fonksiyon, liste/sözlük, hata ayıklama, kod okuma, HTML/JS temel.

Kapasite notu: 96,6M parametre çok adımlı muhakemede sınırlıdır. Veriyle **tek adımlı
aritmetik ve kısa kod** ölçülebilir biçimde iyileşir; geniş muhakeme için mimari/ölçek
gerekir (bu çalışmanın kapsamı dışı).

---

## 6. Çok turlu sohbet nasıl geliştirilebilir?

1. **600 belge**, 5 senaryo tipinin her birinde ~120 örnek: ad/bilgi hatırlama, takip
   sorusu, konu değişimi, kullanıcı düzeltmesi, tercih tutarlılığı.
2. Her belgede `context_anchor` alanı: hangi bilginin hatırlanması gerektiği açıkça
   yazılır; doğrulama, son cevapta bu bilginin geçmesini arar.
3. Doğal devam: assistant cevabı önceki tura **açıkça** dayanır; "Evet, öyle" gibi
   boş devamlar yasak (standart 8).
4. 2–6 tur; ortalama 360 supervised token; kısa/orta/uzun dağılımı dengeli.
5. Bugünkü 51 belge silinmez; yenileri ayrı klasörde üretilir, sonra birleştirilir.

---

## 7. Yeni veri setinin kalitesi nasıl doğrulanacak?

`DATA_VALIDATION_PLAN.md`'deki **15 kapı**, hepsi zorunlu:

- V1–V6: JSONL, chat format, tur sırası, boş assistant, EOS, tokenizer uyumu.
- V7–V9: exact duplicate, near-duplicate (Jaccard ≥0,80), train/val leakage.
- V10–V11: kod syntax/çalıştırma, matematik hesabı.
- V12–V14: 15 kalite standardı, uzunluk dengesi, dil temizliği.
- V15: mevcut validation SHA'larının değişmemesi.

Bugünkü korpus V1–V9, V11, V15'i geçiyor; V10 uygulanamıyor (kod bloğu yok).
Yeni veri için `validate_new_data.py` yazılmalı (henüz yok — açık eksik).

---

## 8. Eğitimden önce hangi testler zorunlu olacak?

1. `unittest discover -s tests/integration -p "test_*.py"` → 0 hata.
2. `test_p1_masking.py` (20 test) → tamamı geçer.
3. `audit_dataset.py` → tüm sayılar raporla tutarlı, 0 duplicate/leakage/EOS eksik.
4. `validate_new_data.py` → V1–V14 %100 (yazıldıktan sonra).
5. `benchmark_capability.py` → taban çizgisi (3/36 ve 6/36) kayıtlı.
6. Tokenizer smoke → vocab 151.669.
7. Validation `.i32/.i8` SHA karşılaştırması → değişmemiş.
8. Checkpoint SHA'ları → eğitim öncesi/sonrası aynı (eski dosyalar).

---

## 9. Hangi K3 checkpoint başlangıç noktası olarak öneriliyor ve neden?

**Öneri: `training/checkpoints/equinoxai_k3_turnstop_best.pt`**

| Ölçüt | turnstop_best (adım 25) | turnstop (adım 200) |
|---|---:|---:|
| Yetenek benchmark'ı | **6/36** | 3/36 |
| Makro val loss | **4,8247** | 4,8370 |
| Rol etiketi echo | **1** | 2 |
| EOS ile biten | **17/36** | 15/36 |
| TR sohbet | **4/6** | 2/6 |

Gerekçe: aynı mimari/tokenizer; tur-başı EOS onarımını içeriyor; ölçülen üç eksende
(makro loss, yetenek, echo) daha iyi. Adım 25 erken bir checkpoint olduğu için
"daha az eğitilmiş" değil, "daha az bozulmuş" olarak okunmalıdır.

Yedekler: `turnstop.pt` (daha çok EOS davranışı öğrenmiş olabilir), taban çizgisi
`masked_best.pt`. `masked.pt`, `repair.pt` gibi makro loss'u kötü olan checkpoint'ler
başlangıç için önerilmez.

---

## 10. Eğitim için hazır veri geliştirme planı

| Aşama | İçerik | Belge | Token | Kapı |
|---|---|---:|---:|---|
| A1 Pilot | Her kategoriden 50 | 400 | ~96k | V1–V14 %100, insan örneklemi ≥%95 |
| A2 P0 | Çok turlu + talimat + matematik + Python | 1.950 | ~576k | Kategori başına ≥20 validation |
| A3 P1/P2 | Tek turlu + açıklama + GK + JS/HTML | 800 | ~68k | Denge ±2 puan |
| A4 Entegrasyon (onaylı) | Manifest + ağırlık + tam denetim | 3.150 | ~740k | Tüm kapılar |
| Eğitim (ayrı onay) | turnstop_best'ten, 250–300 adım, LR 8e-5 | — | — | Benchmark eşikleri |

Eğitim **bu çalışmada başlatılmadı** ve A4 tamamlanmadan başlatılmamalıdır.

---

## Üretilen dosyalar

| Dosya | İçerik |
|---|---|
| `DATASET_AUDIT.md` | Kategori/kova bazında gerçek token, supervision, EOS, tekrar, sızıntı |
| `DATA_GAP_ANALYSIS.md` | 36 istemlik gerçek doğruluk ölçümü ve veri nedeni |
| `DATA_DEVELOPMENT_PLAN.md` | Hedef miktarlar, denge, aşamalar, bütçe |
| `DATA_QUALITY_STANDARDS.md` | 15 kalite standardı + otomatik kontroller |
| `DATA_VALIDATION_PLAN.md` | 15 kapı, sızıntı politikası, zorunlu testler |
| `BENCHMARK_PLAN.md` | Taban çizgisi, genişletme, eşikler |
| `DATA_DEVELOPMENT_SUMMARY.md` | Bu rapor |
| `audit_dataset.py` | Denetim aracı (salt-okunur) |
| `benchmark_capability.py` | Yetenek benchmark'ı (salt-okunur) |
| `data_audit_metrics.json` | Denetim çıktısı |
| `capability_benchmark.json` | Benchmark çıktısı (36 istem × 2 checkpoint) |
| `checkpoint_integrity.txt` | 16 checkpoint SHA-256 |

---

## Açık eksikler (dürüst liste)

1. `validate_new_data.py` yazılmadı; V1–V14'ün yeni veri üzerinde çalıştırılması
   için gerekli.
2. Genişletilmiş 90 istemlik benchmark yazılmadı (plan var).
3. İnsan değerlendirmesi yapılmadı; tüm ölçütler otomatik.
4. Yeni veri üretilmedi (bu çalışmanın kuralı gereği).
5. Model kapasitesi nedeniyle genel bilgi/muhakeme hedefleri düşük tutuldu.
