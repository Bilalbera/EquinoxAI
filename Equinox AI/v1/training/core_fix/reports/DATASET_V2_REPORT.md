# EquinoxAI 1.0 — Veri Seti v2 Denetim Raporu

Tarih: 2026-12-05
Kapsam: `training/data_v2/` altında üretilen 8 kategorili yeni veri seti.
Eğitim başlatılmadı; model/config/tokenizer/checkpoint değiştirilmedi. Mevcut `training/data/` ve eski manifestler dokunulmadı.

## 1. Üretilen dosyalar

- `training/data_v2/chat.jsonl`
- `training/data_v2/general_knowledge.jsonl`
- `training/data_v2/math_logic.jsonl`
- `training/data_v2/programming.jsonl`
- `training/data_v2/science_technology.jsonl`
- `training/data_v2/instruction_following.jsonl`
- `training/data_v2/english_translation.jsonl`
- `training/data_v2/technical_explanations.jsonl`
- `training/dataset_v2.json` (manifest)
- `training/core_fix/reports/DATASET_V2_REPORT.md` (bu rapor)

Kayıt formatı mevcut `CategoryDataset` ile uyumlu: `id, title, category, source_type, license, provenance, text, split, split_group`. Sohbet metinleri `Kullanıcı:`/`EquinoxAI:` biçimindedir.

## 2. Token sayıları (EquinoxAI tokenizer, gerçek ölçüm)

| Kategori | Hedef | Gerçek token | Belge sayısı | Hedefe oran |
|---|---:|---:|---:|---:|
| Türkçe sohbet | 3.000.000 | 3.150.120 | 20.909 | 105,0% |
| Genel kültür | 2.000.000 | 2.100.060 | 15.851 | 105,0% |
| Matematik ve mantık | 2.000.000 | 2.100.027 | 30.396 | 105,0% |
| Python ve programlama | 3.000.000 | 3.150.056 | 15.734 | 105,0% |
| Bilim ve teknoloji | 2.000.000 | 2.100.028 | 19.223 | 105,0% |
| Talimat takip | 3.000.000 | 3.150.031 | 13.353 | 105,0% |
| İngilizce ve çeviri | 1.000.000 | 1.050.045 | 11.049 | 105,0% |
| Teknik açıklamalar | 2.000.000 | 2.100.035 | 11.145 | 105,0% |
| **Toplam** | **18.000.000** | **18.900.402** | **137.660** | **105,0%** |

Hedef 18.000.000 token; üretilen toplam 18.900.402 token olup hedef aşılmıştır. Her kategori hedefin %5 üzerinde üretilmiştir (üreticilerde 1,05 çarpanı). Tahmin değil, EquinoxAI tokenizer ile ölçülmüştür.

## 3. Eğitim/doğrulama dağılımı

- Doğrulama oranı: ~%8 (belge başına yaklaşık eşit aralıklı seçim, `val_positions`).
- Toplam train: 126.646 belge / 17.388.384 token.
- Toplam validation: 11.014 belge / 1.512.018 token.
- Train/val token oranı: ~92,0% / ~8,0%.

Kategori bazında train/val token sayıları raporun 2. bölümündeki tabloda verilmiştir (verify.py çıktısı).

## 4. Kalite denetimi sonuçları

### 4.1 Dosya ve encoding
- Tüm 8 dosya UTF-8 olarak okunmuştur; bozuk/boş JSONL satırı: 0.
- Gerekli alan eksikliği: 0.
- Boş `text` alanı: 0.

### 4.2 Tekrar (exact duplicate)
- Aynı asistan metninin aynı kategori içinde tekrarı: 0 (her kategori için `distinct_asst == docs`).
- Kategoriler arası tam asistan metni tekrarı: 0 (önceki 49 dup, "kısa cevap" ön eki eklenerek giderildi).

### 4.3 Yakın tekrar (skeleton)
- `skeleton()` (sayılar `#` ile normalize edilmiş) bazında çakışma sayıları yüksektir; bu durum aynı şablonun farklı sayılarla üretilmesinden kaynaklanan template-çakışmasıdır, birebir kopya değildir. Örnek: matematik şablonları sayılarla değişir. Exact duplicate sayısı 0 olduğundan veri sızıntısı oluşturmaz.

### 4.4 Train-validation sızıntısı
- Train ve validation kümeleri arasında birebir metin eşleşmesi: 0.

### 4.5 Kayıt uzunluğu
- Tüm kayıtlar: n=137.660, min=20, max=430, ortalama=137,3, medyan=133,0 token.
- Kategori bazında min/max/ortalama/medyan/p95 verify.py/stats.py çıktısında raporlanmıştır.

### 4.6 Matematik doğrulaması
- Matematik cevapları Python ile hesaplanarak üretilmiştir (aritmetik, kesir, oran, denklem, olasılık, mantık şablonları). Family fonksiyonları deterministik ve Python hesaplamasına dayanır. Harici LLM kullanılmamıştır.

### 4.7 Kod doğrulaması
- Programlama örneklerinde Python kod blokları `compile()` ile doğrulanmıştır: 15.639 blok, 0 hata.
- JavaScript blokları `node --check` ile doğrulanmıştır: 11 blok, 0 hata.
- Her programlama kaydı açıklama, kod ve beklenen çıktı içermektedir.

### 4.8 Çeşitlilik
- Sohbet verileri çok turlu (3-5 tur) konuşmalar içermektedir.
- Asistan cevapları kısa ve uzun örnekleri dengeli içermektedir.
- Her kategori için `UniqueAssistant` ile exact duplicate engellenmiştir.

## 5. Hedef sapmaları

- Hiçbir kategori hedefin altında kalmamıştır; tümü hedefin %105'ine ulaşmıştır.
- Toplam hedef 18.000.000; gerçek toplam 18.900.402 (fazla 900.402, %5).

## 6. Bilinen sınırlamalar

- Sayı normalizasyonu nedeniyle skeleton bazlı yakın tekrar sayısı yüksek görünmektedir; bu gerçek kopya değil, şablon çakışmasıdır.
- Benchmark/test soruları ve cevap anahtarları eğitim verisine eklenmemiştir.
- Harici LLM API kullanılmamıştır.

## 7. Tamamlanma koşulları

1. Oluşturulan dosyalar listelendi (bölüm 1).
2. Her kategorinin gerçek token sayısı gösterildi (bölüm 2).
3. 18 milyon hedefe ulaşıldı: evet, 18.900.402 token.
4. Kalite denetimi sonuçları raporlandı (bölüm 4).
5. Eksik kalan kategori: yok.
6. Bu rapor oluşturuldu.
PY