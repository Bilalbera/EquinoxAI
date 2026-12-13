# EquinoxAI K3 — Veri Doğrulama ve Sızıntı Planı (DATA_VALIDATION_PLAN)

Tarih: 2026-12-02
Kapsam: Yeni veri **ana sete alınmadan önce** çalıştırılacak zorunlu kontroller.
Durum: Plan hazır; mevcut veri üzerinde uygulanabilir kontroller **çalıştırıldı**
(`audit_dataset.py`). Yeni veri henüz üretilmediği için "yeni veri kapıları"
henüz uygulanmadı — bu raporda açıkça belirtilmiştir.

---

## 1. Dosya yerleşimi (ana setten ayrı)

```
training/data/development/
  chat_tr_multi/         *.jsonl   # 600 belge hedefi
  instruction_following/ *.jsonl   # 500
  math_qa/               *.jsonl   # 600
  python_qa/             *.jsonl   # 250
  web_qa/                *.jsonl   # 100 (JS/HTML)
  knowledge_qa/          *.jsonl   # 200
  chat_tr_single/        *.jsonl   # 700
  explanation_tr/        *.jsonl   # 200
  validation/            *.jsonl   # ~315, split:"validation"
  reports/               *.json    # doğrulama çıktıları
```

- Bu klasör **`dataset.json`'a dahil değildir**. Eğitim bunları görmez.
- Ana sete alma işlemi ayrı ve onaylı bir adımdır; bu çalışmada yapılmamıştır.
- Mevcut `training/data/qa_chat/k3_chat_validation.jsonl` **değiştirilmez**;
  yeni validation ayrı dosyalarda tutulur.

---

## 2. Doğrulama hattı (12 kapı)

Her kapı başarısızsa veri **reddedilir**; kısmi kabul yoktur.

| # | Kapı | Yöntem | Eşik |
|---|---|---|---|
| V1 | Bozuk JSONL | Satır satır `json.loads`, `text` alanı | 0 hata |
| V2 | Chat format | `is_chat_text` + `parse_chat_turns` | %100 geçerli |
| V3 | Rol sırası | `parse_chat_turns` dönüşümlü kontrol | 0 hata |
| V4 | Boş assistant | Tur gövdesi `.strip()` | 0 boş |
| V5 | EOS | `document_token_labels` son token == 151645 | %100 |
| V6 | Tokenizer uyumu | Yeniden encode; uzunluk eşit; vocab 151.669 | 0 uyuşmazlık |
| V7 | Exact duplicate | Normalize metin SHA-256 (yeni veri içinde ve mevcut korpusa karşı) | 0 |
| V8 | Near duplicate | 5-gram MinHash + Jaccard ≥ 0,80 | 0 çift |
| V9 | Train/val leakage | Farklı split'te Jaccard ≥ 0,80 + aynı `scenario_id` | 0 çift |
| V10 | Kod syntax | Her kod bloğu `compile()`; çalıştırılabilir örneklerde beklenen çıktı | %100 |
| V11 | Matematik | Sonuç yeniden hesaplanır (`math.isclose`, 1e-6) | %100 |
| V12 | Kalite standartları | `DATA_QUALITY_STANDARDS.md` tablosu (15 madde) | %100 |

Ek olarak:

| # | Kapı | Yöntem | Eşik |
|---|---|---|---|
| V13 | Uzunluk dengesi | Kategori başına kısa/orta/uzun | %30/45/25 ±10 |
| V14 | Dil temizliği | Cümle bazında Türkçe/İngilizce | İngilizce ≤%20 |
| V15 | Validation dokunulmazlığı | Mevcut validation dosya SHA'ları öncesi/sonrası | Değişmedi |

---

## 3. Sızıntı politikası (ayrıntı)

1. **Grup anahtarı:** her örnek `topic` veya `scenario_id` taşır. Aynı gruptaki tüm
   belgeler aynı split'e gider (mevcut `CategoryDataset._group_key` mantığı).
2. **Şablon ailesi:** aynı şablonla üretilmiş örnekler (ör. "X kaçtır?" kalıbı)
   `template_id` ile işaretlenir; aynı `template_id` hem train hem validation'da
   bulunamaz.
3. **Cross-split near-dup:** eğitim setine alınacak her yeni belge, **mevcut
   validation'ın tamamıyla** Jaccard karşılaştırmasına girer. ≥0,80 ise train'e
   alınmaz.
4. **Validation kopyalanmaz:** yeni validation dosyaları yalnızca
   `training/data/development/validation/` altında; train dosyalarına sembolik
   kopya/link yasak.
5. **Mevcut validation değişmez:** entegrasyon öncesi ve sonrası
   `training/.token_cache` validation `.i32`/`.i8` dosyalarının SHA-256'sı alınır;
   fark varsa entegrasyon geri alınır.

---

## 4. Mevcut veri üzerinde çalıştırılan kontroller (gerçek sonuç)

`audit_dataset.py` ile bugünkü korpus:

| Kapı | Sonuç |
|---|---|
| V1 bozuk JSONL | 0 |
| V2–V4 chat format / sıra / boş assistant | 0 hata |
| V5 terminal EOS | 934/934 (%100) |
| V6 tokenizer uyumu | 0 uyuşmazlık |
| V7 exact duplicate | 0 |
| V8 near duplicate | 0 |
| V9 train/val leakage | 0 |
| V10 kod syntax | **0 kod bloğu var** (kapı uygulanamıyor — veri eksikliği) |
| V11 matematik | 62 denklem, 0 hata |
| V15 validation | Bu çalışmada değişmedi |

Yani mevcut veri **V1–V9, V11, V15'i geçiyor**; V10 uygulanamıyor çünkü chat
formatında kod örneği yok. Bu, `DATA_GAP_ANALYSIS.md` §3.5 ile tutarlıdır.

---

## 5. Araçlar

| Araç | Durum | Ne yapar |
|---|---|---|
| `audit_dataset.py` | **Mevcut** | Mevcut korpusun tam denetimi (V1–V11, V15) |
| `benchmark_capability.py` | **Mevcut** | 36 istemlik gerçek doğruluk ölçümü |
| `validate_new_data.py` | **Önerilen (henüz yok)** | Yeni klasörü V1–V14 ile denetler, `reports/gate_report.json` üretir |
| `build_eval_holdout.py` | Mevcut | Bağımsız held-out set üretimi |

`validate_new_data.py` için kabul edilmiş arayüz (entegrasyondan önce yazılmalı):

```bash
python training/k3_prep/data_development/validate_new_data.py \
  --input training/data/development \
  --existing training/dataset.json \
  --report training/data/development/reports/gate_report.json \
  --fail-on-error
```

Çıkış kodu 0 değilse veri manifest'e alınmaz.

---

## 6. Entegrasyon kapıları (ana sete alma)

Aşağıdakilerin **hepsi** sağlanmadan `dataset.json` değiştirilmez:

1. A1 pilotu tamamlanmış ve V1–V14 %100 geçmiş.
2. Kategori başına validation ≥20 belge; toplam validation ≈315.
3. Cross-split leakage 0; mevcut validation SHA'ları değişmemiş.
4. Yeni supervised toplam ≈740k; denge tablosu ±2 puan içinde.
5. `TRAIN_CATEGORY_WEIGHTS` yeniden hesaplanmış (ayrı onay) ve toplam 1,0.
6. Eğitim öncesi tam `audit_dataset.py` tekrar çalıştırılmış; önceki sayılarla
   fark gerekçelendirilmiş.
7. Benchmark taban çizgisi (3/36 ve 6/36) kayıtlı; yeni koşu aynı istemlerle
   yapılacak.

---

## 7. Eğitimden önce zorunlu testler (özet)

| Test | Zorunlu mu | Gerekçe |
|---|---|---|
| `unittest discover tests/integration` | **Evet** | Format/maskeleme/EOS regresyonu |
| `test_p1_masking.py` (20 test) | **Evet** | Tur-başı EOS ve prefix maskeleme |
| `audit_dataset.py` (tam) | **Evet** | Veri bütünlüğü |
| `validate_new_data.py` (V1–V14) | **Evet** (yazılınca) | Yeni veri kalitesi |
| `benchmark_capability.py` | **Evet** | Taban çizgisi/regresyon |
| Tokenizer smoke | Evet | Vocab 151.669 |
| Validation SHA karşılaştırması | **Evet** | Sızıntı/değişmezlik |

---

## 8. Sınırlar

1. `validate_new_data.py` henüz yazılmadı; kapıların bir kısmı bugün yalnızca
   `audit_dataset.py` içinde mevcut. Yeni veri üretilmeden önce yazılması gerekir.
2. Near-duplicate eşiği 0,80; 0,6–0,8 arası benzerlik "kabul" sayılır. Daha sıkı
   eşik yanlış pozitif üretir (Türkçe ekler nedeniyle).
3. Kod çalıştırma, modelin ürettiği değil **insan tarafından yazılmış** yeni veri
   için yapılır; güvenlik için `subprocess` yerine sınırlı `exec` kullanılmalıdır.
4. Bu plan mevcut veriyi değiştirmez; yalnızca yeni veri için kapı tanımlar.
