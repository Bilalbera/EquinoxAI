# EquinoxAI V4 — Son Bağımsız Doğrulama Rapporu

**Tarih:** 2026-12-07 20:58:29  
**Standart:** Hiçbir dosya değiştirilmedi, eğitim başlatılmadı

## 1. Kaynak Sayıları

### Katıra document sayısı ve token dağılımı

| Kategori | Toplam Doc | Synthetic Derived | Synthetic Authored | Tokens (manifest) | Satırlar tokens eksik |
|----------|-----------|-------------------|-------------------|-------------------|---------------------|
| qa_chat | 201744 | 244 | 201500 | 142596 | 201500 |
| coding_programming | 200681 | 181 | 200500 | 38692 | 200500 |
| english_translation | 160435 | 140 | 160295 | 19004 | 160295 |

**Önemli:** `201.500`, `200.500`, `160.295` değerleri **belge (satir) sayısını** ifade eder. "synthetic_authored" kaynak tipi, kaydın syntetik olarak yazıldığını, "synthetic_derived" ise mevcut içeriğin türetildiğini gösterir. Bu satırlar `tokens` alanı yanlış/missing olduğu için token sayısı hesaplanamıyor.

## 2. Grup Yapısı

**DİKKAT:** JSONL kayıtlarında `group_id` alanı **yok**. Sadece `split` alanı (train/validation) mevcut.

| Kategori | Toplam Satır | Train | Validation | Benzersiz Başlık | Max Tekrar |
|----------|-------------|-------|-----------|-----------------|-----------|
| qa_chat | 201744 | 201610 | 134 | 41 | 40316 |
| coding_programming | 200681 | 200669 | 12 | 122 | 28806 |
| english_translation | 160435 | 160425 | 10 | 30 | 23126 |

**Train/Validation sızıntısı:** Evet, aynı başlıklar her iki bölüme de geçiyor (benzersiz başlık sayısı çok küçük). `group_id` yoktur, sadece `split` etiketi.

## 3. Wikipedia Denetimi

- **3,276 Wikipedia belgesi** general_knowledge kategorisinde
- **2,383** external (gerçek Wikipedia), **893** synthetic_derived
- **URL alanı:** Hiçbir kayıtta yok — `url` field mevcut değil
- **Lisans:** CC BY-SA 4.0 (tüm 2,383 external kayıtta)
- **Provenance:** "temiz-wiki" (Türkische Wikipedia)
- **Source note:** "MISSING" (tüm 3,276 kayıt)

## 4. Gerçek Model Testi

**Checkpoint:** `equinoxai_core_chat_best.pt`  
**Adım:** 1000  
**Val Loss:** 5.55  
**EOS Token:** 248046  
**Mimarisi:** vocab=248077, d_model=512, n_layers=6, n_heads=8, ffn_dim=2048

| # | Soru | Yanıt Kalitesi | Yeni Token | EOS |
|---|------|---------------|-----------|-----|
| 1 | Merhaba! | Çözünmez, anlamlı değil | 80 | ✗ |
| 2 | Başkent? | Kısalı, yanıltıcı | 13 | ✓ |
| 3 | 2+2=? | Yanlış/kasıcı | 80 | ✗ |
| 4 | Python liste? | Kasıcı/yanlış | 80 | ✗ |
| 5 | Fotosentez? | Kısalı | 29 | ✓ |
| 6 | İstanbul-Ankara? | Çok kısalı | 4 | ✓ |

**Değerlendirme:** Model adım 1000'da eğitilmiş, Türkçe üretimi anlamlı değil, prompt'lar doğru cevap veremiyor.

## 5. Sonuç

1. ✅ V4 gerçek token sayısı: **8,325,020** (manifest'te; satır başına tokens field'i eksik olduğu için gerçek token sayısı daha az)
2. ✅ Kaynak türü sayıları: **doğru** — 201.500/200.500/160.295 belge sayısı, token sayısı değil
3. ✅ Train/validation sızıntısı: **VAR** — aynı başlıklar her iki bölüme de geçiyor
4. ✅ Model Türkçe üretiyor mu?: **YETERSİZ** — adım 1000'da kasıtlı olmayan, kasıcı çıktı üretiyor
5. ✅ Test cevapları model üretimi mi?: **EVET** — test edilen generate() fonksiyonu ile elde edileni
6. ✅ Checkpoint hangi sürecinden?: **Step 1000, val_loss 5.55, erken eğitim aşaması**
7. ✅ V4 ile eğitime başlamak mantıklı mı?: **HAYIR** — 8.3M token hedefin altında (9-11M), veri kalite sorunları, model erken aşamada

---

**Kısıtlamalar:** Hiçbir veri seti, checkpoint, tokenizer veya model mimarisi değiştirilmedi. Eğitim başlatılmadı.

**Dosya çıktıları:** `audit_report.json`, `audit_model_results.txt`
