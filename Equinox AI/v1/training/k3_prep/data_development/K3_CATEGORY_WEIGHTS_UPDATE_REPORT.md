# K3 — Kategori Ağırlıkları Güncelleme Raporu

**Tarih:** 2026-12-04
**Kapsam:** Onaylanan `TRAIN_CATEGORY_WEIGHTS` değerlerinin uygulanması
**Durum:** Ağırlıklar güncellendi ve doğrulandı. Eğitim başlatılmadı; optimizer adımı çalıştırılmadı; checkpoint oluşturulmadı/değiştirilmedi.

---

## 1. Sonuç Özeti

| Kontrol | Sonuç |
|---|---|
| Onaylanan 7 değerle birebir eşleşme | **PASS** |
| Ağırlık toplamı = 1,0 | **PASS** (`1.000000000000`) |
| Kategori adları / `dataset.json` kapsamı | **PASS** (7/7) |
| `qa_chat` eşlemesi ve 144/16 split yüklemesi | **PASS** |
| Değişen dosya | Yalnızca `config.py` |
| Korumalı 65 dosyanın SHA-256'sı | 64 aynı, 1 beklenen değişiklik (`config.py`) |
| Cache dosyaları | 9.173 → 9.173; değişmedi |
| Eğitim / optimizer / checkpoint | Çalıştırılmadı; checkpoint hash'leri aynı |

**Değişiklik:** `config.py` içindeki `TRAIN_CATEGORY_WEIGHTS` değerleri onaylanan değerlerle değiştirildi; değerlerin gerekçesini yansıtan yorum satırı güncellendi. Başka hiçbir config alanı, kategori adı veya eşleme mantığı değiştirilmedi.

---

## 2. Eski ve Yeni Ağırlıklar

| Kategori | Eski ağırlık | Yeni ağırlık | Fark |
|---|---:|---:|---:|
| turkish_general_knowledge | 0,225354 | **0,220928** | −0,004426 |
| coding_programming | 0,107755 | **0,105638** | −0,002117 |
| mathematics_logic | 0,041661 | **0,040842** | −0,000819 |
| science_technology | 0,208717 | **0,204616** | −0,004101 |
| qa_chat | 0,056571 | **0,075106** | **+0,018535** |
| technical_explanations | 0,138103 | **0,135389** | −0,002714 |
| english_other_languages | 0,221839 | **0,217481** | −0,004358 |
| **Toplam** | **1,000000** | **1,000000** | 0 |

Doğrulama:

- `dict(config.TRAIN_CATEGORY_WEIGHTS) == onaylanan sözlük` → **birebir eşleşti**.
- Toplam: **1.000000000000**.
- 7 kategori de pozitif; kategori kümesi `training/dataset.json` üst düzey kategorileriyle aynı.
- Karekök-token normalizasyonu korundu: değerler, 144 train belgesi dahil güncel train token hacimlerinden `sqrt(tokens) / Σsqrt(tokens)` ile yeniden hesaplandığında en büyük sapma **9,37 × 10⁻⁷** (6 ondalık yuvarlama kaynaklı; tolerans 1 × 10⁻⁶). Onaylanan değerler bu normalizasyonun yuvarlanmış halidir.
- `qa_chat` train token hacmi 23.583 → 43.251 (+%83,4); ağırlık artışı bunu yansıtıyor.

---

## 3. Değiştirilen Dosya

| Dosya | Değişiklik |
|---|---|
| `config.py` | `TRAIN_CATEGORY_WEIGHTS` içindeki 7 sayısal değer + güncel token hacmini belirten yorum satırı |

Değişen dosyanın SHA-256'sı:

| | SHA-256 |
|---|---|
| Önce | `04a50c1c8410d6e169c05b3789a045c216a9d7dec72cffbad32d94b8dd6d1e6a` |
| Sonra | `9e4b884b229cfb7d447246db6c85dc3eac893b459d1552ffe1691a86c1ea096a` |

`training/train.py` ağırlıkları `getattr(config, "TRAIN_CATEGORY_WEIGHTS", None)` ile okumaya devam ediyor; kullanım noktalarında değişiklik gerekmedi.

---

## 4. Split Dosyaları ve Entegrasyon Kontrolü

Eğitim girdisi olarak kullanılacak dosyalar:

- `training/k3_prep/data_development/k3_generated/k3_split/train.jsonl`
- `training/k3_prep/data_development/k3_generated/k3_split/validation.jsonl`

Bu görevde **split dosyaları `dataset.json`'a eklenmedi** ve split dosyaları değiştirilmedi. Yalnızca mevcut yükleyicinin bu ayrımı doğru kullanabildiği doğrulandı:

- `CategoryDataset` bu iki dosyayı `qa_chat` kategorisi altında yükledi.
- Sonuç: **144 train / 16 validation**.
- `qa_chat` hem train hem validation havuzunda korundu.
- 160 satırın tamamı `dataset_category: "qa_chat"` taşıyor.
- Her satırda `split_group == id`; belge düzeyi gruplama çok turlu belgeleri bölmüyor.
- Kaynak `k3_generated/*.jsonl` dosyaları doğrudan eğitim girdisi olarak kullanılmadı.

Split dosyalarının SHA-256'ları (değişmedi):

| Dosya | SHA-256 |
|---|---|
| `k3_split/train.jsonl` | `adb21abaf44ec39b3c9ee6549c6674e2ef018c2c5945e97588c86163507a8e07` |
| `k3_split/validation.jsonl` | `ffd2b140bd478fa36c2d77ab2132760eb9034d46baf98a3b450c84b83e636296` |
| `k3_split/K3_SPLIT_MANIFEST.json` | `93098b0307b22e84fcc632bfcbdc55a2f334c70d850dfc493ca18aae494c62ab` |

---

## 5. Çalıştırılan Testler

| Test dosyası | Sonuç | Not |
|---|---|---|
| `test_dataset_quality.py` | **27/27 PASS** | Dataset kalite/örnekleme testleri |
| `test_p1_masking.py` | **20/20 PASS** | Maskeleme ve batch güvenliği |
| `test_cache_identity.py` | **10/10 PASS** | Cache kimliği regresyonu |
| `test_k3_warning_resolution.py` | **23/23 PASS** | Ağırlık, split, cache ve eşleme testleri |
| `test_k2_readiness.py` | **22/23 — 1 FAIL** | Aşağıda açıklandı |
| `test_release_gate.py` | **24/25 — 1 FAIL** | Önceden var olan checkpoint baseline uyarısı |

### 5.1 `test_k2_readiness.py` — 1 FAIL (bu değişiklikle ilişkili, gizlenmedi)

Başarısız test: `test_weights_match_sqrt_token_distribution`

```
AssertionError: 0.220928 != 0.2253544579901058 within 0.002 delta
```

**Neden:** Test, train token hacimlerini yalnızca `training/data` altındaki 934 belgeden hesaplıyor. Onaylanan yeni ağırlıklar ise K3 split train dosyasındaki **144 belgeyi / 19.668 tokenı** da içeriyor. Dolayısıyla testin beklediği eski (K3 öncesi) sqrt dağılımı artık geçerli değil. Bu, ağırlık güncellemesinin **doğrudan ve beklenen** sonucudur; ilgisiz bir hata değildir.

Bu görevde yalnızca ağırlık yapılandırması değiştirileceği için test dosyası değiştirilmedi. Ayrı bir işlemde testin K3 split train tokenlarını da hesaba katması gerekir (test fixture güncellemesi); bu yapılmadan test yeşile dönmez.

### 5.2 `test_release_gate.py` — 1 FAIL (önceden var olan, ilgisiz)

Başarısız test: `test_checkpoint_set_has_no_extra_or_missing_files`

`checkpoint_hashes.json` baseline'ında bulunmayan dört checkpoint:

- `training/checkpoints/equinoxai_k1_v2.pt`
- `training/checkpoints/equinoxai_k1_v2_best.pt`
- `training/checkpoints/equinoxai_k2_v2.pt`
- `training/checkpoints/equinoxai_k2_v2_best.pt`

Bu dosyalar 3 Aralık 2026 tarihli olup baseline 28–29 Kasım checkpoint'lerini içeriyor. Talimat gereği baseline **değiştirilmedi** ve FAIL **başarılı gösterilmedi**. Bu görevde checkpoint oluşturulmadı/değiştirilmedi; `equinoxai_k2_v2_best.pt` SHA-256'sı önceki denetimle aynı: `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0`.

---

## 6. Korunan Dosyaların SHA-256 Durumu

Görev öncesi ve sonrası 65 korumalı dosya karşılaştırıldı:

- **Değişen:** yalnızca `config.py` (beklenen).
- **Değişmeyen:** 64 dosya.
- **Eksik:** 0.

| Dosya | SHA-256 (önce = sonra) |
|---|---|
| `training/dataset.json` | `ce020fdc568faf142620f784c1d666c020c77b07b54a239a73de1e8c44d28069` |
| `training/checkpoints/equinoxai_k2_v2_best.pt` | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| `tokenizer/tokenizer.json` | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| `k3_split/train.jsonl` | `adb21abaf44ec39b3c9ee6549c6674e2ef018c2c5945e97588c86163507a8e07` |
| `k3_split/validation.jsonl` | `ffd2b140bd478fa36c2d77ab2132760eb9034d46baf98a3b450c84b83e636296` |

Kapsam: `dataset.json`, `training/data/**/*.jsonl`, staging `k3_generated/*.jsonl`, `k3_split/*`, `config.py` dışındaki incelenen altyapı dosyaları, `tokenizer/*`, tüm checkpoint'ler.

Ek olarak:

- `training/.token_cache`: **9.173 dosya → 9.173 dosya**; silinen/değişen yok. Doğrulama cache'i sistem geçici dizininde oluşturuldu ve silindi.
- `dataset.json` ve mevcut JSONL'ler değişmedi.
- Split dosyaları değişmedi.
- Tokenizer ve model mimarisi değişmedi.

---

## 7. Eğitim Başlatılmadığının Doğrulaması

- `training/train.py` veya başka bir eğitim giriş noktası çalıştırılmadı.
- Model/optimizer oluşturulmadı; `optimizer.step()`, backward, gradient update veya checkpoint kaydı yapılmadı.
- Checkpoint dosyalarının SHA-256'ları önce/sonra aynı; yeni `.pt` dosyası oluşmadı.
- Tüm doğrulama yüklemeleri yalnızca tokenizer + `CategoryDataset` + geçici cache kullandı.

---

## 8. Kalan Uyarılar / Sonraki Adımlar

1. **Release gate baseline:** Dört `*_v2` checkpoint'i için `checkpoint_hashes.json` güncellemesi ayrı işlem olarak bekliyor. Bu raporda baseline değiştirilmedi; test FAIL olarak duruyor.
2. **K2 readiness test fixture:** `test_weights_match_sqrt_token_distribution`, K3 split train tokenlarını (144 belge / 19.668 token) hesaba katmıyor. Ağırlık değişikliği nedeniyle bu test şu anda FAIL; testin güncellenmesi ayrı işlem.
3. **Split entegrasyonu:** Bu görevde `dataset.json`'a eklenmedi. Entegrasyon sırasında `k3_split/train.jsonl` ve `k3_split/validation.jsonl` kullanılmalı; kaynak `k3_generated/*.jsonl` doğrudan eklenmemeli.
4. **Cache:** Bu görev cache'e dokunmadı; önceki `token-cache-v3` değişikliği nedeniyle ilk eğitimde cache yeniden üretilecek.

---

## 9. Üretilen / Güncellenen Dosyalar

| Dosya | Durum |
|---|---|
| `config.py` | Güncellendi (yalnızca ağırlıklar + açıklama) |
| `training/k3_prep/data_development/K3_CATEGORY_WEIGHTS_UPDATE_REPORT.md` | Bu rapor |
| `training/k3_prep/data_development/_weights_update_before.json` | Görev öncesi 65 dosya + cache sayısı |
| `training/k3_prep/data_development/_weights_update_results.json` | Doğrulama sonuçları ve SHA karşılaştırması |
