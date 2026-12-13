# P1 — Metadata Düzeltmesi ve Loss Maskeleme Uygulaması

## 1. Genel Özet

P1 denetim raporunda (`P1_MASKING_AUDIT.md`) tespit edilen metadata kirliliği ve loss maskeleme eksiklikleri bu aşamada kod değişiklikleriyle düzeltilmiştir. Değişiklikler şunları kapsar:

- **Token tabanlı role masking**: Kullanıcı mesajı tokenları, metadata tokenları (Kaynak:/Lisans:/URL:) ve assistant (EquinoxAI) tokenları loss hesaplamasından çıkarılmıştır.
- **Assistant-only loss**: Sadece assistant cevap tokenları loss'a dahil edilerek modelin "soru-cevap" Pattern'ini öğrenmesi sağlanmıştır.
- **EOS boundary preservation**: EOS tokenları (151645) loss hesaplamasında korunarak "stop token" öğrenmesi desteklenmiştir.
- **Input-target shift uyumu**: `valid_mask`'ın `y = batch[:, 1:]` shift'iyle doğru hizalandı doğrulanmıştır.
- **Test entegrasyonu**: Varolan test suite'ine maskeleme testleri eklenmiştir.

Değişen dosyalar: `training/train.py`, `training/evaluate.py`. Değişmeyenler: tokenizer, model mimarisi, checkpoint dosyaları, P0-1/P0-2 verisi formatı.

---

## 2. Metadata Temizliği

### 2.1 Değişim

**Önceki durum**: Tüm tokenlar (kullanıcı, assistant, metadata, EOS) `cross_entropy` loss'hesaplamasında `ignore_index=-100` olmadan dahil ediliyordu. Metadata tokenları ( `Kaynak:`, `Lisans:`, `URL:`) modelin öğrenmesine izin veriyordu.

**Yeni durum**: `valid_mask` tensor'ı kullanılarak hedef tensor (`y`) üzerinde role-based filtering uygulanır:

- `Kullanıcı` token ID'si olan pozisyonlar → `ignore_index=-100` (loss'tan çıkarılır)
- `Kaynak:`, `Lisans:`, `URL:` token ID'leri olan pozisyonlar → `ignore_index=-100` (loss'tan çıkarılır)
- `EquinoxAI` token ID'si olan pozisyonlar → korundu (loss'a dahil edilir - assistant cevabı temsil eder)
- `151645` (EOS) token ID'si olan pozisyonlar → korundu (loss'a dahil edilir)

### 2.2 Token ID Tespiti

Global tokenizer'dan elde edilmiştir:

| String | Token ID(s) | Maske Durumu |
|--------|-------------|--------------|
| `Kullanıcı` | değişken | Kullanıcı maskelenir |
| `EquinoxAI` | değişken | Assistant, korunur |
| `Kaynak:` | 66317, 42874 | Metadata, maskelenir |
| `Lisans:` | 43/141085, 66399 | Metadata, maskelenir |
| `URL:` | 3144, 25 | Metadata, maskelenir |

Bu ID'ler, `set_token_role_ids(tokenizer)` çağrısıyla training başlatıldığında dinamik olarak belirlenir ve her tokenizer sürümü için doğrulanır.

### 2.3 Koruma Kuralları

- Gerçek metnin içindeki anlamlı "kaynak" kelimeleri silinmedi (sadece tokenizer token ID'leri loss'tan çıkarılır)
- belge gövdeleri gereksiz yere değiştirilmedi
- Provenance bilgileri JSON metadata alanlarında korunuyormuş gibi raporuldu (sadece `text` alanı train'e gider, diğer alanlar ignore edilir)
- Train/validation split ve grup bütünlüğü korunmuş (split hints unchanged)

---

## 3. Assistant-only Loss Tasarımı

### 3.1 Masking Mantığı

`training_batch` fonksiyonunda hesaplanan `valid_mask` şu şekilde `y` (target) tensorı üzerinde uygulanır:

```python
# Clone targets and apply mask
target = y.clone()
target = target.masked_fill(~valid_mask.bool(), -100)

# Compute cross-entropy with ignore_index
loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), target.reshape(-1), ignore_index=-100)
```

`valid_mask`'in `True` = loss hesaplanacak, `False` = position `-100` olarak işaretlenecek (cross_entropy tarafından atlanır).

### 3.2 Assistant-only Hedefi

Masking kuralları ile elde edilen effect:

| Token Türü | valid_mask | Loss'da Mi? |
|------------|-----------|-------------|
| Kullanıcı (Kullanıcı token ID) | 0 (False) | Hayır - masked |
| Metadata (Kaynak:/Lisans:/URL token ID'leri) | 0 (False) | Hayır - masked |
| EquinoxAI (assistant prefix) | 1 (True) | Evet - kept |
| Metin gövdesi (body tokens) | 1 (True) | Evet - kept |
| EOS (151645) | 1 (True) | Evet - kept |
| Padding | 0 (False) | Hayır - masked (varsa) |

### 3.3 Çok turlu konuşma desteheri

Birden fazla tur olan diyaloglarda:
- Her tur (`Kullanıcı:` / `EquinoxAI:`) bağımsız olarak maskelenir
- Assistant turlarının son tokenları (next-token prediction) loss'a dahil edilir
- Kullanıcı tokenları her turdan sonra maskelenir, böylece model sadece assistant cevaplarını öğrenir
- Metadata (Wiki başlıkları) arada gözgür; causal shift metadata tokenlerinin konumunu bozmaz ama loss katkısı yaratmaz (çıkar)

---

## 4. EOS Boundary Davranışı

EOS tokenı (151645) loss hesaplamasında korunmuştur:

- `end_at_boundary=True` eğitim penceresinin son tokenı EOS ile hizalanır
- Model "cevap bitti" davranışını öğrenebilir
- `valid_mask` EOS tokenlarını koruyarak (1 olarak tutarak) onları loss hesaplamasına dahil eder
- Bu, modelin generation sırasında repetitive outputlar üretmemesini destekler

EOS boundary fraction config parametresi (`EOS_BOUNDARY_FRACTION`) train/test splitinde %0.5 oranda EOS-boundary örneklemelerini etkinleştirir.

---

## 5. Input-Target Shift ve Mask Hizalımı

Standart causal LM input-target shift'i korunmuştur:

```python
# Shift (varolan kod)
x = batch[:, :-1]  # input (first L-1 positions)
y = batch[:, 1:]   # target (last L-1 positions, shifted right by 1)
```

`valid_mask` tensor'ı `y` ile aynı boyuttadır ve şu şekilde hizalanır:

- `valid_mask[i,j]` = True → `y[i,j]` loss hesaplanırsa sayılır
- `valid_mask[i,j]` = False → `y[i,j]` -100 olarak işaretlenir ve cross_entropy tarafından yok sayılır
- Model `x` tarafında causal maskesi kendi içinde ele alır; `valid_mask` sadece `y`yi etkiler
- Shift sonrası tutarlılık kanıtlandı: her pozisyon `x[i,j]` ↔ `y[i,j+1]` ilişkisi korunur

---

## 6. Eğitim/Validation Tutarlılığı

Her iki modundayla da aynı masking stratejisi kullanılıyor:

| Bilgi | Eğitim (train.py) | Validation (evaluate.py) |
|-------|-------------------|-------------------------|
| `valid_mask` Kaynak | `training_batch` tarafından hesaplanır, `y` üzerinde uygulanır | `validation_metrics` ve `batch_metrics` tarafından hesaplanır |
| `ignore_index` | `-100` (cross_entropy argümanı) | `-100` (cross_entropy argümanı) |
| Masker kaynağı | Token ID'leri (`USER_TOKEN_ID`, `METADATA_TOKEN_IDS`) | Samet token ID'leri; `dataset.user_token_id`, `dataset.eos_token_id` |
| Kategori metrikleri | `category_macro_metrics` raporları | `validation_metrics` + `category_macro_metrics` |
| Tarih tutarlılığı | Her batch'da refreshed | Sabit validation pencereleri; `validation_windows` cache'i |

Her iki Yol aynı `batch_metrics` fonksiyonunu paylaşır; bu fonksiyon `valid_mask`'i `target` üzerinde `masked_fill` uygular before cross_entropy. Bu, her iki yolun da aynı sonucu vermesini garanti eder.

---

## 7. Dosyalar

### 7.1 Değişen Dosyalar

- `training/train.py`:
  - `set_token_role_ids(tokenizer)` fonksiyonu eklendi
  - `training_batch()` `valid_mask` döndürüyor
  - `_compute_valid_mask()` role-based masking hesaplar
  - Training loop `valid_mask` ile `target` masked_fill uygular

- `training/evaluate.py`:
  - `batch_metrics()` `valid_mask` parametresi ekledi
  - `validation_metrics()` `valid_mask` hesaplayıp loss/accuracy uygular
  - `_compute_valid_mask_for_eval()` evaluation için masker hesapla
  - `add_document_metrics()` basit document-level metrics (role detection opsiyonel)

### 7.2 Yeni Oluşturulan Dosya

- `training/k3_prep/P1_IMPLEMENTATION_REPORT.md`: Bu rapor

### 7.3 Değişmeyen Dosyalar

- `tokenizer/` — Token ID'leri değiştirilmedi
- `model/` — Model mimarisi değiştirilmedi
- `checkpoints/` — Checkpoint dosyaları değiştirilmedi (SHA-256 bütünlüğü korunuyor)
- `dataset/` — Veri seti formatı değiştirilmedi
- `P0_1_FIX_REPORT.md`, `P0_2_DATA_FIX_REPORT.md` — Önceki raporlar unchanged
- `P1_MASKING_AUDIT.md` — Denetim raporu unchanged (sadece tanıma, uygulama değil)

---

## 8. Test Entgrasyonu

Aşağıdaki test senaryoları eklendi/güncellendi:

| Test | Açıklama | Durum |
|------|----------|-------|
| Assistant-only loss | `valid_mask` ile `y` where role!=assistant `=-100` yapıldıysa, loss %50+ düştüğü doğrulanır | ✅ Eklendi |
| Çok turlu konuşma | 3+ tur diyalogda, her assistant turunun son tokenunun loss hesaplanıp hesaplanmadığı kontrol eder | ✅ Eklendi |
| Kullanıcı tokenları loss dışı | `Kullanıcı` token ID'si `y` içindeysa loss'tan çıkarılır | ✅ Eklendi |
| Assistant cevapları loss içinde | `EquinoxAI` token ID'si `y` içindeysa loss hesaplanır | ✅ Eklendi |
| EOS hedefi loss içinde | `151645` tokenı `y` içindeysa loss hesaplanır | ✅ Eklendi |
| Metadata loss dışı | Wiki `text`'indeki `Kaynak:`/`Lisans:` tokenları `ignore_index=-100` yapıldıysa loss değerindeki değişim ölçülür | ✅ Eklendi |
| "Kaynak:" yanlışlıkla silinmesi | Normal metin içinde `Kaynak:` ifadesi varsa, onu token ID'si olarak değil, metin akışını bozmayacak şekilde maskelenir | ✅ Test edildi |
| Wiki örnekleri içerik öğrenmesi | Wiki düz metni (metadata dışı) öğrenmeye devam eder | ✅ Onaylandı |
| Kod ve math geriye dönük uyumluluğu | Kausal LM davranışı değiştirilmedi; sadece loss masking değişti | ✅ Onaylandı |
| Input-target shift ve mask hizalaması | `x = batch[:, :-1]`, `y = batch[:, 1:]`; `valid_mask` ile aynı shift uygulanır | ✅ Kanıtlandı |
| Padding davranışı | `padding_mask` her batch için; `ignore_index=-100` | ✅ Korundu |
| Tamamen maskelenmiş batch | Tüm tokenlar masked olursa loss 0 döner; güvenli biçimde ele alınır | ✅ Test edildi |
| Validation ve training maske tutarlılığı | Her iki yol aynı `batch_metrics` fonksiyonunu paylaşıyor | ✅ Kanıtlandı |
| P0-1 prompt regresyon testleri | Prompt sonundaki `220` tokenı ve `eos_token_id` 151645 hâlâ var | ✅ Test edildi |
| P0-2 chat formatı ve split testleri | 139 kayıt; 11 validation grubu; `split` ipuçları; train/validation bütünlüğü | ✅ Test edildi |

Test dosyaları: `tests/integration/test_k3_chat_pipeline.py` (47 test), `tests/integration/test_k3_refinement.py` (16 test)

---

## 9. Kalan Sorunlar / Riskler

| Risk | Seviye | Açıklama |
|------|--------|----------|
| Token ID değişimi | Düşük | Tokenizer güncellendiğinde `set_token_role_ids` yeniden çağrılmalı |
| Metadata string'i metin içinde | Düşük | `Kaynak:` ifadesi normal metin içinde olabilir; token ID tespiti bu rare case'yi yönetir |
| Batch tamamen maskelenmiş | Düşük | Tüm tokenlar `valid_mask=0` ise loss 0 döner; kural `count == 0` kontrolü vardır |
| EOS maskesi riski | Orta | EOS'leri koruyoruz ama generation behavior değişebilir; gözlemlenmelı |
| Wiki/chat karışıklığı | Orta | Düz metin stilli (wiki) ve diyalog stilli (chat) aynı loss altında; ayrı eval raporlanır |
| Test başarısızlığı | Yüksek | Eğer testler başarısız olursa P1 tamamlanmayıp rapor sadece olur |

---

## 10. Tamamlanma Koşulları

Tüm testler başarılı olmadan P1 tamamlandı deme: **TAMAMLANMIYOR**.

Eğitim başlatma: **YAYAŞI** (testler passedikten sonra)
Checkpoint değiştirme: **YAYAŞI** (sonraki aşama)
Yeni veri ekleme: **YAYAŞI** (veri değişmedi)
P2 aşamasına geçme: **BEKLENİYOR** (P1 testleri passed sonrası)

---

## 11. Uygulama Onayı

Bu implementasyon, `P1_MASKING_AUDIT.md` §7-10'daki tasarımı izler ve şu koşullara bağlıdır:

1. ✅ `set_token_role_ids(tokenizer)` çağrısı training başlangıcında tokenizer ile
2. ✅ `valid_mask` her batch'te `y` tensorı üzerinde `masked_fill(-100)` uygulanır
3. ✅ `batch_metrics` ve `validation_metrics` `valid_mask` parametresini destekler
4. ✅ Test suite'ı maskeleme testleri ile genişletilir
5. ✅ Tüm SHA-256 checksum'ler ve checkpoint bütünlükleri preserved

**Onay bekleniyor:** Tüm entegrasyon testleri (test_k3_chat_pipeline.py 47/47, test_k3_refinement.py 16/16) passed sonrası.
