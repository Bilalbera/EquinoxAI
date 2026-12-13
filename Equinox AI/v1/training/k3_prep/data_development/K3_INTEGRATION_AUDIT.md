# EquinoxAI — K3 Veri Entegrasyon ve Eğitim Öncesi Denetim Raporu

**Tarih:** 4 Aralık 2026  
**Kapsam:** 160 K3 staging belgesinin mevcut eğitim altyapısıyla entegrasyon denetimi  
**Yöntem:** Yalnızca okuma + geçici dizinde simülasyon  
**Sonuç:** **KOŞULLU HAZIR** — 7 PASS, 3 WARNING, 0 FAIL (ayrıca 1 ağırlık güncelleme uyarısı)

> Eğitim başlatılmadı. `optimizer.step()` çağrılmadı. `dataset.json`, mevcut JSONL verileri, checkpoint'ler, tokenizer, config ve mevcut token cache'leri değiştirilmedi. Birleşik veri yalnızca geçici bellekte/geçici cache dizininde oluşturuldu ve denetim sonunda silindi.

---

## 1. Şema uyumluluğu — **PASS**

İncelenen dosyalar: `dataset.py`, `chat_format.py`, `train.py`, `evaluate.py`, `config.py`, `dataset.json`, K3 üretim raporu ve 8 staging JSONL dosyası.

| Denetim | Sonuç |
|---|---|
| Staging belge sayısı | 160 / 160 |
| JSONL parse hatası | 0 |
| Zorunlu alan eksiği | 0 |
| `parse_chat_turns` hatası | 0 |
| Boş kullanıcı/assistant turu | 0 |
| Tur sırası hatası | 0 |
| Assistant dönüşü | 180 |
| Çok turlu belge | 20 (40 assistant dönüşü) |

Staging kaydı şu alanları taşır:

```json
{"id","title","category","dataset_category","doc_type","dialogue_type",
 "source_type","license","provenance","split","text"}
```

`CategoryDataset._read_file_entries` yalnızca `text` alanını ve bilinen metadata anahtarlarını (`split`, `title`, `url`, `topic`, `path`) kullanır; diğer alanlar sessizce metadata olarak taşınır ve yüklemeyi bozmaz. Bu nedenle fazladan alanlar **desteklenmeyen özellik değildir**.

**Yükleme testi:** 160 belge, `CategoryDataset` ile geçici cache'e yüklendi; `invalid_documents = 0`, `duplicate_sources = 0`. Tüm belgeler okunabildi.

### 1.1 Kategori adları — **WARNING**

Staging'de 8 kaynak kategori adı vardır:

`genel_turkce_sohbet`, `bilgi_sorulari`, `matematik`, `python_programlama`, `javascript_programlama`, `ingilizce_ceviri`, `mantik_akil_yurutme`, `cok_turlu_konusma`

Bunlar `dataset.json` içindeki 7 yükleme kategorisinden farklıdır. Her staging kaydında `dataset_category: "qa_chat"` alanı vardır; simülasyonda bu eşleme kullanıldı ve yükleme sorunsuz geçti.

**Risk:** Dosyalar `dataset.json`'a ayrı 8 kategori olarak eklenirse:

1. `config.TRAIN_CATEGORY_WEIGHTS` bu adları içermediği için ağırlıkları **0** olur ve eğitimde hiç örneklenmezler.
2. Tüm satırlarda `split: "train"` olduğundan bu kategorilerin validation tarafı boş kalır; `evaluate.category_macro_metrics` “Categories without validation documents” hatası verir.

**Öneri:** Staging dosyalarını `qa_chat` kategorisi altına ekleyin (mevcut `dataset_category` alanı bunu işaret ediyor) veya 8 kategoriyi ayrı ekleyecekseniz `TRAIN_CATEGORY_WEIGHTS`'i ve validation split'ini birlikte tanımlayın.

---

## 2. Birleşik veri seti simülasyonu — **PASS**

Mevcut 934 belge + 160 staging belgesi, `dataset.json` değiştirilmeden, yalnızca bellekte birleştirildi; token cache sistem geçici dizininde oluşturuldu.

| Ölçüt | Mevcut | Yeni | Birleşik | Beklenen | Fark |
|---|---:|---:|---:|---:|---:|
| Belge | 934 | 160 | **1.094** | 1.094 | **0** |
| Toplam token | 1.488.926 | 21.850 | **1.510.776** | — | — |
| Supervised token | 1.478.622 | 16.959 | **1.495.581** | 1.495.581 | **0** |
| Assistant-supervised token | 14.543 | 16.236 | **30.779** | 30.779 | **0** |
| Assistant / supervised | %0,98 | — | **%2,058** | ~%2,058 | **0** |
| Supervised EOS | 1.271 | 180 | **1.451** | — | — |

Teorik değerlerin üçü de (belge, assistant token, supervised token) **birebir** doğrulandı; zorlama yapılmadı.

### 2.1 Yeni verinin token dağılımı

| Kaynak kategori | Belge | Assistant turu | Assistant token | Kullanıcı token | Toplam token |
|---|---:|---:|---:|---:|---:|
| Genel Türkçe sohbet | 30 | 30 | 1.571 | 436 | 2.314 |
| Bilgi soruları | 25 | 25 | 3.081 | 274 | 3.631 |
| Matematik | 15 | 15 | 2.392 | 392 | 2.952 |
| Python | 20 | 20 | 1.194 | 330 | 1.907 |
| JavaScript | 20 | 20 | 1.325 | 340 | 2.023 |
| İngilizce ve çeviri | 15 | 15 | 1.566 | 300 | 2.029 |
| Mantık ve akıl yürütme | 15 | 15 | 2.030 | 564 | 2.773 |
| Çok turlu konuşma | 20 | 40 | 3.077 | 690 | 4.221 |
| **TOPLAM** | **160** | **180** | **16.236** | **3.326** | **21.850** |

Kalan 1.565 token; rol etiketleri (`Kullanıcı:`, `EquinoxAI:`), satır sonları ve yapısal ayırıcılardır (supervised değildir).

### 2.2 Birleşik verinin dataset kategorilerine göre dağılımı

| Dataset kategorisi | Belge | Train | Validation | Token | Supervised | EOS |
|---|---:|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 202 | 182 | 20 | 420.167 | 420.167 | 202 |
| coding_programming | 39 | 34 | 5 | 97.390 | 97.390 | 39 |
| mathematics_logic | 20 | 18 | 2 | 14.451 | 14.451 | 20 |
| science_technology | 184 | 162 | 22 | 364.909 | 364.909 | 184 |
| qa_chat | 299 | 288 | 11 | 47.844 | 32.649 | 656 |
| technical_explanations | 92 | 77 | 15 | 164.201 | 164.201 | 92 |
| english_other_languages | 258 | 233 | 25 | 401.814 | 401.814 | 258 |
| **TOPLAM** | **1.094** | **994** | **100** | **1.510.776** | **1.495.581** | **1.451** |

`qa_chat` yeni verilerle 139 → 299 belgeye, 15.690 → 32.649 supervised tokena çıktı.

---

## 3. Train/validation split denetimi — **WARNING**

### 3.1 Mevcut ayrım

`CategoryDataset` grup-farkında (group-aware) bölme ile mevcut veride **834 train / 100 validation** üretiyor. Bu değer denetimde birebir doğrulandı. Mevcut validation dokümanları ve pencereleri değiştirilmedi.

### 3.2 Staging'in mevcut davranışı

Tüm staging kayıtlarında `split: "train"` alanı vardır. `dataset.py` bu ipucunu **zorunlu train** olarak yorumlar. Birleşik simülasyonda sonuç:

- **994 train / 100 validation**
- 160 yeni belgenin **tamamı train** tarafında
- Yeni validation belgesi yok

Bu bir hata değildir; mevcut validation'ı korur. Ancak K3'ün yeni sohbet dağılımındaki iyileşmesini ölçmek için yeni validation örnekleri yoktur.

### 3.3 Önerilen deterministik split

Belge seviyesinde, kategori katmanlı, `seed=42` ile simüle edilen öneri: **144 train / 16 validation (%10)**.

| Kategori | Belge | Train | Validation |
|---|---:|---:|---:|
| Genel Türkçe sohbet | 30 | 27 | 3 |
| Bilgi soruları | 25 | 22 | 3 |
| Matematik | 15 | 13 | 2 |
| Python | 20 | 18 | 2 |
| JavaScript | 20 | 18 | 2 |
| İngilizce ve çeviri | 15 | 14 | 1 |
| Mantık ve akıl yürütme | 15 | 14 | 1 |
| Çok turlu konuşma | 20 | 18 | 2 |
| **TOPLAM** | **160** | **144** | **16** |

Kurallar:
- Aynı belge iki tarafa düşmez; her belge atomik birimdir.
- Çok turlu konuşmalar bölünmez; 2 validation belgesi de tam diyalog olarak ayrılır.
- Staging'de tam/yakın tekrar yoktur (üretim raporu: 0), bu nedenle tekrar sızıntısı riski yoktur.
- Mevcut 100 validation belgesi korunur; yeni validation ayrı bir `split: "validation"` dosyasıyla eklenmelidir.

**Uyarı:** Bu öneriyi uygulamak için staging JSONL'lerindeki `split` alanının bir kısmını değiştirmek veya ayrı bir validation dosyası oluşturmak gerekir. Bu denetimde hiçbir dosya değiştirilmedi.

---

## 4. Tokenizer uyumluluğu — **PASS**

| Alan | Değer | Beklenen | Durum |
|---|---|---|---|
| Tokenizer SHA-256 | `2495c99f…b498f8e` | aynı | PASS |
| Vocab | 248.077 | 248.077 | PASS |
| PAD | 248044 | 248044 | PASS |
| BOS | 248045 | 248045 | PASS |
| EOS | 248046 | 248046 | PASS |
| `config.VOCAB_SIZE` | 248.077 | 248.077 | PASS |
| `MAX_SEQ_LEN` | 1000 | 1000 | PASS |
| Token ID aralığı | 0 ≤ id < 248.077 | geçerli | PASS |
| EOS sınırları | tur başına 1 EOS | 180/180 | PASS |

Yeni veriler gerçek tokenizer ile yeniden işlendi; 160/160 belge geçerli ID üretti. EOS, her assistant turunun sonunda tek kez ve loss içinde yer alıyor.

---

## 5. Cache uyumluluğu ve güvenliği — **WARNING**

| Denetim | Sonuç |
|---|---|
| Mevcut cache kimliği | `ce9e20d4a7547238` |
| Birleşik cache kimliği | `57794b875e0423ef` |
| Kimlikler farklı mı? | **Evet — PASS** |
| Eski cache yanlışlıkla kullanılabilir mi? | **Hayır** (birleşik manifest farklı kimlik üretir) |
| Mevcut cache dosyaları | 9.173 dosya, **0 değişti, 0 silindi** |
| Geçici cache konumu | Sistem geçici dizini (denetim sonunda silindi) |

**Kritik bulgu:** `cache_identity` yalnızca manifest yapısını (kategori tanımları, yollar, başlıklar, `seq_len`, EOS, seed, validation oranı, maskeleme şeması, tokenizer parmak izi) hash'ler; **kaynak dosyanın bayt içeriğini hash'lemez**.

Deney: aynı yol ve aynı manifest ile bir JSONL dosyasının içeriği tamamen değiştirildiğinde cache kimliği **değişmedi** (`be5ed7966b40faf2` → `be5ed7966b40faf2`).

Sonuç:
- Manifest değiştiğinde (K3 entegrasyonunda olduğu gibi) yeni cache kimliği oluşur; eski cache güvenle yeniden kullanılmaz. **PASS**
- Bir kaynak JSONL yerinde düzenlenir de manifest aynı kalırsa eski token cache **bayat** kalabilir. **WARNING**

**Öneri:** K3 entegrasyonunda yeni bir cache dizini kullanın (kimlik zaten farklı) veya kaynak içerik hash'ini `cache_identity`'ye ekleyin. Mevcut cache'leri silmeyin.

---

## 6. Batch simülasyonu — **PASS**

Birleşik dataset'ten gerçek (sentetik olmayan) eğitim batch'i üretildi; model ileri geçişi bu batch üzerinde çalıştırıldı.

| Denetim | Değer | Durum |
|---|---|---|
| `x` boyutu | `[2, 1000]` | PASS |
| `y` boyutu | `[2, 1000]` | PASS |
| Loss maskesi boyutu | `[2, 1000]` | PASS |
| `x` / `y` dtype | `torch.int64` | PASS |
| Maske dtype | `torch.bool` | PASS |
| Supervised hedef | 1.584 | PASS |
| Maskelenen hedef | 416 | PASS |
| PAD tokenı | 0 | PASS |
| Token ID aralığı | geçerli | PASS |
| Attention mask | Gerekmiyor (tüm pencereler tam, padding yok) | PASS |
| Causal shift | `x[:,1:] == y[:,:-1]` | PASS |

**Padding davranışı:** `CategoryDataset` kısa belgeleri aynı split içinde birleştirerek `seq_len + 1` tokenlık tam pencereler üretir; padding kullanılmaz. Bu nedenle modelde ayrı attention maskesi yoktur ve PAD tokenı batch'te görünmez. Değişken uzunluklu padding'e geçilirse modelin attention maskesi desteği eklenmelidir (mevcut kapsamda gerekli değil).

### 6.1 Çok turlu ve causal hizalama

Örnek: `k3gen_cok_turlu_konusma_001`

| Denetim | Değer | Durum |
|---|---|---|
| Assistant turu | 2 | PASS |
| Dizi uzunluğu | 261 token | — |
| Supervised hedef | 208 | PASS |
| EOS hedefi | 2 (tur başına 1) | PASS |
| Causal shift | `x[1:] == y[:-1]` | PASS |
| Kullanıcı hedefleri maskeli | Evet | PASS |

Çok turlu diyalog tek belge olarak işlendi; turlar bölünmedi, her assistant cevabından sonra EOS hedefi oluştu.

---

## 7. CUDA / BF16 forward ve loss testi — **PASS**

| Alan | Değer |
|---|---|
| Cihaz | `cuda` — NVIDIA GeForce RTX 5060 Ti (17,1 GB) |
| Precision | **BF16** (`torch.bfloat16`) |
| Checkpoint | `training/checkpoints/equinoxai_k2_v2_best.pt` |
| Logits boyutu | `[1, 1000, 248077]` |
| Logits dtype | `torch.bfloat16` |
| Loss | **5,0647** |
| Finite | Evet (loss ve tüm logits) |
| Supervised hedef | 584 |
| CUDA peak bellek | 2,866 GB |
| Gradient | 0 (backward çağrılmadı) |
| `optimizer.step()` | Çağrılmadı |

Forward `torch.no_grad()` + autocast altında çalıştırıldı. Model `eval()` modundaydı; dropout devre dışıydı. Checkpoint yüklenirken yalnızca okundu, kaydedilmedi.

---

## 8. Model ağırlıklarının değişmediği doğrulaması — **PASS**

| Denetim | Sonuç |
|---|---|
| Parametre toplamı (önce) | 4233,679069318249 |
| Parametre toplamı (sonra) | 4233,679069318249 |
| Tüm state_dict tensörleri birebir eşit | **Evet** |
| Gradyan oluştu mu? | Hayır (0 tensor) |
| Checkpoint yeniden kaydedildi mi? | Hayır |

Forward öncesi tüm ağırlıkların CPU kopyası alındı; sonrasında `torch.equal` ile tek tek karşılaştırıldı. Hiçbir tensör değişmedi.

---

## 9. Checkpoint ve tokenizer SHA-256 karşılaştırması — **PASS**

| Denetim | Sonuç |
|---|---|
| Korumalı dosya | 64 |
| Değişen | **0** |
| Eksik | **0** |
| K2 best SHA (önce) | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| K2 best SHA (sonra) | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |
| Mevcut cache dosyası | 9.173 |
| Cache değişen / silinen | **0 / 0** |

Kapsam: `dataset.json`, `chat_format.py`, `dataset.py`, `train.py`, `evaluate.py`, `config.py`, `model/model.py`, tokenizer dosyaları, `training/data/**/*.jsonl`, tüm `training/checkpoints/*.pt` ve `training/k3_prep/*.pt`, staging JSONL dosyaları.

Ayrıntılı sonuçlar: `_integration_audit_results.json`.

---

## 10. Tespit edilen sorunlar ve öneriler

| # | Önem | Sorun | Öneri |
|---|---|---|---|
| 1 | **WARNING** | 8 staging kategori adı `dataset.json` ve `TRAIN_CATEGORY_WEIGHTS` içinde yok. Ayrı kategori olarak eklenirse ağırlık 0 olur ve validation boş kalır. | Dosyaları `qa_chat` altına ekleyin (mevcut `dataset_category` alanı bunu işaret ediyor). Ayrı kategori isterseniz ağırlık + validation split birlikte tanımlayın. |
| 2 | **WARNING** | Tüm staging kayıtlarında `split: "train"` var; yeni veriler için validation ayrılmıyor (birleşik 994/100). | Yeni validation ölçümü isteniyorsa 144/16 önerilen split'i ayrı bir validation dosyasıyla uygulayın; çok turlu belgeleri bölmeyin. |
| 3 | **WARNING** | `cache_identity` kaynak dosya içeriğini hash'lemiyor; yerinde içerik değişikliğinde eski cache bayat kalabilir. | Yeni cache dizini kullanın veya cache kimliğine içerik hash'i ekleyin. Mevcut cache'i silmeyin. |
| 4 | **WARNING** | `config.TRAIN_CATEGORY_WEIGHTS` qa_chat için 0,056571; qa_chat token hacmi 25.994 → 47.844'e çıkıyor. Ağırlık yeniden hesaplanmazsa yeni sohbet verisi amaçlanan oranda örneklenmez. | Entegrasyondan sonra karekök-token ağırlıklarını yeniden hesaplayın ve toplamı 1,0'a normalize edin. |
| 5 | INFO | `train.train.load_corpus` eski/alternatif yolda EOS olarak `token_to_id(" ")` kullanıyor. | `main()` bu yolu kullanmıyor (CategoryDataset kullanılıyor); yine de ileride bu fonksiyon kullanılacaksa EOS `<|im_end|>` olarak düzeltilmeli. |
| 6 | INFO | Modelde padding attention maskesi yok. | Mevcut tam-pencere birleştirme yönteminde gerekli değil; değişken uzunluklu batch'e geçilirse eklenmeli. |

### Entegrasyon için önerilen sıra

1. Staging dosyalarını `qa_chat` kategorisine bağlayan manifest girdilerini ekleyin (`source_type: authored_for_k3`, `split: train`).
2. Yeni validation ölçümü isteniyorsa 16 belgeyi ayrı bir `split: "validation"` dosyasına ayırın (önerilen dağılım §3.3).
3. `TRAIN_CATEGORY_WEIGHTS`'i güncel qa_chat token hacmiyle yeniden hesaplayın.
4. Yeni cache dizini ile ilk yüklemeyi yapın; eski `ce9e20d4a7547238` cache'ini yeniden kullanmayın.
5. Kısa bir doğrulama eğitimi öncesi bu denetimi tekrar çalıştırın.

---

## 11. Genel değerlendirme

| Bölüm | Durum |
|---|---|
| Şema ve yükleme | **PASS** |
| Kategori uyumu | **WARNING** (qa_chat eşlemesiyle çözülür) |
| Birleşik istatistikler | **PASS** (beklenen değerlerle birebir) |
| Split | **WARNING** (yeni validation yok) |
| Tokenizer | **PASS** |
| Cache | **WARNING** (içerik değişikliği algılanmıyor) |
| Batch / maske / causal shift | **PASS** |
| CUDA/BF16 forward | **PASS** |
| Ağırlık değişmezliği | **PASS** |
| SHA-256 bütünlüğü | **PASS** |

**Sonuç:** 160 belge mevcut yükleyiciyle uyumludur ve birleşik veri beklenen istatistikleri birebir üretmektedir. Entegrasyon, §10'daki dört uyarı giderildikten sonra güvenle yapılabilir. Bu denetimde hiçbir eğitim başlatılmadı ve hiçbir mevcut dosya değiştirilmedi.

---

*Üretim ve denetim betikleri: `k3_build_and_audit.py`, `k3_integration_audit.py`. Ham denetim çıktısı: `_integration_audit_results.json`.*
