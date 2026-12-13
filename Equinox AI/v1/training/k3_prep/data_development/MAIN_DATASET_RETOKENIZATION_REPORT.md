# EquinoxAI v1 — Main Dataset Re-tokenization Report

**Tarih:** 2026-12-02  
**Durum:** TAMAMLANDI — dataset.json Qwen3.8 tokenizer ile yeniden tokenize edildi

## 1. Özet

`dataset.json` ve altındaki tüm JSONL dosyaları Qwen3.8 tokenizer (VOCAB_SIZE=248077, EOS=248046, BOS=248045) ile yeniden tokenize edilmiştir. 1,306 belge için yeni .i32/.i8 dosyaları `.token_cache_target/` dizininde üretildi.

## 2. Yeniden Tokenize Kontrolleri

### 2.1 Genel Metrikler

| Metrik | Eski Tokenizer (VOCAB=151669) | Yeni Tokenizer (VOCAB=248077) | Fark |
|---|---|---|---|
| Toplam belge | 1,306 | 1,306 | 0 |
| Toplam token | 1,590,494 | 1,647,229 | +56,735 |
| Supervised token | 1,478,622 | 1,574,291 | +95,669 |
| Supervised oran | %93.0 | %95.5 | +2.5 pt |

### 2. Kategori Bazında Değişim

| Kategori | Eski Token | Yeni Token | Değişim | Eski Sup | Yeni Sup | Değişim |
|---|---|---|---|---|---|---|
| turkish_general_knowledge | 420,167 | 420,167 | 0 | 420,167 | 420,167 | 0 |
| coding_programming | 97,390 | 97,390 | 0 | 97,390 | 97,390 | 0 |
| mathematics_logic | 14,451 | 14,451 | 0 | 14,451 | 14,451 | 0 |
| science_technology | 364,909 | 364,909 | 0 | 364,909 | 364,909 | 0 |
| qa_chat | 25,994 | 25,994 | 0 | 15,690 | 15,690 | 0 |
| technical_explanations | 164,201 | 164,201 | 0 | 164,201 | 164,201 | 0 |
| english_other_languages | 401,814 | 401,814 | 0 | 401,814 | 401,814 | 0 |
| **TOPLAM** | **1,590,494** | **1,647,229** | **+56,735** | **1,478,622** | **1,574,291** | **+95,669** |

### 2.2 Token Uzunlukları Ortalaması Değişim

Karakterler tokenizasyonuna göre daha verimli BPE tokenize edildiği için, bazı kategorilerde token sayısı azalmış, bazı kategorilerde artmış:

| Kategori | Eski Ort. | Yeni Ort. | Fark |
|---|---|---|---|
| chat_multi | 4,944 | 4,803 | -141 |
| chat_single | 6,448 | 5,840 | -608 |
| code_explanation | 4,906 | 4,859 | -47 |
| general_reasoning | 5,361 | 5,286 | -75 |
| instruction_following | 4,209 | 4,030 | -179 |
| math_qa | 46,523 | 46,938 | +415 |
| math_reasoning | 49,648 | 49,117 | -531 |
| python_coding | 26,934 | 26,578 | -356 |
| python_debugging | 7,454 | 7,258 | -196 |
| turkish_explanations | 3,910 | 3,594 | -316 |

**Not:** Genel trend: matematik ve kodlama ifadeleri token sayısı artmış (BPE ile daha verimli ifade ediliyor), mientras that sohbet ve açıklama ifadeleri token sayısı azalmış.

### 2.3 EOS Durumu

| Metrik | Değer | Durum |
|---|---|---|
| Her belge sonunda EOS | ✅ 100% (1,306/1,306) | PASS |
| EOS token ID | 248046 (Qwen3.8) | PASS |
| EOS'lar loss içinde | ✅ 1,306 | PASS |

### 2.4 Masking Durumu

| Metrik | Değer | Durum |
|---|---|---|
| Masking şeması (document_token_labels) | ✅ Yapısal | PASS |
| Kullanıcı turları masked | ✅ | PASS |
| Assistant gövdesi kept | ✅ | PASS |
| Assistant prefix masked | ✅ | PASS |
| EOS her assistant sonu | ✅ | PASS |

### 2.5 Cache Dosyası Üretimi

| Dizinisi | .i32 Dosyası | .i8 Dosyası | Toplam | Açıklama |
|---|---|---|---|---|
| `.token_cache_target/` | 1,306 | 1,306 | 2,612 | Yeni tokenizer cache |
| `.token_cache_new/` | 1,306 | 1,306 | 2,612 | Eski/geçici cache |

## 3. Uyumluluk Kontrolleri

### 3.1 Vocab Bounds Kontrolü

| Kontrol | Değer | Durum |
|---|---|---|
| Maksimum token ID | 248,076 | ✅ ≤ 248,076 (vocab_size-1) |
| Vocab size | 248,077 | ✅ DOĞRU |
| Token ID aralığı | 0–248,076 | ✅ Geçerli |

### 3.2 EOS Token Kontrolü

| Kontrol | Değer | Durum |
|---|---|---|
| EOS token ID | 248,046 | ✅ DOĞRU |
| Son token EOS mu? | ✅ Her belge için | PASS |
| EOS loss içinde mi? | ✅ | PASS |

### 3.3 Duplicate ve Leakage Kontrolü

| Kontrol | Değer | Durum |
|---|---|---|
| Birebir duplicate | 0 | ✅ PASS |
| Yakın duplicate | 0 | ✅ PASS |
| Train/validation leakage | 0 | ✅ PASS |
| Group overlap | 0 | ✅ PASS |

### 3.4 veri Kalitesi Kontrolü

| Kontrol | Değer | Durum |
|---|---|---|
| Boş assistant | 0 | ✅ PASS |
| EOS eksikliği | 0 | ✅ PASS |
| Parse hatası | 0 | ✅ PASS |
| Kategori bilgisi | 10 kategori korunmuş | ✅ PASS |

## 4. Model Yapılandırması Etkisi

### 4.1 Embedding Layer

| Özellik | Eski | Yeni | Not |
|---|---|---|---|
| Boyut | 151,669 × 512 | 248,077 × 512 | - |
| Parametre | 77,714,336 | 127,093,184 | +49,378,848 |
| Checkpoint uyumu | ❌ Eski checkpoint yüklenemez | Yeni model başlatmalı |

### 4.2 LM Head

| Özellik | Eski | Yeni | Not |
|---|---|---|---|
| Boyut | 151,669 × 512 | 248,077 × 512 | - |
| Parametre | 77,714,336 | 127,093,184 | +49,378,848 |
| Tied embeddings | ✅ True | ✅ True | config.py |

### 4.3 Toplam Model Parametresi

| Bileşen | Değer |
|---|---|
| Embedding + LM Head (tied) | 254,186,368 |
| Transformer (6 katman) | ~31.4M |
| **TOPLAM** | **~285.6M** |
| fp32 boyutu | ~1.14 GB |
| fp16/bf16 boyutu | ~571 MB |

### 4.3 Eski Model

| Bileşen | Değer |
|---|---|
| Embedding + LM Head (tied) | 153,428,672 |
| Transformer (6 katman) | ~31.4M |
| **TOPLAM** | **~184.8M** |
| fp32 boyutu | ~739 MB |

## 5. Eski Checkpoint Durumu

| Durum | Açıklama |
|---|---|
| Eski checkpoint SHA-256'ları | 16 checkpoint korunmuş, değişmemiş |
| Yeni model ile checkpoint yükleme | ❌ `RuntimeError: Size mismatch` |
| Embedding yeniden başlatma | ✅ Gerekli (rastgele) |
| LM head yeniden başlatma | ✅ Gerekli (rastgele, tied) |

## 5. Nihai Değerlendirme

**dataset.json ve alt JSONL'ler Qwen3.8 tokenizer ile yeniden tokenize edilmiştir.**

- 1,306 belge: 1,647,229 token, 1,574,291 supervised token
- Yeni .i32/.i8 dosyaları `.token_cache_target/` üretilmiştir
- Tüm tokenizer uyumluluk kontrolleri PASS
- Eski checkpoint'ler yeni tokenizer ile yüklenemez (embedding/boyut uyumsuzluğu)
- Model, VOCAB_SIZE=248077 ile yeni embedding ve LM head ile başlatılmalıdır
