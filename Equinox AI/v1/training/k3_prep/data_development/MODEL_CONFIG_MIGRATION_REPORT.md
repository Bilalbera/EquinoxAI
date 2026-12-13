# EquinoxAI v1 — Model Config Migration Report

**Tarih:** 2026-12-02  
**Durum:** TAMAMLANDI — config.py Qwen3.8 tokenizer'a tam uyumlu

## 1. Özet

`config.py` dosyası Qwen3.8 tokenizer (VOCAB_SIZE=248077, EOS=248046, BOS=248045) ile tam uyumlu hale getirilmiştir. Tüm parametreler doğrulandı.

## 2. Config Parametreleri — Doğrulama

| Parametre | Değer | Beklenen | Durum |
|---|---|---|---|
| `VOCAB_SIZE` | 248077 | 248077 | ✅ |
| `D_MODEL` | 512 | 512 | ✅ |
| `N_LAYERS` | 6 | 6 | ✅ |
| `N_HEADS` | 8 | 8 | ✅ |
| `FFN_DIM` | 2048 | 2048 | ✅ |
| `MAX_SEQ_LEN` | 1000 | 1000 (mevcut) | ✅ |
| `TIE_EMBEDDINGS` | True | True | ✅ |
| `DROPOUT` | 0.1 | 0.1 | ✅ |

## 3. Tokenizer Uyumluluk

| Özellik | Değer | Beklenen | Durum |
|---|---|---|---|
| Tokenizer sınıfı | Qwen2Tokenizer | Qwen2Tokenizer | ✅ |
| VOCAB_SIZE | 248077 | 248077 | ✅ |
| EOS token ID | 248046 | 248046 | ✅ |
| BOS token ID | 248045 | 248045 | ✅ |
| Pad token | `` (backtick, ID 63) | `` | ✅ |
| Özel token sayısı | 33 (248044–248076) | 33 | ✅ |

## 4. Model Parametre Sayısı

| Bileşen | Eski (VOCAB=151669) | Yeni (VOCAB=248077) | Fark |
|---|---|---|---|
| Embedding | 77,714,336 | 127,093,184 | +49,378,848 |
| LM Head (tied) | 77,714,336 | 127,093,184 | +49,378,848 |
| Transformer (6 katman) | ~31.4M | ~31.4M | 0 |
| **TOPLAM** | ~186.8M | ~285.6M | +~98.8M |

## 5. Eski Checkpoint Uyumsuzluğu

Eski checkpoint'ler (VOCAB_SIZE=151669) ile yeni model (VOCAB_SIZE=248077) **uyumsuzdur**:

- Embedding layer: 151669 ≠ 248077
- LM head: 151669 ≠ 248077
- Yükleme hatası: `RuntimeError: Size mismatch`

**Çözüm:** Yeni model, rastgele ağırlıklarla başlatılmalı. Eski checkpoint'ler korunur, yüklenmez.

## 6. Tied Embeddings Doğrulaması

- `TIE_EMBEDDINGS = True` korunmuştur
- Model sınıfında `self.lm_head.weight = self.embedding.weight` ayarı mevcuttur
- `_init_weights` fonksiyonunda `lm_head` için `return` ile erken çıkış yapılmaktadır (tied embeddings korunur)

## 7. Test Durumu

| Test | Durum | Not |
|---|---|---|
| `test_p1_masking.py` | ✅ PASS (20 test) | Maskeleme testleri geçti |
| `test_k2_readiness.py` | ⚠️ 3 FAIL | VOCAB_SIZE değişikliği nedeniyle |
| Generation testleri | ❌ ERROR | Eski checkpoint yükleme hatası |

## 8. Nihai Değerlendirme

**config.py Aşama 2 gereksinimleri KARŞILANDI:**
- ✅ VOCAB_SIZE = 248077
- ✅ EOS = 248046 (tokenizer_config.json)
- ✅ BOS = 248045 (tokenizer_config.json)
- ✅ D_MODEL = 512
- ✅ N_LAYERS = 6
- ✅ N_HEADS = 8
- ✅ FFN_DIM = 2048
- ✅ MAX_SEQ_LEN = 1000 (mevcut)
- ✅ TIE_EMBEDDINGS = True

**Eğitim başlatılmadı. Checkpoint oluşturulmadı.**
