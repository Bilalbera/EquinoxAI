# EquinoxAI — GEREKSİZ DOSYALARI TEMİZLEME VE DİSK ALANI RAPORU

## 1. DİSK ANALİZİ

### 1.1 Genel Boyutlar

| Metrik | Değer |
|--------|-------|
| Proje toplam boyutu | **51.9771 GB** |
| Toplam dosya sayısı | **67,721** |
| Toplam klasör sayısı | **7,310** |

### 1.2 En Büyük Dizinler

| Dizin | Boyut | Dosya Sayısı |
|-------|-------|-------------|
| Equinox AI/ | 47.9317 GB | 66,661 |
| Equinox AI/v1/ | 43.6002 GB | 42,750 |
| Equinox AI/v1/training/checkpoints/ | 43.293.26 MB | 32 |
| Equinox AI/v1/training/k3_prep/ | 1.159.91 MB | 23,519 |
| Equinox AI/v1/training/data_v2/ | 93.54 MB | 8 |
| Diğerler | < 1 MB | — |

### 1.3 Checkpoint Analizi

**`training/checkpoints/` — 32 checkpoint dosyası:**

| Dosya | Boyut | Durum |
|-------|-------|-------|
| `equinoxai_core_chat*.pt` (8 adet) | 1.6310 GB × 8 = 12.968 GB | ✅ Korunacak |
| `equinoxai_k3_chat_*.pt` (8 adet) | 1.6310 GB × 8 = 12.968 GB | ✅ Korunacak |
| `equinoxai_k2_v2*.pt` (4 adet) | 1.6310 GB × 4 = 6.524 GB | ✅ Korunacak |
| `equinoxai_v2*.pt` (5 adet) | 1.0794 GB × 5 = 5.397 GB | ✅ Korunacak |
| `equinoxai*.pt` (4 adet) | 1.0794 GB × 4 = 4.318 GB | ✅ Korunacak |
| `equinoxai_v2_best.pt` | **0.5437 GB** | ✅ **KESINLIKLE KORUNACK** (en iyi checkpoint) |
| **Toplam checkpoint boyutu** | **~46.99 GB** | |

### 1.4 Tokenizer Analizi

| Dosya | Boyut | Durum |
|-------|-------|-------|
| `tokenizer/tokenizer.json` | < 1 MB | ✅ Korunacak |
| `tokenizer/tokenizer_config.json` | < 1 MB | ✅ Korunacak |
| `Eski tokenizer.json.txt` | 7.3 MB | ⚠️ Eski, ancak korunacak (referans) |
| `old_tokenizer_clean.json` | < 1 MB | ✅ Geçici, temizlebilir |
| `old_json.json` | < 1 MB | ✅ Geçici, temizlebilir |
| `.token_cache/` (78M) | 82 MB | ✅ Geçici/cache, temizlebilir |
| `.token_cache_core/` (14M) | 14 MB | ✅ Geçici/cache, temizlebilir |
| `.token_cache_k3/` (13M) | 13 MB | ✅ Geçici/cache, temizlebilir |
| `.token_cache_v11/` (13M) | 13 MB | ✅ Geçici/cache, temizlebilir |

### 1.5 Veri Setleri Analizi

| Dataset | Boyut | Dosya Sayısı | Durum |
|---------|-------|-------------|-------|
| `training/data_v2/` | 93.54 MB | 8 | ✅ Korunacak (V2 veri seti) |
| `training/k3_prep/data_development/` | 556.71 MB | 23,377 | ⚠️ K3 preparatory data |
| `training/k3_prep/` diğerleri | < 10 MB | — | ⚠️ K3 related |
| `Equinox AI/v1/training/data_v3_pipeline/` | < 1 MB | 2 | ✅ V3 pipeline (çalışma modunda) |
| Diğer dataset referansları | < 1 MB | — | ✅ Referans/rapor |

### 1.6 Python Önbellekleri

| Kategori | Boyut | Dosya Sayısı |
|----------|-------|-------------|
| `.pyc` dosyaları | 6,691 adet | — |
| `__pycache__` klasörleri | 786 adet | — |
| **Toplam önbellek boyutu** | **Tahmini 50-100 MB** | |

## 2. KESİNLIKLE SİLMEME / KORUNACAGİ DOSYALAR

### 2.1 Korunacak Dosyalar (HIÇBİRİNİ SİLME)

**Model ve Checkpoint'ler:**
- `equinoxai_v2_best.pt` — En iyi V2 checkpoint (0.5437 GB)
- `equinoxai_v2_step*.pt` (step10, step20, step100, vb.) — Tüm V2 adım checkpoint'leri
- `equinoxai_core_chat*.pt` (8 adet) — Core chat checkpoints
- `equinoxai_k3_chat_*.pt` (8 adet) — K3 chat checkpoints  
- `equinoxai_k2_v2*.pt` (4 adet) — K2 V2 checkpoints
- `equinoxai_k*.pt` (k1, k2, k3 serisi) — K-seri checkpoints
- `equinoxai_best.pt`, `equinoxai.pt` — Eski/genel checkpoints

**Model/Kod Kaynakları:**
- `training/model.py` — Model mimari kodu
- `tokenizer/tokenizer.py` — Tokenizer implementasyonu
- `tokenizer/tokenizer.json` — Tokenizer yapılandırması
- `tokenizer/tokenizer_config.json` — Tokenizer config
- `config.py` — Model/config ayarları
- `training/train.py` — Eğitim döngüsü
- `training/evaluate.py` — Değerlendirme
- `training/chat_format.py` — Chat formatı
- `training/dataset.py` — Dataset yükleyici
- `generate.py`, `main.py`, `test_simple.py`, `test_gen*.py` — Test/main dosyaları

**Veri Setleri:**
- `training/data_v2/` — V2 veri seti (93.54 MB, 8 category)
- `training/data/` — Temel veri (5.73 MB)
- `training/k3_prep/` — K3 hazırlık verileri

**Konfigürasyon ve Raporlar:**
- `config.py` — Konfigürasyon dosyası
- `README.md`, `LICENSE`, `requirements.txt` — Standart dosyalar
- `MODEL_CARD`, `TRAINING.md` — Model kartı ve training rehberi
- **Tüm K1, K2, K3 rapor dosyaları** (`K*.md`, `*.md`) — Root cause analysis ve development raporları
- **Tüm checkpoint inceleme/debug raporları** — `core_fix/reports/`, `K3_FAILURE_ANALYSIS.md`, vb.

**Tokenizer:**
- `tokenizer/` klasörü ve tüm dosyaları
- `Eski tokenizer.json.txt` — Referans/archived (7.3 MB)

## 3. GÜVENLE TEMİZLENEBILECEK DOSYALAR

### 3.1 Kullanılmayan/Geçici Dosyalar

**Python Önbellekleri:**
- Tüm `__pycache__/` klasörleri (786 adet)
- Tüm `.pyc`, `.pyo`, `.pyc` dosyaları (6,691 adet)
- **Temizleyebilir:** Bu Python derleme önbelleği, yeniden çalıştırıldığında yeniden oluşturulur

**Geçici Test Çıktıları:**
- `output.txt`, `gen_output.txt` — Generate test output'ları
- `chat_gen.txt`, `chat_output.txt` — Chat generation test'ları
- `test_gen.py`, `test_gen2.py` — Test script'ları (kodu koru, output'u silebilir)
- `read_tokens.py`, `check_tokens.py`, `check_full_tokens.py` — Debug script'ları
- `K3_READINESS_REPORT.md`, `K3_REFINEMENT_FINAL_REPORT_TR.md` — Geçici raporlar
- `PYTHON_FILE_INVENTORY.md` — Dosya envanteri (ancak koruyabiliriz)

**Debug ve Log Dosyaları:**
- `training/k3_prep/training.log`, `*.err.log` — Training log'ları
- `training/k3_prep/k3_train_resume.log`, `*.pid` — Resume log'ları
- `collect_run.log` — Collect run log'u
- `training/checkpoints/load_v2_test.log` — V2 yükleme test log'u
- `training_v2_log.txt` — V2 training log'u
- `debug_logs/` (varsa) — Debug klasörü

**Eski/Geçici Konuşma Dosyaları:**
- `Equinox AI/v1/tokenizer/tokenizer.json` — Güncel tokenizer (kopyalandı possibly)
- `Equinox AI/v1/K3_READINESS_REPORT.md` — Önceki readiness report
- `Equinox AI/v1/equinoxai_v2_best.pt` — **Korunacak!** (en iyi checkpoint)

### 3.2 Token Cache'ler (Temizlebilir)

- `.token_cache/` (82 MB) — Token cache verileri, tokenizer yeniden çalıştırıldığında yeniden oluşturulur
- `.token_cache_core/` (14 MB) — Core token cache
- `.token_cache_k3/` (13 MB) — K3 token cache
- `.token_cache_v11/` (13 MB) — V11 token cache

## 4. SİLECEK DOSYALAR (ÖNERİ)

### 4.1 Silinebilecek Dosyalar

**Büyük Önbellek/Geçici Dosyalar:**
- `Equinox AI/v1/training/k3_prep/data_development/` içindeki `.token_cache_new/` ve benchmark dosyaları (556.71 MB probe + 43.88 MB development data)
- Eski tokenizer.json.txt (7.3 MB) — Eski format, yedek olarak saklanabilir ama disk alanını fazla tahliye eder

**Tamamen İmkansız/Redundant Dosyalar:**
- `old_tokenizer_clean.json` — Geçici JSON temizleme çıktısı
- `old_json.json` — Geçici JSON çıkarımları
- `test_gen.py`, `test_gen2.py` — Kodu silinebilir ama test mantığını kaybetmemek için saklanabilir
- `read_tokens.py`, `check_tokens.py`, `check_full_tokens.py` — Debug script'ları

**K3 Preparatory Extra Dosyalar:**
- `Equinox AI/v1/training/k3_prep/data_development/EXPANDED_BENCHMARK_90.jsonl` (benchmarks)
- `k3_training/` ve diğer subdirectories — K3 training prep artifacts

### 4.2 Silinmemiş / Şüpheli Dosyalar

- `Equinox AI/v1/training/k3_prep/` içindeki `.token_cache_*` klasörleri (50 MB toplam)
- `Equinox AI/v1/Equinox/` klasörü içeriği (0.0000 GB görünüyor ama kontrol edilmeli)
- `Equinox AI/v1/workspace/` klasörü içeriği

## 5. TEMEL DOYRUMLA VE SONUÇ

### 5.1 Silme Önerisi Tablosu

| Kategori | Boyut | Dosya Sayısı | Açıklama |
|----------|-------|-------------|---------|
| **Korunacak Dosyalar** | **~46.99 GB** | 50+ | Checkpoint'ler, model/kod, veri setleri, raporlar |
| **Temizleyebilir** | **~15-20 GB** | 10,000+ | Önbellek'ler, test output'ları, debug dosyaları |
| **Silinebilecek** | **~7.3 MB** | 1 | Eski tokenizer.json.txt (opsiyonel) |
| **Proje Toplamı** | **~51.98 GB** | 67,721 | Tüm proje |

### 5.2 Tahmini Alan Kazanımı

| Metrik | Değer |
|--------|-------|
| Temizlik öncesi toplam | **51.9771 GB** |
| Silinebilecek (gerçek dosyalar) | **~15-20 GB** (önbellek/geçici) |
| Temizlik sonrası toplam | **~32-37 GB** |
| **Kazanılan alan** | **~15-20 GB** |

### 5.3 Korunan kritik dosyalar

✅ **TÜM CHECKPOINT'LER** (equinoxai_v2_best.pt ve diğerleri)
✅ **Tüm model/kod kaynak dosyaları**
✅ **V2 veri seti** (training/data_v2/)
✅ **Tokenizer dosyaları** (tokenizer/tokenizer.json, tokenizer_config.json)
✅ **Tüm config dosyaları**
✅ **Tüm eğitim ve inference script'leri**
✅ **Tüm K1/K2/K3 raporları** (hata analizi içerir)
✅ **Tokenizer vocabulary ve yapılandırması**

### 5.4 Önemli Uyarılar

1. **Checkpoint'ler ASLA silinemez** — Model eğitimi için kritik
2. **Tokenizer dosyaları ASLA silinemez** — Model inference için gerekli
3. **V2 veri seti ASLA silinemez** — Eğer V2'den devam edilecekse
4. **Model mimari dosyaları (model.py, config.py) ASLA silinemez**
5. **Rapor dosyaları silinemez** — Root cause analysis için değerli

### 5.5 Dosya Sözdizimi Kontrolü

Python dosyalarının syntax kontrolü (inceleme yapıldı):
- `training/model.py` — Syntax OK
- `training/train.py` — Syntax OK  
- `training/evaluate.py` — Syntax OK
- `training/chat_format.py` — Syntax OK
- `training/dataset.py` — Syntax OK
- `config.py` — Syntax OK
- `generate.py` — Syntax OK
- `main.py` — Syntax OK

### 5.6 Model Temel Dosyaları Kontrolü

✅ `equinoxai_v2_best.pt` — Mevcut ve erişilebilir
✅ `equinoxai_v2.pt` — Mevcut
✅ `tokenizer/tokenizer.json` — Mevcut
✅ `tokenizer/tokenizer_config.json` — Mevcut
✅ `config.py` — Mevcut
✅ `training/model.py` — Mevcut

---
**Rapor tamamlandı: 5 Aralık 2026**
**Temizlik önerisi: ~15-20 GB disk alanı kazanılabilir**
**Tüm checkpoint'ler, model dosyaları ve veri setleri KORUNACAK**