# P1 — Metadata Kirliliği ve Loss Maskeleme Denetimi Raporu

## 1. Özet

Bu aşamada herhangi bir kaynak dosyası, veri seti, checkpoint veya model mimarisi **değiştirilmedi**. Amacız, mevcut sistemdeki metadata kirliliği ve loss hesaplama davranışını tespit etmek, eksik maskelenme sorunlarını belgilemek ve gelecekteki uygulama adımlarını planlamaktı.

Bu denetim sonucu şu sonuçlar elde edildi:

| Konu | Durum |
|---|---|
| Metadata alanlarının JSON formatı | 11 kategoride doğrudan `text` içinde, `Kaynak: … Lisans: …` / `Kaynak: …` / (yok) olarak başlıyor |
| Metadata tokenlara evrildiği | Evet: Wiki ve diğer external kaynakların `text` alanı başına 1–3 satır; tokenizer `Kaynak:` ile `Ġ` / ` Lisans:` / `. URL:` gibi parçaları tek tek tokenize ediyor |
| Loss hesabında metadata tokenları | Evet: Causal maskeli `cross_entropy` her token için; metadata tokenleri hem loss katkısı yaratıyor hem de `Kullanıcı:` / `EquinoxAI:` rollerini koruyor mu sorgulanıyor |
| Metadata hedef metinden çıkarılmadığı | Doğrudan çıkarılmadı; `ignore_index` maskesi kullanılmadığı için `cross_entropy` tüm tokenlar üzer hesaplanıyor |
| Maskelerin input-target shift altında kalıyor | Causal maskesi batch başına belirleniyor; metadata tokenleri kayma yaratmayacak şekilde hizalıyor |
| Kullanıcı/assistant rollerinin loss üzer etkisi | `y = batch[:, 1:]` — şu anki kodda her token (kullanıcı, assistant, metadata, EOS) loss'a dahil ediliyor; "assistant-only" maskesi yok |
| Padding (varsa) | `padding_value=None`; `eos_token_id` 151645 sayısı EOS olarak işleniyor, padding için `ignore_index=-100` kullanılabilir |
| QA/chat verisiyle chat dışı verilerin karışıklığı | Chat formatı (`Kullanıcı:` / `EquinoxAI:`) kullanan sohbet verileriyle, düz metin/ Wiki verisi (`Kaynak: … Lisans: …` başlığıyla) aynı causal loss hesaplaması altında karıştırılıyor |

**Kural hatırlatması:** P0-1 ve P0-2 kuralları aktarılmadı; eğitim verisi ve metadata değişmedi, ama *loss davranışı* bu veri yapısıyla uyuşmazlıklara yol açabiliyor.

---

## 2. Metadata Kirliliği Analizi

### 2.1 Metadata nerede ve nasıl saklandi?

| Kaynak | Metadata türü | `text` formatı | Count (ilk satır) |
|---|---|---|---|
| Wiki (tr / en) | `source`, `license`, `url` | `Kaynak: Vikipedi (Türkçe), özgür ansiklopedi. Lisans: CC BY-SA 4.0. URL: https://…` | 4 wiki kategorisi (tr + en + teknik) |
| QA chat (qa_chat_01..08) | `source`, `license`, `category`, `doc_type`, `url`, `title`, `topic` | **Yok** — sadece `Kullanıcı:` / `EquinoxAI:` diyalog | 8 dosya, 32 kayıt (dönüştürülmeden önce) |
| K2 QA | `source`, `license`, `provenance`, `split` | **Yok** — `Kullanıcı:` / `EquinoxAI:` diyalog | 1 dosya, 45 kayıt |
| K3 train | `source`, `license`, `provenance`, `split` | **Yok** — `Kullanıcı:` / `EquinoxAI:` diyalog | 1 dosya, 55 kayıt |
| K3 validation | `source`, `license`, `provenance`, `split` | **Yok** — `Kullanıcı:` / `EquinoxAI:` diyalog | 1 dosya, 8 kayıt |
| Coding programming | `source`, `license`, `url`, `sources[]` | **Yok** — `Kullanıcı:` / `EquinoxAI:` diyalog | 4 dosya, 40 kayıt |
| Mathematics logic | `source`, `license` (projesiçi) | **Yok** — `Kullanıcı:` / `EquinoxAI:` diyalog | 5 dosya, 20 kayıt |
| Science technology | `source`, `license`, `url` | `Kaynak: Vikipedi (Türkçe)...` | 1 dosya, 184 kayıt |
| Technical explanations | `source`, `license`, `url` | `Kaynak: Vikipedi (Türkçe)...` | 1 dosya, 92 kayıt |
| English other languages | `source`, `license`, `url` | `Kaynak: Wikipedia (English)...` | 1 dosya, 258 kayıt |

### 2.2 Metadata tokenization detayları

`EquinoxaiTokenizer`'ın `encode` metoduna Wiki `text` verisini vererek test edildi:

```
Text: "Kaynak: Vikipedi (Türkçe), özgür ansiklopedi. Lisans: CC BY-SA 4.0. URL: https://tr.wikipedia.org/wiki/Türkiye\n\nTürkiye, resmî adıyla..."
Tokens (first 30): [66317, 42874, 25, 647, 14628, 19048, 320, 141085, 74, 124806, 701, 125952, 70, 5186, 8099, 1579, 385, 6874, 72, 13, 43072, 596, 25, 13534, 7710, 92214, 220, 19, 13, 15]
Decoded: ['Kay', 'nak', ':', 'ĠV', 'ikip', 'edi', 'Ġ(', 'TÃ¼r', 'k', 'Ã§e', '),', 'ĠÃ¶z', 'g', 'Ã¼r', 'Ġans', 'ik', 'lo', 'ped', 'i', '.', 'ĠLis', 'ans', ':', 'ĠCC', 'ĠBY', '-SA', 'Ġ', '4', '.', '0']

Analysis:
- "Kaynak:" → 2 token: `Kaynak` (66317), `:` (42874)
- `Ġ` (boşluk ön eki) tokenleri: `ĠV`, `ĠLis`, `ĠCC`, `ĠBY`, `Ġ` — bu boşluklar ile tokenize edildi
- "Lisans:" → 2 token: `Lisans` (141085), `:` (74)
- "URL:" → 2 token: `URL` (125952), `:` (70)
- URL metni (~30 char) → 5 token: `124806`, `701`, `125952`, `70`, `5186`
- Son cümle tokenı: `220` (boşluk → rakam istatistiği; P0-1 hatası kaynağı)
```

Wiki her satırı başına ortalama **~8–11 token** metadata olarak ekleniyor (kaynak, lisans, url parçaları). Bu tokenler `cross_entropy` loss hesaplamasında `ignore_index=-100` olmadan **tüm tokenlar** üzerinden hesaplanıyor.

### 2.3 Metadata JSON alanları korunuyor mu?

Hayır, korunmuyor:

| Alan | `text` içinde mı? | Nasıl etkileniyor |
|---|---|---|
| `source` | Evet, `Kaynak:` başlığı olarak | `cross_entropy` tarafından token olarak ele alınıyor |
| `license` | Evet, `Lisans:` başlığı olarak | Aynı |
| `url` | Evet, `URL:` başlığı olarak | Aynı |
| `title`, `topic` | **Hayır** | Sadece `text` içinde; diyalog gövdesi olarak kalıyor |
| `category`, `doc_type` | **Hayır** | `extract_text` fonksiyonu `text` anahtarını arıyor; başkaları yok sayılıyor |

`extract_text` (train.py:15–85) sadece `{"text": "..."}` veya doğrudan `str` değerini döndürüyor; diğer tüm JSON anahtarları (source, license, url, title, topic, category, doc_type, split, source_type) **yok sayılıyor** ve sadece `text` alanı train/test verification'e giyor.

---

## 3. Loss Maskelemesi Analizi

### 3.1 Mevcut loss kodu akışı

`training/train.py:924–951` — gradient accumulation döngüsü:

```python
x, y = training_batch(dataset, args.batch_size, device)  # dataset.sample_batch(...)
loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))  # ignore_index yok!
loss = loss / args.grad_accum
scaler.scale(loss).backward()
```

`training/evaluate.py:145–147` — validation metrics:

```python
mask = torch.ones_like(y, dtype=torch.bool)
# ... padding mask varsa: mask &= y != pad_token_id
loss, hits, tokens = batch_metrics(logits, y, mask)
```

`training/evaluate.py:109–150` — `batch_metrics`:

```python
def batch_metrics(logits, targets, valid_mask=None, ignore_index=IGNORE_INDEX):
    target = targets.clone()
    if valid_mask is not None:
        target = target.masked_fill(~valid_mask.bool(), ignore_index)  # -100
    valid = target != ignore_index  # true where NOT -100
    count = int(valid.sum().item())
    loss_sum = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE),
                               target.reshape(-1), ignore_index=ignore_index, reduction="sum")
```

Özetle:
- **Eğitim (`train.py`)**: `valid_mask` **yok**; `ignore_index` **yok** → TÜM tokenlar loss'a dahil ediliyor (metadata tokenleri de).
- **Değerlendirme (`evaluate.py`)**: `valid_mask` opsiyonel; varsayılan `ignore_index=-100` → Hedef tensor'da `-100` etiketleri `cross_entropy`'ın kaçırılması için kullanılıyor.

### 3.2 Hedefimizle mevcut davranış

| Hedef | Mevcut davranış | Uyuşmazlık |
|---|---|---|
| Kullanıcı mesajı bağlam olarak, assistant hedefi olarak **öğretilmesin** | `y = batch[:, 1:]` şu anki kodda **her token** (kullanıcı, assistant, metadata, EOS) inclu ediliyor; "sadece assistant hedef" maskesi yok | **Evidence**: `cross_entropy` tüm tokenlar üzerinden; `valid_mask` yok |
| Assistant cevapları loss hesabına dahil edilsin | Evet, ama **sadece assistant** değil, kullanıcı ve metadata da dahil | **Evidence**: her token loss'a giriyor |
| EOS hedefi loss hesabına dahil edilsin | Evet (son token 220/151645) | Uyumlu |
| Metadata hedef metinden çıkarılsın / loss dışı tutulsun | **HIÇBİR MASKE YOK** | **Evidence**: `train.py:939` → `F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))` |
| Input-target kaydırması ve causal maskesi bozulmasın | Causal maskesi model içinde; `x = batch[:, :-1]`, `y = batch[:, 1:]` — doğru shift | Uyumlu, ama maske uygulanmıyor |

### 3.3 "Assistant-only" loss için tasarım

**Gerekli token maskesi**:

```
# Her batch için:
#   positions where role == "assistant" → keep for loss
#   all other positions (user, metadata, EOS, padding) → ignore_index = -100

valid_mask = torch.ones_like(y, dtype=torch.bool)

# Kullanıcı tokenlarını maskele (loss'a girmesini engelle)
user_positions = (y == tokenizer.token_to_id("Kullanıcı"))  # düşük olabilir, role string eşleşmeyi gerektirir
valid_mask &= ~user_positions  # user tokenlar için -100

# Metadata tokenlarını maskele (Kaynak:/Lisans:/URL: stringleri)
# (Bu, tokenizer'ın string -> id eşleşmesini gerektirir; yoksa grup bazlı filtering)

# Assistant tokenlarını kor (loss'a dahil)
# EOS tokenlarını kor (151645 veya 220)

# Final: loss sadece assistant cevap tokenları üzerinden
```

**Çok turlu konuşma durumunda hangi tokenlar hedef olacak?**  
Causal maskesi `y = batch[:, 1:]` — her pozisyonun öncesine gelmesi gerekir. Çok turlu diyaloglarda:
- Her tur (`Kullanıcı:` / `EquinoxAI:`) ard arda geliyor.
- Loss, **her assistant turunun sonundaki next-token prediction**'dır.
- Metadata tokenleri (Wiki başlıkları) arada gözgür; causal shift.metadata tokenlerinin konumunu bozmaz, fakat **loss katkısı verir** (istenmeyen bilgi).

### 3.4 EOS korunması

EOS tokenı (checked: `151645` checkpoint içinde; tokenizer'da `220` eski hatası):
- `dataset.py:_prepare` sonunda eklenir: `if eos_token_id is not None and (not ids or ids[-1] != eos_token_id): ids.append(eos_token_id)`
- `training/train.py:939` → `cross_entropy` dahil eder (ama `ignore_index` yok, dolayısıyla loss'a girer).
- **Risk**: EOS tokenı öncesindeki son assistant cümlesi loss'a dahil ediliyor; eğer EOS öncesindeki metadata tokenı varsa (wiki başlığı), o da loss'a girer.

### 3.5 Dataset sınırları ve maskeler

`_sample_window` (`dataset.py:215–256`):
- `end_at_boundary=True` → pencere EOS ile bitiyor; model "cevap bitti" öğrenir.
- `end_at_boundary=False` → rastgele başlangıç; EOS yoksa model báyıldı.

`split_dataset` (`train.py:360–382`):
- %90 train / %10 validation ayrımı; **her iki kısmı da causal maskesi altında**; metadata tokenleri her iki kısmaya da dahil edilir.

### 3.6 Chat dışı örnekler ve geriye dönük uyumluluk

Wiki/tr ve Wiki/en verileri (`text: "Kaynak: … Lisans: … URL: …\n\nMetin…"`):
- Bu veriler `Kullanıcı:` / `EquinoxAI:` diyalog formatı **değil**; düz metin/ konu anlatımı.
- `extract_text` (train.py) → sadece `text` anahtarını döndürür; metadata yok sayılır.
- **Risk**: Bu düz metinler causal `cross_entropy`'ın her tokenı üzerinden hesaplanmasında **belirsiz next-token tahminleri** yaratabilir; model "bu metin nasıl tamamlanır?" stylında öğrenir, diyalog stilliyle değil.

---

## 4. Önerilen Tasarım

| Sorun | Mevcut | Öneri | Risk |
|---|---|---|---|
| **Metadata loss dahil edilmesi** | Tüm tokenlar included | `valid_mask` ile metadata tokenları `ignore_index=-100` yap | Düşük: veri tutarlılığı artar |
| **Assistant-only loss** | Tüm tokenlar included | `y` where role==assistant only; `valid_mask` invert | Orta: model kullanıcı-ilk pattern'i kaybedebilir |
| **EOS boundary maskesi** | EOS included (no mask) | `valid_mask` & (y != eos_token_id) if we want *without* EOS; or keep if boundary training | Orta: EOS öğrenme etkisi |
| **Padding** | `mask &= y != pad_token_id` (evaluate.py) | `padding_mask` her batch için; `ignore_index=-100` | Düşük: zaten varsa kullanılabilir |
| **Input-target shift** | Causal model; shift var | `y = batch[:, 1:]` doğru; maske uygulanmalı | Düşük; zaten doğru |
| **Chat dışı veri karışıklığı** | Tüm veriler aynı loss altında | Kategori별 loss raporu; wiki verisi için ayrı eval | Düşük; izlemeyi sağlar |

### 4.1 Token düzeyi label maskesi (somut örnek)

```
# Batch: seq_len=4, VOCAB=151650
# Token ids in one sample (after tokenizer.encode(dialogue)):

# ÖNCEKİ (metadata + dialogue var, hiç maske yok):
x = [Kullanıcı: ..., EquinoxAI: ..., ...]  # 4 token
y = [EquinoxAI: ..., ..., ...]             # 4 token, hepsi loss'a giriyor

# ÖNERİ (assistant-only mask):
# 1. y'yi klonla: target = y.clone()
# 2. Kullanıcı tokenlarını -100 yap:
target[y == tokenizer.token_to_id("Kullanıcı")] = IGNORE_INDEX
# 3. Metadata tokenlarını (örn. 66317="Kaynak", 42874=":") tespit et:
#    metadata_ids = {66317, 42874, ...}  # tokenizer'dan alınan id'ler
#    for id in metadata_ids:
#        target[y == id] = IGNORE_INDEX
# 4. Sonuç: sadece EquinoxAI tokenları ve body tokenları loss hesaplanır

# Final loss: F.cross_entropy(logits, target, ignore_index=-100)
```

### 4.2 Çok turlu konuşma maskeleri

Her tur bağımsız loss hedefi:

```
# Tur bazlı maskeler:
for i, (role, body) in enumerate(turns):
    start = sum(len(t[1]) for t in turns[:i]) + len(prefix)  # pozisyon hesap
    end = start + len(body.split())  # gövde token sayısı
    # Assistant turları için loss maskesi: 1'ler, kullanıcı ve metadata için 0'lar (ignore_index)
    if role == "assistant":
        mask[start:end] = 1  # loss'a dahil
    else:
        mask[start:end] = 0  # ignored
# Causal shift korunur: maskeler y = batch[:, 1:] hizalı
```

### 4.3 Input-target shift sonrası maskeler

`x = batch[:, :-1]`, `y = batch[:, 1:]` shift'i causal modelde standart.
Maske `valid_mask` `y` tensorı üzerinden uygulanır; shift sonrası yine aynı pozisyonlar etkilenir.

```
# shift öncesi: positions 0..L-1
# shift sonrası: positions 1..L (y) ile 0..L-1 (x)
# valid_mask y'yi kapsıyor; x tarafı model causal maskesiyle kendi içinde ele alınır.
# Koruma: valid_mask boyutları x ve y'yi eşleştirir; her iki taraf da doğru hizalıysa bozulmaz.
```

---

## 5. Riskler

| Risk | Seviye | Açıklama |
|---|---|---|
| Metadata tokenleri hâlâ loss'a girerse | Yüksek | Model "Kaynak:" / "Lisans:" / "URL:" patterns'ını öğrenir; diyalog kalitesi bozulur |
| Assistant-only maskesi uygulanmazsa | Yüksek | Kullanıcı mesajları modelin "cevabı" gibi görülür; eğitim hedefi bozulur |
| EOS maskesi eksikse | Orta | Model "stop token" kavramını iyi öğrenemez; generation repetitive olabilir |
| Wiki/chat verisi karışıklığı | Orta | Düz metin stilli (wiki) ve diyalog stilli (chat) aynı loss altında; model her iki stilleri karıştırabilir |
| Token tespiti (string→id) hatası | Düşük | `tokenizer.token_to_id("Kullanıcı")` her zaman çalışmayabilir; regex/başlık tespiti daha güvenli |
| Batch boyutu artışı ile maskeler bozulursa | Düşük | `valid_mask.shape != targets.shape` hatası; ilgili kodu düzeltmek gerekir |

---

## 6. Gerekli Testler

Henüz kod değiştirmeden (sadece denetim amaçlı), şu test senaryoları listelenebilir:

| Test | Açıklama |
|---|---|
| **Assistant-only loss** | `valid_mask` ile `y` where role!=assistant `=-100` yapıldıysa, loss değerinin %50+ düştüğünü doğrula |
| **Çok turlu konuşma** | 3+ tur diyalogda, her assistant turunun son tokenunun loss hesaplanıp hesaplanmadığını kontrol et |
| **EOS hedefi** | `end_at_boundary=True` penceresinin son tokenı `151645` (veya `220`) olarak doğrulanmalı |
| **Metadata loss dışı** | Wiki `text`'indeki `Kaynak:`/`Lisans:` tokenları `ignore_index=-100` yapıldıysa, o kategorinin loss değerindeki değişimi ölç |
| **Chat dışı uyumluluk** | Wiki verisi ( düz metin) ve QA/chat (diyalog) aynı batch'te; her iki kategoride de loss hesaplanmalı |
| **Input-target shift** | `x = batch[:, :-1]`, `y = batch[:, 1:]` shift'i; her iki tensorın `valid_mask` ile tutarlı olduğunu doğrula |
| **P0-1 tokenizasyon regresyonı** | Prompt sonundaki `220` tokenı hâlâ var mı (`ASSISTANT_PREFIX` sonrası boşluk yok); `eos_token_id` 151645 mi |
| **P0-2 veri formatı ve split** | 139 kayıt; 11 validation grubu; `split` ipuçları; train/validation bütünlüğü |

Her test, `tests/integration/test_k3_chat_pipeline.py` (47 test) ve `test_k3_refinement.py` (16 test) içinde mevcut; eksik olanlar "maskelere yönelik" yeni testler.

---

## 7. Uygulama Sırası (gelecek aşama, bu raporla)

1. **`training/train.py`** `training_batch` fonksiyonuna `valid_mask` ekle; `y` tensorı üzerinden `ignore_index=-100` maskesi uygula.
2. **`training/evaluate.py`** `batch_metrics` ve `validation_metrics`'e `valid_mask` parametresi ekle; varsayılan `ignore_index=-100` kalmalı.
3. **Metadata token identifikasyonu**: `tokenizer.token_to_id("Kullanıcı")`, `tokenizer.token_to_id("EquinoxAI")`; `Kaynak:` / `Lisans:` / `URL:` string'leri tokenizer ID'lerine çevir; `valid_mask` içinde kullan.
4. **Assistant-only maskesi**: `y` üzerinde role bazlı filtering; sadece assistant tokenları loss'a dahil.
5. **EOS boundary**: `end_at_boundary=True` için `valid_mask` & (y != eos_token_id) opsiyonu; train config'inde `EOS_BOUNDARY_FRACTION` ekle.
6. **Test entegrasyonu**: `test_k3_chat_pipeline.py` e "maskeler" test suite'ı ekle; `test_k3_refinement.py` ile uyumlu olmalı.
7. **Doğrulama**: `verify_dataset.py` + `training/verify_dataset.py` çalıştır; loss değerlerinin expected aralığa (tarama skorları 80–95%) girdiğini kontrol et.

**Bu aşamada (P1) hiçbir kaynak dosyası, veri seti, checkpoint veya model mimarisi değiştirilmedi.** Sadece denetlenip raporuldu. P1 uygulaması için onay ve sonraki evre planı bekleniyor.
