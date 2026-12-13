# EquinoxAI 1.0 — K2 Öncesi Kontrollü Veri ve Eğitim Altyapısı Güncellemesi

Bu rapor gerçek dosyalar ve çalıştırılan testler üzerinden hazırlanmıştır.
**Eğitim başlatılmadı, checkpoint yazılmadı, model ağırlıkları değiştirilmedi.**
Tüm işlemler CPU üzerinde, sentetik testler ve salt okunur denetimlerle yapıldı.

---

## 1. Yapılan değişiklikler

| # | İş | Durum |
|---|---|---|
| 1 | QA hazırlık setinin manifeste eklenmesi | **Tamamlandı** (45 diyalog, yalnızca train) |
| 2 | `introduction.html` tekilleştirmesi | **Uygulanmadı** — belgeler birebir aynı değil (bkz. §3) |
| 3 | Kategori ağırlıklarının yalnızca eğitime uygulanması | **Tamamlandı** |
| 4 | Sabit 100 validation penceresi + makro loss altyapısı | **Tamamlandı** (eğitim döngüsü değiştirilmedi) |
| 5 | Testler ve güvenlik kontrolü | **Tamamlandı** (53 test + 2 doğrulama betiği) |

Veri seti: **827 → 872 belge**, **1.608.285 → 1.611.529 token** (EOS dahil).
Train token 1.424.330 → **1.427.574**; validation 183.955 olarak **değişmedi**.

## 2. QA manifest entegrasyonu

Kaynak `training/k2_prep/qa_chat_k2_dialogues.jsonl` korunarak
`training/data/qa_chat/k2_qa_dialogues.jsonl` olarak eklendi. İki dosya
birebir aynıdır: sha256 `75f500e66284fab3139cacf39803b0e2dbff01545fd74eb8f66c25e4f4be0d99`.

Manifest kaydı (`training/dataset.json`, `qa_chat` altında):

```json
{
  "path": "data/qa_chat/k2_qa_dialogues.jsonl",
  "title": "K2 hedef formatlı QA diyalogları (45 diyalog)",
  "document_count": 45,
  "source": "EquinoxAI proje içi K2 hazırlık diyalogları",
  "license": "Proje içi özgün içerik",
  "source_type": "generated",
  "provenance": "k2_prep/qa_chat_k2_dialogues.jsonl",
  "split": "train"
}
```

Doğrulananlar:

| Kontrol | Sonuç |
|---|---|
| JSONL geçerliliği | 45/45 geçerli, 0 bozuk satır |
| Zorunlu alanlar (`id,title,source_type,based_on,text`) | 45/45 |
| `based_on` kaynağı | 45/45 dolu, mevcut korpus dosyalarını gösteriyor |
| Rol sırası | 45/45 `Kullanıcı:` ile başlıyor ve `EquinoxAI:`/`Kullanıcı:` dönüşümlü |
| Boş mesaj | 0 |
| Tekrarlanan diyalog | 0 (birebir), tekrarlanan cevap 0 |
| Türkçe karakter | Korunuyor; U+FFFD 0 |
| Sequence length | En uzun diyalog < 1.000 token (pencereleme gerekmiyor) |
| Manifestte yüklenme | Dosya tam olarak **1 kez** listeli; dataset 45 belgeyi bir kez yüklüyor |
| Çift yükleme | `duplicate_sources = 0` |

QA kategorisi: **77 belge** (32 mevcut + 45 yeni), **74 train / 3 validation**.
Yeni 45 diyalog yalnızca train tarafına sabitlendi; mevcut 3 validation
belgesi (`Müzik ve sanat`, `Güçlü şifre…`, `Yavaş internet…`) aynen korundu.
Böylece QA validation seti K1 ile karşılaştırılabilir kaldı.

Toplam QA train token: 18.891 → **22.135** (+3.244).

## 3. introduction.html tekilleştirme sonucu

İki içerik karşılaştırıldı:

| Ölçü | Değer |
|---|---:|
| Eski belge (`coding_python_01`, "Python'a gayri resmi giriş") | 20.305 karakter gövde, 114 paragraf |
| Yeni parçalar (`coding_python_advanced`, 2 parça) | 16.374 karakter gövde, 118 paragraf |
| Ortak paragraf | 61 / 118 |
| Yalnız eski belgede | 53 paragraf, 11.547 karakter |
| Yalnız yeni parçalarda | 57 paragraf, 8.845 karakter |
| Normalize benzerlik | 0,8368 (birebir eşit değil) |
| Ortak paragrafların token karşılığı | 2.398 token (tek kopya) |

**Sonuç: otomatik silme yapılmadı.** İki belge tamamen aynı olmadığı ve her
iki tarafta da yalnız birinde bulunan içerik olduğu için talimattaki
"birebir aynı değilse otomatik silme yapma" kuralı uygulandı. Belge kimlikleri,
kaynak URL'leri ve kategori bilgileri korundu; train/validation grubu
(ikisi de aynı `introduction.html` grubunda, validation tarafında) bozulmadı.

**Daha geniş bulgu:** Tekrar yalnızca `introduction.html` ile sınırlı değil.
`coding_python_01/02/03` içindeki 9 tam sayfa belgesi, `coding_python_advanced`
içindeki yeniden parçalanmış kopyalarla kısmen örtüşüyor:

| URL | Eski belge | Yeni parça | Fazla kopya token |
|---|---|---|---:|
| introduction.html | Python'a gayri resmi giriş | 2 | 2.398 |
| controlflow.html | Kontrol akışı araçları | 5 | 3.972 |
| datastructures.html | Veri yapıları | 3 | 3.955 |
| inputoutput.html | Girdi ve çıktı | 3 | 1.908 |
| errors.html | Hatalar ve istisnalar | 3 | 2.475 |
| classes.html | Sınıflar | 5 | 3.104 |
| stdlib2.html | Standart kütüphane turu II | 2 | 2.049 |
| venv.html | Sanal ortamlar ve paketler | 1 | 834 |
| floatingpoint.html | Kayan noktalı aritmetik ve ek | 2 | 2.125 |
| **Toplam** | 9 belge | 26 parça | **22.820** |

- Hiçbir çiftte **birebir aynı belge gövdesi yok** (0 tam eşleşme).
- Eski belgelerde toplam **141.781 karakter** yalnız-eski içerik var; yeni
  parçalarda **99.911 karakter** yalnız-yeni içerik var. Bu yüzden belge silmek
  bilgi kaybına yol açar.
- ≥200 karakterlik paragraf filtresiyle ölçülen fazla kopya 11.430 token;
  tüm paragraflar dahil edildiğinde 22.820 token (kodlama token'ının ~%19'u).

**Önerilen güvenli tekilleştirme (onay bekliyor):** Her URL için yeni parça
seti kanonik kalsın; eski belgeden yalnızca yeni sette birebir bulunan
paragraflar çıkarılsın, kalan benzersiz paragraflar `<konu> (eski ek)` adlı tek
bir belgeye taşınsın. Bu, ~22.820 token tekrarı kaldırırken 141.781 karakterlik
benzersiz içeriği korur. Uygulanmadan önce manifest `document_count` ve
validation grup ataması yeniden doğrulanmalıdır.

## 4. Kategori ağırlıkları

Karekök-token ağırlığı, güncel train token dağılımından yeniden hesaplandı
(QA eklenmesi sonrası) ve 6 ondalığa yuvarlanarak `config.py` içine yazıldı.
Toplam **1,000000**; yeniden hesapla en büyük sapma **4,2×10⁻⁶**.

| Kategori | Train token | Token payı % | `TRAIN_CATEGORY_WEIGHTS` | Ağırlık payı % |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 407.673 | 28,56 | 0,226074 | 22,61 |
| coding_programming | 103.919 | 7,28 | 0,114141 | 11,41 |
| mathematics_logic | 13.280 | 0,93 | 0,040803 | 4,08 |
| science_technology | 361.906 | 25,35 | 0,213006 | 21,30 |
| qa_chat | 22.135 | 1,55 | 0,052683 | 5,27 |
| technical_explanations | 157.420 | 11,03 | 0,140483 | 14,05 |
| english_other_languages | 361.241 | 25,30 | 0,212810 | 21,28 |
| **Toplam** | **1.427.574** | 100 | **1,000000** | 100 |

Davranış sözleşmesi:

- Ağırlıklar yalnızca `sample_batch("train", …)` çağrısında kullanılır.
- `category_weights=None` → eşit kategori örneklemesi (geriye uyumlu).
- Bilinmeyen anahtar, negatif, NaN/Inf veya toplamı sıfır olan ağırlık
  `ValueError` ile reddedilir.
- Sıfır ağırlık o kategoriyi tamamen dışlar; verilmeyen kategori de sıfır
  sayılır (mevcut davranış korundu).
- `dataset.sampling_summary()` ile gerçekleşen örnekleme sayıları ve payları
  ölçülebilir; `reset_sampling_counts()` sayacı sıfırlar.
- Aynı seed aynı batch'leri üretir (test: iki bağımsız dataset, 3 batch,
  birebir aynı tensörler).
- 5.000 gerçek örneklemde gözlenen paylar ağırlıklardan en fazla 0,03 sapma
  gösterdi.

## 5. Training ve validation ayrımı

`dataset.py`'ye **açık split ipucu** eklendi: bir manifest kaydı veya satırı
`"split": "train" | "validation"` taşıyorsa o kaynak grubu karıştırmaya
girmez ve belirtilen tarafa atanır. Geçersiz ipucu
`DatasetConfigurationError` ile (sessizce yutulmadan) durur; çelişkili
ipuçları reddedilir.

- QA dosyası manifestte `"split": "train"` ile işaretli → 45 belgenin tamamı
  train'de. Validation'a otomatik ekleme yok.
- Mevcut 32 QA belgesinin ataması değişmedi (3 validation aynı).
- Diğer 6 kategorinin train/validation dağılımı **birebir aynı** kaldı.
- Toplam: **780 train / 92 validation** belge; **grup sızıntısı 0**.
- `verify_dataset.py`: 872/872 belge, 1.610.657 manifest token + 872 EOS =
  1.611.529 dataset token; exit 0.

## 6. Validation stratejisi

- `config.VALIDATION_WINDOWS = 100`, `config.EVAL_BATCHES = 100`.
- `CategoryDataset.validation_windows(count, batch_size, category)` pencereleri
  **bir kez** üretip önbellekler. Tohum `seed + 1` ile bağımsız bir RNG kullanır;
  eğitim örneklemesi, kategori ağırlıkları ve eğitim RNG durumu pencereleri
  değiştirmez (test edildi: eğitim batch'lerinden önce/sonra birebir aynı).
- Validation kategori seçimi **eşit olasılıklıdır** (doğal dağılım); 1.400
  pencerelik planda her kategori ~%14,3 (±0,05) çıktı.
- Çok kategorili ağırlık validation'a verilirse `ValueError`; yalnızca tek
  kategori (kategori bazlı değerlendirme) serbest.
- `evaluate.category_macro_metrics(...)`: overall + yedi kategori + **makro
  loss** (kategori loss'larının eşit ağırlıklı ortalaması) üretir.
  `k1_eval` artık 100 pencere kullanıyor ve rapora
  `macro_category_validation` ekliyor.
- **Best checkpoint uyumluluğu:** `train.py` hâlâ overall validation loss'a
  göre seçim yapıyor. Makro loss hesaplama altyapısı hazır ve uyumlu; ancak
  seçim kriterini değiştirmek eğitim semantiğini değiştireceği için bu
  aşamada **aktive edilmedi** (onay gerekli). Maliyet: 100 pencere × 7
  kategori ≈ 700.000 değerlendirme token'ı / tam rapor.

## 7. Test sonuçları

| Komut | Sonuç |
|---|---|
| `unittest tests/integration/test_dataset_quality.py` | **25/25 OK** |
| `unittest tests/integration/test_k2_readiness.py` | **20/20 OK** |
| `unittest tests/integration/test_remaining.py` | **8/8 OK** |
| `python training/verify_dataset.py` | **exit 0** (yalnızca 146 kısa belge uyarısı) |
| `python training/audit_k2.py --json …/k2_audit_after.json` | **exit 0** |
| `py_compile` (değişen 8 dosya) | **exit 0** |

Yeni testlerin kapsadığı başlıklar: QA dosyasının manifestten tek yüklenmesi,
QA rol sırası/boş mesaj/tekrar/Türkçe karakter, QA'nın train-only olması,
`introduction.html` belgelerinin birebir aynı olmadığının kanıtı, korpusta
birebir yinelenen belge olmaması, ağırlıkların toplamı 1 ve sqrt-token
dağılımına uyumu, gerçek veride örnekleme payları, geçersiz ağırlık reddi,
validation doğal dağılımı, sabit validation pencereleri, split ipucu,
seed determinizmi, sızıntı 0, belge/token toplamları ve parametre sayısı.

## 8. Güncellenen dosyalar

**Değiştirildi**
- `config.py` — `TRAIN_CATEGORY_WEIGHTS` (toplam 1,0), `VALIDATION_WINDOWS=100`,
  `EVAL_BATCHES=100`.
- `training/dataset.py` — `split` ipucu, `DatasetConfigurationError`,
  `validation_windows`/`validation_plan` (önbellekli, bağımsız),
  `sampling_summary`/`reset_sampling_counts`, validation çok-kategori ağırlık
  koruması, `Counter` importu.
- `training/train.py` — eğitimde `TRAIN_CATEGORY_WEIGHTS`; `evaluate()`
  doğal dağılımlı sabit pencereler kullanıyor (ağırlık geçmiyor).
- `training/train_k1.py` — yalnızca eğitim örnekleme ağırlığı kaynağı.
- `training/k1_eval.py` — 100 pencere, `macro_category_validation`.
- `training/evaluate.py` — `validation_metrics`, `category_macro_metrics`.
- `training/dataset.json` — QA kaydı + `split: train`.
- `tests/integration/test_dataset_quality.py` — 7 yeni test (25'e çıktı).

**Eklendi**
- `training/data/qa_chat/k2_qa_dialogues.jsonl` — 45 diyalog (kaynağın birebir
  kopyası; asıl dosya `training/k2_prep/` altında korunuyor).
- `tests/integration/test_k2_readiness.py` — 20 gerçek-veri testi.
- `training/stage_reports/k2_audit_after.json` — güncelleme sonrası denetim.
- `training/K2_IMPLEMENTATION_REPORT.md` — bu rapor.

**Değiştirilmedi**
- `training/data/coding_programming/*.jsonl` (tekilleştirme uygulanmadı).
- `training/data/qa_chat/qa_chat_01…08.jsonl` (mevcut QA kaynağı).
- `model/model.py`, `tokenizer/**`, `test_main.py`, `training/k2_prep/*.jsonl`.
- Checkpoint dosyaları.

## 9. Checkpoint bütünlük kontrolü

İşlem öncesi ve sonrası değerler **birebir aynı**:

| Dosya | SHA-256 | mtime | Boyut |
|---|---|---|---|
| `equinoxai.pt` | `0802d28271ff01ccf96c613c258571a1793a12c73de0d41014281a509d7cfd14` | 2026-11-28 14:25:06 | 1.158.949.863 |
| `equinoxai_best.pt` | `9372f04053ad4e1c2d222345e5b44513f255c823feaa853b2c5af04a3b049009` | 2026-11-28 14:25:04 | 1.158.951.403 |
| `equinoxai_k1_2000.pt` | `237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7` | 2026-11-28 16:26:49 | 1.158.952.327 |
| `equinoxai_k1_best.pt` | `899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941` | 2026-11-28 16:06:58 | 1.158.952.391 |

- Checkpoint dizininde **yeni dosya yok**, hiçbir `.pt` yazılmadı.
- Tokenizer dosyaları değişmedi (`tokenizer.json` `2060f1d2…`, `tokenizer.py`
  `19baa759…`, `tokenizer_config.json` `53e5c9e3…`).
- `model/model.py` değişmedi (`aa8ae3fc…`).
- Model parametre sayısı testi: **96.569.856** (değişmedi).
- Mimari, sözlük boyutu (151.669), `MAX_SEQ_LEN`, `TIE_EMBEDDINGS` korundu.
- Gerçek eğitim çalıştırılmadı; yalnızca CPU testleri ve salt okunur betikler
  çalıştı. `config.py` hash'i bilinçli olarak değişti (`da226461…`).

## 10. K2 hazırlık durumu

**Hazır:**
- QA hedef formatlı veri manifestte ve yalnızca train'de; mevcut QA/validation
  düzeni korunuyor.
- Eğitim örneklemesi karekök-token ağırlıklarıyla, toplam 1,0 ve ölçülebilir.
- Validation sabit 100 pencere, doğal dağılım, eğitimden bağımsız.
- Makro kategori loss ve kategori bazlı raporlama altyapısı hazır.
- 53 test + 2 doğrulama betiği geçiyor; sızıntı 0; checkpoint'ler bozulmadı.

**Onay bekleyenler:**
1. `introduction.html` ve diğer 8 URL için güvenli birleştirme (benzersiz
   paragrafları koruyarak ~22.820 token tekrarı kaldırma).
2. Best checkpoint kriterinin makro kategori loss'a çevrilmesi.
3. LR horizon'un K2 toplam adımına (öneri 2.500) ayarlanması.
4. Veri büyütme: Türkçe açıklamalı kod, temel JavaScript, ileri Python ve
   QA'da 150+ kısa diyalog hedefi.

K2 eğitimi **başlatılmadı**. Eğitim ve checkpoint üretimi için ayrıca kullanıcı
onayı gerekiyor.
