# EquinoxAI 1.0 — Veri Seti Düzeltme ve Doğrulama Raporu

Bu rapordaki tüm sayılar `training/dataset.json`, `training/data/**/*.jsonl`,
`training/dataset.py`, `config.py` ve mevcut `EquinoxaiTokenizer` üzerinden
yeniden hesaplanmıştır. Gerçek eğitim başlatılmamış; checkpoint, model ve
tokenizer dosyalarına dokunulmamıştır.

## 1. Başlangıç durumu

| Ölçü | Değer |
|---|---:|
| JSONL dosyası | 21 |
| Belge | 823 |
| Karakter | 5.502.639 |
| Token | 1.608.822 |
| Train / validation belge | 811 / 12 |
| Validation token payı | %2,01 |
| Validation’sız kategori | 4 (general, science, technical, english) |
| Yanlış Wikipedia URL’si | 9 belge |
| Üst dizini gösteren Python URL’si | 12 belge |
| Çapraz konulu birleşik belge | 4 |
| Tekrarlı kaynak başlığı | 28 |
| İç metadata tutarsızlığı | 36 belge (toplam 52 iç belge hizalandı) |

## 2. Yapılan değişiklikler

1. **Kaynak-grup bazlı deterministik bölme** (`training/dataset.py`).
2. **9 yanlış Wikipedia URL’si** gerçek sayfalarla değiştirildi.
3. **12 Python belgesinin URL’si** gerçek alt sayfalara çekildi; 12 belgeye
   `sources` listesi eklendi (3 manifest kaydında görünür).
4. **4 çapraz konulu belge** ikişer bağımsız belgeye ayrıldı (827 belge).
5. **28 tekrarlı kaynak/lisans/URL başlığı** gövdeye dokunulmadan kaldırıldı.
6. **52 proje içi belgenin** kaynak/lisans metni ve JSONL metadata’sı
   hizalandı; `original` / `generated` ayrımı korundu.
7. Manifest gerçek dosyalardan yeniden üretildi; çoklu kaynak desteği eklendi.
8. Doğrulama betiği yeni bölme ve şema için genişletildi.

## 3. Validation bölmesi algoritması

`CategoryDataset._prepare` artık belgeleri **kaynak grubu** düzeyinde böler:

- Grup anahtarı sırasıyla `url`, `topic`, `title`, dosya yolu, kaynak sırasıdır.
  Aynı URL’den gelen tüm parçalar (ör. “Fizik (bölüm 1/4)…(4/4)”) tek gruptadır.
- Gruplar `random.Random(f"{seed}:{category}:split")` ile karıştırılır; aynı
  veri + aynı seed her zaman aynı bölmeyi üretir.
- Hedef, kategorinin **token** toplamının %10’udur. Gruplar sırayla eklenir;
  hedefi büyük ölçüde aşan son grup geri alınır. Grup bütünlüğü %10’a göre
  önceliklidir.
- Tek bağımsız grubu olan kategori yapay olarak bölünmez; validation’ı boş kalır
  ve `categories_without_validation` ile raporlanır (bu veri setinde yok).
- API (`from_json`, `sample_batch`, `summary`) korunmuştur; `TokenDocument`
  alanına geriye uyumlu `group` eklenmiştir. Eski `text`/`path` kayıtları ve
  `files` listesi çalışmaya devam eder.

## 4. Kategori bazında train / validation

| Kategori | Belge | Karakter | Token | Kısa | Train belge | Val belge | Train token | Val token | Val % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| turkish_general_knowledge | 202 | 1.307.889 | 457.213 | 2 | 180 | 20 | 407.086 | 49.742 | 10,89 |
| coding_programming | 39 | 476.838 | 118.938 | 0 | 34 | 5 | 103.919 | 15.058 | 12,66 |
| mathematics_logic | 20 | 34.474 | 14.973 | 0 | 18 | 2 | 13.280 | 1.713 | 11,43 |
| science_technology | 184 | 1.239.195 | 411.272 | 1 | 164 | 19 | 368.136 | 42.932 | 10,44 |
| qa_chat | 32 | 60.224 | 21.081 | 0 | 29 | 3 | 18.891 | 2.222 | 10,52 |
| technical_explanations | 92 | 574.915 | 183.959 | 4 | 76 | 12 | 161.104 | 21.282 | 11,67 |
| english_other_languages | 258 | 1.805.126 | 400.022 | 0 | 233 | 25 | 361.241 | 39.039 | 9,75 |
| **TOPLAM** | **827** | **5.498.661** | **1.607.458** | **7** | **734** | **86** | **1.433.657** | **171.988** | **10,71** |

- Dataset’e giren belge: **820** (7 kısa belge 512 filtresinde).
- Dataset token toplamı (EOS dahil): **1.605.645**.
- Grup sızıntısı: **0**; tüm kategorilerde train ve validation var.
- Deterministik bölme testi: **geçti** (iki bağımsız yükleme aynı sonucu verdi).

## 5. Kaynak ve lisans düzeltmeleri

- `Türkiye'de nüfus` (3 belge) → `https://tr.wikipedia.org/wiki/Türkiye_demografisi`
- `Geleneksel Türk tiyatrosu` (3 belge) → `https://tr.wikipedia.org/wiki/Türk_tiyatrosu`
- `Türk mimarisi` (3 belge) → `https://tr.wikipedia.org/wiki/Osmanlı_mimarisi`
- 12 Python belgesi `tutorial/index.html` yerine gerçek alt sayfaya bağlandı
  (`appetite`, `controlflow`, `datastructures`, `modules`, `inputoutput`,
  `errors`, `classes`, `stdlib`, `stdlib2`, `venv`, `floatingpoint`, `appendix`
  ve ilgili ikincil sayfalar). Tümü HTTP **200**.
- Lisanslar korundu: Vikipedi **CC BY-SA 4.0**, Python **PSF License 2.0**.
- 52 iç belgede `source_type` (`original` / `generated`) ve metadata metinle
  eşleşiyor; dış kaynak gibi gösterilmedi, sahte URL eklenmedi.
- Çoklu kaynak şeması: `sources: [{url, source, license}]`; 12 belgede dolu,
  3 manifest kaydında görünür.

## 6. Birleşik belgelerin durumu

- 4 çapraz konulu belge ayrıldı:
  “Türk dili + Boğaziçi”, “Biyoçeşitlilik + Okyanus bilimi”,
  “İşlemci + Yorumlayıcı”, “Programlama dili + API”.
  Her yeni belge kendi URL/kaynak/lisans metadata’sına sahip.
- Kalan 26 aynı konulu birleşik belgede tekrarlı kaynak blokları kaldırıldı;
  gövde metni korundu.
- Gövde bütünlüğü: yedekle karşılaştırmada normalize edilmiş gövde metni
  **birebir aynı**. Yalnızca 8 karakter boşluk ve metadata başlıkları değişti;
  hiçbir paragraf/cümle silinmedi.

## 7. Kaynak türü dağılımı

| Tür | Belge |
|---|---:|
| external | 775 |
| original (matematik) | 20 |
| generated (QA) | 32 |

## 8. Token ve veri hacmi

- Manifest token: **1.607.458** (başlangıç 1.608.822; −1.364 yalnızca 28
  tekrarlı metadata başlığının kaldırılması).
- Gövde token farkı: −3 (yalnızca boşluk normalizasyonu).
- Dataset token (EOS dahil): **1.605.645**.
- `config.py`: batch 1 × grad-accum 16 × seq 512 = **8.192 token/adım**;
  10.000 adım = **81.920.000 token** → **≈51,0 korpus geçişi**.
  Örnekleme belge uzunluğuna göre ağırlıklı olduğundan bu klasik epoch
  garantisi değil, yaklaşık değerdir.
- 151.669 sözlük ve 6 katmanlı model için 1,6M token küçük bir korpustur.

## 9. Test sonuçları

| Test | Sonuç |
|---|---|
| `training/verify_dataset.py` | **exit 0** (yalnızca 7 kısa belge uyarısı) |
| `--network` URL kontrolü | **exit 0**, düzeltilen tüm URL’ler 200 |
| Entegrasyon testleri (`test_remaining.py`) | **7/7 OK, exit 0** |
| Tokenizer testi | **exit 0** |
| JSON / UTF-8 / U+FFFD | 827/827 geçerli, 0 bozuk |
| Tam yinelenen belge | 0 |
| Train/validation grup sızıntısı | 0 |
| Batch üretimi | train `(2,512)`, validation `(2,512)` |
| EOS davranışı | doğrulandı |
| Boş validation | doğru `ValueError` |
| Eski şema / `files` uyumluluğu | geçti |
| Çoklu kaynak metadata | 3 manifest kaydı, geçti |

## 10. Bilinen eksiklikler

1. **7 kısa belge** (2.633 token, %0,16) 512 token filtresinde dataset dışında:
   Türk dili (246), Boğaziçi (339), Oşinografi (387), İşlemci (435),
   Yorumlayıcı (398), Programlama dili (448), API (380). Metinler diskte ve
   manifestte korunuyor; eğitimde kullanılmıyor.
2. **2 teknik konu eksik:** Sürüm kontrolü, Mikroservis. Güvenilir Türkçe
   kaynak bulunamadı; uydurma içerik eklenmedi.
3. “Türk dili” belgesi bir anlam ayrımı sayfasıdır; içerik kısa ve ansiklopedik
   derinliği düşüktür.
4. Validation oranı grup bütünlüğü nedeniyle %9,75–12,66 aralığında.

## 11. Eğitim öncesi kalan riskler

- 7 kısa belgenin eğitimde kullanılmaması nedeniyle bu konularda kapsama zayıf.
- 2 eksik teknik konu, teknik kategorinin çeşitliliğini sınırlıyor.
- 1,6M token, 51 geçişe rağmen küçük korpus; ezberleme riski ve sınırlı
  genelleme.
- Validation artık tüm kategorileri kapsıyor; ancak bazı kategorilerde
  (matematik 2, QA 3 belge) validation örnek sayısı az.

## 12. Nihai karar

- **Veri bütünlüğü:** Doğrulandı. 827 belge, geçerli JSON/UTF-8, 0 tekrar,
  0 sızıntı; içerik kaybı yok.
- **Teknik eğitim hazırlığı:** **Evet.** Tüm kategoriler train/validation’da,
  bölme deterministik, batch/tokenizer testleri geçiyor.
- **Değerlendirme güvenilirliği:** **İyileşti ancak tam değil.** Validation
  %10,71 ve tüm kategorilerde var; matematik/QA validation örnekleri az.
- **Genel:** Eğitim başlatılabilir; 2 eksik konu ve 7 kısa belge kapsam
  sınırlaması olarak kabul edilmeli. Eğitim için ayrıca onay gerekir.

## 13. Değiştirilen / eklenen dosyalar

**Değiştirildi**
- `training/dataset.py` — kaynak-grup bazlı deterministik bölme, `group` alanı,
  genişletilmiş `summary`, çoklu kaynak okuma.
- `training/dataset.json` — 827 belge, 21 dosya, `sources` desteği.
- `training/build_manifest.py` — `sources` alanını manifeste taşır.
- `training/verify_dataset.py` — yeni bölme/şema testleri, `--network`.
- `training/DATA_REPORT.md` — bu rapor.
- `training/data/**/*.jsonl` — 9 URL, 12 Python URL, 52 iç metadata, 4 belge
  ayrımı, 28 tekrarlı başlık temizliği.

**Eklendi**
- `training/repair_dataset.py` — tekrarlanabilir metadata/konu onarımı ve
  gövde koruma denetimi.

**Değiştirilmedi**
- `training/train.py`, `training/evaluate.py`, `main.py`, `config.py`,
  `model/**`, `tokenizer/**`, checkpoint’ler ve model ağırlıkları.
