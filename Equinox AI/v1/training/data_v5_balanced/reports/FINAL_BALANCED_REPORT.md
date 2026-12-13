# EquinoxAI V5 — Dengeli Veri Seti Son Raporu

Tarih: 2026-12-12  
Veri seti sürümü: `5.0-balanced`  
Kapsam: yalnızca veri seti, denetim ve doğrulama. Eğitim başlatılmadı, checkpoint'ler ve tokenizer değiştirilmedi.

## 1. Yönetici özeti

- Yeni veri seti **9027 belge** ve **675158 içerik tokenı** içeriyor.
- Train: 8074 belge / 604588 token; validation: 953 belge / 70570 token.
- Hedef 24.000.000 token; gerçekleşen **%2.81**. Eksik: **23324842 token**.
- Tüm zorunlu kontroller geçti: JSONL, tokenizer sayımı, matematik, çalıştırılan Python kodu, talimat hesabı, EOS, train/validation ayrımı ve loader.
- Eski veri setinin en büyük sorunları (matematik tek şablon baskınlığı, şablon sızıntısı, kısa cevaplar) yeni yapıda giderildi. Ancak hedef hacmin çok altında kalındı; bu bilinçli olarak gizlenmedi.

## 2. Eski veri setinin sorunları (önceki raporlardan)

| Sorun | Ölçüm |
|---|---|
| Toplam hacim | 351.292 token, 9.738 belge |
| Matematik payı | %81,05 token |
| Matematik şablonu | Yalnızca 31 rakam-maskeli şablon |
| Şablon sızıntısı | Validation'ın %87,1'i train şablonuyla aynı |
| Cevap uzunluğu | Matematik cevaplarının %93,4'ü 1-30 karakter |
| Çok turlu sohbet | 0 belge |
| İngilizce çeşitliliği | Yalnızca 128 çeviri çifti, gramer/sohbet yok |

Bu sorunlar `V5_DATASET_COVERAGE_AUDIT.md`, `V5_GENERATION_BENCHMARK.md` ve `V5_GENERATION_COLLAPSE_ANALYSIS.md` raporlarında ölçülmüştür. Yeni set bu dosyaları değiştirmez.

## 3. Kategori bazında sonuçlar

| Kategori | Belge | Train | Val | Token | Hedef | Tamamlanma | Eksik token |
|---|---:|---:|---:|---:|---:|---:|---:|
| turkish_language | 118 | 101 | 17 | 7370 | 3000000 | %0.25 | 2992630 |
| general_knowledge | 247 | 225 | 22 | 9773 | 3000000 | %0.33 | 2990227 |
| mathematics_logic | 6324 | 5678 | 646 | 539177 | 3000000 | %17.97 | 2460823 |
| coding_programming | 73 | 66 | 7 | 8547 | 3000000 | %0.28 | 2991453 |
| science_technology | 119 | 107 | 12 | 5030 | 3000000 | %0.17 | 2994970 |
| instruction_following | 1804 | 1591 | 213 | 92610 | 3000000 | %3.09 | 2907390 |
| technical_explanations | 105 | 95 | 10 | 4990 | 3000000 | %0.17 | 2995010 |
| english_translation | 237 | 211 | 26 | 7661 | 3000000 | %0.26 | 2992339 |

Hedefler kullanıcı isteğindeki 3.000.000 token/kategori değerleridir. Hiçbir kategori hedefe ulaşmadı; en yakın kategori matematiktir ve bu, doğrulanabilir programatik üretimin diğer kategorilerden daha kolay ölçeklenmesindendir.

## 4. Örnek sayıları, uzunluk ve çeşitlilik

| Kategori | Belge | Ortalama token | Medyan token | En kısa | En uzun | Alt konu |
|---|---:|---:|---:|---:|---:|---:|
| turkish_language | 118 | 62.5 | 41 | 22 | 272 | 23 |
| general_knowledge | 247 | 39.6 | 37 | 26 | 124 | 12 |
| mathematics_logic | 6324 | 85.3 | 86 | 46 | 133 | 21 |
| coding_programming | 73 | 117.1 | 115 | 38 | 229 | 35 |
| science_technology | 119 | 42.3 | 41 | 27 | 60 | 10 |
| instruction_following | 1804 | 51.3 | 50 | 23 | 93 | 18 |
| technical_explanations | 105 | 47.5 | 46 | 28 | 82 | 10 |
| english_translation | 237 | 32.3 | 32 | 21 | 55 | 5 |

Genel ortalama: **74.8 token**; medyan: **78 token**; en kısa 21, en uzun 272.

## 5. Tekrar ve sızıntı sonuçları

| Kontrol | Sonuç |
|---|---:|
| total_documents | 9027 |
| all_token_fields_match_tokenizer | True |
| total_exact_duplicates | 0 |
| total_normalized_duplicates | 0 |
| train_val_id_overlap | 0 |
| train_val_text_overlap | 0 |
| train_val_masked_template_overlap | 0 |
| train_val_split_group_leak | 0 |
| all_pass | True |

Tam/normalize/soru/cevap tekrarı ve train-validation metin, kimlik, aile sızıntısı sıfırdır. Rakam-maskeli şablon sızıntısı da sıfırdır; çünkü bölme aile düzeyinde yapılır. Yakın tekrar taraması her kategoride ilk 600 belge üzerinde 5 kelimelik shingle ve Jaccard ≥ 0,80 ile yapıldı.

## 6. Doğrulama sonuçları

| Kontrol | Durum | Ayrıntı |
|---|---|---|
| JSONL/schema/encoding | GEÇTİ | 9027 belge, 0 sorun |
| Token sayısı = tokenizer çıktısı | GEÇTİ | 0 uyumsuz |
| Metinde özel token yok | GEÇTİ | 0 belge |
| Train/val kimlik ayrımı | GEÇTİ |  |
| Aile (split_group) sızıntısı yok | GEÇTİ | 0 ortak aile |
| Train/val tam metin sızıntısı yok | GEÇTİ |  |
| Matematik denklem doğrulaması | GEÇTİ | 9125 denklem denetlendi, 0 hatalı |
| Python kodu yeniden çalıştırma | GEÇTİ | 47 kayıt, 0 hatalı, 6 çıktı tahmini atlandı |
| Talimat cevaplarının yeniden hesabı | GEÇTİ | 272 kayıt, 0 hatalı |
| EOS tur başına ve sonda | GEÇTİ | 0 sorun |
| Cevap sonu noktalama | GEÇTİ | 0/9084 cevap noktalama ile bitmiyor |
| Generation benchmark eğitimde yok | GEÇTİ | 0/45 çakışma |
| Dataset loader | GEÇTİ | train=8074, val=953, geçersiz=0, kısa=9027 |
| Loader split sayıları | GEÇTİ | 8074/953 != 8074/953 |

Matematikte 6324 belge içindeki 9.125 denklem bağımsız olarak yeniden hesaplandı. 47 Python kaydı yeniden çalıştırıldı ve çıktılar birebir eşleşti; 6 çıktı tahmini kaydı kod bloğu içermediği için ayrı sayıldı. 1804 talimat kaydından 272'si yeniden hesaplandı.

## 7. Provenance (kaynak) bilgileri

| Alan | Değer | Belge |
|---|---|---:|
| verification | computed-python | 6574 |
| verification | manual-review | 855 |
| verification | computed-sort | 420 |
| verification | computed-transform | 265 |
| verification | computed-filter | 240 |
| verification | computed-format | 231 |
| verification | computed-rule | 211 |
| verification | computed-extract | 126 |
| verification | executed-python | 47 |
| verification | computed-count | 32 |
| verification | executed-node | 10 |
| verification | executed-sqlite | 8 |
| verification | static-review | 6 |
| verification | compiled-javac | 2 |
| origin | programmatic-verified | 6324 |
| origin | programmatic | 1775 |
| origin | authored | 855 |
| origin | programmatic-executed | 67 |
| origin | authored-static | 6 |

Tüm içerik proje içinde üretildi (`license: project-authored`). Dış kaynak, URL veya uydurulmuş atıf yoktur. `manual-review` etiketi, cevabın otomatik araçla değil yazım sırasında elle kontrol edildiğini belirtir; bağımsız üçüncü taraf doğrulaması iddia edilmez.

## 8. EOS ve pencere analizi

- Belge tokenı (EOS hariç): 675158; tur başına eklenen EOS ile birlikte 684242 token. EOS sayısı 9084 (tüm tokenların %1.31'si).
- Asistan turu: 9084; her tur kendi EOS'unu taşıyor. Loss'a giren token payı: %55.8.
- Noktalamasız/kesik cevap: 0.
- PAD tokenı kullanılmıyor: `CategoryDataset` belgeleri birleştirir, kısa son pencere kırpılır. Ölçülen padding: 0.
- `EOS_BOUNDARY_FRACTION = 0.75` bu veri setinde değiştirilmedi. Yeni kayıtlarda cevap sonu EOS'u yapısaldır; ayar yalnızca eski pencere sınırı seçimini etkiler. Erken EOS'un asıl kaynağı eski veri setindeki kısa ve şablon cevaplardı; yeni sette cevaplar tam cümleyle biter.

Kategori bazında pencere benzetimi `reports/EOS_ANALYSIS.md` dosyasındadır. Örnek: her kategoride 1000 tokenlık pencerelerin çoğunda ortada EOS yoktur; EOS yoğunluğu 1000 token başına 10-20 aralığındadır.

## 9. Eksik kalan hedefler

- Toplam hedefin **23324842 tokenı** eksik.
- En büyük eksikler: Türkçe sohbet, genel bilgi, bilim, teknik açıklama, kodlama ve İngilizce. Bu kategorilerde elle yazılmış kaliteli içerik sınırlıdır.
- Matematik dışındaki kategorilerde hedefe ulaşmak için lisansı açık, doğrulanabilir dış korpuslar veya çok daha büyük elle yazım ekipleri gerekir. Bu çalışmada uydurma kaynak veya tekrar üretimi yapılmadı.
- Eğitim öncesi `config.TRAIN_CATEGORY_WEIGHTS` yeni kategori adlarıyla güncellenmelidir. Öneri: `reports/suggested_train_weights.json` (karekök-token ağırlıkları). Bu dosya config'e uygulanmadı.

## 10. Yapılan değişiklikler

- `training/data_v5_balanced/` altında yeni klasör yapısı oluşturuldu; 8 kategori × `train.jsonl` + `val.jsonl`.
- `common.py`: kayıt biçimi, token sayımı, aile bazlı bölme, JSONL yazımı.
- `gen_*.py`: kategori üreticileri. Matematik Python ile hesaplanır; Python, JavaScript, SQL ve Java örnekleri çalıştırılır/derlenir.
- `build_balanced_dataset.py`, `audit_balanced_dataset.py`, `validate_balanced_dataset.py`, `analyze_eos.py`, `run_generation_benchmark.py`.
- `generation_benchmark.jsonl`: 45 görülmemiş soru; hiçbiri eğitim/değerlendirme setinde yok.
- Eski veri setleri, checkpoint'ler, tokenizer ve `config.py` değiştirilmedi.

## 11. Başarısız testler

Son doğrulama koşusunda başarısız test yoktur. Geliştirme sırasında bulunan ve düzeltilen gerçek hata: harita ölçeği ailesinde kilometre hesabı yanlıştı (tam sayı bölmesi kullanılıyordu); düzeltildi ve tüm denklemler yeniden doğrulandı. Ayrıca doğrulayıcıdaki üç terimli toplam ve yüzde ifadesi eşleştirme yanlış pozitifleri giderildi.

## 12. Eğitim için hazır olma durumu

- Veri biçimi, loader uyumu, maskeleme ve EOS davranışı test edildi: hazır.
- Hacim hedefin çok altında: 24M yerine 675158 token. Bu setle yapılacak eğitim önceki V5'ten daha temiz ama daha küçük bir korpus kullanır.
- Öneri: bu setle kısa bir pilot eğitim yapıp generation benchmark ile ölçmek; paralel olarak eksik kategoriler için lisanslı dış veri eklemek.
- Eğitim başlatılmadı; checkpoint'lere dokunulmadı.

## 13. Dosyalar

| Dosya | Açıklama |
|---|---|
| `build_balanced_dataset.py` | Veri setini üretir |
| `common.py` | Ortak kayıt ve bölme yardımcıları |
| `gen_turkish.py` … `gen_english.py` | Kategori üreticileri |
| `audit_balanced_dataset.py` | Tekrar/sızıntı denetimi |
| `validate_balanced_dataset.py` | Eğitim öncesi testler |
| `analyze_eos.py` | EOS ve pencere analizi |
| `run_generation_benchmark.py` | Checkpoint ile benchmark çalıştırır |
| `generation_benchmark.jsonl` | 45 görülmemiş soru |
| `reports/dataset_v5_balanced.json` | Manifest |
| `reports/audit_balanced_dataset.json` | Denetim sonuçları |
| `reports/validation_balanced_dataset.json` | Test sonuçları |
| `reports/eos_analysis.json` | EOS analizi |
| `reports/suggested_train_weights.json` | Önerilen örnekleme ağırlıkları |

|  |  |
| --- | --- |
|  |  |
|  |  |

|  |  |
| --- | --- |
|  |  |
|  |  |
