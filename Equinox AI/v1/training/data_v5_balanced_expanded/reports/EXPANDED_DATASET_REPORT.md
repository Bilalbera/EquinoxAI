# EquinoxAI V5 — Genişletilmiş Veri Seti Raporu

Tarih: 2026-12-13  
Veri seti sürümü: `5.1-balanced-expanded`  
Klasör: `training/data_v5_balanced_expanded/`  
Kapsam: veri, lisans, PAD sözleşmesi ve doğrulama. Eğitim başlatılmadı; checkpoint, tokenizer, model ağırlığı ve mimari değiştirilmedi.

## 1. Yönetici özeti

- Toplam **3,743,291 içerik tokenı**, **88,033 belge**.
- Train: 78,770 belge / 3,350,764 token. Validation: 9,263 belge / 392,527 token (%10.49).
- 24.000.000 hedefinin **%15.6** kadarı var. Eksik: **20,256,709 token**.
- Önceki set 675,158 token ve 9,027 belgeydi. Artış: **+3,068,133 token**.
- Yazma öncesi ayıklanan tekrar: 0. Kaynaklarda tam veya normalize tekrar bulunmadı; denetim de sıfır tekrar ölçtü.
- Yalnızca **English & Translation** kategorisi 3M hedefine ulaştı. Diğer altı kategori hâlâ hedefin çok altında; sebebi ve seçenekleri bölüm 10'da.
- PAD uyuşmazlığı yoktur: PAD kimliği 248044'tür ve doğrudur. Eski rapordaki `PAD=0` sayısı **kullanılan padding tokenı sayısıdır**, kimlik değildir. İki gerçek altyapı hatası bulundu ve düzeltildi (bölüm 8).

## 2. Kategori bazında sonuç

| Kategori | Belge | Train | Val | Token | 3M hedef | Tamamlanma | Eksik token | Val token payı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| turkish_language | 150 | 129 | 21 | 12,084 | 3,000,000 | %0.4 | 2,987,916 | %9.67 |
| general_knowledge | 276 | 251 | 25 | 12,376 | 3,000,000 | %0.41 | 2,987,624 | %9.49 |
| mathematics_logic | 6,324 | 5,678 | 646 | 539,177 | 3,000,000 | %17.97 | 2,460,823 | %10.48 |
| coding_programming | 111 | 99 | 12 | 13,525 | 3,000,000 | %0.45 | 2,986,475 | %9.92 |
| science_technology | 141 | 127 | 14 | 6,646 | 3,000,000 | %0.22 | 2,993,354 | %9.80 |
| instruction_following | 1,826 | 1,610 | 216 | 94,099 | 3,000,000 | %3.14 | 2,905,901 | %10.49 |
| technical_explanations | 126 | 114 | 12 | 6,496 | 3,000,000 | %0.22 | 2,993,504 | %9.88 |
| english_translation | 79,079 | 70,762 | 8,317 | 3,058,888 | 3,000,000 | %101.96 | 0 | %10.50 |
| **TOPLAM** | **88,033** | **78,770** | **9,263** | **3,743,291** | 24.000.000 | %15.6 | 20,256,709 | — |

Validation payı her kategoride %8–12 aralığında tutuldu; bölme aile (`split_group`) düzeyinde yapıldı.

## 3. Yeni eklenen belgeler

| Kaynak | Belge |
|---|---:|
| Temel set (`data_v5_balanced`, korundu) | 9,027 |
| authored_expansion | 148 |
| coding_expansion | 38 |
| tatoeba_external | 78,820 |
| **Toplam** | **88,033** |

Yeni eklenen belge: **79,006**.

## 4. Kaynakların lisansları

| Lisans | Token | Belge |
|---|---:|---:|
| CC BY 2.0 FR | 3,050,016 | 78,820 |
| project-authored | 693,275 | 9,213 |

Tatoeba kaydı:

- Lisans: **CC BY 2.0 FR** (site varsayılanı; https://creativecommons.org/licenses/by/2.0/fr/)
- Ticari kullanım: True; türev: True; atıf zorunlu: True
- Atıf: Tatoeba contributors, https://tatoeba.org (CC BY 2.0 FR)
- Kayıt: 78,820 çift / 3,050,016 token
- Sınır: Site varsayılanı. Toplu dışa aktarımda cümle bazlı lisans alanı yok.
- Uygulanan filtreler: 3–22 kelime, cümle sonu noktalama, harf oranı ≥ 0,55, iki tarafta da tekil metin.

Koşullu lisanslar (CC BY-SA, NC, ND, ODbL) kabul edilmedi. Ayrıntı: `sources/LICENSE_REGISTRY.md`.

## 5. Validation dağılımı

| Kategori | Val belge | Val token | Val payı |
|---|---:|---:|---:|
| turkish_language | 21 | 1,169 | %9.67 |
| general_knowledge | 25 | 1,174 | %9.49 |
| mathematics_logic | 646 | 56,512 | %10.48 |
| coding_programming | 12 | 1,342 | %9.92 |
| science_technology | 14 | 651 | %9.80 |
| instruction_following | 216 | 9,875 | %10.49 |
| technical_explanations | 12 | 642 | %9.88 |
| english_translation | 8,317 | 321,162 | %10.50 |

Validation belgeleri bağımsız kaynak ailelerinden seçildi. Tatoeba çiftlerinde aile, cümle çifti kimliğidir; bir çiftin iki tarafı da aynı tarafta kalır.

## 6. Leakage ve tekrar sonuçları

| Kontrol | Sonuç |
|---|---:|
| Belge | 88033 |
| Tam tekrar | 0 |
| Normalize tekrar | 0 |
| Soru tekrarı | 23 |
| Cevap tekrarı | 541 |
| Train/val kimlik çakışması | 0 |
| Train/val metin çakışması | 0 |
| Rakam-maskeli şablon çakışması | 0 |
| Split-group sızıntısı | 0 |
| Yakın tekrar çifti (Jaccard ≥ 0,80) | 0 |
| Eksik provenance alanı | 0 |

Soru tekrarı payı %0.04, cevap tekrarı payı %0.80. Bu paylar farklı sorulara verilen aynı kısa cevaplardan gelir (ör. "Evet."); train/validation metin çakışması sıfırdır.

Yakın tekrar taraması her kategoride ilk 400 belge üzerinde 5 kelimelik shingle ve Jaccard ≥ 0,80 eşiğiyle yapıldı. Tüm belgelerde değil, örneklemde ölçüldü.

Tatoeba kayıtları çeviri görevidir. İstem metni 5 gerçek kalıptan biri, cevap ise çeviri cümlesidir. Kalıp sabittir ama içerik her çiftte farklıdır; aile anahtarı çift kimliğidir, bu yüzden bir çiftin iki tarafı aynı split'te kalır.

## 7. PAD sorununun kök nedeni

Bileşen bileşen ölçüm (`reports/pad_probe.json`):

| Alan | Ölçülen değer |
|---|---|
| Vocabulary | 248077 |
| PAD `<|endoftext|>` | 248044 |
| BOS `<|im_start|>` | 248045 |
| EOS `<|im_end|>` | 248046 |
| Konuşma EOS kimliği | 248046 |
| 0 kimliği | geçerli token: True, `!` |
| 0 = PAD mı | False |
| Temel sette PAD tokenı | 0 |
| Temel sette BOS tokenı | 0 |
| Temel sette EOS tokenı | 9084 |
| Denetlenen token | 684,242 |

Sonuç: **kimlik uyuşmazlığı yoktur.** PAD 248044, BOS 248045, EOS 248046 ve vocabulary 248077 değerleri tokenizer, config, dataset parmak izi ve değerlendirme hattında aynıdır. Ayrı bir collate fonksiyonu yoktur; eğitim yükleyicisi hazır tensörleri yığar. `0` kimliği PAD değil, geçerli bir token'dır (`!`); yani hiçbir yerde yanlışlıkla PAD gibi kullanılamaz.

`PAD=0` sayısının gerçek nedeni: eğitim yükleyicisi hiç padding üretmez. `CategoryDataset` aynı split'teki belgeleri birleştirir ve pencereyi doldurur; kısa son pencere kırpılır. Bu yüzden ölçülen padding tokenı sayısı sıfırdır. Eski rapor bu sayıyı "PAD" adıyla yazdığı için kimlik sanılmıştır.

## 8. Yapılan düzeltmeler

1. `training/chat_format.py::eos_token_id` — EOS bulunamazsa `<|endoftext|>`, yani PAD kimliğini döndürüyordu. Bu, üretimin yanlış tokenla durmasına yol açabilirdi. Artık PAD kimliği asla EOS olarak döndürülmez; çözümlenemezse açık `ValueError` verilir.
2. `training/evaluate.py::add_document_metrics` — `pad_token_id` parametresi alınıyor ama kullanılmıyordu. Artık PAD hedefleri loss maskesinden çıkarılır ve tamamen maskelenen parça atlanır.
3. `tests/integration/test_pad_contract.py` — PAD/BOS/EOS kimlikleri, 0 kimliği, padding'siz pencere, PAD'in loss dışı kalması, tamamen maskeli batch ve eğitim/inference EOS uyumu için gerçek testler.

Tokenizer dosyası, model ağırlıkları, checkpoint'ler ve mimari değiştirilmedi.

## 9. Test sonuçları

| Kontrol | Durum | Ayrıntı |
|---|---|---|
| JSONL/şema/kodlama | GEÇTİ | 88033 belge, 0 sorun |
| Token sayısı = tokenizer çıktısı | GEÇTİ | 0 uyumsuz |
| Metinde özel token yok | GEÇTİ | 0 belge |
| Train/val kimlik ayrımı | GEÇTİ | 0 ortak kimlik |
| Aile (split_group) sızıntısı yok | GEÇTİ | 0 ortak aile |
| Train/val tam metin sızıntısı yok | GEÇTİ | 0 ortak metin |
| Tokenizer PAD/BOS/EOS kimlikleri | GEÇTİ | pad=248044, bos=248045, eos=248046 |
| PAD kimliği 0 değil | GEÇTİ | pad=248044 |
| 0 kimliği geçerli bir token | GEÇTİ | id_to_token(0)='!' |
| Veri metninde PAD tokenı yok | GEÇTİ | 0 PAD |
| Veri metninde BOS tokenı yok | GEÇTİ | 0 BOS |
| Her belge EOS ile bitiyor ve maske hizalı | GEÇTİ | 0 sorunlu belge |
| Matematik denklem doğrulaması | GEÇTİ | 9125 denklem, 0 hatalı |
| Python kodu yeniden çalıştırma | GEÇTİ | 59 kayıt, 59 çalıştırıldı, 0 hatalı |
| JavaScript örnekleri etiketli | GEÇTİ | 15 kayıt |
| Talimat cevaplarının yeniden hesabı | GEÇTİ | 240 kayıt, 0 hatalı |
| Lisans izin listesi | GEÇTİ | 0 izinsiz lisans |
| Tatoeba lisans kaydı | GEÇTİ | records=78820, tokens=3050016 |
| Dış kayıtlarda atıf ve kaynak bağlantısı | GEÇTİ | 78820 kayıt, 0 eksik |
| Generation benchmark eğitimde yok | GEÇTİ | 0/45 çakışma |
| Manifest belge/token sayıları dosyalarla uyumlu | GEÇTİ | 0 uyumsuz kategori |
| Dataset loader | GEÇTİ | train=4320, val=900, geçersiz=0, kısa=5218 |
| Her kategori validation içeriyor | GEÇTİ | [] |
| Loader PAD üretmiyor | GEÇTİ | 0 PAD hedef |
| Batch maskesi en az bir hedef içeriyor | GEÇTİ | mask oranı=0.625 |

`validate_expanded.py` sonucu: **TÜM KONTROLLER GEÇTİ**.

Ek test koşuları:

- `tests/integration/test_release_gate.py -k "train_batch_contract or fully_masked_batch_is_safe"` → **2 passed**.
- `tests/integration/test_pad_contract.py` → **10 passed**.

Not: `CategoryDataset` tam sette 88.033 belge için ~176.000 önbellek dosyası yazar. Yükleme testi bu yüzden her kategoriden örneklenmiş gerçek belgelerle yapıldı (1.200 train + 300 val). Tam set belge ve token sayıları manifest ile JSONL dosyalarından ayrıca doğrulandı.

Bu çalışmanın dışındaki testlerde 3 başarısızlık var: `CheckpointIntegrity` fazladan checkpoint dosyası görüyor ve `test_k3_chat_pipeline` sayacıları eski k3 korpusuyla uyuşmuyor. Bu dosyalar bu çalışmada değiştirilmedi.

### EOS ve pencere

- İçerik tokenı: 3,831,430; EOS: 88,139; PAD: 0.
  (Bu sayı tur başına eklenen EOS'ları da içerir; manifestteki 3,743,291 token yalnızca JSONL metnidir.)
- Asistan turu: 88,139; loss'a giren token payı: %31.7.
- Noktalamasız/kesik cevap: 0.
- `EOS_BOUNDARY_FRACTION`: 0.75 (değiştirilmedi).

## 10. Eksik kalan işler

- Hedefin 20,256,709 tokenı eksik. Gerçekleşen %15.6.
- Matematik dışındaki altı kategoride hedefe ulaşılamadı. Bu kategoriler için lisansı uygun (CC0 / CC BY / kamu malı) Türkçe korpus çok sınırlı. Vikipedi ve benzeri kaynaklar CC BY-SA olduğu için otomatik alınmadı.
- Seçenekler: (a) CC BY-SA kullanımına yazılı onay verip türev veri setini aynı lisansla paylaşmak; (b) lisanslı veri satın almak; (c) elle yazım ekibiyle üretimi sürdürmek.
- `config.TRAIN_CATEGORY_WEIGHTS` bu sete göre güncellenmedi. Öneri: `reports/suggested_train_weights.json` (karekök-token ağırlıkları). Uygulanmadı çünkü eğitim başlatma yasağı var.
- Yakın tekrar taraması örneklem üzerinde yapıldı; tüm belgelerde kapsamlı ikili karşılaştırma yapılmadı.

## 11. Eğitim hazırlık durumu

- Biçim, loader uyumu, PAD/BOS/EOS sözleşmesi, loss maskesi ve validation bağımsızlığı test edildi: **hazır**.
- Hacim: 24M yerine 3,743,291 token. Bu setle eğitim, önceki setten büyük ve daha dengeli bir korpus kullanır ama hedefin altındadır.
- Eğitim başlatılmadı. Checkpoint, optimizer ve tokenizer dosyalarına dokunulmadı.

## 12. Dosyalar

| Dosya | Açıklama |
|---|---|
| `common.py` | Kayıt biçimi, token sayımı, aile bazlı bölme |
| `build_expanded.py` | Veri setini üretir |
| `gen_authored.py` | Elle yazılmış yedi kategori |
| `gen_coding2.py` | Çalıştırılan/derlenen kod örnekleri |
| `fetch_tatoeba.py` | Lisansı belgelenmiş dış kaynağı indirir ve dönüştürür |
| `pad_probe.py` | PAD/BOS/EOS kimlik sondası |
| `audit_expanded.py` | Tekrar/sızıntı/lisans denetimi |
| `validate_expanded.py` | Eğitim öncesi testler |
| `analyze_eos.py` | EOS ve pencere analizi |
| `sources/LICENSE_REGISTRY.md` | Kaynak ve lisans kayıtları |
| `reports/dataset_v5_balanced_expanded.json` | Manifest |
| `reports/audit_expanded.json` | Denetim sonuçları |
| `reports/validation_expanded.json` | Test sonuçları |
| `reports/eos_analysis_expanded.json` | EOS analizi |
| `reports/pad_probe.json` | PAD ölçümleri |
| `reports/suggested_train_weights.json` | Önerilen örnekleme ağırlıkları |

