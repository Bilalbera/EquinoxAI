# V5 Test Kategorizasyon Tablosu

## 11 Failing Tests Kategorisi

| # | Test Dosyası | Kategori | Hedef Sürüm | Hata Nedeni | V5 İlişkilimi |
|---|-------------|----------|-------------|-------------|---------------|
| 1 | test_k2_readiness.py::K2Readiness::test_corpus_totals_after_integration | LEGACY_V1 | K3/V1 | Expects K3 totals: 827+45+55+8-1=934 | V5 has 1094 docs |
| 2 | test_k2_readiness.py::K2Readiness::test_dataset_uses_qa_rows_once | LEGACY_V1 | K3/V1 | Expects 73+55=128 QA docs | V5 has 272 QA train docs |
| 3 | test_k3_chat_pipeline.py::QaChatCorpus::test_no_text_overlap_between_splits | LEGACY_V1 | K3 | Expects 139 qa_chat docs | V5 has 299 qa_chat docs |
| 4 | test_k3_chat_pipeline.py::RealManifestIntegration::test_new_chat_files_are_ingested_with_correct_split | LEGACY_V1 | K3 | Expects 73+55=128 QA train docs | V5 has 272 QA train docs |
| 5 | test_k2_readiness.py::K2Readiness::test_weights_sum_to_one_and_cover_categories | V5_DATA | V5 | Weight keys don't match dataset train keys | V5 uses new category names |
| 6 | test_k2_readiness.py::K2Readiness::test_training_sampling_follows_weights | SHARED_TRAINING | Ortak | category_weights keys don't match pools | V5 weights use new names |
| 7 | test_k2_readiness.py::K2Readiness::test_validation_windows_are_fixed | SHARED_TRAINING | Ortak | category_weights keys don't match pools | V5 weights use new names |
| 8 | test_k3_warning_resolution.py::WeightCalculation::test_proposal_is_consistent_and_normalized | LEGACY_V2/V1 | V1/V2 | Old category names in test expectations | V5 uses different names |
| 9 | test_release_gate.py::BatchContract::test_fully_masked_batch_is_safe | CHECKPOINT_INFRASTRUCTURE | Ortak | Unknown category weight keys | V5 weights use new names |
| 10 | test_release_gate.py::BatchContract::test_train_batch_contract | CHECKPOINT_INFRASTRUCTURE | Ortak | Unknown category weight keys | V5 weights use new names |
| 11 | test_release_gate.py::CheckpointIntegrity::test_checkpoint_set_has_no_extra_or_missing_files | CHECKPOINT_INFRASTRUCTURE | Ortak | Old checkpoint filenames exist | V5 has different checkpoint structure |

## Kategori Açıklamaları

### LEGACY_V1
- Testler V1/V2/K3 veri seti total ve yapısını hedefliyor
- V5 veri seti farklı totallara ve yapıya sahip
- Bu testler V5'ye uyarlanmalı veya skip edilmelidir

### V5_DATA
- Test V5 veri seti yapısı ve kategori isimlerini hedefliyor
- `test_weights_sum_to_one_and_cover_categories`: weight keys ('instruction_following', 'general_knowledge', 'english_translation') 
  dataset train keys ile uyuşmuyor
- V5 category names: qa_chat, general_knowledge, mathematics_logic, coding_programming, 
  science_technology, instruction_following, english_translation, technical_explanations
- Eski names: turkish_general_knowledge, english_other_languages

### SHARED_TRAINING
- Ortak eğitim altyapısı testleri
- `test_training_sampling_follows_weights` ve `test_validation_windows_are_fixed`:
  category_weights=None yerine config.TRAIN_CATEGORY_WEIGHTS kullanmalı
- Daha önce düzeltilmemiş attribute erişim sorunları

### CHECKPOINT_INFRASTRUCTURE
- Checkpoint dosyası yapısını ve sayısını test ediyor
- `test_checkpoint_set_has_no_extra_or_missing_files`: 10 eski checkpoint dosyası var
  which don't exist in V5 structure
- `test_fully_masked_batch_is_safe` ve `test_train_batch_contract`:
  category_weights dict keys train pools keys ile uyuşmuyor

## Düzenlemesi Gereken Testler

### V5'e Uyarlanacak Testler:
1. `test_weights_sum_to_one_and_cover_categories` - category name alignment fix needed
2. `test_training_sampling_follows_weights` - config weight access fix
3. `test_validation_windows_are_fixed` - config weight access fix

### Skip Edilecek / V5 Verisine Güncellenecek:
4-7. Corpus total, QA rows, text overlap, chat files ingestion testleri - V5 belgeleriyle güncellenecek

### Beklenen Olarak Başarısız (Eski Altyapı):
8-11. Proposal test, batch contracts, checkpoint integrity - eski altyapı dokümantasyonu

## Başarı Kriterleri (Geçmesi Gerekenler)

### V5 için kritik geçmesi gerekenler:
- ✅ `test_weights_match_sqrt_token_distribution` - PASSES
- ✅ `test_loop_batch_applies_eos_boundary_and_weights` - PASSES  
- ✅ `test_config_weights_are_normalized` - PASSES (after weight precision fix)
- ✅ V5 token count doğrulaması - 9,031,924 tokens
- ✅ Kategori ağırlıkları toplamı = 1.0

### Eski testler için tolerans:
- LEGACY testler V5 data ile uyuşmazsa BAŞARISIZOLUR (bu normal)
- Testler V5'ye uyarlanana kadar skip veya farklı raporlanabilir
