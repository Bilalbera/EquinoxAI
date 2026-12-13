# EquinoxAI V5 Balanced — Denetim Raporu

Toplam belge: **9027**

| Kategori | Belge | Train | Val | Token | Val % | Tam tekrar | Normalize tekrar | Yakın tekrar (örneklem) | Maskeli şablon sızıntısı | Grup sızıntısı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| turkish_language | 118 | 101 | 17 | 7370 | 10.1 | 0 | 0 | 0 | 0 | 0 |
| general_knowledge | 247 | 225 | 22 | 9773 | 9.3 | 0 | 0 | 0 | 0 | 0 |
| mathematics_logic | 6324 | 5678 | 646 | 539177 | 10.5 | 0 | 0 | 0 | 0 | 0 |
| coding_programming | 73 | 66 | 7 | 8547 | 10.2 | 0 | 0 | 0 | 0 | 0 |
| science_technology | 119 | 107 | 12 | 5030 | 10.1 | 0 | 0 | 0 | 0 | 0 |
| instruction_following | 1804 | 1591 | 213 | 92610 | 10.5 | 0 | 0 | 0 | 0 | 0 |
| technical_explanations | 105 | 95 | 10 | 4990 | 10.2 | 0 | 0 | 0 | 0 | 0 |
| english_translation | 237 | 211 | 26 | 7661 | 10.4 | 0 | 0 | 0 | 0 | 0 |

## Kontroller

- `total_documents`: **9027**
- `all_token_fields_match_tokenizer`: **True**
- `total_exact_duplicates`: **0**
- `total_normalized_duplicates`: **0**
- `train_val_id_overlap`: **0**
- `train_val_text_overlap`: **0**
- `train_val_masked_template_overlap`: **0**
- `train_val_split_group_leak`: **0**
- `all_pass`: **True**

Maskeli şablon sızıntısı (rakamlar `#` yapıldıktan sonra ortak metin) bilgi amaçlı ölçülür. Aile bazlı bölme nedeniyle tam metin, soru, cevap ve grup sızıntısı hedefi sıfırdır.
