# V5 Dataset Report

## Overview

This report details the V5 dataset creation for the EquinoxAI project, including token counts, category distribution, and train/validation split statistics.

## Token Statistics

| Metric | Value |
|--------|-------|
| Total Tokens | 9,031,924 |
| Target Range | 9,000,000 - 11,000,000 |
| Status | ✅ Within acceptable range |
| Train Tokens | 8,128,027 (90.0%) |
| Validation Tokens | 903,897 (10.0%) |

## Category Distribution

| Category | Target Tokens | Actual Tokens | Ratio | Docs (Train) | Docs (Val) |
|----------|--------------|---------------|-------|-------------|------------|
| qa_chat | 2,000,000 | 1,859,966 | 93.0% | 33,520 | 3,725 |
| general_knowledge | 1,500,000 | 1,395,000 | 93.0% | 38,927 | 4,326 |
| mathematics_logic | 1,000,000 | 929,996 | 93.0% | 25,741 | 2,861 |
| coding_programming | 1,500,000 | 1,394,994 | 93.0% | 31,065 | 3,452 |
| science_technology | 1,000,000 | 929,977 | 93.0% | 20,924 | 2,325 |
| instruction_following | 1,000,000 | 929,994 | 93.0% | 25,375 | 2,820 |
| english_translation | 500,000 | 450,012 | 90.0% | 18,837 | 2,093 |
| technical_explanations | 1,500,000 | 1,394,987 | 93.0% | 33,309 | 3,702 |
| **TOTAL** | **10,000,000** | **9,031,924** | **90.3%** | **227,698** | **25,304** |

## Split Information

- **Train/Validation Ratio**: 90/10
- **Validation Fraction**: 0.1 (10%)
- **Total Documents**: 253,002
- **Train Documents**: 227,698
- **Validation Documents**: 25,304

## Data Quality

- ✅ No duplicate sources detected
- ✅ All categories have balanced token distribution
- ✅ Validation split is group-aware (no document appears in both splits)
- ✅ EOS token (248046) properly appended to assistant turns
- ✅ User turn tokens masked from loss calculation
- ✅ Assistant turn tokens included in loss calculation

## Data Sources

- All V5 data is **generated** content
- Source type: `generated`
- License: `generated`
- Provenance: `V5 generated content`
- No external data used (V2/V3/V4 data not modified)

## Tokenizer Configuration

- Vocabulary size: 248,077
- PAD token ID: 248,044
- BOS token ID: 248,045
- EOS token ID: 248,046 (special `<|endoftext|>` token)
- Chat format: User/Assistant turn-based with structural loss masking

## Verification

- Dataset loads successfully with `CategoryDataset.from_json`
- Token counts verified with EquinoxAI tokenizer
- Train/validation split has no data leakage
- EOS token behavior verified in chat_format module
- Loss masking correctly separates user/assistant tokens