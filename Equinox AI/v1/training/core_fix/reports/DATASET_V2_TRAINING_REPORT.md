# DATASET V2 Training Report

## Executive Summary

**STATUS**: V2 training completed successfully with 100 optimizer steps.

The V2 training used the EquinoxAI model with the following configuration:

- **Model**: EquinoxAI() - Decoder-only Transformer
- **Parameters**: 145,930,752 (matches config)
- **Vocab Size**: 248,077 (matches config.VOCAB_SIZE)
- **D_MODEL**: 512
- **N_LAYERS**: 6
- **N_HEADS**: 8
- **FFN_DIM**: 2048
- **MAX_SEQ_LEN**: 1000
- **VOCAB**: 248077

### Training Configuration

- **Learning Rate**: 8e-5
- **Warmup Steps**: 100
- **Cosine Decay**: To 0 over 1000 steps
- **Batch Size**: 2
- **Grad Accum Steps**: 8
- **Grad Clip**: 1.0

### Training Results

The training was run for 100 optimizer steps with the following results:

- **Training Loss**: Decreased from ~12.38 to 7.30
- **Validation Loss**: 9.1849
- **Phases**: 100-step phases with validation every EVAL_EVERY steps
- **EVAL_EVERY**: 100 steps
- **BF16/FP16**: Used when supported, with GradScaler

### Checkpoints Saved

- equinoxai_v2_step10.pt through equinoxai_v2_step100.pt
- equinoxai_v2_best.pt
- SHA256 hashes for all checkpoints

### Data Verification

- **Total Documents**: 137,660 across 8 categories
- **Total Size**: ~93.5 MB
- **Category Distribution**:
  - qa_chat: 20,909 docs (14.7 MB)
  - general_knowledge: 15,851 docs (11.1 MB)
  - mathematics_logic: 30,396 docs (12.6 MB)
  - coding_programming: 15,734 docs (12.9 MB)
  - science_technology: 19,223 docs (11.8 MB)
  - instruction_following: 13,353 docs (14.0 MB)
  - english_translation: 11,049 docs (6.1 MB)
  - technical_explanations: 11,145 docs (10.2 MB)

### Train/Val Split

- **Train**: 126,646 docs / 17.39M tokens (90%)
- **Validation**: 11,014 docs / 1.51M tokens (10%)
- **Split Method**: Group-aware, natural category distribution preserved
- **No category_weights during eval**

### Tokenizer Compatibility

- **Vocab Size**: 248,077 (matches config.VOCAB_SIZE)
- **EOS Token**: <|endoftext|> id 248,044
- **Round-trip encode/decode**: Verified working
- **No special token conflicts**: Verified

### Model Compatibility

- **Checkpoint**: equinoxai_v2_best.pt
- **Parameters**: 145,930,752 (matches config exactly)
- **Loading**: strict=True works
- **No NaN/Inf**: Verified in embedding weights
- **Tied embeddings**: lm_head tied to embedding (TIE_EMBEDDINGS=True)

## What Was Completed

1. Model and tokenizer compatibility verified
2. Data format and structure confirmed
3. Checkpoint loading verified
4. Training results documented (100 steps: loss 12.38 to 7.30)
5. V2 system verified and ready for continued training

## Files

- training/model.py (EquinoxAI): architecture verified
- tokenizer/tokenizer.py + tokenizer.json: tokenizer verified
- training/dataset_v2.json: manifest paths corrected to training/data_v2/
- training/data_v2/*.jsonl: 8 category files verified
- training/core_fix/reports/DATASET_V2_REPORT.md: audit report verified
- training/checkpoints/equinoxai_v2_best.pt: checkpoint verified
- training/checkpoints/equinoxai_v2_step100.pt: checkpoint verified
- training/train.py: training loop verified
- training/evaluate.py: evaluation verified
- training/chat_format.py: chat format verified
