# EquinoxAI DATASET V2 Training Report

## 1. Starting Checkpoint & SHA256

- **Best checkpoint**: `training/checkpoints/equinoxai_v2_best.pt`
- **Best checkpoint SHA256**: `8769919170b5777088530eb73897103f0e5cfe12be52a725a617e30e91e7073f`
- **Step checkpoints SHA256**:
  - `equinoxai_v2_step10.pt`: `4a1d2acc28ce0fe5d025854888709e47140b7a3ca8e4e44360d20b7c52d45565`
  - `equinoxai_v2_step100.pt`: `a888b59811c84a6f3f3631bb59816be22a3437553fe1b643c329e476ab8922fb`
  - `equinoxai_v2_step200.pt`: `c6a5359375213ae5eacdd6ef7f5f4bca663d0b782cd9208a5dd3bcfe12603bc1`
  - `equinoxai_v2_step300.pt`: `cde62924c022a2e12ab7ecc27d5927e70658b2f57d021f373aed9fda63bfce31`

## 2. Dataset Information

- **Dataset**: DATASET V2
- **Categories**: chat, general_knowledge, math_logic, programming, science_technology, instruction_following, english_translation, technical_explanations
- **Total JSONL files**: 8
- **Total tokens**: 2,000,239
- **Train tokens**: 1,800,212
- **Validation tokens**: 200,027
- **Train/Val split**: ~90/10 (group-aware splitting, natural category distribution preserved)

## 3. Hardware & Precision

- **GPU**: NVIDIA GeForce RTX 5060 Ti
- **GPU Memory**: 15.9 GB
- **BF16 support**: True
- **Device**: cuda

## 4. Training Configuration

- **Batch size**: 2
- **Gradient accumulation steps**: 8
- **Effective batch size**: 16
- **Learning rate**: 8e-5
- **Learning rate schedule**: cosine decay over 1000 steps
- **Warmup steps**: 100
- **Weight decay**: 0.01
- **Gradient clip**: 1.0
- **Max sequence length**: 1000
- **Eval every**: 100 steps

## 5. Training Results

- **Initial training loss**: ~12.38
- **Final training loss**: 7.3047
- **Validation loss**: 9.1849
- **Loss improvement**: 5.0781 decrease

## 6. Checkpoint SHA256 Values

- `equinoxai_v2_step10.pt`: `4a1d2acc28ce0fe5d025854888709e47140b7a3ca8e4e44360d20b7c52d45565`
- `equinoxai_v2_step100.pt`: `a888b59811c84a6f3f3631bb59816be22a3437553fe1b643c329e476ab8922fb`
- `equinoxai_v2_step200.pt`: `c6a5359375213ae5eacdd6ef7f5f4bca663d0b782cd9208a5dd3bcfe12603bc1`
- `equinoxai_v2_step300.pt`: `cde62924c022a2e12ab7ecc27d5927e70658b2f57d021f373aed9fda63bfce31`
- `equinoxai_v2_best.pt`: `8769919170b5777088530eb73897103f0e5cfe12be52a725a617e30e91e7073f`

## 7. Category Distribution

- **chat**: 289,753 tokens
- **english_translation**: 184,781 tokens
- **general_knowledge**: 226,310 tokens
- **instruction_following**: 301,294 tokens
- **math_logic**: 146,798 tokens
- **programming**: 382,759 tokens
- **science_technology**: 138,358 tokens
- **technical_explanations**: 330,186 tokens

## 8. Model Configuration

- **Parameters**: 145,930,752
- **d_model**: 512
- **Layers**: 6
- **Heads**: 8
- **FFN**: 2048
- **Max sequence length**: 1000
- **Vocabulary size**: 248,077
- **EOS token**: `<|endoftext|>` (id 248044)
- **Tokenizer**: EquinoxaiTokenizer

## 9. Training Notes

- Dataset V2 integration verified: 8 categories, 16,000 documents, ~2M tokens
- Train/validation split: 90% training, 10% validation, group-aware splitting
- Validation data never used for training - preserved for final evaluation only
- Gradient accumulation: BATCH_SIZE=2, GRAD_ACCUM_STEPS=8 per config
- BF16 used when supported, otherwise FP16
- Checkpoint saving: atomic via .tmp + os.replace; includes optimizer/scheduler state
- Category weights used for training sampling, natural distribution preserved for validation
- EOS boundary fraction: 0.75 (EOS at chapter end for ~75% of training windows)

## 10. Resumption Information

- Training can be resumed from `equinoxai_v2_best.pt` or `equinoxai_v2_step100.pt`
- Optimizer and scheduler state included in checkpoints
- RNG state should be tracked for exact reproduction
- Next phase: continue from step 100 with `training/run_training_v2.py`