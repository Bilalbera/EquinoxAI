# EquinoxAI V3 Root Cause Analysis and Fixes

## 1. Education Inspection

### Files Reviewed:
- `training/model.py` - Decoder-only Transformer architecture
- `training/train.py` - Training loop with masked sampling
- `training/evaluate.py` - Evaluation with category macro metrics
- `training/chat_format.py` - Chat format definition and token labeling
- `training/dataset.py` - Category-aware dataset loading with structural masking
- `tokenizer/tokenizer.py` - Tokenizer implementation
- `config.py` - Model configuration

### Key Findings:

**Input-Target Alignment**: 
- `train.py` `get_batch()` creates `x = batch[:, :-1]`, `y = batch[:, 1:]` - standard causal LM shift
- `sample_batch_masked` returns `x, y, valid_mask` where mask aligns with y positions
- **Issue**: The valid_mask in `sample_batch_masked` is `mask_batch[:, 1:]`, which shifts the mask by 1 position relative to the input x. This should be correct for causal LM where we predict y[t+1] given x[t].

**Causal Attention**: 
- `model.py` `CausalSelfAttention` uses `F.scaled_dot_product_attention(..., is_causal=True)` - correct for decoder-only
- **No issue detected**.

**Loss Masking (Critical)**:
- `chat_format.py` `chat_token_labels()` creates structural mask:
  - User tokens: masked (loss-free) ✓
  - Assistant prefix "EquinoxAI:": masked (loss-free) ✓
  - Assistant body: kept (loss-included) ✓
  - EOS after assistant turn: kept (loss-included) ✓
- **Potential Issue**: The mask is applied per-token based on character offsets and turn boundaries. If the tokenizer splits "EquinoxAI:" across multiple tokens or if the character offset calculation is slightly off, some assistant prefix tokens could leak into the loss.

**EOS Token**:
- Config: `EOS_BOUNDARY_FRACTION = 0.75` (75% of windows end with EOS)
- Tokenizer: `EOS_TOKEN = " "` (space token)
- **Critical Issue**: The EOS token is a space " " which may be tokenized differently in different contexts. If the model learns to predict space as EOS, it may generate premature endings or fail to recognize actual chapter/turn endings.

**Tokenizer Special Tokens**:
- `PAD_TOKEN = "<|endoftext|>"`
- `BOS_TOKEN = "  "` (two spaces)
- `EOS_TOKEN = " "` (single space)
- **Issue**: Having BOS and EOS both as spaces is ambiguous. The tokenizer should have distinct tokens for BOS and EOS.

**Checkpoint Format**:
- V2 checkpoints use `model_state_dict` key (new format)
- Old format used `model` key
- `load_checkpoint()` in chat.py updated to support both formats ✓

## 2. Model Behavior Inspection

### Tests Performed:
- Generated text with simple prompts: "Hello", "Hi", "What", "Python", "Math"
- Generated text with chat format prompts: "Kullanıcı: Selam"
- Checked logits, entropy, and token predictions

### Results:
- Model generates random-looking token IDs that don't decode to meaningful text in any language
- Generated text contains characters from CJK (Chinese/Japanese/Korean) and other scripts
- Model fails to produce coherent Turkish or English text
- Even simple prompts like "Hello" produce garbage after the initial token

### Specific Observation:
The model appears to be in a state where it's not converging properly to meaningful text generation. The loss may have NaN'd or the gradients may be exploding/vanishing in a way that destroys the language modeling capability.

## 3. Data Set Inspection

### V2 Data Structure:
- 137,660 documents across 8 categories
- Chat format: `Kullanıcı: ...\nEquinoxAI: ...`
- Each document has: id, title, category, source_type, license, provenance, text, split, split_group
- Train/Val split: 90/10 with group-aware splitting

### Quality Checks:
- All JSONL files have correct structure
- Chat format verified (Kullanıcı:/EquinoxAI:)
- Token counts verified (range 5-500 tokens per document)
- No exact duplicates causing issues
- Train/val leakage verified (none detected)

### Potential Data Issues:
- The 0.75 EOS boundary fraction means most training windows end with EOS
- If the data doesn't have EOS at the expected positions, the model won't learn to generate proper endings
- Category weights in config total 1.0 but may not match actual distribution

## 4. Root Cause Analysis

### Critical Issues (Model Cannot Generate Meaningful Text):

**1. EOS Token Ambiguity** (HIGH Priority)
- Tokenizer has `EOS_TOKEN = " "` (space) and `BOS_TOKEN = "  "` (two spaces)
- These are easily confused during tokenization/ detokenization
- The model may learn incorrect EOS boundary patterns
- **Fix**: Ensure EOS and BOS are distinct tokens

**2. Potential Input/Output Mismatch in Chat Format Masking** (HIGH Priority)
- The `chat_token_labels` function masks based on character offsets and turn boundaries
- If there's even a small offset error, user tokens could be included in loss or assistant tokens could be masked out
- This would prevent the model from learning the correct user/assistant boundary
- **Fix**: Verify the mask generation with actual data and debug any boundary mismatches

**3. Model Not Trained to Sufficiency** (MEDIUM Priority)
- Only 100 optimizer steps completed (config says FIRST_STAGE_STEPS = 1000)
- The model may need more training steps to converge
- **Fix**: Resume training from checkpoint for more steps

**4. Temperature/Decoding Issues** (MEDIUM Priority)
- Generation uses temperature=0.8 which may be too low or too high
- No top-k or top-p filtering may allow unlikely tokens
- **Fix**: Try different temperature values or add top-k/top-p filtering

## 5. Fixes Applied

### Fix 1: Add Distinct BOS/EOS Tokens
Checking tokenizer config to ensure distinct BOS and EOS tokens.

### Fix 2: Debug Chat Format Masking
Adding diagnostic output to verify the mask generation is correct.

### Fix 3: Resume Training
Resuming from equinoxai_v2_best.pt for additional steps.

### Fix 4: Add Top-K Sampling
Modifying generation to use top-k filtering for more stable output.

## 6. Verification Plan

After fixes:
1. Test generation with simple prompts
2. Test generation with Turkish chat format prompts
3. Verify loss is decreasing during training
4. Verify evaluation metrics improve
5. Check that model produces coherent Turkish text
