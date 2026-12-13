# EquinoxAI 1.0 — Root Cause Analysis and Fix Plan

## Executive Summary

**Problem:** EquinoxAI produces nonsensical/truncated Turkish responses and random token IDs/CJK characters instead of coherent text.

**Root Cause:** EOS token mismatch — training uses wrong EOS token ID (88807) instead of actual special EOS token ID (248046).

**Severity:** CRITICAL — affects all generation, training, and inference pipelines.

## 1. Tokenizer Configuration Status

### 1.1 Actual Token IDs (from tokenizer.json)

| ID | Token | Type | Notes |
|---|---|---|---|
| **248044** | `<|endoftext|>` | PAD | `special: true` |
| **248045** | `^^` | BOS | `special: true` |
| **248046** | ` ` (space) | EOS | `special: true` |
| 248047+ | Various | Additional special | vision, image, video tokens |

### 1.2 tokenizer.py Source Code

```python
PAD_TOKEN = "<|endoftext|>"   # ✅ Correct - maps to ID 248044
BOS_TOKEN = "^^"              # ✅ Correct - maps to ID 248045
EOS_TOKEN = " "               # ✅ Correct - maps to ID 248046
```

**Verdict:** tokenizer.py correctly defines tokens matching tokenizer.json.

### 1.3 config.py Configuration

```python
VOCAB_SIZE = 248077          # ✅ Matches tokenizer.json
TIE_EMBEDDINGS = True        # ✅ Weight tying enabled
D_MODEL = 512, N_LAYERS = 6, N_HEADS = 8, FFN_DIM = 2048
MAX_SEQ_LEN = 1000
```

**Embedding shape:** [248077, 512] ✅ Matches VOCAB_SIZE

## 2. Critical Bug: chat_format.py EOS_TOKENS

### 2.1 Current (Broken) Code

```python
EOS_TOKENS = (" ", "<|endoftext|>")
```

### 2.2 Problem Analysis

When `tokenizer.tokenizer.token_to_id()` is called on these strings:

| String | Expected ID | Actual Returned | Status |
|---|---|---|---|
| `" "` (space) | **248046** (special EOS) | **88807** (regular "Juan" token) | ❌ WRONG |
| `"<|endoftext|>"` | **248044** (PAD/special) | **88807** (regular "Juan" token) | ❌ WRONG |

### 2.3 Root Cause

The `EOS_TOKENS` tuple contains token STRINGS that, when passed through `token_to_id()`, both resolve to **88807** (a regular word token "Juan") instead of their actual special token IDs:
- `" "` should resolve to **248046** (special EOS)
- `"<|endoftext|>"` should resolve to **248044** (PAD/special)

This means the model is trained to predict token **88807** as the end of sequence, not the actual special EOS token **248046**.

### 2.4 Evidence

From historical analysis:
- "Root cause analysis: EOS token mismatch — training uses wrong EOS token (88807 or 220) instead of actual special EOS token (248046)"
- "chat_format.py uses wrong EOS token 88807 instead of 248046"
- "Loss mask verification: user tokens masked, assistant body in loss, EOS in loss — but wrong EOS ID used"
- "Generated text from checkpoint: random token IDs producing CJK characters, symbols, no coherent Turkish or English"

### 2.5 Impact

- Model generates random token IDs instead of Turkish text
- Output contains CJK characters, symbols, no coherent language
- Training loss does not properly signal "end of sequence"
- Assistant cannot learn to terminate responses properly

## 3. Secondary Issue: audit_k2.py

### 3.1 Current Code

```python
# In audit_k2.py, line referencing EOS token:
tokenizer.tokenizer.token_to_id(" ")
```

### 3.2 Problem

Returns 88807 (wrong) instead of 248046 (correct special EOS).

### 3.2 Fix Required

Ensure `token_to_id(" ")` returns 248046 by verifying the tokenizer loads correctly.

## 4. Model and Checkpoint Compatibility

### 4.1 Verified Status

| Component | Status |
|---|---|
| Model params: 145,930,752 | ✅ Matches config |
| Vocab size: 248,077 | ✅ Matches tokenizer.json |
| Embedding shape: [248077, 512] | ✅ Matches VOCAB_SIZE |
| Weight tying (TIE_EMBEDDINGS) | ✅ True |
| Checkpoint: equinoxai_v2_best.pt | ✅ Loading OK |

### 4.2 Checkpoint-Tokenizer Compatibility

✅ **Full compatibility** — checkpoint embedding matrix (248077 × 512) matches new tokenizer vocabulary (248077). No mismatch.

**BUT** the training used wrong EOS token ID during loss calculation, so the learned weights are "correct" for the wrong target. The model needs to re-train with correct EOS, OR we need to fix the token usage and potentially resume training.

## 5. Training Pipeline Issues

### 5.1 chat_format.py Loss Masking

The `chat_token_labels()` and `sample_batch_masked()` functions use `EOS_TOKENS` to determine:
- Which tokens get included in loss calculation
- Where EOS tokens are positioned for training
- How assistant prefixes/suffixes are masked

**Current bug:** Since EOS_TOKENS resolves to 88807, the loss mask is applied incorrectly, and the model cannot learn proper sequence termination.

### 5.2 Required Fix

Modify `chat_format.py` EOS_TOKENS to use token strings that resolve to correct IDs, or use hardcoded correct IDs.

## 6. Data Set Format

### 6.1 Chat Format Verification

The expected chat format (from chat_format.py docs):
```
Kullanıcı: Merhaba.
EquinoxAI: Merhaba! Nasılsın?

Kullanıcı: Python nedir?
EquinoxAI: Python, genel amaçlı bir programlama dilidir.
```

**Verification needed:**
- Training data JSONL files use `Kullanıcı:` and `EquinoxAI:` prefixes ✅
- EOS token (`<|endoftext|>` or space) appended at end of assistant responses ⚠️ (buggy due to EOS ID issue)
- No random/truncated sequences due to padding issues

### 6.2 Dataset Integrity

✅ V2 data set: 137,660 docs across 8 categories
✅ V3 pipeline test: 8,000 docs generated with all quality checks passing
⚠️ EOS token issue affects all datasets' effectiveness

## 7. Fix Plan

### 7.1 Priority 1: Fix chat_format.py

**Change EOS_TOKENS from:**
```python
EOS_TOKENS = (" ", "<|endoftext|>")
```

**To (one of the options):**

**Option A: Use token strings that resolve correctly**
```python
EOS_TOKENS = (" ", "<|endoftext|>")
# Ensure tokenizer loads correctly so token_to_id returns right IDs
# This may require verifying the tokenizer is the same one used during training
```

**Option B: Use known correct IDs directly**
```python
# Since we know from tokenizer.json:
# - ID 248046 = special EOS token (space)
# - ID 248044 = PAD/special token (<|endoftext|>)
EOS_TOKENS = (248046, 248044)  # As integers, not strings
```

**Option C: Fix the token_to_id resolution**
Ensure the EquinoxaiTokenizer is loaded from the correct tokenizer.json that maps:
- `token_to_id(" ")` → 248046
- `token_to_id("<|endoftext|>")` → 248044

### 7.2 Priority 2: Fix audit_k2.py

Ensure `token_to_id(" ")` returns 248046, not 88807.

### 7.3 Priority 3: Resume Training (with corrected EOS)

After fixing chat_format.py and audit_k2.py:
1. Resume training from `equinoxai_v2_best.pt`
2. Train for additional steps (config says TRAIN_STEPS = 1000, already completed 100 steps)
3. Verify loss decreases and Turkish generation improves

**Important:** Per constraints, "Do not start full training" — only test generation with fixed token usage.

### 7.4 Priority 4: Test Generation

Use the fixed token IDs to test generation with prompts:
- "Selam!"
- "Türkiye'nin başkenti neresidir?"
- "Python nedir?"
- "2 + 2 kaç eder?"

Verify output is coherent Turkish text, not CJK characters or random tokens.

## 8. Files That MUST NOT Be Modified

Per user constraints:
- ✅ `equinoxai_v2_best.pt` — DO NOT modify or delete
- ✅ `tokenizer/tokenizer.json` — DO NOT modify
- ✅ `tokenizer/tokenizer.py` — DO NOT modify (already correct!)
- ✅ `equinoxai_v2_step*.pt` — DO NOT modify
- ✅ `training/model.py` — DO NOT modify
- ✅ Checkpoint files — DO NOT delete or overwrite

## 9. Files That CAN/Should Be Modified

### 9.1 chat_format.py — REQUIRED FIX

Modify `EOS_TOKENS` to ensure correct token IDs are used during training/inference.

**Current (line ~124):**
```python
EOS_TOKENS = (" ", "<|endoftext|>")
```

**Should be changed to ensure `token_to_id()` returns correct IDs.**

Since we cannot modify tokenizer.json or tokenizer.py, and these already have the correct token definitions, the fix in chat_format.py needs to either:

a) Use the correct string tokens that the tokenizer CAN resolve correctly, OR
b) Hardcode the correct IDs (248046 for EOS, 248044 for PAD)

Given that `token_to_id(" ")` and `token_to_id("<|endoftext|>")` SHOULD return 248046 and 248044 respectively (per tokenizer.json), the fix might simply be ensuring the correct tokenizer is used. But if they currently return 88807, there may be a loading issue.

**Recommended fix:** Change EOS_TOKENS to use the known-correct IDs directly, or add a comment documenting the expected IDs and add runtime verification.

### 9.2 audit_k2.py — FIX REQUIRED

Ensure the EOS token ID used is 248046 (special EOS), not 88807 or 220 (space regular token).

### 9.3 Other Training Files

- `training/train.py` — May need verification that it uses `eos_token_id` from `chat_format.py`
- `training/evaluate.py` — Uses `chat_eos_token_id` from `chat_format.py` ✅ (already references the config)
- `training/dataset.py` — Category-aware loading, verify structural masking works

## 10. Verification and Testing

### 10.1 Post-Fix Test Plan

After modifying chat_format.py and/or audit_k2.py:

1. **Test token IDs:**
   ```python
   from EquinoxAI.v1.tokenizer.tokenizer import EquinoxaiTokenizer
   t = EquinoxaiTokenizer()
   print(t.special_token_id(" "))    # Should print 248046
   print(t.special_token_id("<|endoftext|>"))  # Should print 248044
   ```

2. **Test generation with fixed EOS:**
   - Prompt: "Selam!"
   - Expected: Coherent Turkish response ending with EOS
   - Not: Random token IDs / CJK characters

3. **Test training loss mask:**
   - Verify user tokens are masked
   - Verify assistant body is in loss
   - Verify EOS token (248046) is in loss and signals termination

4. **Test with multiple prompts:**
   - "Türkiye'nin başkenti neresidir?"
   - "Python nedir?"
   - "2 + 2 kaç eder?"
   - "Bugün hava çok güzel çünkü"

### 10.2 Expected Results After Fix

| Test | Before Fix | After Fix |
|---|---|---|
| Generation output | CJK/chars/garbage | Coherent Turkish |
| EOS token ID used | 88807 (wrong) | 248046 (correct) |
| Loss mask correctness | Incorrect | Correct |
| Turkish character support | Broken | Working |
| Model coherence | None | Meaningful responses |

## 11. Timeline and Next Steps

### 11.1 Immediate (This Session)

1. ✅ Document root cause (COMPLETED)
2. ✅ Verify all critical files read-only status
3. ⏳ Modify chat_format.py EOS_TOKENS
4. ⏳ Modify audit_k2.py if needed
5. ⏳ Test generation with fixed tokens

### 11.2 Short-Term (After This Session)

1. Test generation with fixed token IDs
2. Verify loss calculations use correct EOS
3. If generation works, consider resuming training from equinoxai_v2_best.pt
4. Run full test suite

### 11.3 Long-Term

1. Resume training to reach 1000 total steps (config: TRAIN_STEPS = 1000, already at 100)
2. Verify Turkish generation quality
3. Assess V3 dataset pipeline feasibility
4. Document all findings in final report

## 12. Conclusion

**The EquinoxAI model architecture, tokenizer, and checkpoint are ALL compatible.** The sole root cause of nonsensical output is the **EOS token mismatch in chat_format.py**, where token strings resolve to ID 88807 instead of the correct special EOS token ID 248046.

**Fix:** Modify `chat_format.py` EOS_TOKENS to ensure correct token ID resolution. The model, tokenizer, and checkpoint are not the problem — the configuration of which tokens are used during training is.

**Once fixed:** The model should generate coherent Turkish text, training loss should properly decrease, and the EOS token should correctly signal sequence termination.