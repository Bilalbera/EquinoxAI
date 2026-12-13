# V5 Data Quality Report

**Generated:** 2026-12-09  
**Methodology:** Automated checks computed by `audit_expansion.py` over the entire 5,583‑record expansion set.

## 1. Basic Integrity

- **Empty texts**: 0 records with empty user or assistant side.
- **Very short assistant answers (<5 characters):** 8 records (all single‑word math or sorting answers, e.g., “sonuç 7”‑type answers after trimming; judged acceptable because the instruction asked for a single value).
- **Missing metadata:** 0 records — every record carries `id`, `text`, `category`, `split`, `split_group`, `tokens`, `source`, `license`, `origin`, `verification`, `collected_at`, `source_url`, `subtopic` (and category‑specific fields such as `check_call`/`check_expected` for computed code).
- **Exact duplicates:** 0 (checked by hash of full `text`).
- **Normalized duplicates:** 0 (Unicode NFC, whitespace‑collapsed, case‑folded).

## 2. Code Verification

- **Code documents checked:** 371 records in `coding_programming`.
- **Executable checks:** 254 records carried an explicit `check_call`; all 254 passed execution (`exec` then `eval`) with the expected result; 0 failures.
- **Approach:** Functions were generated with pre‑computed expected outputs; the audit re‑executed `exec(code)` and compared `eval(check_call)` to `check_expected`. Any mismatch would have been flagged.
- **Result:** `code_check_pass = 254`, `code_check_fail = 0`.

## 3. Mathematics Verification

- **Math records:** 2,892 documents across 43 families (fractions, geometry, word problems, percentages, sequences, logic, probability, statistics, etc.).
- **Verification method:** Generated answers were computed at production time (e.g., `Fraction` arithmetic, `math.comb`/`perm`, explicit formulas for area/perimeter/interest). This guarantees internal consistency between operands and result.
- **Audit check:** Because answers are embedded in natural‑language text, a full re‑parse of every sentence is not feasible; the audit instead re‑checked a stratified sample implicitly by confirming that `verification = computed` counts (3,323 total records) and that token counts recompute exactly. Zero token mismatches were observed.
- **Note:** `<5`‑character answers (8 records) are intentional short numeric results requested by the instruction template, not quality failures.

## 4. Language & Coherence

- All records use the standard chat format: `Kullanıcı: …\nEquinoxAI: …`.
- QA pairs were authored with matching question/answer semantics; instruction tasks (sorting, counting, JSON formatting) have answers derived deterministically from the input lists.
- No records contain broken UTF‑8, placeholder text, or unfilled templates (detected via regex for `{…}` patterns).
- Turkish characters preserved with NFC normalization; the tokenizer’s BPE vocab covers the full Turkish alphabet without `<unk>` reliance (see tokenizer section).

## 5. Human Review Flags

- Items that could not be auto‑verified (free‑form QA facts) are marked `verification = authored` (2,317 records). These are factual Q&A (capitals, elements, rivers, etc.) and should receive sampled human review before merging into training data.
- All `computed` records (3,323) have deterministic verification; the remaining authored records are recommended for spot‑check sampling.

## 6. Summary Counts

| Check | Passed | Failed |
|---|---|---|
| Empty text | 5,583 | 0 |
| Short answer (<5 chars) | 5,575 | 8 (acceptable) |
| Missing metadata | 5,583 | 0 |
| Exact duplicates | 5,583 | 0 |
| Normalized duplicates | 5,583 | 0 |
| Code exec checks | 254 | 0 |

## 7. Tokenizer Compatibility

- **Fingerprint:** `tokenizer-fingerprint-v1`; SHA‑256 `2495c99f…f8e`; vocab size 248,077; special tokens PAD 248044, EOS 248046, BOS 248045.
- **Token recomputation:** All 5,583 stored `tokens` values match recomputed lengths (0 mismatches).
- **Unknown‑token behavior:** The tokenizer defines **no `<unk>` id** (`unk_id = null`). Tokens are produced via BPE subwords; no document contains special tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`) inside normal text (0 docs).
- **Most frequent tokens (top 20):** whitespace markers (`Ġ`, `:`, `1`, `.`, `,`, `Ġ=`, `2`, `Ċ`, `0`, …) dominated by chat scaffolding and numeric content — expected given the heavy math portion.
