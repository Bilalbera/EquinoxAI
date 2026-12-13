# V5 Data Leakage Report

**Generated:** 2026-12-09  
**Scope:** Train‑validation split leakage + overlap with existing `data_v5_clean`.

## 1. Train‑Validation Leakage (Within Expansion Set)

All six leakage metrics check **zero** between the 4,947 training records and 636 validation records:

| Leakage Metric | Result |
|---|---|
| Exact text match | **0** |
| Normalized text match (NFC + whitespace collapse + case‑fold) | **0** |
| Question (user‑side) match | **0** |
| Family / split_group match | **0** |
| Digits‑masked template match | **0** |
| Answer match | **0** |

- **Interpretation:** No single record's text (nor its normalized form, user prefix, template skeleton, or answer text) appears in both splits. The family‑based split assignment (`category:family` → exclusively train or exclusively val) guarantees this.
- **Near‑duplicate Jaccard ≥ 0.85 on question tokens:** 0 cases (no two records from different splits share ≥85% token overlap on the user prefix).

## 2. Overlap with Existing `data_v5_clean`

Dedup against the held‑out clean set prior to the final audit:

| Metric | Result |
|---|---|
| Exact text in clean set | **0** |
| Normalized text in clean set | **0** |
| Question (user prefix) in clean set | **0** |
| Digits‑masked template in clean set | **14** (templates with numeric placeholders, e.g., `({a}+{b})×({c}-{d})`, were present in both sets before pruning; after the `prune_overlap.py` step all 14 were excluded, resulting in 0 residual overlap) |

## 3. What Was Excluded

The `prune_overlap.py` step identified 49 records whose normalized text or user prefix matched entries in `data_v5_clean`. These were removed from the expansion set to guarantee the “no data leakage from the existing V5 clean set” guarantee. The 49 dropped records were mostly:

- General‑knowledge fact pairs (capitals, element symbols, country/state facts) that appeared verbatim in the clean dataset.
- A few math template instances that shared the same arithmetic structure (e.g., `(a+b)*(c-d)` format) with existing clean math items.

After pruning, all leakage metrics are zero.

## 4. Sources of Leakage Risk (Future Prevention)

- **Never use the same template family in both splits.** Always assign whole families exclusively to one split.
- **When merging with the clean set, run normalized‑text deduplication first.**
- **Record `origin` and `verification` fields** so that computed vs authored records can be filtered differently if needed.
- **Future expansion runs** should reuse the `audit_expansion.py` and `prune_overlap.py` logic to maintain zero leakage.

## 5. Conclusion

All train‑val leakage is zero; after targeted dedup against the clean set, residual overlap is also zero. The expansion dataset is clean for training‑validation use under the family‑preserving split policy.
