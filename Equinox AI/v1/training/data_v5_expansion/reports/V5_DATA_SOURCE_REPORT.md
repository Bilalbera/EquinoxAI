# V5 Data Source Report

**Generated:** 2026-12-09  
**Repository:** `EquinoxAI V5 expansion` (project‑authored candidate dataset, separate from `data_v5_clean`).

## 1. Source Summary

| Source | Records |
|---|---|
| `EquinoxAI V5 expansion (proje içi özgün içerik)` | 5,583 |

**License:** `project-authored` for all 5,583 records.  
No external websites, books, or datasets were copied verbatim; every record was either:

- Authored manually within this task (`origin = authored_expansion`, 2,317 records), or
- Programmatically generated with computed answers (`origin = generated_expansion`, 3,323 records).

## 2. Origin Breakdown

| Origin | Count | Description |
|---|---|---|
| `authored_expansion` | 2,317 | Hand‑written Q&A pairs, technical explanations, and concept descriptions. |
| `generated_expansion` | 3,323 | Deterministically computed math problems (fractions, geometry, percentages, sequences, word problems, logic), instruction tasks (sorting, counting, JSON formatting), and verifiable code examples. |

## 3. Verification Breakdown

| Verification | Count |
|---|---|
| `authored` | 2,317 |
| `computed` | 3,323 |

All computed records were checked by execution or by construction; authored records are recommended for sampled human review before training.

## 4. URL Access

`source_url` is empty for all records because no external URL was used. **No web access was performed** during this run; no attempt was made to retrieve external texts.

## 5. Copyright & Licensing Notes

- All content is original to this project’s authors.
- No third‑party copyrighted text was incorporated.
- In compliance with the task requirement, any data of unclear license status was **not** used; no external dataset was bulk‑copied.

## 6. Collected At

- **Date:** 2026‑12‑09 (recorded in the `collected_at` field of every record).

## 7. Files Covered

This source breakdown applies to every record in:

- `training/data_v5_expansion/train.jsonl` (4,947 records)
- `training/data_v5_expansion/val.jsonl` (636 records)
- Per‑category JSONL files: `qa_chat.jsonl`, `general_knowledge.jsonl`, `mathematics_logic.jsonl`, `coding_programming.jsonl`, `science_technology.jsonl`, `instruction_following.jsonl`, `technical_explanations.jsonl` (and `english_translation.jsonl`, intentionally empty — no English data added).

## 8. Conclusion

The expansion set is fully traceable to a single project‑internal source (`EquinoxAI V5 expansion`), uniformly licensed as `project-authored`, with metadata fields `source`, `license`, `origin`, `verification`, and `collected_at` populated on every record.
