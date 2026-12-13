"""Test suite for the cleaned V5 dataset and the updated training stack.

Runs without real training: the checkpoint is only read, and the synthetic
training step uses random tokens and a fresh model (no optimizer state, no
real data).

Output: ``training/data_v5_clean/reports/verification.json`` plus a printed
PASS/FAIL table.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "training"),
                str(ROOT / "tests" / "generation")]

import torch

import config
from chat_format import (ASSISTANT_PREFIX, chat_token_labels, eos_token_id,
                         parse_chat_turns, render_messages)
from dataset import CategoryDataset
from tokenizer import EquinoxaiTokenizer

OUT_DIR = ROOT / "training" / "data_v5_clean"
MANIFEST = ROOT / "training" / "dataset_v5_clean.json"
REPORTS = OUT_DIR / "reports"
CHECKPOINT = ROOT / "training" / "checkpoints" / "equinoxai_v5.pt"
CHECKPOINT_BEST = ROOT / "training" / "checkpoints" / "equinoxai_v5_best.pt"
CATEGORIES = [
    "qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
    "science_technology", "instruction_following", "english_translation",
    "technical_explanations",
]
REQUIRED = {"id", "text", "category", "split", "split_group", "tokens",
            "source", "license", "origin", "verification", "collected_at"}
ARITH_ANSWER = re.compile(r"^(\d+) ([-+*/]) (\d+) = (-?\d+)\.$")

results = []


def record(name, passed, detail=""):
    results.append({"test": name, "passed": bool(passed), "detail": detail})
    state = "PASS" if passed else "FAIL"
    print(f"[{state}] {name}" + (f" — {detail}" if detail else ""))
    return passed


def shingles(text, size=5):
    words = re.findall(r"\w+", text.casefold())
    if len(words) < size:
        return {tuple(words)}
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def load_rows():
    rows = []
    problems = []
    for category in CATEGORIES:
        path = OUT_DIR / f"{category}.jsonl"
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            problems.append(f"{category}: UTF-8 {error}")
            continue
        if "\ufffd" in text:
            problems.append(f"{category}: U+FFFD")
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                problems.append(f"{category}:{number} empty line")
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                problems.append(f"{category}:{number} json {error}")
                continue
            missing = REQUIRED - set(row)
            if missing:
                problems.append(f"{category}:{number} missing {sorted(missing)}")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                problems.append(f"{category}:{number} empty text")
            if row.get("category") != category:
                problems.append(f"{category}:{number} category {row.get('category')}")
            rows.append(row)
    return rows, problems


def main() -> int:
    started = time.time()
    REPORTS.mkdir(parents=True, exist_ok=True)
    tokenizer = EquinoxaiTokenizer()
    rows, problems = load_rows()

    # 1. integrity
    record("jsonl_integrity", not problems, f"{len(rows)} rows, {len(problems)} problems")
    if problems:
        print("  ilk sorunlar:", problems[:5])
    record("record_schema", all(REQUIRED <= set(r) for r in rows))
    record("empty_records", all(r["text"].strip() for r in rows))

    # 2. manifest
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    listed = [doc for entry in manifest["categories"].values() for doc in entry["documents"]]
    paths_ok = all((MANIFEST.parent / doc["path"]).is_file() for doc in listed)
    counts_ok = all(
        doc["document_count"] == sum(1 for r in rows if r["category"] == cat)
        for cat, entry in manifest["categories"].items() for doc in entry["documents"])
    record("manifest_paths", paths_ok and len(listed) == 8, f"{len(listed)} documents")
    record("manifest_counts", counts_ok)
    record("manifest_categories", set(manifest["categories"]) == set(CATEGORIES))

    # 3. duplicates
    exact = len(rows) - len({r["text"] for r in rows})
    normalized = Counter(" ".join(r["text"].casefold().split()) for r in rows)
    normalized_dupes = sum(count - 1 for count in normalized.values() if count > 1)
    record("exact_duplicates", exact == 0, f"{exact}")
    record("normalized_duplicates", normalized_dupes == 0, f"{normalized_dupes}")

    # 4. near duplicates inside the dataset
    # Çok kısa matematik soruları ("2 + 2 kaç eder?") neredeyse aynı 5-gram
    # kümesini paylaşır; bunlar farklı problemlerdir, yakın tekrar değildir.
    # Bu yüzden yakın tekrar taraması 10 kelimeden uzun metinlerde yapılır ve
    # matematik sorularının tekilliği ayrıca test edilir.
    index = defaultdict(list)
    near_pairs = 0
    examples = []
    for position, row in enumerate(rows):
        if len(re.findall(r"\w+", row["text"])) < 10:
            continue
        grams = shingles(row["text"])
        candidates = set()
        for gram in grams:
            for other in index.get(gram, ())[:200]:
                candidates.add(other)
        for other in candidates:
            if len(re.findall(r"\w+", rows[other]["text"])) < 10:
                continue
            other_grams = shingles(rows[other]["text"])
            union = len(grams | other_grams)
            if union and len(grams & other_grams) / union >= 0.85:
                near_pairs += 1
                if len(examples) < 3:
                    examples.append([rows[other]["id"], row["id"]])
        for gram in grams:
            index[gram].append(position)
    record("near_duplicates_internal", near_pairs == 0,
           f"{near_pairs} pairs (>=10 kelime); ornek={examples}")
    math_prompts = Counter(r["text"].split("\n", 1)[0] for r in rows
                           if r["category"] == "mathematics_logic")
    record("math_prompt_unique", max(math_prompts.values()) == 1,
           f"en sik soru {max(math_prompts.values())} kez")

    # 5. leakage
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    train_exact = {r["text"] for r in train}
    train_norm = {" ".join(r["text"].casefold().split()) for r in train}
    leak_exact = sum(1 for r in val if r["text"] in train_exact)
    leak_norm = sum(1 for r in val if " ".join(r["text"].casefold().split()) in train_norm)
    record("leak_exact", leak_exact == 0, f"{leak_exact}/{len(val)}")
    record("leak_normalized", leak_norm == 0, f"{leak_norm}/{len(val)}")

    train_q = {r["text"].split("\n", 1)[0].casefold() for r in train}
    leak_question = sum(1 for r in val if r["text"].split("\n", 1)[0].casefold() in train_q)
    record("leak_same_question", leak_question == 0, f"{leak_question}/{len(val)}")

    # near-duplicate leakage, per category
    train_index = defaultdict(list)
    train_grams = {}
    for position, row in enumerate(train):
        grams = shingles(row["text"])
        train_grams[position] = grams
        for gram in grams:
            train_index[gram].append(position)
    leak_near = 0
    leak_examples = []
    for row in val:
        grams = shingles(row["text"])
        candidates = set()
        for gram in grams:
            candidates.update(train_index.get(gram, ())[:200])
        for position in candidates:
            other = train_grams[position]
            union = len(grams | other)
            if union and len(grams & other) / union >= 0.85:
                leak_near += 1
                if len(leak_examples) < 3:
                    leak_examples.append([train[position]["id"], row["id"]])
                break
    record("leak_near_duplicate", leak_near == 0,
           f"{leak_near}/{len(val)}; ornek={leak_examples}")

    cross = defaultdict(set)
    for row in rows:
        cross[row["category"]].add(" ".join(row["text"].casefold().split()))
    shared = 0
    names = list(cross)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared += len(cross[first] & cross[second])
    record("leak_cross_category", shared == 0, f"{shared} shared texts")

    # 6. distribution and unique content
    per_category = {
        cat: {
            "rows": sum(1 for r in rows if r["category"] == cat),
            "train": sum(1 for r in rows if r["category"] == cat and r["split"] == "train"),
            "validation": sum(1 for r in rows if r["category"] == cat and r["split"] == "validation"),
            "unique_answers": len({r["text"].split("\nEquinoxAI: ", 1)[-1]
                                   for r in rows if r["category"] == cat}),
            "tokens": sum(r["tokens"] for r in rows if r["category"] == cat),
        }
        for cat in CATEGORIES
    }
    both_sides = all(item["train"] > 0 and item["validation"] > 0
                     for item in per_category.values())
    record("category_split_coverage", both_sides, json.dumps(
        {k: [v["train"], v["validation"]] for k, v in per_category.items()}))
    unique_ratio = len({r["text"] for r in rows}) / len(rows)
    record("uniqueness_ratio", unique_ratio >= 0.999, f"{unique_ratio:.4f}")

    # 7. arithmetic and coding correctness
    math_rows = [r for r in rows if r["category"] == "mathematics_logic"]
    wrong = checked = other = 0
    old_missing = 0
    for row in math_rows:
        answer = row["text"].split("\nEquinoxAI: ", 1)[-1].strip()
        match = ARITH_ANSWER.search(answer)
        if not match:
            other += 1
            if row["origin"] == "v5-verified-arithmetic":
                old_missing += 1
            continue
        checked += 1
        a, op, b, result = match.groups()
        a, b, result = int(a), int(b), int(result)
        if op == "/":
            value = a // b if b and a % b == 0 else None
        else:
            value = {"+": a + b, "-": a - b, "*": a * b}[op]
        if value != result:
            wrong += 1
    record("arithmetic_recheck", wrong == 0 and old_missing == 0,
           f"{checked} checked, {wrong} wrong, {other} other, {old_missing} eski kayit desensiz")

    from fractions import Fraction
    frac = re.compile(r"^(\d+)/(\d+) ([-+*]) (\d+)/(\d+) = (\d+)/(\d+)\.$")
    frac_checked = frac_wrong = 0
    for row in math_rows:
        answer = row["text"].split("\nEquinoxAI: ", 1)[-1].strip()
        match = frac.match(answer)
        if not match:
            continue
        a, b, op, c, d, num, den = match.groups()
        a, b, c, d, num, den = map(int, (a, b, c, d, num, den))
        left = Fraction(a, b)
        right = Fraction(c, d)
        value = left + right if op == "+" else left - right if op == "-" else left * right
        frac_checked += 1
        if value.numerator != num or value.denominator != den:
            frac_wrong += 1
    record("fraction_recheck", frac_wrong == 0,
           f"{frac_checked} checked, {frac_wrong} wrong")

    pct = re.compile(r"^(\d+) sayısının %(\d+)'si (\d+)'tir\.$")
    pct_checked = pct_wrong = 0
    for row in math_rows:
        answer = row["text"].split("\nEquinoxAI: ", 1)[-1].strip()
        match = pct.match(answer)
        if not match:
            continue
        base, percent, value = map(int, match.groups())
        pct_checked += 1
        if base * percent // 100 != value or base * percent % 100:
            pct_wrong += 1
    record("percent_recheck", pct_wrong == 0,
           f"{pct_checked} checked, {pct_wrong} wrong")

    python_rows = [r for r in rows if r.get("check_call")]
    failed = []
    for row in python_rows:
        scope = {}
        code = row["text"].split("\nEquinoxAI: ", 1)[1]
        try:
            exec(compile(code, "<item>", "exec"), scope)
            value = eval(row["check_call"], scope)
        except Exception as error:  # noqa: BLE001
            failed.append([row["id"], repr(error)])
            continue
        if value != row["check_expected"]:
            failed.append([row["id"], f"{value!r} != {row['check_expected']!r}"])
    record("python_code_executes", not failed,
           f"{len(python_rows) - len(failed)}/{len(python_rows)} ok; ilk={failed[:3]}")

    # 8. tokenizer
    vocab = tokenizer.tokenizer.get_vocab_size()
    ids = {name: tokenizer.tokenizer.token_to_id(name)
           for name in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")}
    record("tokenizer_vocab", vocab == config.VOCAB_SIZE == 248077, f"{vocab}")
    record("special_token_ids",
           ids == {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046},
           json.dumps(ids))

    samples = [
        "Türkçe karakterler: çğıöşü ÇĞİÖŞÜ",
        "English text with 123 numbers.",
        "Matematik: 12 × 8 = 96, 3² = 9, 1/2 + 1/3 = 5/6",
        "def topla(a, b):\n    return a + b",
        "const x = [1, 2, 3];\nconsole.log(x);",
        "Satır bir\nSatır iki\nSatır üç",
    ] + [r["text"] for r in rows[:: max(1, len(rows) // 200)]]
    bad_roundtrip = [text for text in samples if tokenizer.decode(tokenizer.encode(text)) != text]
    record("tokenizer_roundtrip", not bad_roundtrip, f"{len(bad_roundtrip)} failures")
    out_of_range = sum(1 for text in samples for token in tokenizer.encode(text)
                       if not 0 <= token < vocab)
    record("token_id_bounds", out_of_range == 0, f"{out_of_range} out of range")

    # 9. masks
    sample_text = render_messages([("user", "Türkiye'nin başkenti neresidir?"),
                                   ("assistant", "Türkiye'nin başkenti Ankara'dır.")])
    pairs = chat_token_labels(sample_text, tokenizer, eos_token_id(tokenizer))
    sample_ids, keep = pairs
    turns = parse_chat_turns(sample_text)
    offsets = list(tokenizer.tokenizer.encode(sample_text).offsets)
    body_start = turns[1].start + len("EquinoxAI:")
    checked = bad = 0
    for i, (start, end) in enumerate(offsets):
        if start >= body_start and end <= turns[1].end:
            checked += 1
            bad += 0 if keep[i] else 1
        elif start >= turns[0].start and end <= turns[0].end:
            checked += 1
            bad += 1 if keep[i] else 0
    record("mask_alignment", bad == 0 and checked >= 10,
           f"{bad}/{checked} misaligned")
    user_region = [i for i, (start, end) in enumerate(offsets)
                   if end <= turns[0].end]
    record("mask_prompt_excluded", all(not keep[i] for i in user_region),
           f"{len(user_region)} prompt tokens")
    base_keep_len = len(keep) - 1  # son EOS
    record("mask_eos_kept", keep[-1] and sample_ids[-1] == eos_token_id(tokenizer))
    record("mask_no_shift", len(keep) == len(sample_ids) and base_keep_len > 10)

    # 10. dataset loading and validation batches
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CategoryDataset.from_json(
        MANIFEST, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=OUT_DIR / ".token_cache",
        eos_token_id=eos_token_id(tokenizer),
    )
    summary = dataset.summary()
    record("dataset_loading",
           summary["invalid_documents"] == 0
           and all(summary["validation_documents"][c] > 0 for c in CATEGORIES),
           json.dumps(summary["train_documents"]))
    batches = dataset.validation_batches(4, 2)
    shapes_ok = all(x.shape == y.shape == mask.shape == (2, config.MAX_SEQ_LEN)
                    for x, y, mask in batches)
    record("validation_batches", shapes_ok, f"{len(batches)} batches")
    train_batches = dataset.sample_batch_masked("train", 2, torch.device("cpu"))
    record("train_batch_mask", train_batches[2].shape == train_batches[1].shape
           and bool(train_batches[2].any()))

    # 11. checkpoint (read only)
    def checkpoint_hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest(), path.stat().st_mtime

    hashes = {}
    for path in (CHECKPOINT, CHECKPOINT_BEST):
        ok = path.is_file()
        if ok:
            digest, mtime = checkpoint_hash(path)
            hashes[path.name] = {"sha256": digest, "mtime": mtime,
                                 "size_mb": round(path.stat().st_size / 1024 ** 2, 1)}
        else:
            hashes[path.name] = None
    record("checkpoint_files", all(v is not None for v in hashes.values()), json.dumps(
        {k: (v or {}).get("size_mb") for k, v in hashes.items()}))

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    expected = {"vocab_size": config.VOCAB_SIZE, "d_model": config.D_MODEL,
                "n_layers": config.N_LAYERS, "n_heads": config.N_HEADS,
                "ffn_dim": config.FFN_DIM, "max_seq_len": config.MAX_SEQ_LEN}
    saved = state.get("config") or {}
    record("checkpoint_config_match",
           all(saved.get(k) == v for k, v in expected.items()),
           json.dumps({k: saved.get(k) for k in expected}))
    record("checkpoint_fields",
           {"model", "optimizer", "scheduler", "rng", "step"} <= set(state),
           f"step={state.get('step')}")
    finite_weights = all(bool(torch.isfinite(v).all()) for v in state["model"].values()
                         if torch.is_tensor(v) and v.is_floating_point())
    record("checkpoint_finite", finite_weights)

    # 12. benchmark scoring without generation
    import test_conversation_benchmark as bench
    template = "Tabii, bunu yapabilirim. İşlem tamamlandı."
    good = "Bugün hava açık ve ılık. Akşama doğru biraz serinleyebilir."
    made_up = {"text": template, "keywords": ["hava", "sıcak"], "empty": False,
               "logits_finite": True, "echo": False, "digits": 0.0, "tokens": 8,
               "repeat": 0.0, "hit_eos": True, "to_max": False,
               "template": bench.looks_like_template(template)}
    made_up["passed"] = bool(not made_up["empty"] and made_up["logits_finite"]
                             and not made_up["echo"] and not made_up["template"]
                             and bench.TESTS[0][3](made_up))
    record("benchmark_rejects_template", not made_up["passed"])
    good_record = dict(made_up, text=good, template=bench.looks_like_template(good),
                       keywords=["hava", "sıcak", "soğuk", "güzel", "yağmur", "açık", "serin"])
    good_record["passed"] = bool(not good_record["empty"] and not good_record["template"]
                                 and bench.TESTS[1][3](good_record))
    record("benchmark_accepts_relevant", good_record["passed"])

    # 13. loss metrics and synthetic step
    from model.model import EquinoxAI
    from evaluate import paired_validation_metrics
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float32
    pair = paired_validation_metrics(model, dataset, device, amp_enabled, amp_dtype,
                                     windows=4, batch_size=2)
    valid = (math.isfinite(pair["assistant_answer"]["loss"])
             and math.isfinite(pair["all_token"]["loss"])
             and pair["all_token"]["tokens"] > pair["assistant_answer"]["tokens"])
    record("loss_metrics_separate", valid, json.dumps({
        "assistant_answer_loss": round(pair["assistant_answer"]["loss"], 6),
        "all_token_loss": round(pair["all_token"]["loss"], 6),
        "assistant_tokens": pair["assistant_answer"]["tokens"],
        "all_tokens": pair["all_token"]["tokens"],
    }))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    synthetic = EquinoxAI(gradient_checkpointing=False).to(device)
    optimizer = torch.optim.AdamW(synthetic.parameters(), lr=1e-5)
    x = torch.randint(0, config.VOCAB_SIZE, (2, 64), device=device)
    y = torch.randint(0, config.VOCAB_SIZE, (2, 64), device=device)
    before = synthetic.embedding.weight.detach().clone()
    loss = torch.nn.functional.cross_entropy(
        synthetic(x).reshape(-1, config.VOCAB_SIZE), y.reshape(-1))
    loss.backward()
    optimizer.step()
    changed = not torch.equal(before, synthetic.embedding.weight.detach())
    record("synthetic_training_step",
           bool(torch.isfinite(loss)) and changed, f"loss={loss.item():.4f}")
    del synthetic, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 14. data quality gates
    forbidden = [
        "Türkiye'nin başkenti İstanbul", "Tabii, bunu yapabilirim",
        "Bu konu hakkında bilgi Bu konu", "temel olarak şöyle çalışır: Bu süreç.",
    ]
    hits = [marker for marker in forbidden
            if any(marker in r["text"] for r in rows)]
    record("no_known_bad_content", not hits, f"{hits}")

    top_share = max(
        Counter(r["text"].split("\nEquinoxAI: ", 1)[-1]
                for r in rows if r["category"] == cat).most_common(1)[0][1]
        / max(1, per_category[cat]["rows"])
        for cat in CATEGORIES)
    record("max_answer_share", top_share <= 0.10, f"{top_share:.4f}")

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "elapsed_seconds": round(time.time() - started, 1),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "total": len(results),
        "results": results,
        "per_category": per_category,
        "checkpoints": hashes,
        "dataset_summary": summary,
    }
    (REPORTS / "verification.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n{payload['passed']}/{payload['total']} passed, {payload['failed']} failed "
          f"({payload['elapsed_seconds']}s)")
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
