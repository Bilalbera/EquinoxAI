#!/usr/bin/env python3
"""Pre-training checks for the balanced dataset.

Checks: JSONL/schema, tokenizer token counts, special-token misuse, math
equations, executed Python outputs, instruction answers, EOS/loss mask,
train/validation separation and the CategoryDataset loader.

Exit code 1 when a required check fails.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "training"))

import common  # noqa: E402
from common import CATEGORIES, EOS_ID, TOK  # noqa: E402

REPORTS = HERE / "reports"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def load_split(split):
    rows = []
    for category in CATEGORIES:
        path = HERE / category / ("train.jsonl" if split == "train" else "val.jsonl")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def check_structure(train, val):
    required = {"id", "text", "category", "split", "split_group", "tokens",
                "source", "license", "origin", "verification", "collected_at"}
    problems = []
    for row in train + val:
        missing = required - set(row)
        if missing:
            problems.append((row.get("id"), sorted(missing)))
        if row["category"] not in CATEGORIES:
            problems.append((row.get("id"), "bad category"))
        if not row["text"].strip():
            problems.append((row.get("id"), "empty text"))
        if not row["text"].startswith("Kullanıcı: "):
            problems.append((row.get("id"), "bad start"))
        if "\ufffd" in row["text"]:
            problems.append((row.get("id"), "replacement char"))
    check("JSONL/schema/encoding", not problems, f"{len(train) + len(val)} belge, {len(problems)} sorun")

    mismatch = [r["id"] for r in train + val if r["tokens"] != common.ntok(r["text"])]
    check("Token sayısı = tokenizer çıktısı", not mismatch, f"{len(mismatch)} uyumsuz")

    specials = [r["id"] for r in train + val
                if any(tok in r["text"] for tok in
                       ("<|endoftext|>", "<|im_start|>", "<|im_end|>"))]
    check("Metinde özel token yok", not specials, f"{len(specials)} belge")

    ids_train = {r["id"] for r in train}
    ids_val = {r["id"] for r in val}
    check("Train/val kimlik ayrımı", not (ids_train & ids_val))

    groups_train = {r["split_group"] for r in train}
    groups_val = {r["split_group"] for r in val}
    check("Aile (split_group) sızıntısı yok", not (groups_train & groups_val),
          f"{len(groups_train & groups_val)} ortak aile")

    texts_train = {common.normalize(r["text"]) for r in train}
    texts_val = {common.normalize(r["text"]) for r in val}
    check("Train/val tam metin sızıntısı yok", not (texts_train & texts_val))


INT_PAIR = re.compile(r"(?<![\d/])(-?\d+)\s*([+\-×*÷])\s*(\d+)\s*=\s*(-?\d+)(?![\d/])")
FRAC_PAIR = re.compile(r"(\d+)/(\d+)\s*([+\-×])\s*(\d+)/(\d+)\s*=\s*(\d+)/(\d+)")


def _int_eq(match):
    a, op, b, result = int(match.group(1)), match.group(2), int(match.group(3)), int(match.group(4))
    if op == "÷" and b == 0:
        return False
    expected = {"+": a + b, "-": a - b, "×": a * b, "*": a * b,
                "÷": a // b if b else None}[op]
    return expected == result


def _frac_eq(match):
    n1, d1 = int(match.group(1)), int(match.group(2))
    op = match.group(3)
    n2, d2 = int(match.group(4)), int(match.group(5))
    rn, rd = int(match.group(6)), int(match.group(7))
    if d1 == 0 or d2 == 0 or rd == 0:
        return False
    a, b = Fraction(n1, d1), Fraction(n2, d2)
    expected = {"+": a + b, "-": a - b, "×": a * b}[op]
    return expected == Fraction(rn, rd)


CHAIN_SUM = re.compile(r"(?<![\d/])(-?\d+(?:\s*\+\s*-?\d+)+)\s*=\s*(-?\d+)(?![\d/])")


def check_math(train, val):
    rows = [r for r in train + val if r["category"] == "mathematics_logic"]
    total = 0
    bad = []
    for row in rows:
        text = row["text"]
        # Üç terimli toplamlar ayrı doğrulanır; iki terimli desen bunların
        # içinde yanlış eşleşir.
        covered = []
        for match in CHAIN_SUM.finditer(text):
            terms = [int(value) for value in re.findall(r"-?\d+", match.group(1))]
            result = int(match.group(2))
            total += 1
            covered.append(match.span())
            if sum(terms) != result:
                bad.append((row["id"], match.group(0)))

        def in_chain(span):
            return any(start <= span[0] and span[1] <= end for start, end in covered)

        for match in INT_PAIR.finditer(text):
            if in_chain(match.span()):
                continue
            # Daha uzun bir ifadenin parçası olan ikili eşleşmeleri atla:
            # "48 × 100 ÷ 20 = 240" içinde "100 ÷ 20" tek başına kontrol edilmez.
            prefix = text[max(0, match.start() - 4):match.start()].strip()
            if prefix and prefix[-1] in "+-×*÷":
                continue
            total += 1
            if not _int_eq(match):
                bad.append((row["id"], match.group(0)))
        for match in FRAC_PAIR.finditer(text):
            total += 1
            if not _frac_eq(match):
                bad.append((row["id"], match.group(0)))
    if bad:
        for item in bad[:5]:
            print("  örnek:", item)
    check("Matematik denklem doğrulaması", not bad,
          f"{total} denklem denetlendi, {len(bad)} hatalı")
    return len(rows)


def check_code(train, val):
    rows = [r for r in train + val
            if r.get("verification") == "executed-python"]
    pattern = re.compile(r"```python\n(.*?)```", re.S)
    output_pattern = re.compile(r"Çıktı:\n```\n(.*?)\n```", re.S)
    bad = []
    skipped = 0
    for row in rows:
        code_match = pattern.search(row["text"])
        output_match = output_pattern.search(row["text"])
        if not code_match:
            # Çıktı tahmini kayıtlarında kod kullanıcı turundadır.
            if "Kodun çıktısı" in row["text"]:
                skipped += 1
                continue
            bad.append((row["id"], "kod bloğu yok"))
            continue
        if not output_match:
            bad.append((row["id"], "çıktı bloğu yok"))
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "main.py"
            path.write_text(code_match.group(1), encoding="utf-8")
            proc = subprocess.run([sys.executable, "-X", "utf8", str(path)],
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=30, cwd=tmp)
        if proc.returncode != 0:
            bad.append((row["id"], "kod çalışmadı"))
        elif proc.stdout.strip() != output_match.group(1).strip():
            bad.append((row["id"], "çıktı farklı"))
    check("Python kodu yeniden çalıştırma", not bad,
          f"{len(rows)} kayıt, {len(bad)} hatalı, {skipped} çıktı tahmini atlandı")


def check_instruction(train, val):
    rows = [r for r in train + val if r["category"] == "instruction_following"]
    bad = []
    checked = 0
    for row in rows:
        text = row["text"]
        if "küçükten büyüğe sırala:" in text or "büyükten küçüğe sırala:" in text:
            prompt = text.split("\n")[0]
            answer = text.split("EquinoxAI: ", 1)[1].strip().rstrip(".")
            values = [int(v) for v in re.findall(r"\d+", prompt.split("sırala:", 1)[1])]
            expected = sorted(values, reverse="büyükten" in prompt)
            checked += 1
            if [int(v) for v in re.findall(r"\d+", answer)] != expected:
                bad.append(row["id"])
        elif "kaç kelime var:" in text:
            prompt = text.split("\n")[0]
            sentence = prompt.split("kaç kelime var:", 1)[1].strip()
            answer = text.split("EquinoxAI: ", 1)[1]
            checked += 1
            if str(len(sentence.split())) not in answer:
                bad.append(row["id"])
        elif "büyük harflerle yaz:" in text:
            sentence = text.split("\n")[0].split("büyük harflerle yaz:", 1)[1].strip()
            answer = text.split("EquinoxAI: ", 1)[1]
            checked += 1
            if answer.strip() != sentence.upper():
                bad.append(row["id"])
    check("Talimat cevaplarının yeniden hesabı", not bad,
          f"{checked} kayıt, {len(bad)} hatalı")
    return len(rows)


def check_eos_mask(train, val):
    from chat_format import chat_token_labels, parse_chat_turns
    bad = []
    truncated = 0
    answers = 0
    for row in (train + val):
        if not row["text"].startswith("Kullanıcı: "):
            continue
        ids, keep = chat_token_labels(row["text"], TOK, EOS_ID)
        turns = parse_chat_turns(row["text"])
        assistant_turns = [t for t in turns if t.role == "assistant"]
        if ids.count(EOS_ID) < len(assistant_turns):
            bad.append((row["id"], "eksik EOS"))
        if ids[-1] != EOS_ID:
            bad.append((row["id"], "sonda EOS yok"))
        if not any(keep):
            bad.append((row["id"], "boş maske"))
        for turn in assistant_turns:
            answers += 1
            body = turn.body.rstrip()
            last = body.splitlines()[-1].strip() if body else ""
            list_item = last.startswith("- ") or re.match(r"^\d+\.\s", last)
            constrained = (turn.body.strip().lower() in {"pozitif değil", "tek", "çift"}
                           or row["subtopic"] == "liste")
            if not (body.endswith((".", "!", "?", "`", ")", ":", "”", '"', "}", "]"))
                    or list_item or len(body.split()) == 1 or constrained):
                truncated += 1
    check("EOS tur başına ve sonda", not bad, f"{len(bad)} sorun")
    check("Cevap sonu noktalama", truncated == 0,
          f"{truncated}/{answers} cevap noktalama ile bitmiyor")


def check_benchmark(train, val):
    path = HERE / "generation_benchmark.jsonl"
    if not path.is_file():
        check("Generation benchmark sızıntısı", False, "dosya yok")
        return
    prompts = [json.loads(line)["prompt"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    known = {common.normalize(r["text"].split("\n")[0].split("Kullanıcı: ", 1)[-1])
             for r in train + val}
    hits = [p for p in prompts if common.normalize(p) in known]
    check("Generation benchmark eğitimde yok", not hits, f"{len(hits)}/{len(prompts)} çakışma")


def check_loader():
    try:
        from dataset import CategoryDataset
    except Exception as error:  # pragma: no cover
        check("Dataset loader", False, f"import hatası: {error}")
        return
    manifest = json.loads((REPORTS / "dataset_v5_balanced.json").read_text(encoding="utf-8"))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            data = CategoryDataset(
                manifest["categories"], TOK, seq_len=1000, seed=20261212,
                validation_fraction=0.1, cache_dir=tmp, eos_token_id=EOS_ID,
                manifest_dir=ROOT / "training")
            train_docs = sum(len(v) for v in data.train.values())
            val_docs = sum(len(v) for v in data.validation.values())
        ok = (train_docs + val_docs == manifest["total_docs"]
              and data.invalid_documents == 0
              and not data.train_category_counts)
        check("Dataset loader", ok,
              f"train={train_docs}, val={val_docs}, geçersiz={data.invalid_documents}, "
              f"kısa={data.short_documents}")
        check("Loader split sayıları", train_docs == manifest["total_train_docs"]
              and val_docs == manifest["total_validation_docs"],
              f"{train_docs}/{val_docs} != {manifest['total_train_docs']}/{manifest['total_validation_docs']}")
    except Exception as error:
        check("Dataset loader", False, f"{type(error).__name__}: {error}")


def main():
    train = load_split("train")
    val = load_split("validation")
    check_structure(train, val)
    math_docs = check_math(train, val)
    check_code(train, val)
    instruction_docs = check_instruction(train, val)
    check_eos_mask(train, val)
    check_benchmark(train, val)
    check_loader()

    report = {
        "train_docs": len(train),
        "val_docs": len(val),
        "math_docs": math_docs,
        "instruction_docs": instruction_docs,
        "checks": RESULTS,
        "all_pass": all(item["ok"] for item in RESULTS),
    }
    (REPORTS / "validation_balanced_dataset.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSonuç: {'TÜM KONTROLLER GEÇTİ' if report['all_pass'] else 'BAŞARISIZ KONTROL VAR'}")
    if not report["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
