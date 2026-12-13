#!/usr/bin/env python3
"""Genişletilmiş set için eğitim öncesi testler.

Kontroller: JSONL/şema/kodlama, tokenizer token sayısı, özel token kullanımı,
PAD/BOS/EOS sözleşmesi, EOS tur başına, matematik denklemleri, Python kodunun
yeniden çalıştırılması, talimat cevaplarının yeniden hesabı, lisans izin
listesi, benchmark sızıntısı ve CategoryDataset yükleme.

Bir kontrol başarısız olursa çıkış kodu 1'dir.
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
from common import BOS_ID, CATEGORIES, EOS_ID, PAD_ID, TOK  # noqa: E402

REPORTS = HERE / "reports"
RESULTS = []
ALLOWED_LICENSES = {"project-authored", "CC BY 2.0 FR", "CC0 1.0"}


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return bool(ok)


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
                "source", "license", "origin", "verification", "collected_at",
                "language", "subtopic"}
    problems = []
    for row in train + val:
        missing = required - set(row)
        if missing:
            problems.append((row.get("id"), sorted(missing)))
        if row["category"] not in CATEGORIES:
            problems.append((row.get("id"), "bad category"))
        if not row["text"].startswith("Kullanıcı: "):
            problems.append((row.get("id"), "bad start"))
        if "\ufffd" in row["text"]:
            problems.append((row.get("id"), "replacement char"))
        if row["split"] not in {"train", "validation"}:
            problems.append((row.get("id"), "bad split"))
    check("JSONL/şema/kodlama", not problems,
          f"{len(train) + len(val)} belge, {len(problems)} sorun")

    mismatch = [r["id"] for r in train + val if r["tokens"] != common.ntok(r["text"])]
    check("Token sayısı = tokenizer çıktısı", not mismatch, f"{len(mismatch)} uyumsuz")

    specials = [r["id"] for r in train + val
                if any(token in r["text"] for token in
                       ("<|endoftext|>", "<|im_start|>", "<|im_end|>"))]
    check("Metinde özel token yok", not specials, f"{len(specials)} belge")

    train_ids = {r["id"] for r in train}
    val_ids = {r["id"] for r in val}
    check("Train/val kimlik ayrımı", not (train_ids & val_ids),
          f"{len(train_ids & val_ids)} ortak kimlik")

    groups_train = {r["split_group"] for r in train}
    groups_val = {r["split_group"] for r in val}
    check("Aile (split_group) sızıntısı yok", not (groups_train & groups_val),
          f"{len(groups_train & groups_val)} ortak aile")

    texts_train = {common.normalize(r["text"]) for r in train}
    texts_val = {common.normalize(r["text"]) for r in val}
    check("Train/val tam metin sızıntısı yok", not (texts_train & texts_val),
          f"{len(texts_train & texts_val)} ortak metin")


def check_pad_contract(train, val):
    """PAD/BOS/EOS sözleşmesi, gerçek token kimlikleriyle."""
    inner = TOK.tokenizer
    pad = inner.token_to_id("<|endoftext|>")
    bos = inner.token_to_id("<|im_start|>")
    eos = inner.token_to_id("<|im_end|>")
    check("Tokenizer PAD/BOS/EOS kimlikleri",
          (pad, bos, eos) == (248044, 248045, 248046),
          f"pad={pad}, bos={bos}, eos={eos}")
    check("PAD kimliği 0 değil", pad != 0, f"pad={pad}")
    check("0 kimliği geçerli bir token", inner.id_to_token(0) is not None,
          f"id_to_token(0)={inner.id_to_token(0)!r}")

    pad_hits = bos_hits = eos_hits = 0
    turns = 0
    no_final_eos = 0
    for row in train + val:
        ids = TOK.encode(row["text"])
        pad_hits += ids.count(PAD_ID)
        bos_hits += ids.count(BOS_ID)
        eos_hits += ids.count(EOS_ID)
        answer_turns = row["text"].count("\nEquinoxAI: ") + \
            (1 if row["text"].startswith("EquinoxAI: ") else 0)
        turns += answer_turns
    check("Veri metninde PAD tokenı yok", pad_hits == 0, f"{pad_hits} PAD")
    check("Veri metninde BOS tokenı yok", bos_hits == 0, f"{bos_hits} BOS")

    from chat_format import chat_token_labels
    for row in (train + val):
        ids, keep = chat_token_labels(row["text"], TOK, EOS_ID)
        if ids[-1] != EOS_ID:
            no_final_eos += 1
        if len(ids) != len(keep):
            no_final_eos += 1
    check("Her belge EOS ile bitiyor ve maske hizalı", no_final_eos == 0,
          f"{no_final_eos} sorunlu belge")


INT_PAIR = re.compile(r"(?<![\d/])(-?\d+)\s*([+\-×*÷])\s*(\d+)\s*=\s*(-?\d+)(?![\d/])")
FRAC_PAIR = re.compile(r"(\d+)/(\d+)\s*([+\-×])\s*(\d+)/(\d+)\s*=\s*(\d+)/(\d+)")
CHAIN_SUM = re.compile(r"(?<![\d/])(-?\d+(?:\s*\+\s*-?\d+)+)\s*=\s*(-?\d+)(?![\d/])")


def check_math(train, val):
    rows = [r for r in train + val if r["category"] == "mathematics_logic"]
    total = 0
    bad = []
    for row in rows:
        text = row["text"]
        covered = []
        for match in CHAIN_SUM.finditer(text):
            terms = [int(v) for v in re.findall(r"-?\d+", match.group(1))]
            total += 1
            covered.append(match.span())
            if sum(terms) != int(match.group(2)):
                bad.append((row["id"], match.group(0)))

        def in_chain(span):
            return any(start <= span[0] and span[1] <= end for start, end in covered)

        for match in INT_PAIR.finditer(text):
            if in_chain(match.span()):
                continue
            prefix = text[max(0, match.start() - 4):match.start()].strip()
            if prefix and prefix[-1] in "+-×*÷":
                continue
            a, op, b, result = (int(match.group(1)), match.group(2),
                                int(match.group(3)), int(match.group(4)))
            total += 1
            expected = {"+": a + b, "-": a - b, "×": a * b, "*": a * b,
                        "÷": a // b if b else None}[op]
            if expected != result:
                bad.append((row["id"], match.group(0)))
        for match in FRAC_PAIR.finditer(text):
            n1, d1, n2, d2, rn, rd = (int(match.group(i))
                                      for i in (1, 2, 4, 5, 6, 7))
            op = match.group(3)
            total += 1
            if d1 == 0 or d2 == 0 or rd == 0:
                bad.append((row["id"], match.group(0)))
                continue
            a, b = Fraction(n1, d1), Fraction(n2, d2)
            expected = {"+": a + b, "-": a - b, "×": a * b}[op]
            if expected != Fraction(rn, rd):
                bad.append((row["id"], match.group(0)))
    if bad:
        print("  örnek:", bad[:3])
    check("Matematik denklem doğrulaması", not bad,
          f"{total} denklem, {len(bad)} hatalı")


CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
OUTPUT_BLOCK = re.compile(r"Çıktı:\n```\n(.*?)\n```", re.S)
PREDICT_BLOCK = re.compile(r"Kodun çıktısı:\n```\n(.*?)\n```", re.S)


def _run_python(code: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.py"
        path.write_text(code, encoding="utf-8")
        return subprocess.run([sys.executable, "-X", "utf8", str(path)],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=60, cwd=tmp)


def check_code(train, val):
    """İki biçim de gerçekten çalıştırılır.

    * ``executed-python``: kod asistan turundadır, cevapta ``Çıktı`` bloğu vardır.
    * çıktı tahmini kayıtları: kod kullanıcı turundadır, cevapta ``Kodun çıktısı``
      bloğu vardır. Atlanmaz, kullanıcı turundaki kod çalıştırılıp karşılaştırılır.
    """
    rows = [r for r in train + val if r.get("verification") == "executed-python"]
    bad = []
    checked = 0
    for row in rows:
        code_match = CODE_BLOCK.search(row["text"])
        output_match = OUTPUT_BLOCK.search(row["text"])
        if code_match and output_match:
            code = code_match.group(1)
            expected = output_match.group(1).strip()
        else:
            predict_match = PREDICT_BLOCK.search(row["text"])
            user_turn = row["text"].split("\nEquinoxAI:", 1)[0]
            lines = user_turn.splitlines()
            body = "\n".join(lines[1:]) if len(lines) > 1 else ""
            if not predict_match or not body.strip():
                bad.append((row["id"], "kod veya çıktı bloğu yok"))
                continue
            code = body
            expected = predict_match.group(1).strip()
        proc = _run_python(code)
        checked += 1
        if proc.returncode != 0:
            bad.append((row["id"], "kod çalışmadı"))
        elif proc.stdout.strip() != expected:
            bad.append((row["id"], "çıktı farklı"))
    if bad:
        print("  örnek:", bad[:3])
    check("Python kodu yeniden çalıştırma", not bad,
          f"{len(rows)} kayıt, {checked} çalıştırıldı, {len(bad)} hatalı")

    node_rows = [r for r in train + val if r.get("verification") == "executed-node"]
    check("JavaScript örnekleri etiketli", bool(node_rows), f"{len(node_rows)} kayıt")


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
    check("Talimat cevaplarının yeniden hesabı", not bad,
          f"{checked} kayıt, {len(bad)} hatalı")


def check_license(train, val):
    bad = [r["id"] for r in train + val
           if not all(part.strip() in ALLOWED_LICENSES
                      for part in str(r["license"]).split("/"))]
    check("Lisans izin listesi", not bad, f"{len(bad)} izinsiz lisans")
    manifest_path = HERE / "sources" / "tatoeba_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        check("Tatoeba lisans kaydı", manifest.get("commercial_use") is True
              and manifest.get("attribution_required") is True,
              f"records={manifest.get('records')}, tokens={manifest.get('tokens')}")
        external = [r for r in train + val if r.get("origin") == "external-licensed"]
        missing_attr = [r["id"] for r in external
                        if not r.get("attribution") or not r.get("source_url")]
        check("Dış kayıtlarda atıf ve kaynak bağlantısı", not missing_attr,
              f"{len(external)} kayıt, {len(missing_attr)} eksik")
    else:
        check("Tatoeba lisans kaydı", False, "manifest yok (dış kaynak eklenmedi)")


def check_benchmark(train, val):
    path = ROOT / "training" / "data_v5_balanced" / "generation_benchmark.jsonl"
    if not path.is_file():
        check("Generation benchmark sızıntısı", False, "benchmark dosyası yok")
        return
    prompts = [json.loads(line)["prompt"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    known = {common.normalize(r["text"].splitlines()[0].split("Kullanıcı: ", 1)[-1])
             for r in train + val}
    hits = [p for p in prompts if common.normalize(p) in known]
    check("Generation benchmark eğitimde yok", not hits,
          f"{len(hits)}/{len(prompts)} çakışma")


LOADER_SAMPLE_PER_SPLIT = 1200
LOADER_SAMPLE_VAL = 300


def check_loader():
    """CategoryDataset'i gerçek dosyalarla yükler.

    Tam set 88.033 belge ve ~176.000 önbellek dosyası üretir; bu, test
    süresini saatlere çıkarır. Bu yüzden yükleme testi her kategoriden
    örneklenmiş gerçek belgelerle yapılır (1.200 train + 300 val). Örneklem
    dosyaları geçici dizine yazılır; gerçek veri setine dokunulmaz. Tam set
    belge ve token sayıları manifest ile JSONL'lerden ayrıca doğrulanır.
    """
    try:
        from dataset import CategoryDataset
    except Exception as error:  # pragma: no cover
        check("Dataset loader", False, f"import hatası: {error}")
        return

    manifest = json.loads(
        (REPORTS / "dataset_v5_balanced_expanded.json").read_text(encoding="utf-8"))

    # 1) Manifest ile gerçek satır/token sayıları uyuşuyor mu?
    counts = {}
    for category in CATEGORIES:
        docs = {"train": 0, "validation": 0}
        tokens = {"train": 0, "validation": 0}
        for split, name in (("train", "train.jsonl"), ("validation", "val.jsonl")):
            with (HERE / category / name).open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    docs[split] += 1
                    tokens[split] += row["tokens"]
        counts[category] = (docs, tokens)
    mismatch = [category for category in CATEGORIES
                if counts[category][0]["train"] != manifest["categories"][category]["train_docs"]
                or counts[category][0]["validation"] != manifest["categories"][category]["val_docs"]
                or counts[category][1]["train"] != manifest["categories"][category]["train_tokens"]]
    check("Manifest belge/token sayıları dosyalarla uyumlu", not mismatch,
          f"{len(mismatch)} uyumsuz kategori")

    # 2) Gerçek belgelerle yükleme (örneklem).
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            categories = {}
            for category in CATEGORIES:
                entry = {"files": []}
                for split, name, limit in (("train", "train.jsonl", LOADER_SAMPLE_PER_SPLIT),
                                           ("validation", "val.jsonl", LOADER_SAMPLE_VAL)):
                    target = tmp_root / f"{category}_{split}.jsonl"
                    written = 0
                    with (HERE / category / name).open(encoding="utf-8") as source, \
                            target.open("w", encoding="utf-8", newline="\n") as sink:
                        for line in source:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            row["split"] = split
                            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                            written += 1
                            if written >= limit:
                                break
                    entry["files"].append(target.name)
                categories[category] = entry
            data = CategoryDataset(
                categories, TOK, seq_len=256, seed=common.SEED,
                validation_fraction=0.1, cache_dir=tmp_root / "cache",
                eos_token_id=EOS_ID, manifest_dir=tmp_root)
            train_docs = sum(len(v) for v in data.train.values())
            val_docs = sum(len(v) for v in data.validation.values())
            no_val = [name for name, docs in data.validation.items() if not docs]
            import torch
            x, y, mask = data.sample_batch_masked("train", 2, torch.device("cpu"))
            pad_in_targets = int((y == PAD_ID).sum())
            mask_mean = float(mask.float().mean())
    except Exception as error:
        check("Dataset loader", False, f"{type(error).__name__}: {error}")
        return

    check("Dataset loader", data.invalid_documents == 0
          and train_docs > 0 and val_docs > 0
          and train_docs + val_docs == sum(
              min(LOADER_SAMPLE_PER_SPLIT, counts[c][0]["train"])
              + min(LOADER_SAMPLE_VAL, counts[c][0]["validation"])
              for c in CATEGORIES),
          f"train={train_docs}, val={val_docs}, geçersiz={data.invalid_documents}, "
          f"kısa={data.short_documents}")
    check("Her kategori validation içeriyor", not no_val, f"{no_val}")
    check("Loader PAD üretmiyor", pad_in_targets == 0, f"{pad_in_targets} PAD hedef")
    check("Batch maskesi en az bir hedef içeriyor", bool(mask.any()),
          f"mask oranı={mask_mean:.3f}")


def main():
    train = load_split("train")
    val = load_split("validation")
    check_structure(train, val)
    check_pad_contract(train, val)
    check_math(train, val)
    check_code(train, val)
    check_instruction(train, val)
    check_license(train, val)
    check_benchmark(train, val)
    check_loader()

    report = {
        "train_docs": len(train),
        "val_docs": len(val),
        "train_tokens": sum(r["tokens"] for r in train),
        "val_tokens": sum(r["tokens"] for r in val),
        "checks": RESULTS,
        "all_pass": all(item["ok"] for item in RESULTS),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "validation_expanded.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSonuç: {'TÜM KONTROLLER GEÇTİ' if report['all_pass'] else 'BAŞARISIZ KONTROL VAR'}")
    if not report["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
