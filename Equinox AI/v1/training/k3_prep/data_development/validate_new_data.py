"""Yeni SFT staging verisini bağımsız doğrular.

Hiçbir veriyi sessizce silmez: bir kayıt başarısız olursa nedeniyle birlikte
``staging/quarantine.jsonl`` içine alınır ve ``new_data_validation_report.json``
raporunda dosya adı + kayıt numarasıyla listelenir.

Kontroller:
  * JSONL ayrıştırma ve zorunlu alanlar
  * gerçek tokenizer ile token / supervised token sayımı
  * tur sırası, boş assistant, her assistant turu sonrası EOS
  * birebir ve yakın kopya, train/validation sızıntısı
  * matematik cevabının bağımsız (Fraction tabanlı) yeniden hesabı
  * Python kodunun sözdizimi ve gerçek çalıştırma testi
  * aşırı benzer diyalog kalıbı
  * kategori bazlı token dağılımı
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1]
V1 = HERE.parents[2]
for path in (HERE, TRAINING, V1):
    sys.path.insert(0, str(path))

from chat_format import (ChatFormatError, document_token_labels, eos_token_id,  # noqa: E402
                         parse_chat_turns)
from tokenizer import EquinoxaiTokenizer  # noqa: E402

import gen_math  # noqa: E402
import gen_python  # noqa: E402

STAGING = HERE / "staging"
CATEGORIES = ["chat_single", "chat_multi", "instruction_following",
              "turkish_explanations", "math_qa", "math_reasoning",
              "python_coding", "python_debugging", "code_explanation",
              "general_reasoning"]
NEAR_DUP_THRESHOLD = 0.85
REQUIRED_FIELDS = {"id", "category", "group", "split", "text", "messages",
                   "meta", "tokens", "supervised_tokens", "ends_with_eos"}


# ------------------------------------------------------------ yardımcılar

def shingles(text: str, n: int = 5) -> set[int]:
    words = text.split()
    if len(words) < n:
        return {hash(text)}
    return {hash(" ".join(words[i:i + n])) for i in range(len(words) - n + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_code(text: str) -> str | None:
    match = re.search(r"```python\n(.*?)```", text, re.S)
    return match.group(1) if match else None


def assert_block(func: str, cases) -> str:
    lines = []
    for case in cases:
        *args, expected = case
        lines.append(f"assert {func}{tuple(args)!r} == {expected!r}")
    return "\n".join(lines)


def check_instruction(meta: dict, text: str) -> bool:
    kind = meta.get("check")
    expect = meta.get("expect", "")
    stripped = text.strip()
    if kind == "t_json":
        try:
            return json.loads(stripped) == json.loads(expect)
        except json.JSONDecodeError:
            return False
    if kind == "t_items":
        lines = [l for l in stripped.splitlines() if l.strip()]
        return all(re.match(rf"^{i}\.", l.strip()) for i, l in enumerate(lines, 1))
    if kind == "t_limit_words":
        return len(stripped.split()) <= 12 and stripped.endswith(".")
    if kind == "t_sentences":
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", stripped) if s]
        expected_count = len([s for s in re.split(r"(?<=[.!?])\s+", expect.strip()) if s])
        return len(sentences) == expected_count
    if kind == "t_yesno":
        return stripped in {"Evet", "Hayır"}
    return stripped == expect


def math_check(meta: dict, text: str):
    family = meta.get("family")
    params = meta.get("params")
    if not family or params is None:
        return False, "meta eksik"
    body = text.replace("Sonuç olarak cevap:", "Cevap:")
    return gen_math.verify(family, params, body)


def assistant_text(row) -> str:
    for message in reversed(row["messages"]):
        role, content = message[0], message[1]
        if role == "assistant":
            return content
    return ""


def load_rows():
    rows, problems = [], []
    for category in CATEGORIES:
        path = STAGING / f"{category}.jsonl"
        if not path.is_file():
            problems.append({"file": path.name, "record": None, "error": "dosya yok"})
            continue
        with path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    problems.append({"file": path.name, "record": number,
                                     "error": "boş satır"})
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    problems.append({"file": path.name, "record": number,
                                     "error": f"JSON hatası: {error}"})
                    continue
                missing = REQUIRED_FIELDS - set(row)
                if missing:
                    problems.append({"file": path.name, "record": number,
                                     "error": f"eksik alan: {sorted(missing)}"})
                    continue
                if row["category"] != category:
                    problems.append({"file": path.name, "record": number,
                                     "error": "kategori dosyayla uyuşmuyor"})
                    continue
                row["_file"] = path.name
                row["_record"] = number
                rows.append(row)
    # Validation bölmesi ayrı dosyada tutulur; kategori dosyaları yalnızca
    # train satırlarını içerir. İkisini birlikte doğrula.
    val_path = STAGING / "validation.jsonl"
    if not val_path.is_file():
        problems.append({"file": "validation.jsonl", "record": None, "error": "dosya yok"})
    else:
        with val_path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    problems.append({"file": "validation.jsonl", "record": number,
                                     "error": f"JSON hatası: {error}"})
                    continue
                missing = REQUIRED_FIELDS - set(row)
                if missing:
                    problems.append({"file": "validation.jsonl", "record": number,
                                     "error": f"eksik alan: {sorted(missing)}"})
                    continue
                row["_file"] = "validation.jsonl"
                row["_record"] = number
                rows.append(row)
    return rows, problems


# ------------------------------------------------------------ ana akış

def main():
    tokenizer = EquinoxaiTokenizer()
    eos = eos_token_id(tokenizer)
    rows, structural = load_rows()

    failures = []      # (row, reason)
    per_category = defaultdict(lambda: {"documents": 0, "tokens": 0,
                                        "supervised": 0, "train": 0, "val": 0})
    duplicate_ids = set()
    seen_exact = {}
    signatures = []
    train_sigs, val_sigs = [], []
    leakage = []
    math_bad, code_bad, format_bad, mask_bad = [], [], [], []
    pattern_similar = []

    for row in rows:
        text = row["text"]
        category = row["category"]
        stats = per_category[category]
        stats["documents"] += 1
        stats["tokens"] += int(row["tokens"])
        stats["supervised"] += int(row["supervised_tokens"])
        if row["split"] == "train":
            stats["train"] += 1
        else:
            stats["val"] += 1
            stats.setdefault("val_supervised", 0)
            stats["val_supervised"] += int(row["supervised_tokens"])

        # 1) tokenizer ile yeniden sayım
        ids, keep = document_token_labels(text, tokenizer, eos)
        if len(ids) != row["tokens"] or int(sum(keep)) != row["supervised_tokens"]:
            mask_bad.append({"file": row["_file"], "record": row["_record"],
                             "expected": [row["tokens"], row["supervised_tokens"]],
                             "got": [len(ids), int(sum(keep))]})
            failures.append((row, "token_sayimi_uyusmuyor"))

        # 2) tur yapısı ve EOS
        try:
            turns = parse_chat_turns(text)
        except ChatFormatError as error:
            format_bad.append({"file": row["_file"], "record": row["_record"],
                               "error": str(error)})
            failures.append((row, "sohbet_ayristirilamadi"))
            turns = None
        if turns:
            roles = [t.role for t in turns]
            if roles[0] != "user" or roles[-1] != "assistant":
                format_bad.append({"file": row["_file"], "record": row["_record"],
                                   "error": "tur sırası user ile başlayıp assistant ile bitmiyor"})
                failures.append((row, "tur_sirasi"))
            if any(not t.body.strip() for t in turns if t.role == "assistant"):
                format_bad.append({"file": row["_file"], "record": row["_record"],
                                   "error": "boş assistant turu"})
                failures.append((row, "bos_assistant"))
            assistant_count = roles.count("assistant")
            eos_count = ids.count(eos)
            if eos_count != assistant_count:
                format_bad.append({"file": row["_file"], "record": row["_record"],
                                   "error": f"EOS {eos_count}, assistant turu {assistant_count}"})
                failures.append((row, "eksik_eos"))
            if not ids or ids[-1] != eos:
                format_bad.append({"file": row["_file"], "record": row["_record"],
                                   "error": "belge EOS ile bitmiyor"})
                failures.append((row, "belge_eos"))

        # 3) matematik bağımsız doğrulama
        if category in {"math_qa", "math_reasoning"}:
            ok, why = math_check(row["meta"], text)
            if not ok:
                math_bad.append({"file": row["_file"], "record": row["_record"],
                                 "error": why})
                failures.append((row, "matematik_yanlis"))

        # 4) Python sözdizimi ve çalıştırma
        if category in {"python_coding", "python_debugging", "code_explanation"}:
            # Yalnızca assistant cevabındaki kod çalıştırılır; kullanıcı
            # mesajında hatalı kod örneği bulunabilir. Kod açıklaması
            # kategorisinde kod kullanıcı mesajındadır ve yalnızca sözdizimi
            # denetlenir.
            code = extract_code(assistant_text(row))
            if code is None and category == "code_explanation":
                code = extract_code(row["messages"][0][1])
            if code is None:
                code_bad.append({"file": row["_file"], "record": row["_record"],
                                 "error": "kod bloğu yok"})
                failures.append((row, "kod_bloku_yok"))
            else:
                try:
                    compile(code, "<staging>", "exec")
                except SyntaxError as error:
                    code_bad.append({"file": row["_file"], "record": row["_record"],
                                     "error": f"sözdizimi: {error}"})
                    failures.append((row, "kod_sozdizimi"))
                cases = row["meta"].get("cases") or []
                if row["meta"].get("cases_repr"):
                    import ast
                    cases = ast.literal_eval(row["meta"]["cases_repr"])
                if cases and category != "code_explanation":
                    func = row["meta"].get("func_name")
                    script = code + "\n" + assert_block(func, cases) + "\n"
                    ok, output = gen_python.run_python(script)
                    if not ok:
                        code_bad.append({"file": row["_file"], "record": row["_record"],
                                         "error": f"çalıştırma: {output[-300:]}"})
                        failures.append((row, "kod_calismadi"))

        # 5) talimat ve muhakeme cevabı
        if category == "instruction_following":
            if not check_instruction(row["meta"], assistant_text(row)):
                failures.append((row, "talimat_kurali_bozuk"))
        if category == "general_reasoning":
            answer = row["meta"].get("answer", "")
            if not answer or answer.lower() not in assistant_text(row).lower():
                failures.append((row, "muhakeme_cevabi_eksik"))

        # 6) birebir kopya
        key = " ".join(text.split()).casefold()
        if key in seen_exact:
            duplicate_ids.add(row["id"])
            failures.append((row, "birebir_kopya"))
        else:
            seen_exact[key] = row["id"]

        # 7) yakın kopya
        signature = shingles(text)
        for other_sig, other_id, other_split, other_cat in signatures:
            if jaccard(signature, other_sig) >= NEAR_DUP_THRESHOLD:
                duplicate_ids.add(row["id"])
                failures.append((row, "yakin_kopya"))
                if other_split != row["split"]:
                    leakage.append({"id": row["id"], "file": row["_file"],
                                    "record": row["_record"],
                                    "other_id": other_id, "other_split": other_split})
                break
        signatures.append((signature, row["id"], row["split"], category))
        (train_sigs if row["split"] == "train" else val_sigs).append((signature, row["id"]))

        # 8) aşırı benzer diyalog kalıbı (aynı soru iskeleti, uzun ortak diziler)
        if category in {"chat_single", "chat_multi", "turkish_explanations"}:
            words = text.split()
            if len(words) > 40 and len(set(words)) / len(words) < 0.45:
                pattern_similar.append({"file": row["_file"], "record": row["_record"],
                                        "reason": "düşük sözcük çeşitliliği"})
        ids.append(None)

    # Grup sızıntısı
    train_groups = {r["group"] for r in rows if r["split"] == "train"}
    val_groups = {r["group"] for r in rows if r["split"] == "validation"}
    group_overlap = sorted(train_groups & val_groups)

    # Karantina: build'deki kayıtlar + doğrulama hataları
    quarantine_path = STAGING / "quarantine.jsonl"
    existing = []
    if quarantine_path.is_file():
        with quarantine_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    existing.append(json.loads(line))
    quarantine_ids = {item.get("id") for item in existing}
    added = 0
    with quarantine_path.open("a", encoding="utf-8", newline="\n") as handle:
        for row, reason in failures:
            if row["id"] in quarantine_ids:
                continue
            handle.write(json.dumps({
                "id": row["id"], "category": row["category"], "reason": reason,
                "file": row["_file"], "record": row["_record"], "text": row["text"],
                "meta": row["meta"],
            }, ensure_ascii=False) + "\n")
            quarantine_ids.add(row["id"])
            added += 1

    total_docs = sum(s["documents"] for s in per_category.values())
    total_tokens = sum(s["tokens"] for s in per_category.values())
    total_sup = sum(s["supervised"] for s in per_category.values())
    val_sup = sum(s.get("val_supervised", 0) for s in per_category.values())
    train_sup = total_sup - val_sup

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "equinoxai_k3_new_sft_staging",
        "files": [f"{c}.jsonl" for c in CATEGORIES],
        "totals": {
            "documents": total_docs, "tokens": total_tokens,
            "supervised_tokens": total_sup,
            "train_supervised": train_sup, "validation_supervised": val_sup,
            "supervised_ratio": round(total_sup / total_tokens, 4) if total_tokens else 0,
            "validation_share": round(val_sup / total_sup, 4) if total_sup else 0,
        },
        "per_category": {c: per_category[c] for c in CATEGORIES},
        "token_target": 740000,
        "token_shortfall": 740000 - total_sup,
        "checks": {
            "jsonl_parse_errors": len(structural),
            "tokenizer_mismatches": len(mask_bad),
            "format_errors": len(format_bad),
            "empty_assistant": sum(1 for item in format_bad if "boş" in item["error"]),
            "missing_eos": sum(1 for item in format_bad if "EOS" in item["error"]),
            "exact_duplicates": len([d for d in duplicate_ids if d]),
            "near_duplicate_or_copy": len(duplicate_ids),
            "train_validation_leakage": len(leakage),
            "group_overlap": group_overlap,
            "math_errors": len(math_bad),
            "python_errors": len(code_bad),
            "instruction_format_errors": sum(1 for r, why in failures
                                             if why == "talimat_kurali_bozuk"),
            "reasoning_answer_missing": sum(1 for r, why in failures
                                            if why == "muhakeme_cevabi_eksik"),
            "low_diversity_dialogues": len(pattern_similar),
            "failed_records": len({row["id"] for row, _ in failures}),
            "quarantined_this_run": added,
            "quarantine_total": len(quarantine_ids),
        },
        "errors": {
            "structural": structural[:50],
            "tokenizer": mask_bad[:50],
            "format": format_bad[:50],
            "math": math_bad[:50],
            "python": code_bad[:50],
            "leakage": leakage[:50],
            "pattern": pattern_similar[:50],
        },
    }
    (HERE / "new_data_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))
    for category in CATEGORIES:
        stats = per_category[category]
        print(f"{category:<24}{stats['documents']:>6}{stats['tokens']:>9}"
              f"{stats['supervised']:>9}")


if __name__ == "__main__":
    main()
