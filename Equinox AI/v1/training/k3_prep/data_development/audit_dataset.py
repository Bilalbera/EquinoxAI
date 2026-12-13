"""K3 veri seti denetimi — salt-okunur, gerçek token/maske sayımları.

Hiçbir veri, tokenizer, checkpoint veya config değiştirilmez. Yalnızca okur ve
``data_audit_metrics.json`` üretir.

Ölçülenler
----------
* Manifest kategorisi başına: belge, token, supervised token, ortalama uzunluk,
  EOS sayısı, train/validation dağılımı.
* İçerik kovaları (Türkçe/İngilizce, tek/çok turlu sohbet, matematik, Python,
  JavaScript, HTML, genel bilgi): aynı metrikler. Kova ataması sezgiseldir ve
  rapordadır.
* Kalite kontrolleri: exact duplicate, near-duplicate (MinHash + Jaccard),
  train/validation leakage, bozuk JSONL, tokenizer uyumu, EOS doğrulaması,
  chat format doğrulaması, boş assistant cevabı, assistant/user sıra hatası,
  kod bloklarında syntax, matematik ifadelerinde aritmetik doğrulama.

Kullanım:
    cd "Equinox AI/v1"
    PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe \
        training/k3_prep/data_development/audit_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import zlib
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
from chat_format import (  # noqa: E402
    ChatFormatError, eos_token_id as chat_eos, is_chat_text, parse_chat_turns,
)
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

MANIFEST = ROOT / "training" / "dataset.json"
DATA_DIR = ROOT / "training" / "data"
OUT = HERE / "data_audit_metrics.json"

TR_STOP = {"bir", "ve", "bu", "da", "de", "için", "çok", "ama", "ben", "sen",
           "mi", "mı", "ne", "var", "yok", "gibi", "daha", "en", "ile",
           "olarak", "şu", "o", "ki", "her", "değil", "olan", "olur", "ise"}
EN_STOP = {"the", "of", "and", "is", "to", "in", "that", "it", "for", "on",
           "with", "as", "are", "be", "this", "by", "from", "or", "an", "at"}
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
MATH_EXPR = re.compile(r"(\d+(?:[.,]\d+)?)\s*([+\-×x*/÷])\s*(\d+(?:[.,]\d+)?)")
# Yalnızca kendi başına duran denklemler: kesir içindeki sayılar (3/4 + 1/4)
# ve cümleler arasında kayan eşleşmeler dışlanır. Aksi hâlde "hatalı matematik"
# sayısı yanlış pozitiflerle şişer.
ARITH_EQ = re.compile(
    r"(?<![\d/,.×x+\-*/÷])"
    r"(\d+(?:[.,]\d+)?)\s*([+\-×x*/÷])\s*(\d+(?:[.,]\d+)?)\s*=\s*(\d+(?:[.,]\d+)?)"
    r"(?![\d/])"
)
PY_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


# ----------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------
def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def detect_language(text: str) -> str:
    words = re.findall(r"[a-zçğıöşü]+", text.casefold())
    if not words:
        return "unknown"
    tr_words = sum(1 for w in words if w in TR_STOP)
    en_words = sum(1 for w in words if w in EN_STOP)
    letters = [ch for ch in text if ch.isalpha()]
    tr_char = sum(1 for ch in letters if ch in TR_CHARS) / max(1, len(letters))
    tr_score = tr_words / len(words) + 2.5 * tr_char
    en_score = en_words / len(words)
    return "tr" if tr_score >= en_score else "en"


def content_flags(text: str) -> dict[str, bool]:
    low = text.casefold()
    return {
        "html": any(t in low for t in ("<html", "<!doctype", "<div", "<body", "<p>")),
        "js": any(t in low for t in ("console.log", "javascript", "=>", "function(")),
        "python": any(t in low for t in (">>> ", "def ", "import ", "print(", "python")),
        "math": (len(MATH_EXPR.findall(text)) >= 3
                 or ("problem" in low and "çözüm" in low)
                 or ("denklem" in low and "çöz" in low)),
    }


def shingles(text: str, n: int = 5) -> set[int]:
    words = normalize(text).split()
    if len(words) < n:
        return {zlib.crc32(normalize(text).encode("utf-8"))}
    return {zlib.crc32(" ".join(words[i:i + n]).encode("utf-8"))
            for i in range(len(words) - n + 1)}


_MASK32 = (1 << 32) - 1
_HASHES = [(a, b) for a, b in (
    (0x9E3779B1, 0x85EBCA77), (0xC2B2AE3D, 0x27D4EB2F),
    (0x165667B1, 0x9E3779B9), (0xD3A2646C, 0xFD7046C5),
    (0x27D4EB2F, 0xC2B2AE35), (0x85EBCA77, 0x165667B1),
    (0xFD7046C5, 0xD3A2646C), (0x9E3779B9, 0x27D4EB2F),
    (0xB5297A4D, 0x68E31DA4), (0x1B56C4E9, 0x7FEB352D),
    (0x7FEB352D, 0x846CA68B), (0x846CA68B, 0xB5297A4D),
    (0x68E31DA4, 0x1B56C4E9), (0x2545F491, 0x9E3779B1),
    (0x9E3779B1, 0x7FEB352D), (0x27D4EB2F, 0x2545F491),
)]


def minhash(sh: set[int]) -> tuple[int, ...]:
    return tuple(min(((a * s + b) & _MASK32) for s in sh) for a, b in _HASHES)


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def to_float(token: str) -> float:
    return float(token.replace(".", "").replace(",", "."))


def _standalone(text: str, start: int, end: int) -> bool:
    """Eşleşme tek başına bir denklem mi (zincir/kesir parçası değil)?"""
    before = text[:start].rstrip()
    after = text[end:].lstrip()
    if before and (before[-1] in "+-×x*/÷=^(0123456789,"):
        return False
    if after and (after[0] in "+-×x*/÷=^)0123456789,"):
        return False
    return True


def check_arithmetic(text: str) -> tuple[int, int]:
    """(kontrol edilen, hatalı) aritmetik eşitlik sayısı."""
    checked = errors = 0
    for match in ARITH_EQ.finditer(text):
        if not _standalone(text, match.start(), match.end()):
            continue
        left, op, right, result = match.groups()
        try:
            a, b, c = to_float(left), to_float(right), to_float(result)
        except ValueError:
            continue
        value = {"+": a + b, "-": a - b, "×": a * b, "x": a * b,
                 "*": a * b, "/": a / b if b else None, "÷": a / b if b else None}[op]
        if value is None:
            continue
        checked += 1
        if abs(value - c) > max(1e-6, abs(value) * 1e-6):
            errors += 1
    return checked, errors


def jsonl_health(path: Path) -> dict:
    rows = bad_json = missing_text = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            if isinstance(row, dict):
                if not isinstance(row.get("text"), str) or not row["text"].strip():
                    missing_text += 1
            elif not isinstance(row, str) or not row.strip():
                missing_text += 1
    return {"rows": rows, "bad_json": bad_json, "missing_text": missing_text}


# ----------------------------------------------------------------------
# Yükleme
# ----------------------------------------------------------------------
tokenizer = EquinoxaiTokenizer()
EOS = chat_eos(tokenizer)
manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
manifest_dir = MANIFEST.resolve().parent

dataset = CategoryDataset.from_json(
    str(MANIFEST), tokenizer, config.MAX_SEQ_LEN,
    seed=getattr(config, "DATASET_SEED", 42),
    validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
    cache_dir=ROOT / "training" / ".token_cache", eos_token_id=EOS,
)

group_split: dict[tuple[str, str], str] = {}
for cat in dataset.train:
    for doc in dataset.train[cat]:
        group_split[(cat, doc.group)] = "train"
for cat in dataset.validation:
    for doc in dataset.validation[cat]:
        group_split.setdefault((cat, doc.group), "validation")

queue = {cat: {"train": deque(dataset.train[cat]),
               "validation": deque(dataset.validation[cat])}
         for cat in dataset.train}

records: list[dict] = []
mismatched = []

for cat, entry in manifest["categories"].items():
    candidates = list(entry.get("documents", []))
    for name in entry.get("files", []) or []:
        candidates.append({"path": name})
    unique, seen = [], set()
    for source in candidates:
        if isinstance(source, dict) and isinstance(source.get("path"), str):
            path = Path(source["path"])
            if not path.is_absolute():
                path = manifest_dir / path
            key = str(path.resolve()).casefold()
            if key in seen:
                continue
            seen.add(key)
        unique.append(source)

    for index, source in enumerate(unique):
        for text, meta in dataset._read_source_entries(source):
            text = text.strip()
            if not text:
                continue
            group = CategoryDataset._group_key(meta, cat, index, manifest_dir)
            split = group_split.get((cat, group))
            if split is None or not queue[cat][split]:
                mismatched.append({"category": cat, "group": group, "split": split})
                continue
            doc = queue[cat][split].popleft()

            tokens = doc.tokens()
            masks = doc.masks()
            token_count = int(tokens.numel())
            supervised = int(masks.sum().item())
            eos_count = int((tokens == EOS).sum().item()) if EOS is not None else 0
            ends_eos = bool(token_count and int(tokens[-1].item()) == EOS)

            turns = []
            parse_error = None
            if is_chat_text(text):
                try:
                    turns = parse_chat_turns(text)
                except ChatFormatError as exc:
                    parse_error = str(exc)
            assistant_turns = [t for t in turns if t.role == "assistant"]

            # Tokenizer uyumu: aynı metin aynı uzunlukta tokenize olmalı.
            recomputed, _ = dataset._encode_document(text, EOS)
            tokenizer_ok = len(recomputed) == token_count

            assistant_text = " ".join(t.body for t in assistant_turns) or text
            lang = detect_language(assistant_text)
            flags = content_flags(text)
            # Kova ataması manifest kategorisine dayanır; içerik bayrakları
            # yalnızca kod kategorisini alt bölümlere ayırır. Böylece "metinde
            # matematik geçiyor" gibi gevşek sezgiler kovayı şişirmez.
            if turns:
                bucket = (f"{lang}_chat_multi" if len(assistant_turns) > 1
                          else f"{lang}_chat_single")
            elif cat == "mathematics_logic":
                bucket = "math"
            elif cat == "coding_programming":
                if flags["html"]:
                    bucket = "code_html"
                elif flags["js"]:
                    bucket = "code_js"
                else:
                    bucket = "code_python"
            else:
                bucket = f"{lang}_knowledge"

            records.append({
                "category": cat, "split": split, "bucket": bucket, "lang": lang,
                "tokens": token_count, "supervised": supervised,
                "eos": eos_count, "ends_eos": ends_eos,
                "doc_type": "chat" if turns else "text",
                "assistant_turns": len(assistant_turns),
                "empty_assistant": sum(1 for t in assistant_turns if not t.body.strip()),
                "parse_error": parse_error,
                "tokenizer_ok": tokenizer_ok,
                "flags": flags,
                "norm_hash": hashlib.sha256(normalize(text).encode("utf-8")).hexdigest(),
                "text": text,
            })

# Kuyrukta kalan belge = eşleme hatası (ölçüm güvenilirliği için raporlanır).
leftover = {cat: {split: len(docs) for split, docs in splits.items() if docs}
            for cat, splits in queue.items()}
leftover = {cat: value for cat, value in leftover.items() if value}

# ----------------------------------------------------------------------
# Kova ve kategori toplamları
# ----------------------------------------------------------------------
def summarize(items: list[dict]) -> dict:
    docs = len(items)
    tokens = sum(r["tokens"] for r in items)
    sup = sum(r["supervised"] for r in items)
    eos = sum(r["eos"] for r in items)
    tr_docs = sum(1 for r in items if r["split"] == "train")
    va_docs = docs - tr_docs
    tr_tok = sum(r["tokens"] for r in items if r["split"] == "train")
    va_tok = tokens - tr_tok
    tr_sup = sum(r["supervised"] for r in items if r["split"] == "train")
    return {
        "documents": docs, "tokens": tokens, "supervised": sup,
        "avg_tokens": round(tokens / docs, 1) if docs else 0.0,
        "eos": eos, "eos_per_doc": round(eos / docs, 2) if docs else 0.0,
        "train_docs": tr_docs, "val_docs": va_docs,
        "train_tokens": tr_tok, "val_tokens": va_tok,
        "train_supervised": tr_sup, "val_supervised": sup - tr_sup,
        "supervised_ratio": round(sup / tokens, 4) if tokens else 0.0,
        "ends_eos_docs": sum(1 for r in items if r["ends_eos"]),
    }


by_category = defaultdict(list)
by_bucket = defaultdict(list)
for record in records:
    by_category[record["category"]].append(record)
    by_bucket[record["bucket"]].append(record)

category_table = {cat: summarize(items) for cat, items in by_category.items()}
bucket_table = {bucket: summarize(items) for bucket, items in by_bucket.items()}

total = summarize(records)
chat_records = [r for r in records if r["doc_type"] == "chat"]

# ----------------------------------------------------------------------
# Tekrarlar ve sızıntı
# ----------------------------------------------------------------------
hash_counts = Counter(r["norm_hash"] for r in records)
exact_dupe_docs = sum(count - 1 for count in hash_counts.values() if count > 1)
exact_dupe_by_category = Counter()
for record in records:
    if hash_counts[record["norm_hash"]] > 1:
        exact_dupe_by_category[record["category"]] += 1

signatures = [minhash(shingles(r["text"])) for r in records]
near_pairs = []
leak_pairs = []
for i in range(len(records)):
    for j in range(i + 1, len(records)):
        a, b = records[i], records[j]
        if len(signatures[i]) and sum(x == y for x, y in zip(signatures[i], signatures[j])) < 20:
            continue
        ratio = min(a["tokens"], b["tokens"]) / max(1, max(a["tokens"], b["tokens"]))
        if ratio < 0.7:
            continue
        sim = jaccard(shingles(a["text"]), shingles(b["text"]))
        if sim >= 0.8:
            near_pairs.append((i, j, round(sim, 3)))
            if a["split"] != b["split"]:
                leak_pairs.append((i, j, round(sim, 3)))

# ----------------------------------------------------------------------
# Format / EOS / kod / matematik kontrolleri
# ----------------------------------------------------------------------
empty_assistant = sum(r["empty_assistant"] for r in records)
turn_errors = [r for r in records if r["parse_error"]]
tokenizer_bad = [r for r in records if not r["tokenizer_ok"]]
eos_missing = [r for r in records if not r["ends_eos"]]
chat_without_turns = sum(1 for r in records if r["doc_type"] == "chat" and r["assistant_turns"] == 0)

code_checked = code_ok = 0
code_errors = []
for record in chat_records:
    for block in PY_FENCE.findall(record["text"]):
        code_checked += 1
        try:
            compile(block, "<data>", "exec")
            code_ok += 1
        except SyntaxError as exc:
            code_errors.append({"category": record["category"], "error": str(exc)})

math_checked = math_errors = 0
math_docs = 0
math_error_examples = []
for record in records:
    checked, errors = check_arithmetic(record["text"])
    if checked:
        math_docs += 1
    math_checked += checked
    math_errors += errors
    if errors:
        math_error_examples.append({"category": record["category"], "errors": errors})

# JSONL sağlığı
file_health = {}
for path in sorted(DATA_DIR.rglob("*.jsonl")):
    file_health[str(path.relative_to(DATA_DIR)).replace("\\", "/")] = jsonl_health(path)

# ----------------------------------------------------------------------
# Sohbet payları
# ----------------------------------------------------------------------
total_sup = total["supervised"]
chat_sup = sum(r["supervised"] for r in chat_records)
chat_tokens = sum(r["tokens"] for r in chat_records)
tr_chat_sup = sum(r["supervised"] for r in chat_records if r["lang"] == "tr")
qa_cat = category_table.get("qa_chat", {})
assistant_turn_count = sum(r["assistant_turns"] for r in chat_records)

shares = {
    "chat_supervised_share": round(100 * chat_sup / total_sup, 2) if total_sup else None,
    "chat_token_share": round(100 * chat_tokens / total["tokens"], 2),
    "chat_doc_share": round(100 * len(chat_records) / len(records), 2),
    "tr_chat_supervised_share": round(100 * tr_chat_sup / total_sup, 2),
    "qa_chat_category_supervised_share": (
        round(100 * qa_cat.get("supervised", 0) / total_sup, 2) if total_sup else None),
    "multi_turn_chat_docs": sum(1 for r in chat_records if r["assistant_turns"] > 1),
    "single_turn_chat_docs": sum(1 for r in chat_records if r["assistant_turns"] == 1),
    "assistant_turns": assistant_turn_count,
    "eos_in_chat": sum(r["eos"] for r in chat_records),
    "eos_per_assistant_turn": round(
        sum(r["eos"] for r in chat_records) / assistant_turn_count, 3) if assistant_turn_count else None,
    "chat_avg_tokens": round(chat_tokens / len(chat_records), 1) if chat_records else None,
    "nonchat_avg_tokens": round(
        (total["tokens"] - chat_tokens) / max(1, len(records) - len(chat_records)), 1),
}

checks = {
    "documents": len(records),
    "dataset_invalid_documents": dataset.invalid_documents,
    "dataset_duplicate_sources": dataset.duplicate_sources,
    "dataset_short_documents": dataset.short_documents,
    "mapping_mismatches": len(mismatched),
    "mapping_leftover": leftover,
    "exact_duplicate_docs": exact_dupe_docs,
    "exact_duplicate_by_category": dict(exact_dupe_by_category),
    "near_duplicate_pairs": len(near_pairs),
    "near_duplicate_examples": [
        {"a": records[i]["category"], "b": records[j]["category"],
         "a_split": records[i]["split"], "b_split": records[j]["split"], "jaccard": sim}
        for i, j, sim in sorted(near_pairs, key=lambda p: -p[2])[:10]
    ],
    "train_val_leak_pairs": len(leak_pairs),
    "train_val_leak_examples": [
        {"a": records[i]["category"], "b": records[j]["category"], "jaccard": sim}
        for i, j, sim in sorted(leak_pairs, key=lambda p: -p[2])[:10]
    ],
    "empty_assistant_turns": empty_assistant,
    "turn_order_errors": len(turn_errors),
    "tokenizer_mismatches": len(tokenizer_bad),
    "docs_without_terminal_eos": len(eos_missing),
    "docs_without_terminal_eos_by_category": dict(Counter(r["category"] for r in eos_missing)),
    "chat_docs_without_assistant_turn": chat_without_turns,
    "py_code_blocks_checked": code_checked,
    "py_code_blocks_valid": code_ok,
    "py_code_block_errors": code_errors[:10],
    "math_equalities_checked": math_checked,
    "math_equalities_wrong": math_errors,
    "docs_with_verifiable_arithmetic": math_docs,
    "math_error_examples": math_error_examples,
    "content_flag_docs": {
        flag: sum(1 for r in records if r["flags"][flag])
        for flag in ("python", "js", "html", "math")
    },
    "jsonl_files": file_health,
    "jsonl_bad_rows": sum(v["bad_json"] for v in file_health.values()),
    "jsonl_missing_text": sum(v["missing_text"] for v in file_health.values()),
}

report = {
    "generated_by": "training/k3_prep/data_development/audit_dataset.py",
    "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
    "eos_token_id": EOS,
    "config": {
        "max_seq_len": config.MAX_SEQ_LEN, "vocab_size": config.VOCAB_SIZE,
        "validation_fraction": getattr(config, "VALIDATION_FRACTION", 0.1),
        "seed": getattr(config, "DATASET_SEED", 42),
        "eos_boundary_fraction": config.EOS_BOUNDARY_FRACTION,
        "train_category_weights": config.TRAIN_CATEGORY_WEIGHTS,
    },
    "total": total,
    "categories": category_table,
    "buckets": bucket_table,
    "shares": shares,
    "checks": checks,
    "bucket_method": {
        "description": (
            "Kovalar sezgiseldir: sohbet belgeleri assistant tur sayısına göre tek/çok "
            "turlu; sohbet dışı belgeler HTML/JS/Python/matematik bayraklarına, yoksa "
            "dile göre sınıflandırılır. Bir belge tek kovaya girer; bayraklar ayrıca "
            "sayılır (üst üste binebilir)."
        ),
        "language_rule": "Türkçe karakter oranı + Türkçe/İngilizce stopword oranı",
    },
}

OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

# ----------------------------------------------------------------------
# Konsol özeti
# ----------------------------------------------------------------------
print(f"{'category':<28}{'docs':>6}{'tokens':>10}{'sup':>10}{'avg':>8}"
      f"{'eos':>6}{'tr_d':>6}{'va_d':>6}{'sup%':>7}")
for cat, row in category_table.items():
    print(f"{cat:<28}{row['documents']:>6}{row['tokens']:>10}{row['supervised']:>10}"
          f"{row['avg_tokens']:>8}{row['eos']:>6}{row['train_docs']:>6}{row['val_docs']:>6}"
          f"{100 * row['supervised_ratio']:>6.2f}%")
print(f"{'TOTAL':<28}{total['documents']:>6}{total['tokens']:>10}{total['supervised']:>10}"
      f"{total['avg_tokens']:>8}{total['eos']:>6}{total['train_docs']:>6}{total['val_docs']:>6}"
      f"{100 * total['supervised_ratio']:>6.2f}%")

print(f"\n{'bucket':<22}{'docs':>6}{'tokens':>10}{'sup':>10}{'avg':>8}{'tr_d':>6}{'va_d':>6}")
for bucket, row in sorted(bucket_table.items(), key=lambda kv: -kv[1]["tokens"]):
    print(f"{bucket:<22}{row['documents']:>6}{row['tokens']:>10}{row['supervised']:>10}"
          f"{row['avg_tokens']:>8}{row['train_docs']:>6}{row['val_docs']:>6}")

print("\nSHARES")
for key, value in shares.items():
    print(f"  {key}: {value}")
print("\nCHECKS")
for key, value in checks.items():
    if key in {"jsonl_files", "near_duplicate_examples", "train_val_leak_examples",
               "py_code_block_errors", "exact_duplicate_by_category"}:
        continue
    print(f"  {key}: {value}")
print(f"\nWROTE {OUT.relative_to(ROOT)}")
