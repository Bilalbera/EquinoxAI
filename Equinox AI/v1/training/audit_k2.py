"""K2 öncesi veri seti ve eğitim stratejisi denetimi (salt okunur).

Bu betik hiçbir eğitim başlatmaz, checkpoint yazmaz, veri dosyalarını
değiştirmez. Yalnızca ``training/dataset.json`` + ``training/data/**`` ve
``training/stage_reports/train_steps_k1.jsonl`` dosyalarını okur.

Kullanım:
    python training/audit_k2.py [--json training/stage_reports/k2_audit.json]
"""

from __future__ import annotations

import argparse
import doctest
import hashlib
import json
import re
import statistics
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from chat_format import eos_token_id  # noqa: E402

MANIFEST = ROOT / "training" / "dataset.json"
DATA_DIR = ROOT / "training" / "data"
STEP_LOG = ROOT / "training" / "stage_reports" / "train_steps_k1.jsonl"

SPEAKER_RE = re.compile(r"^([A-ZÇĞİÖŞÜ][\wçğıöşüÇĞİÖŞÜ]{1,20}):\s*(.*)$")
MOJIBAKE = ("Ã¼", "Ã§", "Ã¶", "ÃŸ", "â€", "Ä±", "ÅŸ", "Ã\x9f")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


TURKISH_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s",
                             "ü": "u", "â": "a", "î": "i", "û": "u"})


def normalize_loose(text: str) -> str:
    """Aynı içeriğin farklı biçimlendirmesini yakalamak için noktalama ve aksan atılır."""
    text = unicodedata.normalize("NFKD", text).casefold()
    text = text.translate(TURKISH_FOLD)
    return re.sub(r"[^a-z0-9]+", "", text)


def read_rows(path: Path):
    rows = []
    broken = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                broken.append({"file": path.name, "line": number, "error": str(error)})
                continue
            if isinstance(row, str):
                rows.append({"text": row})
            elif isinstance(row, dict) and isinstance(row.get("text"), str):
                rows.append(row)
            else:
                broken.append({"file": path.name, "line": number,
                               "error": "text alanı yok"})
    return rows, broken


def file_category(path: Path) -> str:
    rel = path.relative_to(DATA_DIR)
    return rel.parts[0] if len(rel.parts) > 1 else "_root"


def document_stats(category: str, path: Path, rows: list[dict]) -> dict:
    texts = [row["text"] for row in rows]
    chars = [len(text) for text in texts]
    paragraphs = [p for text in texts for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = [s for text in texts for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    return {
        "category": category,
        "file": str(path.relative_to(ROOT)),
        "documents": len(texts),
        "characters": sum(chars),
        "char_min": min(chars) if chars else 0,
        "char_max": max(chars) if chars else 0,
        "char_avg": round(statistics.fmean(chars), 1) if chars else 0,
        "empty_documents": sum(1 for text in texts if not text.strip()),
        "whitespace_only": sum(1 for text in texts if text.strip() == "" and text),
        "paragraphs": len(paragraphs),
        "sentences": len(sentences),
        "u_fffd": sum(1 for text in texts if "\ufffd" in text),
        "mojibake": sum(1 for text in texts if any(m in text for m in MOJIBAKE)),
        "control_chars": sum(1 for text in texts if CONTROL_RE.search(text)),
        "non_turkish_ascii_heavy": sum(
            1 for text in texts
            if len(text) > 200 and sum(ch.isascii() for ch in text) / len(text) > 0.95
        ),
        "has_metadata_header": sum(1 for text in texts if text.lstrip().startswith("Kaynak:")),
    }


def duplicates(all_docs: list[tuple[str, str, dict]]) -> dict:
    exact: dict[str, list[tuple[str, str]]] = defaultdict(list)
    loose: dict[str, list[tuple[str, str]]] = defaultdict(list)
    bodies: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for category, file, row in all_docs:
        text = row["text"]
        key = hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
        exact[key].append((category, row.get("title") or file))
        loose[hashlib.sha256(normalize_loose(text).encode("utf-8")).hexdigest()].append(
            (category, row.get("title") or file))
        for paragraph in re.split(r"\n\s*\n", text):
            body = normalize(paragraph)
            if len(body) >= 200 and not body.startswith("kaynak:"):
                bodies[hashlib.sha256(body.encode("utf-8")).hexdigest()].append(
                    (category, row.get("title") or file))

    def report(groups):
        pairs = [group for group in groups.values() if len(group) > 1]
        return {
            "groups": len(pairs),
            "documents_involved": sum(len(group) for group in pairs),
            "examples": [{"titles": sorted({t for _, t in group})[:4],
                          "categories": sorted({c for c, _ in group}),
                          "count": len(group)}
                         for group in pairs[:5]],
        }

    return {
        "exact_normalized": report(exact),
        "loose_formatting_insensitive": report(loose),
        "repeated_paragraphs": report(bodies),
    }


def qa_analysis(rows_by_category: dict) -> dict:
    docs = [row for row in rows_by_category.get("qa_chat", [])]
    turns = []
    speakers = Counter()
    per_doc_turns = []
    problems = []
    questions = 0
    answers = 0
    answer_lengths = []
    short_answers = 0
    duplicate_answers = Counter()
    question_forms = Counter()
    alternation_ok = 0

    for row in docs:
        title = row.get("title", "?")
        lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
        dialogue = []
        for line in lines:
            if line.startswith("Kaynak:"):
                continue
            match = SPEAKER_RE.match(line)
            if match:
                dialogue.append((match.group(1), match.group(2).strip()))
        per_doc_turns.append(len(dialogue))
        if not dialogue:
            problems.append({"title": title, "issue": "diyalog satırı bulunamadı"})
            continue
        ok = True
        for index, (speaker, text) in enumerate(dialogue):
            speakers[speaker] += 1
            turns.append((speaker, text))
            if index and dialogue[index - 1][0] == speaker:
                ok = False
            if text.endswith("?"):
                questions += 1
                question_forms[text.split()[0].casefold() if text.split() else ""] += 1
            else:
                answers += 1
                words = text.split()
                answer_lengths.append(len(words))
                duplicate_answers[normalize(text)] += 1
                if len(words) <= 3:
                    short_answers += 1
        if ok:
            alternation_ok += 1
        else:
            problems.append({"title": title, "issue": "aynı konuşmacı üst üste"})
        if dialogue[0][1].endswith("?") is False and len(dialogue) < 4:
            problems.append({"title": title, "issue": "çok kısa diyalog"})

    # Aynı soru/cevap metinlerinin birden fazla geçmesi.
    answer_dups = {text: count for text, count in duplicate_answers.items() if count > 1}
    target_prefixes = ("Kullanıcı:", "EquinoxAI:", "Soru:", "Cevap:", "Kullanıcı :")
    raw_text = "\n".join(row["text"] for row in docs)
    format_counts = {prefix: raw_text.count(prefix) for prefix in target_prefixes}
    if format_counts["Kullanıcı:"] and format_counts["EquinoxAI:"]:
        format_note = ("Hedef 'Kullanıcı: ... / EquinoxAI: ...' biçimi korpusta mevcut "
                       f"({format_counts['Kullanıcı:']} 'Kullanıcı:', "
                       f"{format_counts['EquinoxAI:']} 'EquinoxAI:').")
    else:
        format_note = ("Hedef 'Kullanıcı: ... / EquinoxAI: ...' biçimi korpusta hiç yok; "
                       "mevcut diyaloglar 'Ad: ...' biçiminde.")

    return {
        "documents": len(docs),
        "dialogue_turns": len(turns),
        "turns_per_document": {
            "min": min(per_doc_turns) if per_doc_turns else 0,
            "max": max(per_doc_turns) if per_doc_turns else 0,
            "avg": round(statistics.fmean(per_doc_turns), 2) if per_doc_turns else 0,
        },
        "speakers": dict(speakers.most_common()),
        "alternation_ok_documents": alternation_ok,
        "questions": questions,
        "answers_or_statements": answers,
        "answer_words_min": min(answer_lengths) if answer_lengths else 0,
        "answer_words_max": max(answer_lengths) if answer_lengths else 0,
        "answer_words_avg": round(statistics.fmean(answer_lengths), 2) if answer_lengths else 0,
        "answer_words_median": statistics.median(answer_lengths) if answer_lengths else 0,
        "short_answers_le3_words": short_answers,
        "short_answer_ratio_percent": round(100 * short_answers / len(answer_lengths), 2)
        if answer_lengths else 0.0,
        "duplicated_answers": len(answer_dups),
        "duplicated_answer_examples": [text[:90] for text in list(answer_dups)[:5]],
        "problems": problems[:20],
        "target_format_present": format_counts,
        "target_format_note": format_note,
    }


SHELL_RE = re.compile(r"^\s*(\$ |>>>\s*\$ |python3?\.\d|py -|C:\\|/usr/|pip |sudo |cd )")


def code_blocks(text: str) -> dict:
    """Kod örneklerini doctest girdileri ve düz girintili bloklar olarak ayırır.

    ``doctest.DocTestParser`` yalnızca ``>>>``/``...`` girdi satırlarını döndürür;
    yorumlayıcı çıktısı (``5.666...``, ``Traceback`` vb.) kaynak sayılmaz.
    Düz bloklar, doctest örneği olmayan 4 boşluk girintili satırlardır.
    """
    examples = []
    try:
        examples = doctest.DocTestParser().get_examples(text)
    except ValueError:
        examples = []
    sessions = [example.source for example in examples if example.source.strip()]

    lines = text.splitlines()
    masked = set()
    for example in examples:
        # example.lineno 0 tabanlıdır; kaynak satır sayısı + olası çıktı satırları.
        start = example.lineno
        span = max(1, example.source.count("\n"))
        for index in range(start, min(len(lines), start + span + 2)):
            masked.add(index)

    plain: list[str] = []
    block: list[str] = []
    for index, raw in enumerate(lines):
        if index in masked:
            continue
        if raw.startswith("    ") and raw.strip():
            block.append(raw[4:])
            continue
        if block:
            source = "\n".join(block)
            if not SHELL_RE.match(source):
                plain.append(source)
            block = []
    if block:
        source = "\n".join(block)
        if not SHELL_RE.match(source):
            plain.append(source)
    return {"sessions": sessions, "plain": plain}


def coding_analysis(rows_by_category: dict) -> dict:
    docs = rows_by_category.get("coding_programming", [])
    blocks = []
    with_code_docs = 0
    doctest_sessions = 0
    for row in docs:
        doc_blocks = code_blocks(row["text"])
        doctest_sessions += len(doc_blocks["sessions"])
        found = ([(block, "doctest") for block in doc_blocks["sessions"]]
                 + [(block, "plain") for block in doc_blocks["plain"]])
        if found:
            with_code_docs += 1
        for block, kind in found:
            blocks.append({"title": row.get("title", "?"), "code": block, "kind": kind})

    compile_ok = compile_fail = 0
    plain_ok = plain_fail = 0
    syntax_errors = []
    for item in blocks:
        source = item["code"]
        if not source.strip():
            continue
        try:
            compile(source, "<corpus-block>", "exec")
            compile_ok += 1
            if item["kind"] == "plain":
                plain_ok += 1
        except (SyntaxError, ValueError) as error:
            compile_fail += 1
            if item["kind"] == "plain":
                plain_fail += 1
            if len(syntax_errors) < 8:
                syntax_errors.append({"title": item["title"], "kind": item["kind"],
                                      "error": f"{type(error).__name__}: {error}",
                                      "snippet": source.strip().splitlines()[0][:90]})

    lower_text = "\n".join(row["text"] for row in docs).casefold()
    advanced = ["class ", "decorator", "async ", "await ", "yield", "lambda", "generator",
                "context manager", "metaclass", "__init__", "dataclass"]
    basic = ["print(", "for ", "if ", "while ", "input(", "list", "dict", "string"]
    return {
        "documents": len(docs),
        "documents_with_code_block": with_code_docs,
        "code_blocks": len(blocks),
        "doctest_sessions": doctest_sessions,
        "plain_blocks": len(blocks) - doctest_sessions,
        "blocks_per_document": round(len(blocks) / len(docs), 2) if docs else 0,
        "python_compile_ok": compile_ok,
        "python_compile_fail": compile_fail,
        "python_compile_ok_percent": round(100 * compile_ok / (compile_ok + compile_fail), 2)
        if (compile_ok + compile_fail) else 0.0,
        "doctest_examples": doctest_sessions,
        "doctest_ok": compile_ok - plain_ok,
        "doctest_fail": compile_fail - plain_fail,
        "plain_blocks_ok": plain_ok,
        "plain_blocks_fail": plain_fail,
        "syntax_check_note": ("Doctest örnekleri yalnızca >>> girdilerinden oluşur; "
                              "yorumlayıcı çıktısı denetime sokulmaz. Başarısız doctest "
                              "örneklerinin çoğu belgede bilinçli olarak gösterilen hatalı "
                              "kod örnekleridir (ör. 'while True print(...)'). Düz bloklar "
                              "HTML->metin dönüşümünde boş satırla bölünebilir; bu yüzden "
                              "düz blok oranı alt sınırdır."),
        "syntax_errors": syntax_errors,
        "javascript_mentions": lower_text.count("javascript") + lower_text.count("js "),
        "javascript_code_blocks": sum(
            1 for item in blocks
            if re.search(r"\b(const|let|var|function|console\.log)\b", item["code"])
        ),
        "python_mentions": lower_text.count("python"),
        "advanced_keyword_hits": {word: lower_text.count(word) for word in advanced
                                  if lower_text.count(word)},
        "basic_keyword_hits": {word: lower_text.count(word) for word in basic
                               if lower_text.count(word)},
        "english_documents": sum(
            1 for row in docs
            if sum(ch.isascii() for ch in row["text"]) / max(1, len(row["text"])) > 0.9
        ),
        "source_urls": sorted({row.get("url") for row in docs if row.get("url")}),
        "titles": [row.get("title") for row in docs],
        "duplicate_code_blocks": len(blocks) - len({hashlib.sha256(
            normalize(item["code"]).encode()).hexdigest() for item in blocks}),
    }


def category_tokens(dataset: CategoryDataset) -> dict:
    result = {}
    for category in dataset.train:
        train_docs = dataset.train.get(category, [])
        val_docs = dataset.validation.get(category, [])
        train_tokens = sum(doc.token_count for doc in train_docs)
        val_tokens = sum(doc.token_count for doc in val_docs)
        lengths = [doc.token_count for doc in train_docs + val_docs]
        result[category] = {
            "train_documents": len(train_docs),
            "validation_documents": len(val_docs),
            "train_tokens": train_tokens,
            "validation_tokens": val_tokens,
            "total_tokens": train_tokens + val_tokens,
            "validation_percent": round(100 * val_tokens / max(1, train_tokens + val_tokens), 2),
            "tokens_per_document_avg": round(statistics.fmean(lengths), 1) if lengths else 0,
            "tokens_per_document_min": min(lengths) if lengths else 0,
            "tokens_per_document_max": max(lengths) if lengths else 0,
        }
    total = sum(item["train_tokens"] for item in result.values())
    for item in result.values():
        item["train_share_percent"] = round(100 * item["train_tokens"] / max(1, total), 2)
        item["uniform_sampling_share_percent"] = round(100 / max(1, len(result)), 2)
        item["token_weighted_sampling_share_percent"] = item["train_share_percent"]
    # Uniform kategori örneklemesinde her adımın beklenen token payı eşittir;
    # bu, küçük kategorilerin çok daha sık görülmesi demektir.
    for name, item in result.items():
        item["epochs_per_10000_steps_uniform"] = round(
            10000 * (1 / len(result)) * config.BATCH_SIZE * config.GRAD_ACCUM_STEPS
            * config.MAX_SEQ_LEN / max(1, item["train_tokens"]), 2)
    return result


def training_strategy() -> dict:
    steps = []
    if STEP_LOG.is_file():
        with STEP_LOG.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    steps.append(json.loads(line))
    if not steps:
        return {"step_log": str(STEP_LOG), "rows": 0}
    losses = [row["train_loss"] for row in steps]
    window = max(1, len(steps) // 10)
    first = statistics.fmean(losses[:window])
    last = statistics.fmean(losses[-window:])
    tail = losses[-200:]
    slope = 0.0
    if len(tail) > 1:
        xs = list(range(len(tail)))
        mean_x = statistics.fmean(xs)
        mean_y = statistics.fmean(tail)
        denominator = sum((x - mean_x) ** 2 for x in xs)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, tail)) / denominator
    grad = [row["gradient_norm"] for row in steps if row.get("gradient_norm") is not None]
    lrs = [row["learning_rate"] for row in steps]
    return {
        "step_log": str(STEP_LOG),
        "rows": len(steps),
        "steps": [steps[0]["global_step"], steps[-1]["global_step"]],
        "train_loss_first_window": round(first, 4),
        "train_loss_last_window": round(last, 4),
        "train_loss_last": round(losses[-1], 4),
        "train_loss_min": round(min(losses), 4),
        "train_loss_min_step": steps[losses.index(min(losses))]["global_step"],
        "last_200_slope_per_step": round(slope, 6),
        "gradient_norm_avg": round(statistics.fmean(grad), 4) if grad else None,
        "gradient_norm_max": round(max(grad), 4) if grad else None,
        "lr_first": lrs[0],
        "lr_1000": lrs[min(999, len(lrs) - 1)],
        "lr_last": lrs[-1],
        "lr_horizon": config.SCHEDULER_TOTAL_STEPS,
        "warmup_steps_in_schedule": 100,
        "config": {
            "learning_rate": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
            "batch_size": config.BATCH_SIZE,
            "grad_accum_steps": config.GRAD_ACCUM_STEPS,
            "max_seq_len": config.MAX_SEQ_LEN,
            "scheduler_total_steps": config.SCHEDULER_TOTAL_STEPS,
            "eval_every_default": getattr(config, "EVAL_EVERY", 100),
            "early_stopping_patience": getattr(config, "EARLY_STOPPING_PATIENCE", 5),
        },
        "tokens_per_step": config.BATCH_SIZE * config.GRAD_ACCUM_STEPS * config.MAX_SEQ_LEN,
    }


def k1_per_category() -> dict:
    path = ROOT / "training" / "stage_reports" / "stage_k1_2000.json"
    previous = ROOT / "training" / "stage_reports" / "stage_k1_1000.json"
    result = {}
    for label, file in (("step_1000", previous), ("step_2000", path)):
        if not file.is_file():
            continue
        report = json.loads(file.read_text(encoding="utf-8"))
        result[label] = {
            "overall": report["overall_validation"],
            "per_category": {name: value["loss"]
                             for name, value in report["per_category_validation"].items()},
        }
    if "step_1000" in result and "step_2000" in result:
        result["loss_change_1000_to_2000"] = {
            name: round(result["step_2000"]["per_category"][name]
                        - result["step_1000"]["per_category"][name], 4)
            for name in result["step_2000"]["per_category"]
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=None, help="denetim JSON çıktısı")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    categories = list(manifest["categories"])

    rows_by_category: dict[str, list[dict]] = defaultdict(list)
    all_docs = []
    broken_rows = []
    files = sorted(DATA_DIR.rglob("*.jsonl"))
    per_file = []
    for path in files:
        rows, broken = read_rows(path)
        category = file_category(path)
        rows_by_category[category].extend(rows)
        broken_rows.extend(broken)
        for row in rows:
            all_docs.append((category, path.name, row))
        per_file.append({"file": str(path.relative_to(ROOT)),
                         "documents": len(rows),
                         "broken": len(broken)})

    file_stats = [document_stats(file_category(path), path, read_rows(path)[0])
                  for path in files]

    tokenizer = EquinoxaiTokenizer()
    cache = tempfile.mkdtemp(prefix="equinox_k2_audit_")
    dataset = CategoryDataset.from_json(
        MANIFEST, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=cache,
        eos_token_id=eos_token_id(tokenizer),
    )
    split = category_tokens(dataset)

    # Tekrarlanan paragrafların ilk kopya dışındaki token maliyeti.
    duplicate_report = duplicates(all_docs)
    seen_paragraphs = set()
    extra_tokens = 0
    extra_tokens_by_category: Counter = Counter()
    for category, file, row in all_docs:
        for paragraph in re.split(r"\n\s*\n", row["text"]):
            body = normalize(paragraph)
            if len(body) < 200 or body.startswith("kaynak:"):
                continue
            if body in seen_paragraphs:
                extra_tokens += len(tokenizer.encode(paragraph))
                extra_tokens_by_category[category] += len(tokenizer.encode(paragraph))
            else:
                seen_paragraphs.add(body)
    duplicate_report["repeated_paragraphs"]["extra_copy_tokens"] = extra_tokens
    duplicate_report["repeated_paragraphs"]["extra_copy_tokens_by_category"] = dict(
        extra_tokens_by_category)

    leakage = {}
    for category in categories:
        train_groups = {doc.group for doc in dataset.train.get(category, [])}
        val_groups = {doc.group for doc in dataset.validation.get(category, [])}
        leakage[category] = len(train_groups & val_groups)

    totals = {
        "files": len(files),
        "documents": sum(item["documents"] for item in file_stats),
        "characters": sum(item["characters"] for item in file_stats),
        "train_tokens": sum(item["train_tokens"] for item in split.values()),
        "validation_tokens": sum(item["validation_tokens"] for item in split.values()),
        "broken_json_rows": len(broken_rows),
        "u_fffd_documents": sum(item["u_fffd"] for item in file_stats),
        "mojibake_documents": sum(item["mojibake"] for item in file_stats),
        "empty_documents": sum(item["empty_documents"] for item in file_stats),
    }
    totals["dataset_tokens"] = totals["train_tokens"] + totals["validation_tokens"]
    totals["validation_percent"] = round(
        100 * totals["validation_tokens"] / max(1, totals["dataset_tokens"]), 2)

    result = {
        "generated_by": "training/audit_k2.py",
        "read_only": True,
        "category_names": categories,
        "totals": totals,
        "per_file": per_file,
        "file_stats": file_stats,
        "split": split,
        "split_leakage_groups": leakage,
        "duplicates": duplicate_report,
        "qa_chat": qa_analysis(rows_by_category),
        "coding_programming": coding_analysis(rows_by_category),
        "training_strategy": training_strategy(),
        "k1_results": k1_per_category(),
        "config_snapshot": {
            "vocab_size": config.VOCAB_SIZE,
            "d_model": config.D_MODEL,
            "n_layers": config.N_LAYERS,
            "n_heads": config.N_HEADS,
            "ffn_dim": config.FFN_DIM,
            "max_seq_len": config.MAX_SEQ_LEN,
            "tie_embeddings": config.TIE_EMBEDDINGS,
        },
    }

    if args.json:
        Path(args.json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    print("=== K2 VERİ DENETİMİ ===")
    print(f"Dosya: {totals['files']} | Belge: {totals['documents']:,} | "
          f"Karakter: {totals['characters']:,}")
    print(f"Token: train {totals['train_tokens']:,} / validation "
          f"{totals['validation_tokens']:,} (%{totals['validation_percent']})")
    print(f"Bozuk JSON satırı: {totals['broken_json_rows']} | "
          f"U+FFFD: {totals['u_fffd_documents']} | "
          f"Mojibake: {totals['mojibake_documents']} | Boş: {totals['empty_documents']}")
    print("\nKategori                 Belge  TrainTok  ValTok  Val%   Pay%   OrtTok  Min  Max")
    for name in categories:
        item = split[name]
        print(f"{name:<24} {item['train_documents'] + item['validation_documents']:>5}  "
              f"{item['train_tokens']:>8,}  {item['validation_tokens']:>6,}  "
              f"{item['validation_percent']:>5.2f}  {item['train_share_percent']:>5.2f}  "
              f"{item['tokens_per_document_avg']:>6.1f}  {item['tokens_per_document_min']:>3}  "
              f"{item['tokens_per_document_max']:>5}")
    print(f"\nSızıntı (grup): {leakage}")
    print(f"Tekrar: {json.dumps(result['duplicates'], ensure_ascii=False)}")
    print(f"\nQA: {json.dumps(result['qa_chat'], ensure_ascii=False, default=str)[:1600]}")
    print(f"\nKod: {json.dumps(result['coding_programming'], ensure_ascii=False, default=str)[:1200]}")
    print(f"\nEğitim: {json.dumps(result['training_strategy'], ensure_ascii=False, default=str)[:1200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
