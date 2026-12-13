"""Tam egitim oncesi SALT-OKUNUR veri ve validation denetimi.

Dosya, checkpoint veya veri DEGISTIRMEZ. Yalnizca:
  * gercek JSONL dosyalarini gercek tokenizer ile tarar,
  * CategoryDataset'in gercekte ne yukledigini olcer (mevcut cache yeniden kullanilir),
  * ayni validation pencerelerinde iki checkpoint'i karsilastirir,
  * veri kalitesi ve kapasite istatistikleri uretir.

Kullanim:
    python pre_training_audit.py --part data
    python pre_training_audit.py --part val
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "training"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRAIN_DIR))

import config  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from chat_format import (  # noqa: E402
    ChatFormatError,
    document_token_labels,
    is_chat_text,
    parse_chat_turns,
    eos_token_id as measured_eos,
)
from dataset import CategoryDataset  # noqa: E402

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
TURKISH_CHARS = set("çğıöşüÇĞİÖŞÜ")
TR_WORDS = {"ve", "bir", "bu", "için", "ile", "daha", "çok", "olarak", "gibi", "değil", "var", "yok"}
EN_WORDS = {"the", "of", "and", "is", "to", "in", "that", "for", "with", "this", "are", "be"}


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def pct(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def char_profile(texts):
    tr_chars = latin = digits = punct = cjk = cyr = arabic = broken = space = 0
    total = 0
    for text in texts:
        total += len(text)
        for ch in text:
            if ch.isspace():
                space += 1
            elif ch.isdigit():
                digits += 1
            elif CJK_RE.match(ch):
                cjk += 1
            elif CYRILLIC_RE.match(ch):
                cyr += 1
            elif ARABIC_RE.match(ch):
                arabic += 1
            elif ch.isalpha():
                if ch in TURKISH_CHARS:
                    tr_chars += 1
                    latin += 1
                elif ch.isascii():
                    latin += 1
            elif ch == "\ufffd":
                broken += 1
            elif not ch.isalnum():
                punct += 1
    return {
        "chars": total,
        "latin_letters": latin,
        "turkish_specific_letters": tr_chars,
        "digits": digits,
        "punctuation": punct,
        "whitespace": space,
        "cjk": cjk,
        "cyrillic": cyr,
        "arabic": arabic,
        "replacement_chars": broken,
        "digit_share": round(digits / total, 5) if total else 0.0,
        "punctuation_share": round(punct / total, 5) if total else 0.0,
        "cjk_share": round(cjk / total, 7) if total else 0.0,
    }


def language_hint(text: str) -> str:
    words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", text.casefold())
    if not words:
        return "other"
    tr = sum(1 for w in words if w in TR_WORDS or any(c in TURKISH_CHARS for c in w))
    en = sum(1 for w in words if w in EN_WORDS)
    if tr == 0 and en == 0:
        return "other"
    return "turkish" if tr >= en else "english"


def read_rows(path: Path):
    """(text, meta) — dataset.py ile ayni okuma kurallari."""
    return CategoryDataset._read_file_entries(path)


def scan_file(path: Path, tokenizer, eos_id: int, keep_examples=False, token_counter=None):
    started = time.time()
    texts = []
    assistant_answers = []
    assistant_turns = 0
    parse_fail = 0
    chat_docs = 0
    lang = collections.Counter()
    for text, _meta in read_rows(path):
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            continue
        texts.append(text)
    empty = 0
    total_rows = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            total_rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("text"), str) and not row["text"].strip():
                empty += 1
    dup = collections.Counter(normalized(t) for t in texts)
    duplicate_rows = sum(count - 1 for count in dup.values() if count > 1)

    chat_flags = [is_chat_text(t) for t in texts]
    chat_docs = sum(chat_flags)
    for text, is_chat in zip(texts, chat_flags):
        if not is_chat:
            continue
        try:
            turns = parse_chat_turns(text)
        except ChatFormatError:
            parse_fail += 1
            continue
        for turn in turns:
            if turn.role == "assistant":
                assistant_turns += 1
                assistant_answers.append(turn.body)

    # Gercek token sayilari (hizli toplu encode)
    raw_tokens = 0
    batch = 256
    for start in range(0, len(texts), batch):
        chunk = texts[start:start + batch]
        encodings = tokenizer.tokenizer.encode_batch(chunk)
        raw_tokens += sum(len(e.ids) for e in encodings)

    # Egitim token sayisi: sohbet belgesi -> her assistant turu icin bir EOS,
    # duz belge -> sona bir EOS. Formul, document_token_labels ile dogrulanir.
    train_tokens = raw_tokens + (assistant_turns if chat_docs else 0) + (len(texts) - chat_docs)
    sample_rows = texts[:30] + texts[-30:]
    mismatches = 0
    for text in sample_rows:
        ids, keep = document_token_labels(text, tokenizer, eos_id)
        predicted = len(tokenizer.encode(text)) + (0 if not is_chat_text(text) else
                                                  sum(1 for t in parse_chat_turns(text) if t.role == "assistant"))
        predicted += 0 if not is_chat_text(text) else 0
        # formul: raw + assistant turlari (sohbet) veya raw + 1 (duz)
        if is_chat_text(text):
            predicted = len(tokenizer.tokenizer.encode(text).ids) + sum(
                1 for t in parse_chat_turns(text) if t.role == "assistant")
        else:
            predicted = len(tokenizer.tokenizer.encode(text).ids) + 1
        if predicted != len(ids):
            mismatches += 1

    answers_dup = collections.Counter(normalized(a) for a in assistant_answers)
    answer_dups = sum(c - 1 for c in answers_dup.values() if c > 1)
    lengths = [len(a) for a in assistant_answers]

    char_stats = char_profile(texts)
    tr = en = other = 0
    for text in texts:
        hint = language_hint(text)
        if hint == "turkish":
            tr += 1
        elif hint == "english":
            en += 1
        else:
            other += 1

    if token_counter is not None:
        for start in range(0, len(texts), 256):
            for encoding in tokenizer.tokenizer.encode_batch(texts[start:start + 256]):
                token_counter.update(encoding.ids)

    return {
        "file": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "rows": total_rows,
        "documents": len(texts),
        "empty_text_rows": empty,
        "characters": char_stats["chars"],
        "tokens_raw": raw_tokens,
        "tokens_training": train_tokens,
        "chat_documents": chat_docs,
        "chat_parse_failures": parse_fail,
        "assistant_turns": assistant_turns,
        "assistant_answer_chars": {
            "count": len(lengths),
            "mean": round(statistics.mean(lengths), 2) if lengths else None,
            "median": pct(lengths, 0.5),
            "p10": pct(lengths, 0.1),
            "p90": pct(lengths, 0.9),
            "max": max(lengths) if lengths else None,
        },
        "duplicate_text_rows": duplicate_rows,
        "duplicate_assistant_answers": answer_dups,
        "language_documents": {"turkish": tr, "english": en, "other": other},
        "chars": char_stats,
        "train_token_formula_mismatches": mismatches,
        "seconds": round(time.time() - started, 1),
    }


def part_data(tokenizer, eos_id):
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    manifests = {
        "dataset.json": TRAIN_DIR / "dataset.json",
        "dataset_v2.json": TRAIN_DIR / "dataset_v2.json",
        "dataset_k3.json": TRAIN_DIR / "dataset_k3.json",
        "dataset_core.json": TRAIN_DIR / "dataset_core.json",
    }
    out["manifests"] = {}
    for name, path in manifests.items():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        entry = {"path": str(path.relative_to(ROOT)), "categories": {}}
        for cat, cat_entry in data["categories"].items():
            files = []
            for doc in cat_entry.get("documents", []):
                ref = doc.get("path") if isinstance(doc, dict) else None
                if not ref:
                    continue
                resolved = Path(ref)
                if not resolved.is_absolute():
                    resolved = path.parent / resolved
                files.append({
                    "manifest_path": ref,
                    "resolved": str(resolved.relative_to(ROOT)) if resolved.exists() else str(resolved),
                    "exists": resolved.exists(),
                    "manifest_document_count": doc.get("document_count"),
                    "split_hint": doc.get("split"),
                })
            entry["categories"][cat] = {"documents": files}
        out["manifests"][name] = entry

    # dataset_v2.json'un fiilen yuklenebilir olup olmadigi
    try:
        probe = CategoryDataset.from_json(
            TRAIN_DIR / "dataset_v2.json", tokenizer, config.MAX_SEQ_LEN,
            seed=42, validation_fraction=0.1, eos_token_id=eos_id,
            cache_dir=Path(tempfile.gettempdir()) / "eqx_audit_v2_probe")
        probe_summary = probe.summary()
        out["dataset_v2_probe"] = {
            "train_documents": probe_summary["train_documents"],
            "validation_documents": probe_summary["validation_documents"],
            "invalid_documents": probe.invalid_documents,
            "usable": bool(sum(probe_summary["train_documents"].values()))
            and bool(sum(probe_summary["validation_documents"].values())),
        }
    except Exception as error:  # noqa: BLE001
        out["dataset_v2_probe"] = {"usable": False, "error": f"{type(error).__name__}: {error}"}

    # Gercek dosyalarin taranmasi
    counter = collections.Counter()
    out["v1_files"] = []
    for cat, cat_entry in json.loads((TRAIN_DIR / "dataset.json").read_text(encoding="utf-8-sig"))["categories"].items():
        for doc in cat_entry["documents"]:
            path = TRAIN_DIR / doc["path"]
            if not path.is_file():
                out["v1_files"].append({"file": doc["path"], "missing": True})
                continue
            stats = scan_file(path, tokenizer, eos_id, token_counter=counter)
            stats["category"] = cat
            stats["manifest_document_count"] = doc.get("document_count")
            out["v1_files"].append(stats)

    out["data_v2_files"] = []
    for path in sorted((TRAIN_DIR / "data_v2").glob("*.jsonl")):
        stats = scan_file(path, tokenizer, eos_id)
        stats["category"] = path.stem
        # satir icindeki split alanlari
        splits = collections.Counter()
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    splits[json.loads(line).get("split", "<none>")] += 1
        stats["row_splits"] = dict(splits)
        out["data_v2_files"].append(stats)

    # En sik tokenlar (v1 korpusu)
    vocab = tokenizer.tokenizer
    top = []
    for token_id, count in counter.most_common(25):
        piece = vocab.id_to_token(token_id)
        top.append({"id": token_id, "token": piece, "count": count})
    out["v1_top_tokens"] = top

    def decode_many(ids):
        return [vocab.id_to_token(i) for i in ids]

    # Rakam/sembol agirlikli tokenlarin payi
    digitish = punctish = 0
    for token_id, count in counter.items():
        piece = vocab.id_to_token(token_id) or ""
        stripped = piece.replace("\u0120", "").strip()
        if stripped.isdigit():
            digitish += count
        elif stripped and not any(ch.isalnum() for ch in stripped):
            punctish += count
    total = sum(counter.values()) or 1
    out["v1_token_classes"] = {
        "total_tokens": total,
        "digit_only_share": round(digitish / total, 5),
        "punctuation_only_share": round(punctish / total, 5),
        "distinct_tokens": len(counter),
    }

    # CategoryDataset'in gercekte yukledigi veri (mevcut .rescue_cache yeniden kullanilir)
    started = time.time()
    dataset = CategoryDataset.from_json(
        TRAIN_DIR / "dataset.json", tokenizer, config.MAX_SEQ_LEN, seed=42,
        validation_fraction=0.1, cache_dir=TRAIN_DIR / ".rescue_cache", eos_token_id=eos_id)
    summary = dataset.summary()
    out["loaded_v1"] = summary
    out["loaded_v1"]["cache_metadata_status"] = dataset.cache_metadata_status
    out["loaded_v1"]["cache_reused"] = dataset.cache_metadata_status == "reused"
    out["loaded_v1"]["load_seconds"] = round(time.time() - started, 1)

    # Denetlenen (maskede keep=1) token sayilari: cache maskelerinden
    supervised = {"train": {}, "validation": {}}
    for split, pools in (("train", dataset.train), ("validation", dataset.validation)):
        for cat, docs in pools.items():
            kept = 0
            for doc in docs:
                mask = doc.masks()
                kept += int(mask.sum())
            supervised[split][cat] = kept
    out["supervised_tokens"] = supervised

    # Ornekleme denetimi: 200 adim x 8 mikro-batch x 2
    device = __import__("torch").device("cpu")
    dataset.reset_sampling_counts()
    windows = 0
    unique_prefix = set()
    unique_full = set()
    t0 = time.time()
    for _ in range(200):
        for _ in range(8):
            x, y, mask = dataset.sample_batch_masked(
                "train", 2, device, category_weights=config.TRAIN_CATEGORY_WEIGHTS,
                pin_memory=False, eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
            windows += x.shape[0]
            for row in x:
                key = tuple(int(v) for v in row[:24].tolist())
                unique_prefix.add(key)
            unique_full.add(hashlib.sha1(x.numpy().tobytes()).hexdigest())
    out["sampling_200_steps"] = {
        "windows": windows,
        "tokens_seen": windows * config.MAX_SEQ_LEN,
        "unique_first24": len(unique_prefix),
        "unique_windows": len(unique_full),
        "category_counts": dataset.sampling_summary()["counts"],
        "category_shares": dataset.sampling_summary()["shares"],
        "boundary_windows": dataset.train_boundary_windows,
        "seconds": round(time.time() - t0, 1),
    }
    train_tokens_total = sum(summary["train_tokens"].values())
    out["sampling_200_steps"]["epochs_of_train_split"] = round(
        windows * config.MAX_SEQ_LEN / max(1, train_tokens_total), 3)
    return out


def build_v2_validation_stream(tokenizer, eos_id, limit_docs=None):
    """data_v2 satirlarindaki split=validation belgelerinden sabit token akisi."""
    ids_all = []
    keep_all = []
    per_category = {}
    for path in sorted((TRAIN_DIR / "data_v2").glob("*.jsonl")):
        cat_ids = []
        cat_keep = []
        count = 0
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != "validation":
                    continue
                text = row.get("text") or ""
                if not text.strip():
                    continue
                ids, keep = document_token_labels(text, tokenizer, eos_id)
                cat_ids.extend(ids)
                cat_keep.extend(1 if k else 0 for k in keep)
                count += 1
                if limit_docs and count >= limit_docs:
                    break
        per_category[path.stem] = {"documents": count, "tokens": len(cat_ids),
                                   "supervised": int(sum(cat_keep))}
        ids_all.extend(cat_ids)
        keep_all.extend(cat_keep)
    return ids_all, keep_all, per_category


def make_windows(ids, keep, seq_len, windows):
    """Sabit, ust uste binmeyen pencereler."""
    import torch
    usable = (len(ids) - 1) // seq_len
    xs, ys, ms = [], [], []
    # Akis boyunca esit aralikli pencereler (alfabetik ilk kategorilere sapma yok)
    count = min(windows, usable)
    stride = max(1, usable // max(1, count))
    for index in range(count):
        start = index * stride * seq_len
        chunk = torch.tensor(ids[start:start + seq_len + 1], dtype=torch.long)
        mask = torch.tensor(keep[start:start + seq_len + 1], dtype=torch.bool)
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
        ms.append(mask[1:])
    return xs, ys, ms


def part_val(tokenizer, eos_id):
    import torch
    from torch.nn import functional as F
    from model.model import EquinoxAI

    out = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out["device"] = str(device)
    dataset = CategoryDataset.from_json(
        TRAIN_DIR / "dataset.json", tokenizer, config.MAX_SEQ_LEN, seed=42,
        validation_fraction=0.1, cache_dir=TRAIN_DIR / ".rescue_cache", eos_token_id=eos_id)
    out["v1_validation_documents"] = sum(len(v) for v in dataset.validation.values())
    out["v1_validation_tokens"] = sum(sum(d.token_count for d in docs)
                                      for docs in dataset.validation.values())

    def load(checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        weights = state.get("model") or state.get("model_state_dict")
        model = EquinoxAI(gradient_checkpointing=False)
        model.load_state_dict(weights, strict=True)
        model.to(device).eval()
        return model, state

    def loss_masked(model, xs, ys, ms, autocast=True):
        total = 0.0
        tokens = 0
        batch_means = []
        eos_total = eos_top1 = 0
        with torch.no_grad():
            for x, y, m in zip(xs, ys, ms):
                x = x.to(device)
                y = y.to(device)
                m = m.to(device)
                if not bool(m.any()):
                    continue
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=autocast and device.type == "cuda"):
                    logits = model(x.unsqueeze(0))
                logits = logits.float()
                target = y.unsqueeze(0).masked_fill(~m.unsqueeze(0), -100)
                flat_logits = logits.reshape(-1, logits.size(-1))
                loss = F.cross_entropy(flat_logits, target.reshape(-1), ignore_index=-100,
                                       reduction="sum")
                valid = int((target != -100).sum())
                total += float(loss)
                tokens += valid
                batch_means.append(float(loss) / max(1, valid))
                eos_pos = target == 248046
                if bool(eos_pos.any()):
                    sel = logits[eos_pos]
                    pred = sel.argmax(-1)
                    eos_total += int(eos_pos.sum())
                    eos_top1 += int((pred == 248046).sum())
        return {
            "loss_global_mean": total / max(1, tokens),
            "loss_batch_mean_avg": sum(batch_means) / max(1, len(batch_means)),
            "supervised_tokens": tokens,
            "eos_tokens": eos_total,
            "eos_top1": eos_top1 / eos_total if eos_total else None,
        }

    def loss_unmasked(model, xs, ys):
        total = 0.0
        tokens = 0
        with torch.no_grad():
            for x, y in zip(xs, ys):
                x = x.to(device)
                y = y.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    logits = model(x.unsqueeze(0))
                logits = logits.float()
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                       reduction="sum")
                total += float(loss)
                tokens += y.numel()
        return {"loss_global_mean": total / max(1, tokens), "tokens": tokens}

    checkpoints = {
        "equinoxai_v2_best.pt": TRAIN_DIR / "checkpoints" / "equinoxai_v2_best.pt",
        "rescue_v2_step200.pt": TRAIN_DIR / "checkpoints" / "rescue_v2_step200.pt",
        "equinoxai_v2_step300.pt": TRAIN_DIR / "checkpoints" / "equinoxai_v2_step300.pt",
    }

    # Tum degerlendirme kumelerini once kur (checkpoint yuklemeleri tekrarlanmasin).
    v1_sets = {}
    for window_count in (20, 24, 100):
        batches = dataset.validation_batches(window_count, 1)
        v1_sets[str(window_count)] = (
            [b[0][0] for b in batches], [b[1][0] for b in batches], [b[2][0] for b in batches])
        print(f"[v1 windows {window_count}] supervised="
              f"{int(sum(int(m.sum()) for m in v1_sets[str(window_count)][2]))}", file=sys.stderr, flush=True)

    v2_sets = {}
    for label, eos in (("eos_248046", 248046), ("eos_248044", 248044), ("eos_151645", 151645)):
        ids, keep, per_cat = build_v2_validation_stream(tokenizer, eos)
        xs, ys, ms = make_windows(ids, keep, config.MAX_SEQ_LEN, 60)
        v2_sets[label] = {"xs": xs, "ys": ys, "ms": ms,
                          "meta": {"eos": eos, "tokens": len(ids),
                                   "supervised": int(sum(keep)), "windows": len(xs),
                                   "per_category": per_cat}}
        print(f"[v2 {label}] tokens={len(ids)} windows={len(xs)}", file=sys.stderr, flush=True)

    out["v1_validation"] = {}
    out["data_v2_validation"] = {}
    for name, path in checkpoints.items():
        print(f"[loading {name}]", file=sys.stderr, flush=True)
        model, _state = load(path)
        for window_count, (xs, ys, ms) in v1_sets.items():
            out["v1_validation"].setdefault(window_count, {
                "windows": int(window_count),
                "supervised_tokens": int(sum(int(m.sum()) for m in ms))})
            entry = loss_masked(model, xs, ys, ms)
            entry["unmasked"] = loss_unmasked(model, xs, ys)
            out["v1_validation"][window_count][name] = entry
        for label, payload in v2_sets.items():
            out["data_v2_validation"].setdefault(label, dict(payload["meta"]))
            entry = loss_masked(model, payload["xs"], payload["ys"], payload["ms"])
            entry["unmasked"] = loss_unmasked(model, payload["xs"], payload["ys"])
            out["data_v2_validation"][label][name] = entry
        del model
        torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["data", "val", "all"], default="all")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    tokenizer = EquinoxaiTokenizer()
    eos_id = measured_eos(tokenizer)
    result = {"eos_token_id": eos_id, "max_seq_len": config.MAX_SEQ_LEN,
              "validation_fraction": config.VALIDATION_FRACTION if hasattr(config, "VALIDATION_FRACTION") else 0.1,
              "eval_batches_config": config.EVAL_BATCHES,
              "category_weights": config.TRAIN_CATEGORY_WEIGHTS}
    if args.part in {"data", "all"}:
        result["data"] = part_data(tokenizer, eos_id)
    if args.part in {"val", "all"}:
        result["val"] = part_val(tokenizer, eos_id)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    target = Path(args.out) if args.out else Path(tempfile.gettempdir()) / "eqx_pre_training_audit.json"
    target.write_text(text, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))
    print(f"\n[wrote] {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
