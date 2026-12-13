"""EquinoxAI 1.0 — DERIN KOK NEDEN ANALIZI (salt-okunur).

Hicbir agirlik, checkpoint, dataset, config veya tokenizer dosyasi yazmaz.
Yalnizca okur, olcer ve JSON + Markdown raporu uretir.

    python training/core_fix/root_cause.py
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "core_fix"))
sys.path.insert(0, str(ROOT / "tests" / "generation"))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CKPT_DIR = ROOT / "training" / "checkpoints"
MANIFEST = ROOT / "training" / "dataset_core.json"
OUT = ROOT / "training" / "core_fix" / "reports" / "root_cause.json"
TARGET = CKPT_DIR / "equinoxai_core_chat_best.pt"

REPORT_SHA_EXPECTED = {
    "stageB_report": "8241cbcc5f1365f81adfc94794988960ae33bd760e99d245a826bf33eeec876c",
    "stageB_disk": "6db31d0a60e055a9da8ed592fb3e674e17c771351f7fc3a6d4d9d7ebee5734a7",
}

QUESTIONS = [
    "Selam",
    "Türkiye'nin başkenti neresidir?",
    "Bir yılda kaç ay vardır?",
    "Python'da iki sayıyı toplayan fonksiyon yaz.",
    "Su molekülünün formülü nedir?",
]

TOKENIZER_SAMPLES = [
    "Selam, nasılsın?",
    "Türkiye'nin başkenti Ankara'dır.",
    "25 × 48 = 1200",
    "def topla(a, b): return a + b",
    "Su molekülünün formülü H2O'dur.",
    "The cat is sleeping under the table.",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path: Path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    missing, unexpected = model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


# ---------------------------------------------------------------- 1. ckpt


def checkpoint_section(device, tokenizer):
    files = sorted(CKPT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    rows = []
    for path in files:
        entry = {
            "file": path.name,
            "size": path.stat().st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime)),
        }
        if path.stat().st_size > 1.6e9:  # 248K vocab ckpt
            try:
                state = torch.load(path, map_location="cpu", weights_only=False)
                entry.update({
                    "sha256": sha256_file(path),
                    "step": state.get("step"),
                    "optimizer_step": state.get("optimizer_step"),
                    "scheduler_total_steps": state.get("scheduler_total_steps"),
                    "best_macro_val_loss": state.get("best_macro_val_loss"),
                    "macro_val_loss": state.get("macro_val_loss"),
                    "has_optimizer": isinstance(state.get("optimizer"), dict),
                    "has_scheduler": state.get("scheduler") is not None,
                    "has_scaler": state.get("scaler") is not None,
                    "has_rng": state.get("rng") is not None,
                    "config": state.get("config"),
                    "embedding_shape": list(state["model"]["embedding.weight"].shape),
                    "lm_head_is_embedding": (
                        state["model"]["lm_head.weight"].data_ptr()
                        == state["model"]["embedding.weight"].data_ptr()
                    ),
                })
                del state
            except Exception as exc:  # noqa: BLE001
                entry["error"] = repr(exc)
        rows.append(entry)

    # chat.py gercekten hangi dosyayi yukluyor?
    import chat  # noqa: E402
    default = Path(chat.DEFAULT_CHECKPOINT)
    chat_default = {
        "path": str(default),
        "sha256": sha256_file(default),
        "size": default.stat().st_size,
        "step": torch.load(default, map_location="cpu", weights_only=False).get("step"),
    }

    # raporlardaki kimliklerle karsilastir
    report_ids = {}
    for name in ("eval_core1000.json", "eval_corebest.json", "eval_core2.json", "eval_stageB.json"):
        path = ROOT / "training" / "core_fix" / "reports" / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            report_ids[name] = {
                "checkpoint": data.get("checkpoint"),
                "sha256": data.get("sha256"),
                "step": data.get("step"),
                "macro": (data.get("metrics") or {}).get("macro_loss"),
            }

    # tokenizer <-> checkpoint uyumu
    vocab = tokenizer.tokenizer.get_vocab_size()
    compat = []
    for row in rows:
        if "embedding_shape" in row:
            compat.append({
                "file": row["file"],
                "embedding_vocab": row["embedding_shape"][0],
                "tokenizer_vocab": vocab,
                "match": row["embedding_shape"][0] == vocab,
            })

    return {
        "all_checkpoints": rows,
        "chat_py_default": chat_default,
        "report_identities": report_ids,
        "report_expected_sha": REPORT_SHA_EXPECTED,
        "tokenizer_vocab": vocab,
        "vocab_compat": compat,
        "latest_mtime": rows[0]["file"] if rows else None,
    }


# ------------------------------------------------------------- 2. dataset


def iter_documents(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    base = manifest_path.resolve().parent
    for category, entry in manifest["categories"].items():
        for source in entry.get("documents", []):
            path = base / source["path"]
            if path.suffix.lower() not in {".jsonl", ".ndjson"}:
                continue
            with path.open("r", encoding="utf-8-sig") as handle:
                for line_no, line in enumerate(handle, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        yield category, str(path), line_no, None, "json_error"
                        continue
                    text = payload.get("text")
                    if not isinstance(text, str):
                        yield category, str(path), line_no, None, "no_text"
                        continue
                    yield category, str(path), line_no, text, None


def dataset_section(tokenizer):
    eos = chat_format.eos_token_id(tokenizer)
    stats = {}
    issues = Counter()
    issue_examples = []
    seen_hashes = {}
    duplicates = []
    shingles = {}
    near_dups = []
    lengths = {}
    assistant_tokens_total = 0
    user_tokens_total = 0
    text_tokens_total = 0
    chat_docs = 0
    plain_docs = 0

    for category, path, line_no, text, error in iter_documents(MANIFEST):
        row = stats.setdefault(category, {
            "documents": 0, "tokens": 0, "supervised_tokens": 0,
            "chat_documents": 0, "plain_documents": 0,
            "assistant_tokens": 0, "user_tokens": 0,
        })
        if error:
            issues[error] += 1
            if len(issue_examples) < 12:
                issue_examples.append({"category": category, "file": Path(path).name,
                                       "line": line_no, "issue": error})
            continue
        if not text.strip():
            issues["empty_text"] += 1
            continue
        try:
            ids, keep = chat_format.document_token_labels(text, tokenizer, eos)
        except chat_format.ChatFormatError as exc:
            issues["chat_format_error"] += 1
            if len(issue_examples) < 12:
                issue_examples.append({"category": category, "file": Path(path).name,
                                       "line": line_no, "issue": f"format: {exc}"})
            continue
        row["documents"] += 1
        text_tokens_total += len(ids)
        row["tokens"] += len(ids)
        sup = sum(1 for k in keep if k)
        row["supervised_tokens"] += sup
        lengths.setdefault(category, []).append(len(ids))

        if chat_format.is_chat_text(text):
            row["chat_documents"] += 1
            chat_docs += 1
            turns = chat_format.parse_chat_turns(text)
            for turn in turns:
                n = len(tokenizer.encode(turn.body))
                if turn.role == "assistant":
                    row["assistant_tokens"] += n
                    assistant_tokens_total += n
                else:
                    row["user_tokens"] += n
                    user_tokens_total += n
        else:
            row["plain_documents"] += 1
            plain_docs += 1

        normal = " ".join(text.split())
        h = hashlib.sha1(normal.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            duplicates.append({"category": category, "file": Path(path).name,
                               "line": line_no, "of": seen_hashes[h],
                               "chars": len(normal)})
        else:
            seen_hashes[h] = f"{Path(path).name}:{line_no}"
        if len(normal) > 80:
            key = frozenset(normal.lower().split()[:40])
            for other_key, other in list(shingles.get(category, {}).items())[:400]:
                inter = len(key & other_key)
                union = len(key | other_key) or 1
                if inter / union > 0.85:
                    near_dups.append({"category": category, "file": Path(path).name,
                                      "line": line_no, "of": other, "jaccard": round(inter / union, 3)})
                    break
            else:
                shingles.setdefault(category, {})[key] = f"{Path(path).name}:{line_no}"

    total = {
        "tokens": text_tokens_total,
        "supervised_tokens": sum(r["supervised_tokens"] for r in stats.values()),
        "chat_tokens": sum(r["tokens"] for r in stats.values() if r["chat_documents"]),
        "assistant_tokens": assistant_tokens_total,
        "user_tokens": user_tokens_total,
        "chat_documents": chat_docs,
        "plain_documents": plain_docs,
    }
    for category, row in stats.items():
        row["share_of_tokens"] = round(row["tokens"] / total["tokens"], 4) if total["tokens"] else 0
        row["supervised_ratio"] = round(row["supervised_tokens"] / row["tokens"], 4) if row["tokens"] else 0
        vals = lengths.get(category, [])
        row["mean_length"] = round(statistics.mean(vals), 1) if vals else 0
        row["median_length"] = statistics.median(vals) if vals else 0
        row["max_length"] = max(vals) if vals else 0
        row["over_1024_tokens"] = sum(1 for v in vals if v > 1024)

    # qa_chat icindeki assistant/user orani
    qa = stats.get("qa_chat", {})
    qa_ratio = round(qa.get("assistant_tokens", 0) / max(1, qa.get("assistant_tokens", 0) + qa.get("user_tokens", 0)), 4)

    # etkin ornekleme: agirlik * toplam token -> her adimda gorulen tahmini token
    weights = config.TRAIN_CATEGORY_WEIGHTS
    effective = {
        name: {
            "weight": weights.get(name, 0),
            "raw_tokens": stats.get(name, {}).get("tokens", 0),
            "weighted_share_of_sampling": weights.get(name, 0),
            "weight_over_natural_share": round(
                (weights.get(name, 0) / (stats.get(name, {}).get("tokens", 0) / max(1, total["tokens"]))), 2
            ) if stats.get(name, {}).get("tokens") else None,
        }
        for name in stats
    }

    return {
        "total": total,
        "per_category": stats,
        "qa_assistant_share_of_chat_tokens": qa_ratio,
        "exact_duplicates": duplicates[:10],
        "exact_duplicate_count": len(duplicates),
        "near_duplicate_count": len(near_dups),
        "near_duplicates": near_dups[:5],
        "issues": dict(issues),
        "issue_examples": issue_examples,
        "effective_sampling": effective,
    }


# ----------------------------------------------------------- 3. tokenizer


def tokenizer_section(tokenizer):
    rows = []
    for text in TOKENIZER_SAMPLES:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        pieces = [tokenizer.decode([i]) for i in ids]
        unknown_like = [p for p in pieces if "\ufffd" in p]
        rows.append({
            "text": text,
            "ids": ids,
            "count": len(ids),
            "pieces": pieces,
            "decoded": decoded,
            "roundtrip": decoded == text,
            "has_replacement_char": "\ufffd" in decoded,
            "unknown_pieces": unknown_like,
            "bytes_per_token": round(len(text.encode("utf-8")) / len(ids), 2),
        })
    # Turkce/ascii karsilastirmasi: ayni anlam, farkli yazim
    pairs = [
        ("Türkiye'nin başkenti Ankara'dır.", "Turkiye'nin baskenti Ankara'dir."),
        ("çğıöşü ÇĞİÖŞÜ", "cgiosu CGIOSU"),
    ]
    pair_rows = []
    for a, b in pairs:
        pair_rows.append({
            "turkish": a, "turkish_tokens": len(tokenizer.encode(a)),
            "ascii": b, "ascii_tokens": len(tokenizer.encode(b)),
        })
    return {
        "fingerprint": tokenizer.fingerprint(),
        "special_ids": {
            name: tokenizer.tokenizer.token_to_id(name)
            for name in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
        },
        "samples": rows,
        "turkish_vs_ascii": pair_rows,
    }


# ---------------------------------------------------- 4. format & masking


def format_section(tokenizer):
    demo = "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba! Nasılsın?"
    ids, keep = chat_format.chat_token_labels(demo, tokenizer, chat_format.eos_token_id(tokenizer))
    rows = [{"id": i, "token": tokenizer.decode([i]), "keep": bool(k)}
            for i, k in zip(ids, keep)]
    prompt_ids, prompt = chat_format.encode_prompt(tokenizer, [], "Merhaba.", 900)
    training_ids = tokenizer.encode(demo)
    eos = chat_format.eos_token_id(tokenizer)

    # chat.py'nin modele verdigi ilk tokenlar
    ids_from_chat = tokenizer.encode(chat_format.build_prompt([], "Merhaba."))
    return {
        "training_text": demo,
        "inference_prompt": prompt,
        "inference_prefix_of_training": demo.startswith(prompt),
        "inference_ids": prompt_ids,
        "inference_decoded": tokenizer.decode(prompt_ids),
        "first_ids": prompt_ids[:6],
        "first_tokens": [tokenizer.decode([i]) for i in prompt_ids[:6]],
        "starts_with_bos": bool(prompt_ids and prompt_ids[0] == tokenizer.tokenizer.token_to_id("<|im_start|>")),
        "starts_with_pad": bool(prompt_ids and prompt_ids[0] == tokenizer.tokenizer.token_to_id("<|endoftext|>")),
        "prompt_ends_with_space": prompt.endswith(" "),
        "length": len(prompt_ids),
        "training_prefix_matches": training_ids[:len(prompt_ids)] == prompt_ids,
        "mask": {
            "tokens": rows,
            "keep_count": sum(1 for k in keep if k),
            "total": len(ids),
            "kept_text": tokenizer.decode([i for i, k in zip(ids, keep) if k]),
            "masked_text": tokenizer.decode([i for i, k in zip(ids, keep) if not k]),
        },
        "eos": {
            "id": eos,
            "appears_in_prompt": eos in prompt_ids,
            "target_tail_ids": ids[-3:],
            "chat_py_prompt_matches_encode_prompt": ids_from_chat == prompt_ids,
        },
        "pad_usage": "PAD (=<|endoftext|>) yalnizca padding icin; loss maskesi -100 ile devre disi.",
    }


# ------------------------------------------------------ 5. conditioning


@torch.inference_mode()
def first_token_stats(model, tokenizer, prompts, device, top_n=10):
    eos = chat_format.eos_token_id(tokenizer)
    vectors = []
    rows = []
    for question in prompts:
        ids, _ = chat_format.encode_prompt(tokenizer, [], question, 900)
        tensor = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                            enabled=device.type == "cuda"):
            logits = model(tensor)[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
        top = torch.topk(probs, top_n)
        rows.append({
            "question": question,
            "prompt_tokens": len(ids),
            "entropy_nats": round(entropy, 4),
            "max_prob": round(float(top.values[0]), 6),
            "top10": [
                {"id": int(i), "token": tokenizer.decode([int(i)]),
                 "prob": round(float(p), 6)}
                for p, i in zip(top.values.tolist(), top.indices.tolist())
            ],
            "eos_prob": round(float(probs[eos]), 6) if eos is not None else None,
        })
        vectors.append(F.normalize(logits, dim=-1))

    matrix = []
    for i, a in enumerate(vectors):
        row = []
        for j, b in enumerate(vectors):
            row.append(round(float(torch.dot(a, b)), 6))
        matrix.append(row)
    off_diag = [matrix[i][j] for i in range(len(matrix)) for j in range(len(matrix)) if i != j]
    return {
        "per_prompt": rows,
        "cosine_matrix": matrix,
        "questions": prompts,
        "offdiag_mean": round(statistics.mean(off_diag), 6),
        "offdiag_min": round(min(off_diag), 6),
        "offdiag_max": round(max(off_diag), 6),
    }


# --------------------------------------------------------- 6. parameters


def parameter_section(model):
    groups = Counter()
    params = Counter()
    for name, p in model.named_parameters():
        n = p.numel()
        params[name] = n
        if name.startswith("embedding"):
            groups["embedding"] += n
        elif "attention" in name or ".qkv" in name or "output_projection" in name:
            groups["attention"] += n
        elif "feed_forward" in name:
            groups["feed_forward"] += n
        elif "layer_norm" in name or "norm" in name:
            groups["normalization"] += n
        elif name.startswith("lm_head"):
            groups["output_head"] += n
        else:
            groups["other"] += n
    total = sum(params.values())
    embedding = params.get("embedding.weight", 0)
    return {
        "total": total,
        "groups": dict(groups),
        "group_shares": {k: round(v / total, 4) for k, v in groups.items()},
        "embedding_tokens": embedding / config.D_MODEL,
        "transformer_body": total - embedding,
        "transformer_body_share": round((total - embedding) / total, 4),
        "tied_head": config.TIE_EMBEDDINGS,
        "softmax": {
            "vocab": config.VOCAB_SIZE,
            "d_model": config.D_MODEL,
            "uniform_cross_entropy_nats": round(math.log(config.VOCAB_SIZE), 4),
            "observed_val_loss_nats": None,
            "note": "Her adimda 248.077 sinif uzerinde softmax; egitim sinyali vocab boyutuyla seyrelir.",
        },
    }


# -------------------------------------------------------- 7. decoding


def greedy_generate(model, tokenizer, ids, max_new_tokens, device):
    eos = chat_format.eos_token_id(tokenizer)
    token_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out = token_ids
    for _ in range(max_new_tokens):
        with torch.inference_mode():
            with torch.autocast(device_type=device.type,
                                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                                enabled=device.type == "cuda"):
                logits = model(out[:, -config.MAX_SEQ_LEN:])[:, -1, :].float()
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        out = torch.cat((out, nxt), dim=1)
        if eos is not None and int(nxt[0, 0]) == eos:
            break
    return out[0, token_ids.size(1):].tolist()


def repeat_rate(token_ids, n=4):
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return round(1 - len(set(grams)) / len(grams), 4)


def decoding_section(model, tokenizer, device):
    variants = [
        ("current_T0.8_k40", dict(temperature=0.8, top_k=40)),
        ("greedy", None),
        ("T0.5_k40", dict(temperature=0.5, top_k=40)),
        ("T1.0_k40", dict(temperature=1.0, top_k=40)),
        ("T0.8_k20", dict(temperature=0.8, top_k=20)),
        ("T0.8_k40", dict(temperature=0.8, top_k=40)),
        ("T0.8_no_topk", dict(temperature=0.8, top_k=0)),
    ]
    results = {}
    for name, settings in variants:
        per_question = []
        for question in QUESTIONS:
            ids, prompt = chat_format.encode_prompt(tokenizer, [], question, 900)
            torch.manual_seed(1234)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(1234)
            started = time.perf_counter()
            if settings is None:
                new_ids = greedy_generate(model, tokenizer, ids, 80, device)
            else:
                with torch.inference_mode():
                    out = model.generate(
                        torch.tensor([ids], dtype=torch.long, device=device),
                        max_new_tokens=80,
                        temperature=settings["temperature"],
                        top_k=(settings["top_k"] or None),
                        eos_token_id=chat_format.eos_token_id(tokenizer),
                    )
                new_ids = out[0, len(ids):].tolist()
            text = tokenizer.decode(new_ids).strip()
            per_question.append({
                "question": question,
                "text": text,
                "tokens": len(new_ids),
                "eos": bool(new_ids and new_ids[-1] == chat_format.eos_token_id(tokenizer)),
                "repeat4": repeat_rate(new_ids),
                "digit_share": round(sum(c.isdigit() for c in text) / max(1, len(text)), 4),
                "seconds": round(time.perf_counter() - started, 3),
            })
        results[name] = {
            "settings": settings or {"greedy": True},
            "mean_repeat4": round(statistics.mean(r["repeat4"] for r in per_question), 4),
            "mean_digit_share": round(statistics.mean(r["digit_share"] for r in per_question), 4),
            "eos_hits": sum(1 for r in per_question if r["eos"]),
            "results": per_question,
        }
        print(f"[decoding] {name}: repeat={results[name]['mean_repeat4']} "
              f"digits={results[name]['mean_digit_share']} eos={results[name]['eos_hits']}/5")
    # ayni soruya farkli ayarlarla verilen cevaplarin cesitliligi
    diversity = []
    for index, question in enumerate(QUESTIONS):
        texts = {name: results[name]["results"][index]["text"] for name in results}
        unique = len(set(texts.values()))
        diversity.append({"question": question, "unique_outputs": unique, "of": len(texts)})
    return {"variants": results, "cross_variant_diversity": diversity}


# ------------------------------------------------------------------ main


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()

    print("[1/7] checkpoint dogrulama...", flush=True)
    ckpt = checkpoint_section(device, tokenizer)

    print("[2/7] dataset analizi...", flush=True)
    dataset = dataset_section(tokenizer)

    print("[3/7] tokenizer...", flush=True)
    tok = tokenizer_section(tokenizer)

    print("[4/7] format ve maske...", flush=True)
    fmt = format_section(tokenizer)

    print("[5/7] model yukleniyor...", flush=True)
    model, state = load_model(TARGET, device)

    print("[6/7] soruya kosullama...", flush=True)
    cond = first_token_stats(model, tokenizer, QUESTIONS, device)
    print(f"      offdiag cos ortalama={cond['offdiag_mean']} "
          f"min={cond['offdiag_min']} max={cond['offdiag_max']}")

    print("[7/7] mimari + decoding...", flush=True)
    params = parameter_section(model)
    params["softmax"]["observed_val_loss_nats"] = round(float(state.get("best_macro_val_loss", 0)), 4)
    decoding = decoding_section(model, tokenizer, device)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "checkpoint": ckpt,
        "dataset": dataset,
        "tokenizer": tok,
        "format": fmt,
        "conditioning": cond,
        "parameters": params,
        "decoding": decoding,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[root_cause] yazildi: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
