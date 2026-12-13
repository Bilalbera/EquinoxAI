"""K3 failure analysis — salt okunur olcumler.

Bu betik hicbir sey egitmez, checkpoint yazmaz, model agirliklarini degistirmez.
Yalnizca:

  * korpus/kategori token dagilimi, sayisal token orani, sohbet orani, EOS konumu
  * tokenizer ozel token ID'leri, Turkce kelime ve sayi parcalanmasi
  * input/target kaymasi, EOS-boundary orani, loss maskesi (yok)
  * checkpoint model: tied weights, norm, residual, logit dagilimi, ilk 30 token
  * egitim gecmisi (log/stage JSON'lari)

Cikti: training/k3_prep/k3_failure_analysis.json
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CKPT = ROOT / "training" / "checkpoints" / "equinoxai_k3_refined.pt"
DATA = ROOT / "training" / "dataset.json"
OUT = ROOT / "training" / "k3_prep" / "k3_failure_analysis.json"


def special_tokens(tok):
    t = tok.tokenizer
    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>",
             "<|object_ref_start|>", "<|vision_start|>", "<tool_call>"]
    out = {name: t.token_to_id(name) for name in names}
    out["vocab_size"] = t.get_vocab_size()
    cfg = json.loads((ROOT / "tokenizer" / "tokenizer_config.json")
                     .read_text(encoding="utf-8-sig"))
    out["eos_token_config"] = cfg.get("eos_token")
    out["pad_token_config"] = cfg.get("pad_token")
    out["unk_token_config"] = cfg.get("unk_token")
    out["model_class"] = cfg.get("tokenizer_class")
    out["eos_token_attr"] = t.token_to_id(cfg["eos_token"]) if cfg.get("eos_token") else None
    out["pad_token_attr"] = t.token_to_id(cfg["pad_token"]) if cfg.get("pad_token") else None
    out["unk_token_attr"] = t.token_to_id(cfg["unk_token"]) if cfg.get("unk_token") else None
    return out


def pieces_of(tok, ids):
    return [tok.tokenizer.id_to_token(i) for i in ids]


def render_ids(tok, text):
    ids = tok.encode(text)
    return {"text": text, "ids": ids, "pieces": pieces_of(tok, ids),
            "n": len(ids)}


def tokenizer_probe(tok):
    words = ["Merhaba", "nasılsın", "Türkiye'nin", "bilgisayar", "yapay zekâ",
             "Kullanıcı", "EquinoxAI", "matematik", "programlama"]
    numbers = ["25", "144", "800", "%25", "1000000", "1234567890", "3,14", "2026"]
    return {
        "special": special_tokens(tok),
        "prefixes": [render_ids(tok, chat_format.USER_PREFIX),
                     render_ids(tok, chat_format.ASSISTANT_PREFIX),
                     render_ids(tok, "\n" + chat_format.ASSISTANT_PREFIX)],
        "turkish_words": [render_ids(tok, w) for w in words],
        "numbers": [render_ids(tok, n) for n in numbers],
        "eos_roundtrip": render_ids(tok, "<|im_end|>"),
    }


def iter_docs():
    """dataset.json icindeki tum belgeleri (kategori, metin, meta) uretir."""
    data = json.loads(DATA.read_text(encoding="utf-8-sig"))
    base = DATA.parent
    for category, entry in data["categories"].items():
        for source in entry.get("documents", []):
            path = Path(source["path"])
            if not path.is_absolute():
                path = base / path
            with path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if isinstance(row, dict) and isinstance(row.get("text"), str):
                        yield category, row["text"], row


def corpus_analysis(tok):
    eos_id = chat_format.eos_token_id(tok)
    id_to_token = tok.tokenizer.id_to_token
    per_cat = {}
    total_tokens = total_digits = total_eos = total_docs = 0
    vocab_counts = Counter()
    turkish_chars = set("çğıöşüÇĞİÖŞÜ")
    chat_docs = chat_tokens = 0
    chat_user_tokens = chat_assistant_tokens = 0

    for category, text, row in iter_docs():
        ids = tok.encode(text)
        stats = per_cat.setdefault(category, {
            "documents": 0, "tokens": 0, "digit_tokens": 0, "digit_bearing": 0,
            "eos": 0, "turkish_letters": 0, "letters": 0,
            "chat_docs": 0, "chat_tokens": 0, "numeric_heavy_tokens": 0})
        stats["documents"] += 1
        stats["tokens"] += len(ids)
        total_docs += 1
        total_tokens += len(ids)
        if eos_id is not None:
            stats["eos"] += 1
            total_eos += 1
        letters = [ch for ch in text if ch.isalpha()]
        stats["letters"] += len(letters)
        stats["turkish_letters"] += sum(1 for ch in letters if ch in turkish_chars)
        for tid in ids:
            vocab_counts[tid] += 1
            piece = id_to_token(tid) or ""
            if piece.strip().isdigit():
                stats["digit_tokens"] += 1
                total_digits += 1
            if any(ch.isdigit() for ch in piece):
                stats["digit_bearing"] += 1
        is_chat = chat_format.USER_PREFIX in text and chat_format.ASSISTANT_PREFIX in text
        if is_chat:
            stats["chat_docs"] += 1
            stats["chat_tokens"] += len(ids)
            chat_docs += 1
            chat_tokens += len(ids)
            for line in text.splitlines():
                if not line.strip():
                    continue
                if line.startswith(chat_format.USER_PREFIX):
                    chat_user_tokens += len(tok.encode(line))
                elif line.startswith(chat_format.ASSISTANT_PREFIX):
                    chat_assistant_tokens += len(tok.encode(line))

    for cat, s in per_cat.items():
        s["token_share"] = round(s["tokens"] / total_tokens, 6)
        s["digit_share"] = round(s["digit_tokens"] / max(1, s["tokens"]), 6)
        s["digit_bearing_share"] = round(s["digit_bearing"] / max(1, s["tokens"]), 6)
        s["turkish_letter_share"] = round(s["turkish_letters"] / max(1, s["letters"]), 6)

    seen = len(vocab_counts)
    rare = sum(1 for c in vocab_counts.values() if c < 10)
    return {
        "total_documents": total_docs,
        "total_tokens_no_eos": total_tokens,
        "total_eos": total_eos,
        "total_tokens_with_eos": total_tokens + total_eos,
        "digit_token_share": round(total_digits / max(1, total_tokens), 6),
        "per_category": per_cat,
        "chat": {
            "documents": chat_docs,
            "tokens": chat_tokens,
            "token_share": round(chat_tokens / max(1, total_tokens), 6),
            "user_line_tokens": chat_user_tokens,
            "assistant_line_tokens": chat_assistant_tokens,
            "assistant_share_of_chat": round(chat_assistant_tokens /
                                             max(1, chat_user_tokens + chat_assistant_tokens), 4),
        },
        "vocab": {
            "size": tok.tokenizer.get_vocab_size(),
            "ids_seen": seen,
            "ids_unseen": tok.tokenizer.get_vocab_size() - seen,
            "ids_seen_lt_10": rare,
            "seen_share": round(seen / tok.tokenizer.get_vocab_size(), 4),
            "top_20": [(id_to_token(i), c) for i, c in vocab_counts.most_common(20)],
        },
    }


def dataset_split_analysis(tok):
    eos_id = chat_format.eos_token_id(tok)
    cache = Path(tempfile.mkdtemp(prefix="k3fail_cache_"))
    ds = CategoryDataset.from_json(DATA, tok, config.MAX_SEQ_LEN, seed=42,
                                   validation_fraction=0.1, cache_dir=cache,
                                   eos_token_id=eos_id,
                                   manifest_dir=DATA.parent)
    summary = ds.summary()

    # Training window ornekleri uzerinden EOS-boundary ve kayma olcumu.
    train_end_eos = train_contains_eos = 0
    samples = 2000
    shift_ok = True
    eos_target_tokens = 0
    total_target_tokens = 0
    for _ in range(samples):
        x, y = ds.sample_batch("train", 1, torch.device("cpu"),
                               category_weights=config.TRAIN_CATEGORY_WEIGHTS,
                               pin_memory=False,
                               eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
        if eos_id is not None:
            if int(y[0, -1]) == eos_id:
                train_end_eos += 1
            if bool((y == eos_id).any()):
                train_contains_eos += 1
            eos_target_tokens += int((y == eos_id).sum())
        total_target_tokens += y.numel()
        if not torch.equal(x[0, 1:], y[0, :-1]):
            shift_ok = False

    # Validation: boundary ornekleme yok.
    val_end_eos = 0
    for _ in range(500):
        x, y = ds.sample_batch("validation", 1, torch.device("cpu"), pin_memory=False)
        if eos_id is not None and int(y[0, -1]) == eos_id:
            val_end_eos += 1

    # Ornek bir egitim penceresini coz (kanit).
    x, y = ds.sample_batch("train", 1, torch.device("cpu"),
                           category_weights=config.TRAIN_CATEGORY_WEIGHTS,
                           pin_memory=False,
                           eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
    decoded = tok.decode(x[0].tolist())

    return {
        "summary": summary,
        "train_sampling": ds.sampling_summary(),
        "train_boundary_windows_total": ds.train_boundary_windows,
        "train_window_measure": {
            "samples": samples,
            "end_with_eos": train_end_eos,
            "end_with_eos_rate": round(train_end_eos / samples, 4),
            "contains_eos": train_contains_eos,
            "contains_eos_rate": round(train_contains_eos / samples, 4),
            "eos_target_share": round(eos_target_tokens / max(1, total_target_tokens), 6),
        },
        "validation_window_measure": {
            "samples": 500,
            "end_with_eos": val_end_eos,
            "end_with_eos_rate": round(val_end_eos / 500, 4),
        },
        "shift_correct": shift_ok,
        "sample_window_head": decoded[:400],
        "sample_window_tail": decoded[-200:],
    }


def model_analysis(tok):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = EquinoxAI().to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    emb = model.embedding.weight
    tied = model.lm_head.weight is emb
    norms = sorted({type(m).__name__ for m in model.modules()
                    if "Norm" in type(m).__name__})
    params = sum(p.numel() for p in model.parameters())

    prompt = chat_format.build_prompt([], "Merhaba, nasılsın?")
    ids = tok.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        logits = model(input_ids)[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)
    entropy = float(-(probs * torch.log(probs + 1e-12)).sum())
    top20 = torch.topk(probs, 20)
    eos_id = chat_format.eos_token_id(tok)
    eos_prob = float(probs[eos_id]) if eos_id is not None else None
    eos_rank = int((probs > probs[eos_id]).sum()) + 1 if eos_id is not None else None

    def piece(tid):
        return tok.tokenizer.id_to_token(int(tid))

    # Ilk 30 greedy token: her adimda top-1, olasilik, entropi.
    steps = []
    seq = list(ids)
    with torch.inference_mode():
        for _ in range(30):
            inp = torch.tensor([seq[-config.MAX_SEQ_LEN:]], dtype=torch.long, device=device)
            lg = model(inp)[0, -1, :].float()
            pr = torch.softmax(lg, dim=-1)
            top1 = int(torch.argmax(pr))
            ent = float(-(pr * torch.log(pr + 1e-12)).sum())
            steps.append({"id": top1, "piece": piece(top1), "prob": round(float(pr[top1]), 5),
                          "entropy": round(ent, 3),
                          "eos_prob": round(float(pr[eos_id]), 6) if eos_id is not None else None})
            seq.append(top1)
    generated = tok.decode(seq[len(ids):])

    return {
        "device": str(device),
        "parameters": params,
        "tied_embeddings": tied,
        "norm_types": norms,
        "prompt": prompt,
        "prompt_ids": ids,
        "prompt_pieces": pieces_of(tok, ids),
        "logits": {"mean": round(float(logits.mean()), 4),
                   "std": round(float(logits.std()), 4),
                   "min": round(float(logits.min()), 4),
                   "max": round(float(logits.max()), 4),
                   "entropy": round(entropy, 4),
                   "uniform_entropy": round(math.log(config.VOCAB_SIZE), 4)},
        "top20": [{"id": int(i), "piece": piece(i), "prob": round(float(p), 5)}
                  for p, i in zip(top20.values, top20.indices)],
        "eos_prob": round(eos_prob, 6) if eos_prob is not None else None,
        "eos_rank": eos_rank,
        "first_30_greedy": steps,
        "first_30_text": generated,
    }


def training_history():
    hist = []
    p = ROOT / "training" / "stage_reports" / "train_history.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                hist.append({k: row.get(k) for k in
                             ("start_step", "end_step", "completed_optimizer_steps",
                              "train_loss", "validation_loss", "learning_rate",
                              "avg_step_seconds", "checkpoint")})
    refined = []
    log = ROOT / "training" / "k3_prep" / "k3_refined_train.log"
    if log.is_file():
        import re
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"\[VALIDATION\] Step: (\d+) \| Train Loss: ([\d.]+) \| "
                          r"Overall Validation Loss: ([\d.]+) \| Macro Validation Loss: ([\d.]+)", line)
            if m:
                refined.append({"step": int(m.group(1)), "train": float(m.group(2)),
                                "val": float(m.group(3)), "macro": float(m.group(4))})
    stage = ROOT / "training" / "stage_reports" / "stage_0001000.json"
    per_cat = None
    if stage.is_file():
        d = json.loads(stage.read_text(encoding="utf-8"))
        per_cat = d.get("per_category_validation")
    return {"stages": hist, "refined_validations": refined,
            "k3_per_category": per_cat}


def main():
    tok = EquinoxaiTokenizer()
    print("1/5 tokenizer...", flush=True)
    tok_stats = tokenizer_probe(tok)
    print("2/5 korpus...", flush=True)
    corpus = corpus_analysis(tok)
    print("3/5 split/boundary...", flush=True)
    split = dataset_split_analysis(tok)
    print("4/5 model...", flush=True)
    model = model_analysis(tok)
    print("5/5 egitim gecmisi...", flush=True)
    history = training_history()

    payload = {
        "checkpoint": str(CKPT),
        "checkpoint_step": torch.load(CKPT, map_location="cpu", weights_only=False).get("step"),
        "config": {"MAX_SEQ_LEN": config.MAX_SEQ_LEN, "VOCAB_SIZE": config.VOCAB_SIZE,
                   "D_MODEL": config.D_MODEL, "N_LAYERS": config.N_LAYERS,
                   "N_HEADS": config.N_HEADS, "FFN_DIM": config.FFN_DIM,
                   "EOS_BOUNDARY_FRACTION": config.EOS_BOUNDARY_FRACTION,
                   "TRAIN_CATEGORY_WEIGHTS": config.TRAIN_CATEGORY_WEIGHTS,
                   "BATCH_SIZE": config.BATCH_SIZE, "GRAD_ACCUM_STEPS": config.GRAD_ACCUM_STEPS},
        "tokenizer": tok_stats,
        "corpus": corpus,
        "dataset_split": split,
        "model": model,
        "history": history,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nYazildi: {OUT}")

    # Konsol ozeti
    print("\n== KATEGORI TOKEN PAYLARI ==")
    for cat, s in corpus["per_category"].items():
        print(f"{cat:28s} tok={s['tokens']:8d} pay={s['token_share']*100:5.2f}% "
              f"rakam={s['digit_share']*100:5.2f}% tr_harf={s['turkish_letter_share']*100:5.2f}% "
              f"sohbet_belge={s['chat_docs']}")
    print(f"TOPLAM tok={corpus['total_tokens_no_eos']} (+EOS {corpus['total_eos']}) "
          f"rakam={corpus['digit_token_share']*100:.2f}%")
    print(f"SOHBET pay={corpus['chat']['token_share']*100:.3f}% "
          f"asistan/kullanici={corpus['chat']['assistant_share_of_chat']}")
    v = corpus["vocab"]
    print(f"VOCAB gorulen={v['ids_seen']}/{v['size']} ({v['seen_share']*100:.2f}%) "
          f"<10 kez={v['ids_seen_lt_10']}")
    tw = split["train_window_measure"]
    print(f"TRAIN pencere: EOS-sonu={tw['end_with_eos_rate']*100:.1f}% "
          f"EOS-icerir={tw['contains_eos_rate']*100:.1f}% shift_ok={split['shift_correct']}")
    print(f"VAL pencere: EOS-sonu={split['validation_window_measure']['end_with_eos_rate']*100:.1f}%")
    print(f"MODEL params={model['parameters']:,} tied={model['tied_embeddings']} "
          f"norm={model['norm_types']} entropy={model['logits']['entropy']} "
          f"(uniform {model['logits']['uniform_entropy']}) eos_prob={model['eos_prob']} rank={model['eos_rank']}")
    print("TOP5:", [(t["piece"], t["prob"]) for t in model["top20"][:5]])
    print("ILK 30:", model["first_30_text"][:160].replace("\n", " | "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
