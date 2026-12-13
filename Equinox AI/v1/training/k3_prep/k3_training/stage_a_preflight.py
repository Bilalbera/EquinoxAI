"""K3 Stage A — zorunlu başlangıç kontrolleri (salt okunur).

Hiçbir eğitim, backward, optimizer adımı veya checkpoint yazımı yapmaz.
Tek yan etkisi: ``training/.token_cache_k3`` altında token cache'ini kurar
(eğitimin kullanacağı kalıcı kök).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config  # noqa: E402
from chat_format import eos_token_id as chat_eos_token_id  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from evaluate import load_model_checkpoint  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TRAIN = ROOT / "training"
CKPT_DIR = TRAIN / "checkpoints"
K2_BEST = CKPT_DIR / "equinoxai_k2_v2_best.pt"
MANIFEST = TRAIN / "dataset_k3.json"
CACHE_DIR = TRAIN / ".token_cache_k3"
NEW_CKPTS = [
    "equinoxai_k3_chat_a.pt",
    "equinoxai_k3_chat_a_best.pt",
    "equinoxai_k3_chat_b.pt",
    "equinoxai_k3_chat_b_best.pt",
    "equinoxai_k3_chat_c.pt",
    "equinoxai_k3_chat_c_best.pt",
    "equinoxai_k3_chat_final_best.pt",
]
EXPECTED_K2_SHA = "6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0"
EXPECTED_TOK_SHA = "2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e"
EXPECTED_CACHE_ID = "1ea5ad6e8cb6ce7b"

checks: list[dict] = []


def check(name, ok, detail):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_key(row: dict) -> str:
    split_group = row.get("split_group")
    if isinstance(split_group, str) and split_group.strip():
        return f"split_group:qa_chat:{split_group.strip().casefold()}"
    title = row.get("title")
    if isinstance(title, str) and title.strip():
        return f"title:qa_chat:{title.strip().casefold()}"
    return ""


def main():
    report: dict = {}

    # ---------------------------------------------------------------- 1
    k2_sha = sha256_file(K2_BEST)
    baseline = json.loads((TRAIN / "k3_prep" / "data_development" / "_k2_k3_baseline.json").read_text(encoding="utf-8"))
    baseline_sha = baseline["checkpoint"]["sha256"]
    check("K2 best SHA-256", k2_sha == EXPECTED_K2_SHA == baseline_sha,
          f"{k2_sha} (baseline kaydı: {baseline_sha})")
    check("K2 best step", baseline["checkpoint"]["step"] == 200, baseline["checkpoint"]["step"])
    report["k2_sha256"] = k2_sha

    # ---------------------------------------------------------------- 2
    tok = EquinoxaiTokenizer()
    fp = tok.file_sha256() if hasattr(tok, "file_sha256") else None
    check("Tokenizer SHA-256", fp == EXPECTED_TOK_SHA, fp)
    vocab = tok.tokenizer.get_vocab_size()
    check("Tokenizer vocab", vocab == config.VOCAB_SIZE == 248077, vocab)
    ids = (chat_eos_token_id(tok),
           tok.tokenizer.token_to_id("<|endoftext|>"),
           tok.tokenizer.token_to_id("<|im_start|>"))
    check("EOS/PAD/BOS id", tuple(ids) == (248046, 248044, 248045), ids)
    report["tokenizer"] = {"sha256": fp, "vocab_size": vocab,
                           "eos": ids[0], "pad": ids[1], "bos": ids[2]}

    # ---------------------------------------------------------------- 3
    state = torch.load(K2_BEST, map_location="cpu", weights_only=False)
    cfg = state.get("config") or {}
    expected_cfg = {"vocab_size": config.VOCAB_SIZE, "d_model": config.D_MODEL,
                    "n_layers": config.N_LAYERS, "n_heads": config.N_HEADS,
                    "ffn_dim": config.FFN_DIM, "max_seq_len": config.MAX_SEQ_LEN}
    mismatched = {k: (cfg.get(k), v) for k, v in expected_cfg.items() if cfg.get(k) != v}
    check("Checkpoint config = config.py", not mismatched, mismatched or expected_cfg)
    check("Checkpoint step = 200", state.get("step") == 200, state.get("step"))

    model = load_model_checkpoint(K2_BEST, torch.device("cpu"))
    params = sum(p.numel() for p in model.parameters())
    check("Model parameters = 145,930,752", params == 145_930_752, params)
    all_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    check("K2 weights finite", all_finite, all_finite)
    report["checkpoint"] = {
        "step": state.get("step"), "params": params, "finite": all_finite,
        "best_val_loss": state.get("best_val_loss"),
        "best_macro_val_loss": state.get("best_macro_val_loss"),
        "has_optimizer": "optimizer" in state, "has_scheduler": "scheduler" in state,
        "config": {k: cfg.get(k) for k in expected_cfg},
    }
    del model, state

    # ---------------------------------------------------------------- 4
    for name in NEW_CKPTS:
        exists = (CKPT_DIR / name).exists()
        if exists:
            check(f"Yeni checkpoint yok: {name}", False, "DOSYA MEVCUT")
    check("Yeni checkpoint adları boş", not any((CKPT_DIR / n).exists() for n in NEW_CKPTS),
          f"{len(NEW_CKPTS)} ad kontrol edildi")

    k2_mtime = K2_BEST.stat()
    report["k2_file"] = {"size": k2_mtime.st_size, "mtime": k2_mtime.st_mtime}

    # ---------------------------------------------------------------- 5
    old_cache = TRAIN / ".token_cache"
    old_files = sorted(old_cache.rglob("*")) if old_cache.is_dir() else []
    report["old_cache"] = {"files": sum(1 for p in old_files if p.is_file()),
                           "bytes": sum(p.stat().st_size for p in old_files if p.is_file())}

    # ---------------------------------------------------------------- 6
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    k3_train_rows = [json.loads(l) for l in (TRAIN / "k3_prep" / "data_development" / "k3_generated" / "k3_split" / "train.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    k3_val_rows = [json.loads(l) for l in (TRAIN / "k3_prep" / "data_development" / "k3_generated" / "k3_split" / "validation.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    check("K3 split dosya sayısı", len(k3_train_rows) == 144 and len(k3_val_rows) == 16,
          f"train {len(k3_train_rows)} / validation {len(k3_val_rows)}")
    qa_sources = manifest["categories"]["qa_chat"]["documents"]
    k3_sources = [s for s in qa_sources if "k3_split" in s.get("path", "")]
    check("Manifest K3 kaynakları (qa_chat)", len(k3_sources) == 2, [s["path"] for s in k3_sources])
    check("Eski dataset.json değişmedi (K3 referansı yok)",
          "k3_split" not in (TRAIN / "dataset.json").read_text(encoding="utf-8-sig"),
          "dataset.json içinde k3_split yok")

    dataset = CategoryDataset.from_json(
        MANIFEST, tok, config.MAX_SEQ_LEN,
        seed=config.DATASET_SEED if hasattr(config, "DATASET_SEED") else 42,
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=CACHE_DIR, eos_token_id=chat_eos_token_id(tok),
    )
    summary = dataset.summary()
    total = sum(summary["train_documents"].values()) + sum(summary["validation_documents"].values())
    n_train = sum(summary["train_documents"].values())
    n_val = sum(summary["validation_documents"].values())
    check("Manifest 1.094 / 978 / 116", (total, n_train, n_val) == (1094, 978, 116),
          f"{total} / {n_train} / {n_val}")
    check("Loader invalid_documents = 0", summary["invalid_documents"] == 0, summary["invalid_documents"])
    check("duplicate_sources = 0", summary["duplicate_sources"] == 0, summary["duplicate_sources"])
    check("qa_chat 272 / 27", (summary["train_documents"]["qa_chat"], summary["validation_documents"]["qa_chat"]) == (272, 27),
          (summary["train_documents"]["qa_chat"], summary["validation_documents"]["qa_chat"]))
    check("Cache sürümü token-cache-v3", summary["cache_version"] == "token-cache-v3", summary["cache_version"])
    check("Cache ID = 1ea5ad6e8cb6ce7b", dataset.cache_id == EXPECTED_CACHE_ID, dataset.cache_id)
    check("Cache metadata (miss/reuse)",
          summary["cache_metadata_status"] in {"missing", "reused", "new"}, summary["cache_metadata_status"])

    # ---------------------------------------------------------------- 7
    train_groups = {d.group for docs in dataset.train.values() for d in docs}
    val_groups = {d.group for docs in dataset.validation.values() for d in docs}
    k3_train_keys = [group_key(r) for r in k3_train_rows]
    k3_val_keys = [group_key(r) for r in k3_val_rows]
    missing_keys = sum(1 for k in k3_train_keys if not k)
    k3_train_in_train = sum(1 for k in k3_train_keys if k in train_groups)
    k3_val_in_val = sum(1 for k in k3_val_keys if k in val_groups)
    k3_val_in_train = sum(1 for k in k3_val_keys if k in train_groups)
    k3_train_in_val = sum(1 for k in k3_train_keys if k in val_groups)
    check("K3 train 144/144 train havuzunda", k3_train_in_train == 144 and not missing_keys,
          f"{k3_train_in_train}/144 (gruplu: {144 - missing_keys})")
    check("K3 validation 16/16 validation havuzunda", k3_val_in_val == 16, f"{k3_val_in_val}/16")
    check("K3 validation → train sızıntısı 0", k3_val_in_train == 0, k3_val_in_train)
    check("K3 train → validation sızıntısı 0", k3_train_in_val == 0, k3_train_in_val)

    # metin düzeyi sızıntı: validation metni train belgelerinde geçiyor mu
    val_texts = {r["text"].strip() for r in k3_val_rows}
    train_texts = set()
    for docs in dataset.train.values():
        for doc in docs:
            train_texts.add(tok.decode(doc.tokens().tolist()[:200]).strip()[:120])
    text_leak = sum(1 for t in val_texts if t[:120] in train_texts)
    check("Metin düzeyi validation sızıntısı", text_leak == 0, text_leak)

    report["dataset"] = {
        "total": total, "train": n_train, "validation": n_val,
        "qa_chat": [summary["train_documents"]["qa_chat"], summary["validation_documents"]["qa_chat"]],
        "train_documents": summary["train_documents"],
        "validation_documents": summary["validation_documents"],
        "train_tokens": summary["train_tokens"],
        "validation_tokens": summary["validation_tokens"],
        "cache_id": dataset.cache_id, "cache_version": summary["cache_version"],
        "cache_root": summary["token_cache"],
        "cache_metadata_status": summary["cache_metadata_status"],
        "invalid_documents": summary["invalid_documents"],
        "duplicate_sources": summary["duplicate_sources"],
        "too_short_documents": summary["too_short_documents"],
        "source_count": summary["source_count"],
        "k3_train_in_train": k3_train_in_train,
        "k3_val_in_validation": k3_val_in_val,
        "k3_val_in_train": k3_val_in_train,
        "k3_train_in_validation": k3_train_in_val,
        "text_leak": text_leak,
    }

    # ---------------------------------------------------------------- 8
    usage = shutil.disk_usage(str(TRAIN))
    gb = 1024 ** 3
    check("Boş disk >= 12 GB", usage.free / gb >= 12, f"{usage.free / gb:.1f} GB")
    check("CUDA mevcut", torch.cuda.is_available(), torch.cuda.is_available())
    check("BF16 destekli", torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
          torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
    if torch.cuda.is_available():
        report["gpu"] = torch.cuda.get_device_name(0)
    report["free_gb"] = round(usage.free / gb, 1)

    old_after = sorted(old_cache.rglob("*")) if old_cache.is_dir() else []
    after = {"files": sum(1 for p in old_after if p.is_file()),
             "bytes": sum(p.stat().st_size for p in old_after if p.is_file())}
    check("Eski .token_cache korundu", after == report["old_cache"],
          f"{after['files']} dosya / {after['bytes']} bayt")

    report["checks"] = checks
    report["fails"] = [c for c in checks if c["status"] == "FAIL"]
    out = TRAIN / "k3_prep" / "k3_training" / "stage_a_preflight.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + json.dumps({"fails": report["fails"], "cache_id": dataset.cache_id,
                             "train": n_train, "validation": n_val}, ensure_ascii=False, indent=2))
    return 0 if not report["fails"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
