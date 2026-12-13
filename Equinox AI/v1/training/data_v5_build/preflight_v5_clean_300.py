"""V5 clean 300-step egitim oncesi son kontroller.

Gercek egitim baslatmaz. Su kontrolleri yapar ve JSON + Markdown rapor yazar:

1.  Yeni manifestin yuklenmesi ve temiz veri dizininden okunmasi
2.  Train/validation ayrimi ve icerik duzeyinde sizinti (tam/normalize/yakin)
3.  Tokenizer uyumu ve PAD/BOS/EOS ID'leri
4.  Assistant answer maskesi ve hizalama
5.  Padding/pencerer maskesi (maskesiz all_token ile karsilastirma)
6.  Loss hesabi (gercek model, tek batch, sonlu deger)
7.  Checkpoint mimari uyumu ve parametre sayisi
8.  CUDA, BF16 ve GPU bellegi
9.  Kategori token dagilimi ve karekok agirliklar
10. Korunacak checkpoint'lerin baslangic SHA-256 ve mtime kaydi

Kullanim:
    cd "Equinox AI/v1"
    py -3 training/data_v5_build/preflight_v5_clean_300.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

MANIFEST = TRAINING / "dataset_v5_clean.json"
DATA_DIR = TRAINING / "data_v5_clean"
CACHE_DIR = DATA_DIR / ".token_cache"
REPORTS = DATA_DIR / "reports"
CATEGORY_FILES = [
    "qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
    "science_technology", "instruction_following", "english_translation",
    "technical_explanations",
]
OLD_CHECKPOINTS = [
    TRAINING / "checkpoints" / "equinoxai_v5.pt",
    TRAINING / "checkpoints" / "equinoxai_v5_best.pt",
]
EXPECTED_PARAMETERS = 145_930_752

checks: list[dict] = []


def record(name: str, passed: bool, detail) -> None:
    checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def shingles(text: str, size: int = 5) -> set[str]:
    words = normalize_text(text).split()
    return {" ".join(words[i:i + size]) for i in range(max(0, len(words) - size + 1))}


def main() -> int:
    started = time.time()
    REPORTS.mkdir(parents=True, exist_ok=True)
    print(f"Manifest: {MANIFEST}")
    record("manifest_exists", MANIFEST.is_file(), str(MANIFEST))
    if not MANIFEST.is_file():
        return finish(started)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    found = sorted(manifest.get("categories", {}))
    record("manifest_version", manifest.get("dataset_version") == "5.0-clean",
           manifest.get("dataset_version"))
    record("manifest_categories", found == sorted(CATEGORY_FILES),
           {"found": found, "expected": sorted(CATEGORY_FILES)})

    # --- Korunacak checkpoint'ler: egitim oncesi kimlik -------------------
    baseline = {}
    for path in OLD_CHECKPOINTS:
        if not path.is_file():
            record(f"checkpoint_exists:{path.name}", False, str(path))
            continue
        stat = path.stat()
        digest = sha256_file(path)
        baseline[path.name] = {
            "path": str(path), "sha256": digest, "size_bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        }
        record(f"checkpoint_baseline:{path.name}", True, digest)
    (REPORTS / "checkpoint_baseline.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Tokenizer --------------------------------------------------------
    tokenizer = EquinoxaiTokenizer()
    inner = tokenizer.tokenizer
    vocab = inner.get_vocab_size()
    pad_id = inner.token_to_id("<|endoftext|>")
    bos_id = inner.token_to_id("<|im_start|>")
    eos_id = inner.token_to_id("<|im_end|>")
    chat_eos = chat_format.eos_token_id(tokenizer)
    record("tokenizer_vocab", vocab == config.VOCAB_SIZE,
           {"actual": vocab, "config": config.VOCAB_SIZE})
    record("special_token_ids",
           pad_id == 248044 and bos_id == 248045 and eos_id == 248046 and chat_eos == 248046,
           {"pad": pad_id, "bos": bos_id, "eos": eos_id, "chat_eos": chat_eos})

    # --- Veri seti --------------------------------------------------------
    dataset = CategoryDataset.from_json(
        MANIFEST, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=CACHE_DIR,
        eos_token_id=chat_eos,
    )
    summary = dataset.summary()
    record("dataset_cache_id", isinstance(dataset.cache_id, str) and len(dataset.cache_id) == 16,
           dataset.cache_id)
    record("dataset_from_clean_dir",
           MANIFEST.resolve() == (TRAINING / "dataset_v5_clean.json").resolve()
           and all((DATA_DIR / f"{name}.jsonl").is_file() for name in CATEGORY_FILES),
           {"manifest": str(MANIFEST.resolve()), "data_dir": str(DATA_DIR)})
    record("dataset_token_cache", str(dataset.cache_root).startswith(str(CACHE_DIR.resolve())),
           str(dataset.cache_root))
    train_tokens = summary["train_tokens"]
    val_tokens = summary["validation_tokens"]
    record("train_validation_split",
           all(train_tokens[name] > 0 and val_tokens[name] > 0 for name in CATEGORY_FILES),
           {"train": train_tokens, "validation": val_tokens,
            "train_documents": summary["train_documents"],
            "validation_documents": summary["validation_documents"],
            "categories_without_validation": summary["categories_without_validation"]})

    # --- Kategori token sayilari ve karekok agirliklar --------------------
    sqrt_total = sum(math.sqrt(max(0, train_tokens[name])) for name in CATEGORY_FILES)
    weights = {name: math.sqrt(max(0, train_tokens[name])) / sqrt_total
               for name in CATEGORY_FILES}
    total_train = sum(train_tokens.values())
    total_val = sum(val_tokens.values())
    stats = {}
    for name in CATEGORY_FILES:
        stats[name] = {
            "train_tokens": train_tokens[name],
            "validation_tokens": val_tokens[name],
            "raw_train_share": train_tokens[name] / total_train,
            "sqrt_weight": weights[name],
            "normalized_sampling_weight": weights[name],
            "expected_sampling_share": weights[name],
            "train_documents": summary["train_documents"][name],
            "validation_documents": summary["validation_documents"][name],
        }
    weight_report = {
        "formula": "weight_i = sqrt(train_token_count_i) / sum(sqrt(train_token_count_j))",
        "total_train_tokens": total_train,
        "total_validation_tokens": total_val,
        "weight_sum": sum(weights.values()),
        "validation_distribution": "natural (weights are train-only)",
        "categories": stats,
    }
    (REPORTS / "V5_CATEGORY_WEIGHTS.json").write_text(
        json.dumps(weight_report, ensure_ascii=False, indent=2), encoding="utf-8")
    target = config.TRAIN_CATEGORY_WEIGHTS_V5_CLEAN
    max_diff = max(abs(weights[name] - target.get(name, -1)) for name in CATEGORY_FILES)
    record("category_weights_match_config", max_diff < 1e-6,
           {"max_abs_diff": max_diff, "config_sum": sum(target.values()),
            "computed_sum": sum(weights.values())})
    record("category_weights_sum_to_one", abs(sum(target.values()) - 1.0) < 1e-6,
           sum(target.values()))

    # --- Icerik duzeyi sizinti -------------------------------------------
    rows = {name: {"train": [], "validation": []} for name in CATEGORY_FILES}
    for name in CATEGORY_FILES:
        path = DATA_DIR / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            split = row.get("split")
            if split in {"train", "validation"}:
                rows[name][split].append(row)
    exact = normalized = same_prompt = near = cross = 0
    suspicious: list[dict] = []
    for name in CATEGORY_FILES:
        train_rows = rows[name]["train"]
        val_rows = rows[name]["validation"]
        train_exact = {r["text"].strip() for r in train_rows}
        train_norm = {normalize_text(r["text"]) for r in train_rows}
        train_prompts = {
            r["text"].split("EquinoxAI:")[0].strip().casefold()
            for r in train_rows if "EquinoxAI:" in r["text"]
        }
        index: dict[str, list[tuple[set[str], str]]] = {}
        for row in train_rows:
            sh = shingles(row["text"])
            for gram in list(sh)[:40]:
                index.setdefault(gram, []).append((sh, row["text"]))
        for row in val_rows:
            text = row["text"].strip()
            exact += int(text in train_exact)
            normalized += int(normalize_text(text) in train_norm)
            prompt = text.split("EquinoxAI:")[0].strip().casefold()
            same_prompt += int("EquinoxAI:" in text and prompt in train_prompts)
            sh = shingles(text)
            candidates: list[tuple[set[str], str]] = []
            seen_ids: set[int] = set()
            for gram in list(sh)[:40]:
                for other in index.get(gram, []):
                    if id(other) not in seen_ids:
                        seen_ids.add(id(other))
                        candidates.append(other)
            tail = " ".join(normalize_text(text).split()[-5:])
            for other_sh, other_text in candidates:
                union = len(sh | other_sh)
                if union and len(sh & other_sh) / union >= 0.8:
                    # Ayni govde ama farkli cevap/islem (or. 1/9*1/6 vs 1/9-1/6)
                    # sizinti sayilmaz; supheli olarak ayri raporlanir.
                    same_tail = (" ".join(normalize_text(other_text).split()[-5:]) == tail
                                 and "\n" in text and "EquinoxAI:" in text)
                    if same_tail:
                        near += 1
                        reason = "near-duplicate across split"
                    else:
                        reason = "ayni govde, farkli cevap/islem; sizinti degil"
                    suspicious.append({
                        "category": name, "validation_id": row.get("id"),
                        "train_text": other_text, "validation_text": text,
                        "jaccard": round(len(sh & other_sh) / union, 4),
                        "same_answer_tail": same_tail, "reason": reason,
                    })
                    break
    record("leakage_exact", exact == 0, f"{exact} train/validation cifti")
    record("leakage_normalized", normalized == 0, f"{normalized} cift")
    record("leakage_same_prompt", same_prompt == 0, f"{same_prompt} cift")
    record("leakage_near_duplicate", near == 0, f"{near} cift (5-gram Jaccard >= 0.8)")

    global_texts: dict[str, set[str]] = {}
    for name in CATEGORY_FILES:
        for row in rows[name]["train"] + rows[name]["validation"]:
            key = normalize_text(row["text"])
            global_texts.setdefault(key, set()).add(name)
    cross = sum(1 for names in global_texts.values() if len(names) > 1)
    record("leakage_cross_category", cross == 0, f"{cross} metin birden cok kategoride")

    # --- Maske kontrolleri ------------------------------------------------
    sample_doc = rows["qa_chat"]["train"][0]["text"]
    ids, keep = chat_format.chat_token_labels(sample_doc, tokenizer, chat_eos)
    record("mask_alignment", len(ids) == len(keep) and keep[-1] and not all(keep),
           {"tokens": len(ids), "kept": sum(keep), "masked": len(keep) - sum(keep)})
    x, y, mask = dataset.sample_batch_masked("train", 2, torch.device("cpu"))
    record("padding_mask_shapes",
           x.shape == y.shape == mask.shape and x.shape[1] == config.MAX_SEQ_LEN,
           {"x": list(x.shape), "y": list(y.shape), "mask": list(mask.shape),
            "mask_true": int(mask.sum())})
    record("mask_shift_alignment",
           bool((x[:, 1:] == y[:, :-1]).all()) and bool(mask.any()),
           "y bir sonraki token; maske y ile hizali")
    vx, vy, vmask = dataset.validation_batches(2, 2)[0]
    record("validation_batches", vx.shape == vy.shape == vmask.shape and bool(vmask.any()),
           {"x": list(vx.shape), "mask_true": int(vmask.sum())})

    # --- Checkpoint mimarisi ---------------------------------------------
    model_params = sum(p.numel() for p in EquinoxAI(gradient_checkpointing=False).parameters())
    record("model_parameters", model_params == EXPECTED_PARAMETERS,
           {"actual": model_params, "expected": EXPECTED_PARAMETERS})
    for path in OLD_CHECKPOINTS:
        if not path.is_file():
            continue
        state = torch.load(path, map_location="cpu", weights_only=False)
        expected = {"vocab_size": config.VOCAB_SIZE, "d_model": config.D_MODEL,
                    "n_layers": config.N_LAYERS, "n_heads": config.N_HEADS,
                    "ffn_dim": config.FFN_DIM, "max_seq_len": config.MAX_SEQ_LEN}
        saved = state.get("config", {})
        mismatches = {k: (saved.get(k), v) for k, v in expected.items() if saved.get(k) != v}
        loaded = EquinoxAI(gradient_checkpointing=False)
        incompatible = loaded.load_state_dict(state["model"], strict=True)
        record(f"checkpoint_architecture:{path.name}",
               not mismatches and not incompatible.missing_keys and not incompatible.unexpected_keys,
               {"step": state.get("step"), "mismatches": mismatches,
                "missing": list(incompatible.missing_keys),
                "unexpected": list(incompatible.unexpected_keys)})

    # --- Donanim ----------------------------------------------------------
    cuda = torch.cuda.is_available()
    record("cuda_available", cuda,
           torch.cuda.get_device_name(0) if cuda else "CUDA yok")
    record("bf16_supported", bool(cuda and torch.cuda.is_bf16_supported()),
           torch.cuda.is_bf16_supported() if cuda else None)
    if cuda:
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        used = torch.cuda.memory_allocated(0) / (1024 ** 3)
        record("gpu_memory", total > 8.0, {"total_gb": round(total, 2), "used_gb": round(used, 2)})
    else:
        record("gpu_memory", False, "CUDA yok; egitim baslatilamaz")

    # --- Loss hesabi ------------------------------------------------------
    if cuda:
        device = torch.device("cuda")
        loss_model = EquinoxAI(gradient_checkpointing=False).to(device)
        loss_model.train()
        bx, by, bmask = dataset.sample_batch_masked("train", 1, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = loss_model(bx)
            masked_target = by.masked_fill(~bmask, -100)
            answer_loss = F.cross_entropy(logits.reshape(-1, config.VOCAB_SIZE),
                                          masked_target.reshape(-1), ignore_index=-100)
            all_loss = F.cross_entropy(logits.reshape(-1, config.VOCAB_SIZE),
                                       by.reshape(-1), ignore_index=-100)
        record("loss_masked_finite", bool(torch.isfinite(answer_loss)),
               float(answer_loss.detach().float()))
        record("loss_all_token_finite", bool(torch.isfinite(all_loss)),
               float(all_loss.detach().float()))
        record("loss_values_differ", abs(float(answer_loss) - float(all_loss)) > 1e-6,
               {"assistant_answer": float(answer_loss.detach().float()),
                "all_token": float(all_loss.detach().float())})
        del loss_model, logits
        torch.cuda.empty_cache()

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - started, 2),
        "manifest": str(MANIFEST.resolve()),
        "dataset_cache_id": dataset.cache_id,
        "summary": summary,
        "checks": checks,
        "passed": sum(1 for c in checks if c["status"] == "PASS"),
        "failed": sum(1 for c in checks if c["status"] == "FAIL"),
        "leakage": {"exact": exact, "normalized": normalized,
                    "same_prompt": same_prompt, "near_duplicate": near,
                    "cross_category": cross, "suspicious_matches": suspicious},
        "special_tokens": {"pad": pad_id, "bos": bos_id, "eos": eos_id},
        "model_parameters": model_params,
    }
    (REPORTS / "V5_PREFLIGHT_300.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return finish(started, payload)


def finish(started: float, payload: dict | None = None) -> int:
    failed = [c for c in checks if c["status"] == "FAIL"]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} PASS, {len(failed)} FAIL "
          f"({time.time() - started:.1f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
