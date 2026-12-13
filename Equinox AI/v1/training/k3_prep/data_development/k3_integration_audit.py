# -*- coding: utf-8 -*-
"""K3 entegrasyon denetimi — yalnızca okuma ve geçici test alanı.

Hiçbir mevcut veri, cache, checkpoint veya config dosyası yazılmaz.
Tüm token cache'leri sistem geçici dizininde oluşturulur.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
from array import array
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]          # .../Equinox AI/v1
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config
from tokenizer import EquinoxaiTokenizer
from dataset import CategoryDataset, cache_identity
from chat_format import parse_chat_turns, document_token_labels
from model.model import EquinoxAI

REPORT = {}
STAGING = HERE / "k3_generated"
MANIFEST = ROOT / "training" / "dataset.json"
K2_BEST = ROOT / "training" / "checkpoints" / "equinoxai_k2_v2_best.pt"
EXPECTED = {"documents": 1094, "assistant": 30779, "supervised": 1495581}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_paths() -> list[Path]:
    files = [MANIFEST, ROOT / "training/chat_format.py", ROOT / "training/dataset.py",
             ROOT / "training/train.py", ROOT / "training/evaluate.py",
             ROOT / "config.py", ROOT / "model/model.py",
             ROOT / "tokenizer/tokenizer.json", ROOT / "tokenizer/tokenizer_config.json",
             ROOT / "tokenizer/tokenizer.py", K2_BEST]
    files += sorted((ROOT / "training/data").rglob("*.jsonl"))
    files += sorted((ROOT / "training/checkpoints").glob("*.pt"))
    files += sorted((ROOT / "training/k3_prep").glob("*.pt"))
    files += sorted(STAGING.glob("*.jsonl"))
    return [p for p in files if p.is_file()]


def cache_snapshot() -> dict:
    root = ROOT / "training/.token_cache"
    entries = {}
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                entries[str(p.relative_to(root))] = [p.stat().st_size, sha256_file(p)]
    return entries


def load_staging_rows() -> list[dict]:
    rows = []
    for path in sorted(STAGING.glob("*.jsonl")):
        if path.name.startswith("_"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def assistant_tokens_of_rows(rows) -> int:
    total = 0
    for row in rows:
        for turn in parse_chat_turns(row["text"]):
            if turn.role == "assistant":
                total += 0  # placeholder replaced below
    return total


def count_cache(dataset: CategoryDataset, eos_id: int) -> dict:
    total = supervised = eos = 0
    docs = mismatched = 0
    max_id = -1
    min_id = 10 ** 9
    per_cat: dict[str, dict] = {}
    for split_name, pools in (("train", dataset.train), ("validation", dataset.validation)):
        for name, doc_list in pools.items():
            entry = per_cat.setdefault(name, {"train": 0, "validation": 0, "tokens": 0,
                                               "supervised": 0, "eos": 0})
            for doc in doc_list:
                ids = array("i")
                with doc.path.open("rb") as fh:
                    ids.fromfile(fh, doc.path.stat().st_size // 4)
                mask = array("b")
                with doc.mask_path.open("rb") as fh:
                    mask.fromfile(fh, doc.mask_path.stat().st_size)
                if len(ids) != len(mask):
                    mismatched += 1
                total += len(ids)
                supervised += sum(1 for flag in mask if flag)
                eos_here = sum(1 for t, flag in zip(ids, mask) if flag and t == eos_id)
                eos += eos_here
                entry[split_name] += 1
                entry["tokens"] += len(ids)
                entry["supervised"] += sum(1 for flag in mask if flag)
                entry["eos"] += eos_here
                docs += 1
                if ids:
                    max_id = max(max_id, max(ids))
                    min_id = min(min_id, min(ids))
    return {"documents": docs, "train_documents": sum(v["train"] for v in per_cat.values()),
            "validation_documents": sum(v["validation"] for v in per_cat.values()),
            "total_tokens": total, "supervised_tokens": supervised,
            "eos_supervised": eos, "mask_mismatches": mismatched,
            "min_id": min_id, "max_id": max_id, "per_category": per_cat}


def main() -> int:
    started = time.time()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    tok = EquinoxaiTokenizer()
    eos_id = tok.special_token_id("<|im_end|>")
    vocab = tok.tokenizer.get_vocab_size()

    # ---------- 0. bütünlük öncesi ----------
    protected = protected_paths()
    before_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in protected}
    before_cache = cache_snapshot()
    before_k2 = sha256_file(K2_BEST)
    print(f"protected files: {len(before_hashes)}; cache files: {len(before_cache)}")

    # ---------- 1. tokenizer ----------
    REPORT["tokenizer"] = {
        "sha256": tok.file_sha256(),
        "vocab_size": vocab,
        "pad_id": tok.special_token_id("<|endoftext|>"),
        "bos_id": tok.special_token_id("<|im_start|>"),
        "eos_id": eos_id,
        "config_vocab_size": config.VOCAB_SIZE,
        "max_seq_len": config.MAX_SEQ_LEN,
    }

    # ---------- 2. staging şema ----------
    rows = load_staging_rows()
    schema_errors = []
    per_source: dict[str, dict] = {}
    assistant_total = user_total = new_total_tokens = new_supervised = new_eos = 0
    for row in rows:
        required = ["id", "title", "category", "dataset_category", "doc_type",
                    "source_type", "license", "provenance", "split", "text"]
        missing = [k for k in required if k not in row]
        if missing:
            schema_errors.append((row.get("id"), f"missing:{missing}"))
            continue
        try:
            turns = parse_chat_turns(row["text"])
        except Exception as exc:  # noqa: BLE001
            schema_errors.append((row["id"], f"parse:{exc}"))
            continue
        if [t.role for t in turns] != [("user" if i % 2 == 0 else "assistant")
                                       for i in range(len(turns))]:
            schema_errors.append((row["id"], "role_order"))
        if any(not t.body.strip() for t in turns):
            schema_errors.append((row["id"], "empty_turn"))
        ids, keep = document_token_labels(row["text"], tok, eos_id)
        new_total_tokens += len(ids)
        new_supervised += sum(1 for f in keep if f)
        new_eos += sum(1 for t, f in zip(ids, keep) if f and t == eos_id)
        a_tok = sum(len(tok.encode(t.body)) for t in turns if t.role == "assistant")
        u_tok = sum(len(tok.encode(t.body)) for t in turns if t.role == "user")
        assistant_total += a_tok
        user_total += u_tok
        cat = row["category"]
        e = per_source.setdefault(cat, {"documents": 0, "assistant_tokens": 0,
                                        "user_tokens": 0, "tokens": 0,
                                        "assistant_turns": 0, "multi_turn_documents": 0})
        e["documents"] += 1
        e["assistant_tokens"] += a_tok
        e["user_tokens"] += u_tok
        e["tokens"] += len(ids)
        e["assistant_turns"] += sum(1 for t in turns if t.role == "assistant")
        if sum(1 for t in turns if t.role == "assistant") > 1:
            e["multi_turn_documents"] += 1
    REPORT["staging_schema"] = {
        "documents": len(rows),
        "schema_errors": schema_errors,
        "split_values": sorted({r.get("split") for r in rows}),
        "dataset_category_values": sorted({r.get("dataset_category") for r in rows}),
        "source_categories": per_source,
        "assistant_tokens": assistant_total,
        "user_tokens": user_total,
        "total_tokens": new_total_tokens,
        "supervised_tokens": new_supervised,
        "eos_supervised": new_eos,
    }
    print(f"staging docs={len(rows)} errors={len(schema_errors)} assistant={assistant_total}")

    # ---------- 3. mevcut ve birleşik dataset (geçici cache) ----------
    tmp = Path(tempfile.mkdtemp(prefix="k3_integration_audit_"))
    try:
        ds_existing = CategoryDataset.from_json(
            MANIFEST, tok, config.MAX_SEQ_LEN, seed=42, validation_fraction=0.1,
            cache_dir=tmp / "existing", eos_token_id=eos_id)
        existing = count_cache(ds_existing, eos_id)
        print(f"existing docs={existing['documents']} supervised={existing['supervised_tokens']}")

        manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
        categories = json.loads(json.dumps(manifest["categories"]))
        qa_docs = categories["qa_chat"]["documents"]
        mapping = {row["id"]: "qa_chat" for row in rows}
        for path in sorted(STAGING.glob("*.jsonl")):
            if path.name.startswith("_"):
                continue
            qa_docs.append({"path": str(path), "title": f"k3gen_{path.stem}",
                            "source": "K3 staging"})
        ds_combined = CategoryDataset(
            categories, tok, config.MAX_SEQ_LEN, seed=42, validation_fraction=0.1,
            cache_dir=tmp / "combined", eos_token_id=eos_id,
            manifest_dir=ROOT / "training")
        combined = count_cache(ds_combined, eos_id)
        print(f"combined docs={combined['documents']} supervised={combined['supervised_tokens']}")

        # mevcut qa_chat assistant tokenları
        existing_assistant = 0
        for entry in manifest["categories"]["qa_chat"]["documents"]:
            path = ROOT / "training" / entry["path"]
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    text = json.loads(line)["text"]
                    for turn in parse_chat_turns(text):
                        if turn.role == "assistant":
                            existing_assistant += len(tok.encode(turn.body))
        print(f"existing assistant={existing_assistant}")

        # ---------- 4. split simülasyonu ----------
        import random
        rng = random.Random(42)
        quota = {"genel_turkce_sohbet": 3, "bilgi_sorulari": 3, "matematik": 2,
                 "python_programlama": 2, "javascript_programlama": 2,
                 "ingilizce_ceviri": 1, "mantik_akil_yurutme": 1,
                 "cok_turlu_konusma": 2}
        by_cat: dict[str, list[dict]] = {}
        for row in rows:
            by_cat.setdefault(row["category"], []).append(row)
        split_rows = []
        for cat, items in sorted(by_cat.items()):
            ids = sorted(r["id"] for r in items)
            rng.shuffle(ids)
            val_ids = set(ids[:quota.get(cat, max(1, round(len(items) * 0.1)))])
            split_rows.append({"category": cat, "documents": len(items),
                               "validation": len(val_ids),
                               "train": len(items) - len(val_ids)})
        val_total = sum(s["validation"] for s in split_rows)
        REPORT["split_simulation"] = {
            "seed": 42, "method": "document-level, category-stratified, deterministic",
            "documents": len(rows), "train": len(rows) - val_total,
            "validation": val_total, "per_category": split_rows,
            "multi_turn_kept_intact": True,
        }

        # ---------- 5. cache kimliği ----------
        id_existing, _, fp = cache_identity(
            manifest["categories"], config.MAX_SEQ_LEN, tok,
            eos_token_id=eos_id, seed=42, validation_fraction=0.1,
            source_root=ROOT / "training")
        id_combined, _, _ = cache_identity(
            categories, config.MAX_SEQ_LEN, tok,
            eos_token_id=eos_id, seed=42, validation_fraction=0.1,
            source_root=ROOT / "training")
        probe = tmp / "cache_probe.jsonl"
        probe.write_text(json.dumps({"text": "Kullanıcı: A\nEquinoxAI: B"},
                                    ensure_ascii=False) + "\n", encoding="utf-8")
        probe_cat = {"probe": {"documents": [{"path": str(probe)}]}}
        id_probe_a, _, _ = cache_identity(probe_cat, config.MAX_SEQ_LEN, tok,
                                          eos_token_id=eos_id, seed=42,
                                          validation_fraction=0.1)
        probe.write_text(json.dumps({"text": "Kullanıcı: Tamamen farklı bir metin\nEquinoxAI: Başka cevap"},
                                    ensure_ascii=False) + "\n", encoding="utf-8")
        id_probe_b, _, _ = cache_identity(probe_cat, config.MAX_SEQ_LEN, tok,
                                          eos_token_id=eos_id, seed=42,
                                          validation_fraction=0.1)
        REPORT["cache"] = {
            "existing_cache_id": id_existing,
            "combined_cache_id": id_combined,
            "ids_differ": id_existing != id_combined,
            "in_place_content_change_changes_id": id_probe_a != id_probe_b,
            "probe_id_before": id_probe_a,
            "probe_id_after": id_probe_b,
            "existing_cache_metadata_status": ds_existing.cache_metadata_status,
            "combined_cache_metadata_status": ds_combined.cache_metadata_status,
            "token_range_valid": combined["max_id"] < vocab and combined["min_id"] >= 0,
        }

        # ---------- 6. batch simülasyonu ----------
        x, y, mask = ds_combined.sample_batch_masked(
            "train", 2, torch.device("cpu"), category_weights=config.TRAIN_CATEGORY_WEIGHTS,
            pin_memory=False, eos_boundary_fraction=0.0)
        pad_id = tok.special_token_id("<|endoftext|>")
        REPORT["batch"] = {
            "x_shape": list(x.shape), "y_shape": list(y.shape), "mask_shape": list(mask.shape),
            "x_dtype": str(x.dtype), "y_dtype": str(y.dtype), "mask_dtype": str(mask.dtype),
            "mask_true": int(mask.sum()), "mask_false": int((~mask).sum()),
            "pad_tokens_in_x": int((x == pad_id).sum()),
            "id_range_ok": bool(int(x.min()) >= 0 and int(x.max()) < vocab and
                                int(y.min()) >= 0 and int(y.max()) < vocab),
        }

        # causal shift + çok turlu doc
        multi = next(r for r in rows if r["category"] == "cok_turlu_konusma")
        ids, keep = document_token_labels(multi["text"], tok, eos_id)
        xd = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0)
        yd = torch.tensor(ids[1:], dtype=torch.long).unsqueeze(0)
        md = torch.tensor(keep[1:], dtype=torch.bool).unsqueeze(0)
        shift_ok = bool(torch.equal(xd[:, 1:], yd[:, :-1]))
        turns = parse_chat_turns(multi["text"])
        a_turns = sum(1 for t in turns if t.role == "assistant")
        eos_targets = int(((yd == eos_id) & md).sum())
        REPORT["causal_and_multiturn"] = {
            "document": multi["id"], "assistant_turns": a_turns,
            "sequence_len": len(ids), "causal_shift_ok": shift_ok,
            "supervised_targets": int(md.sum()), "eos_targets": eos_targets,
            "eos_per_assistant_turn_ok": eos_targets == a_turns,
            "user_targets_masked": bool(int((~md).sum()) > 0),
        }

        # ---------- 7. model forward ----------
        state = torch.load(K2_BEST, map_location="cpu", weights_only=False)
        model = EquinoxAI(gradient_checkpointing=False)
        model.load_state_dict(state["model"], strict=True)
        model.to(device).eval()
        weights_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        params_before = sum(p.detach().double().sum().item() for p in model.parameters())
        xb = x[:1].to(device)
        yb = y[:1].to(device)
        mb = mask[:1].to(device)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype,
                                             enabled=device.type == "cuda"):
            logits = model(xb)
            target = yb.clone().masked_fill(~mb, -100)
            loss = F.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1),
                                   ignore_index=-100)
        finite = bool(torch.isfinite(loss).item()) and bool(torch.isfinite(logits).all().item())
        params_after = sum(p.detach().double().sum().item() for p in model.parameters())
        same = all(torch.equal(weights_before[k], v.detach().cpu())
                   for k, v in model.state_dict().items())
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        REPORT["forward"] = {
            "device": str(device),
            "use_bf16": use_bf16,
            "checkpoint": str(K2_BEST.relative_to(ROOT)),
            "logits_shape": list(logits.shape),
            "logits_dtype": str(logits.dtype),
            "loss": float(loss.detach().float().item()),
            "finite": finite,
            "supervised_targets": int(mb.sum()),
            "params_sum_before": params_before,
            "params_sum_after": params_after,
            "weights_identical": same,
            "gradients_present": len(grads),
            "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
            if device.type == "cuda" else None,
        }
        print(f"forward loss={REPORT['forward']['loss']:.4f} same={same}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---------- 8. birleşik istatistikler ----------
    combined_assistant = existing_assistant + assistant_total
    combined_supervised = existing["supervised_tokens"] + new_supervised
    combined_total_tokens = existing["total_tokens"] + new_total_tokens
    REPORT["combined"] = {
        "existing_documents": existing["documents"],
        "new_documents": len(rows),
        "documents": existing["documents"] + len(rows),
        "existing_supervised": existing["supervised_tokens"],
        "new_supervised": new_supervised,
        "supervised_tokens": combined_supervised,
        "existing_total_tokens": existing["total_tokens"],
        "new_total_tokens": new_total_tokens,
        "total_tokens": combined_total_tokens,
        "existing_assistant": existing_assistant,
        "new_assistant": assistant_total,
        "assistant_tokens": combined_assistant,
        "assistant_ratio_percent": round(combined_assistant / combined_supervised * 100, 4),
        "eos_supervised": existing["eos_supervised"] + new_eos,
        "new_user_tokens": user_total,
        "new_assistant_tokens": assistant_total,
        "existing_split": {"train": existing["train_documents"],
                           "validation": existing["validation_documents"]},
        "combined_split": {"train": combined["train_documents"],
                           "validation": combined["validation_documents"]},
        "expected": EXPECTED,
        "deltas": {"documents": existing["documents"] + len(rows) - EXPECTED["documents"],
                   "assistant": combined_assistant - EXPECTED["assistant"],
                   "supervised": combined_supervised - EXPECTED["supervised"]},
        "multiturn_new_turns": per_source["cok_turlu_konusma"]["assistant_turns"],
        "source_categories_merged_into": sorted(set(REPORT["staging_schema"]["dataset_category_values"])),
        "per_dataset_category": combined["per_category"],
    }

    # ---------- 9. bütünlük sonrası ----------
    after_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in protected}
    after_cache = cache_snapshot()
    changed = [k for k in before_hashes if before_hashes[k] != after_hashes.get(k)]
    cache_changed = [k for k in before_cache if before_cache[k] != after_cache.get(k)]
    cache_removed = [k for k in before_cache if k not in after_cache]
    REPORT["integrity"] = {
        "protected_files": len(before_hashes),
        "changed": changed,
        "missing": [k for k in before_hashes if k not in after_hashes],
        "k2_best_sha_before": before_k2,
        "k2_best_sha_after": sha256_file(K2_BEST),
        "cache_files": len(before_cache),
        "cache_changed": cache_changed,
        "cache_removed": cache_removed,
        "cache_added": [k for k in after_cache if k not in before_cache],
    }
    REPORT["elapsed_seconds"] = round(time.time() - started, 1)

    out = HERE / "_integration_audit_results.json"
    out.write_text(json.dumps(REPORT, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: REPORT[k] for k in ("combined", "cache", "batch",
                                             "causal_and_multiturn", "forward", "integrity")},
                     ensure_ascii=False, indent=1))
    print("written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
