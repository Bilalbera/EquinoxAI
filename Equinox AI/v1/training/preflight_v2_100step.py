"""EquinoxAI V2 — 100 adımlık eğitim öncesi doğrulama (salt okunur ölçüm).

Gerçek dosyalardan ölçer:

* manifest yolları ve satır sayıları,
* kategori bazında belge/token sayıları (train/validation),
* toplam korpus, V1 sızıntısı, kategori ağırlığı uyumu,
* EOS 248046 ve yapısal loss maskesi (kullanıcı maskeli, assistant + EOS açık),
* başlangıç checkpoint'inin strict yüklenmesi ve parametre sayısı,
* başlangıç validation loss (train.py ile aynı sabit pencereler).

Checkpoint, manifest veya veri dosyalarını DEĞİŞTİRMEZ. Yalnızca token
önbelleğini (--cache-dir) oluşturur ve ölçüm JSON'unu yazar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config  # noqa: E402
from chat_format import document_token_labels, eos_token_id, parse_chat_turns  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from evaluate import category_macro_metrics  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

V1_CATEGORIES = {"turkish_general_knowledge", "english_other_languages"}
EXPECTED = {
    "total_tokens": 19_215_596,
    "train_tokens": 17_678_358,
    "validation_tokens": 1_537_238,
    "documents": 137_660,
}


def p(msg: str = "") -> None:
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def duplicate_stats(paths) -> dict:
    """Belge ve assistant cevabı tekrarlarını gerçek dosyalardan sayar."""
    answer_counts: Counter = Counter()
    doc_counts: Counter = Counter()
    assistant_turns = 0
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                text = json.loads(line).get("text", "")
                if not text:
                    continue
                doc_counts[hashlib.sha256(text.encode("utf-8")).hexdigest()] += 1
                for raw in text.split("\n"):
                    stripped = raw.strip()
                    if stripped.startswith("EquinoxAI:"):
                        body = stripped[len("EquinoxAI:"):].strip()
                        if body:
                            assistant_turns += 1
                            answer_counts[body] += 1
    repeated = assistant_turns - len(answer_counts)
    top_answer, top_count = answer_counts.most_common(1)[0] if answer_counts else ("", 0)
    duplicated_docs = sum(count - 1 for count in doc_counts.values() if count > 1)
    return {
        "documents": sum(doc_counts.values()),
        "distinct_documents": len(doc_counts),
        "duplicated_documents": duplicated_docs,
        "assistant_answers": assistant_turns,
        "distinct_assistant_answers": len(answer_counts),
        "repeated_assistant_answers": repeated,
        "repeated_assistant_share": round(repeated / assistant_turns, 4) if assistant_turns else None,
        "top_answer_count": top_count,
        "top_answer": top_answer[:120],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "training" / "dataset_v2.json"))
    parser.add_argument("--checkpoint",
                        default=str(ROOT / "training" / "checkpoints" / "rescue_v2_step200.pt"))
    parser.add_argument("--cache-dir",
                        default=str(Path(tempfile.gettempdir()) / "eqx_v2_cache"))
    parser.add_argument("--eval-windows", type=int,
                        default=int(getattr(config, "VALIDATION_WINDOWS", 100)))
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--out",
                        default=str(Path(tempfile.gettempdir()) / "eqx_v2_preflight.json"))
    args = parser.parse_args()

    manifest_path = Path(args.data).resolve()
    manifest_dir = manifest_path.parent
    result: dict = {"data": str(manifest_path), "checkpoint": str(args.checkpoint)}

    # ---------------------------------------------------------------- tokenizer
    p("=" * 78)
    p("1. TOKENIZER / EOS")
    p("=" * 78)
    tokenizer = EquinoxaiTokenizer()
    inner = tokenizer.tokenizer
    vocab = inner.get_vocab_size()
    eid = eos_token_id(tokenizer)
    p(f"tokenizer vocab        : {vocab:,} (config.VOCAB_SIZE={config.VOCAB_SIZE:,})")
    p(f"<|im_start|> id        : {inner.token_to_id('<|im_start|>')}")
    p(f"<|endoftext|> id       : {inner.token_to_id('<|endoftext|>')}")
    p(f"<|im_end|> id          : {inner.token_to_id('<|im_end|>')}")
    p(f"eos_token_id()         : {eid}")
    if vocab != config.VOCAB_SIZE:
        p("FAIL: tokenizer vocabulary does not match config")
        return 1
    if eid != 248046:
        p(f"FAIL: EOS must be 248046, got {eid}")
        return 1
    result["vocab"] = vocab
    result["eos_token_id"] = eid

    # ----------------------------------------------------------------- manifest
    p("")
    p("=" * 78)
    p("2. MANIFEST / DOSYALAR")
    p("=" * 78)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    categories = manifest["categories"]
    p(f"manifest               : {manifest_path}")
    p(f"kategori sayisi        : {len(categories)} -> {sorted(categories)}")
    file_rows = {}
    missing = []
    for name, entry in categories.items():
        for document in entry.get("documents", []):
            raw = Path(document["path"])
            resolved = raw if raw.is_absolute() else (manifest_dir / raw)
            if not resolved.is_file():
                missing.append(str(resolved))
                continue
            lines = sum(1 for line in resolved.open("r", encoding="utf-8-sig") if line.strip())
            file_rows[name] = {
                "file": resolved.name,
                "dir": resolved.parent.name,
                "lines": lines,
                "declared": document.get("document_count"),
            }
            p(f"  {name:24s} {resolved.parent.name}/{resolved.name:28s} "
              f"lines={lines:6d} declared={document.get('document_count')}")
    if missing:
        p(f"FAIL: bulunamayan dosyalar ({len(missing)}): {missing[:3]}")
        return 1
    jsonl_on_disk = sorted(f.name for f in (manifest_dir / "data_v2").glob("*.jsonl"))
    p(f"data_v2 icindeki .jsonl : {len(jsonl_on_disk)} -> {jsonl_on_disk}")
    p(f"V1 kategori adi var mi  : {sorted(set(categories) & V1_CATEGORIES) or 'hayir'}")
    wrong_dir = [name for name, row in file_rows.items() if row["dir"] != "data_v2"]
    if wrong_dir:
        p(f"FAIL: data_v2 disinda dosya: {wrong_dir}")
        return 1
    if len(categories) != 8 or len(jsonl_on_disk) != 8:
        p("FAIL: 8 kategori / 8 dosya bekleniyordu")
        return 1
    result["manifest_files"] = file_rows
    result["v1_categories_present"] = sorted(set(categories) & V1_CATEGORIES)
    result["jsonl_on_disk"] = len(jsonl_on_disk)

    # ------------------------------------------------------------------ dataset
    p("")
    p("=" * 78)
    p("3. VERI YUKLEME (CategoryDataset)")
    p("=" * 78)
    started = time.time()
    dataset = CategoryDataset.from_json(
        str(manifest_path), tokenizer, config.MAX_SEQ_LEN, seed=42,
        validation_fraction=0.1, cache_dir=Path(args.cache_dir), eos_token_id=eid,
    )
    summary = dataset.summary()
    p(f"load suresi            : {time.time() - started:.1f}s")
    p(f"cache                  : {dataset.cache_root}")
    p(f"cache durumu           : {summary['cache_metadata_status']}")
    p(f"gecersiz belge         : {summary['invalid_documents']}")
    p(f"seq_len'den kisa belge : {summary['too_short_documents']}")
    p(f"tekrarli kaynak        : {summary['duplicate_sources']}")

    train_docs = summary["train_documents"]
    val_docs = summary["validation_documents"]
    train_tokens = summary["train_tokens"]
    val_tokens = summary["validation_tokens"]
    p("")
    p(f"{'kategori':24s} {'train_doc':>9s} {'train_tok':>11s} {'val_doc':>8s} {'val_tok':>10s} {'val%':>6s}")
    for name in categories:
        tr_tok = train_tokens.get(name, 0)
        va_tok = val_tokens.get(name, 0)
        share = 100.0 * va_tok / (tr_tok + va_tok) if (tr_tok + va_tok) else 0.0
        p(f"{name:24s} {train_docs.get(name, 0):9d} {tr_tok:11d} "
          f"{val_docs.get(name, 0):8d} {va_tok:10d} {share:5.1f}%")
    total_train = sum(train_tokens.values())
    total_val = sum(val_tokens.values())
    total_all = total_train + total_val
    total_docs = sum(train_docs.values()) + sum(val_docs.values())
    p("-" * 78)
    p(f"{'TOPLAM':24s} {sum(train_docs.values()):9d} {total_train:11d} "
      f"{sum(val_docs.values()):8d} {total_val:10d}")
    p(f"toplam belge           : {total_docs:,}")
    p(f"toplam token           : {total_all:,}")
    p(f"train token            : {total_train:,} ({100.0 * total_train / total_all:.2f}%)")
    p(f"validation token       : {total_val:,} ({100.0 * total_val / total_all:.2f}%)")
    p("beklenen (onceki olcum) : toplam {:,} | train ~{:,} | val {:,}".format(
        EXPECTED["total_tokens"], EXPECTED["train_tokens"], EXPECTED["validation_tokens"]))
    for key, actual in (("total_tokens", total_all), ("train_tokens", total_train),
                        ("validation_tokens", total_val), ("documents", total_docs)):
        delta = 100.0 * (actual - EXPECTED[key]) / EXPECTED[key]
        p(f"  fark {key:18s}: {actual - EXPECTED[key]:+9,d} ({delta:+.3f}%)")
    result.update({
        "train_documents": sum(train_docs.values()),
        "validation_documents": sum(val_docs.values()),
        "documents": total_docs,
        "train_tokens": total_train,
        "validation_tokens": total_val,
        "total_tokens": total_all,
        "per_category": {name: {"train_documents": train_docs.get(name, 0),
                                "train_tokens": train_tokens.get(name, 0),
                                "validation_documents": val_docs.get(name, 0),
                                "validation_tokens": val_tokens.get(name, 0)}
                         for name in categories},
        "invalid_documents": summary["invalid_documents"],
        "short_documents": summary["too_short_documents"],
        "duplicate_sources": summary["duplicate_sources"],
        "cache_dir": str(dataset.cache_root),
        "cache_status": summary["cache_metadata_status"],
    })

    # ------------------------------------------------------------------ weights
    p("")
    p("=" * 78)
    p("4. KATEGORI AGIRLIKLARI")
    p("=" * 78)
    weights = config.TRAIN_CATEGORY_WEIGHTS_V2
    p(f"profil                 : TRAIN_CATEGORY_WEIGHTS_V2 ({len(weights)} anahtar)")
    p(f"agirlik toplami        : {sum(weights.values()):.12f}")
    for name in sorted(weights):
        p(f"  {name:24s} {weights[name]:.2f}")
    unknown = sorted(set(weights) - set(train_docs))
    unw = sorted(name for name in train_docs if name not in weights)
    p(f"bilinmeyen anahtar     : {unknown or 'yok'}")
    p(f"agirliksiz kategori    : {unw or 'yok'}")
    if unknown or unw or abs(sum(weights.values()) - 1.0) > 1e-9:
        p("FAIL: agirliklar V2 kategorileriyle uyusmuyor")
        return 1
    result["category_weights"] = dict(weights)

    # ------------------------------------------------------------------ masking
    p("")
    p("=" * 78)
    p("5. EOS / LOSS MASKESI")
    p("=" * 78)
    example = None
    with (manifest_dir / "data_v2" / "chat.jsonl").open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                example = json.loads(line)["text"]
                break
    turns = parse_chat_turns(example)
    ids, keep = document_token_labels(example, tokenizer, eid)
    eos_count = sum(1 for value in ids if value == eid)
    assistant_turns = sum(1 for turn in turns if turn.role == "assistant")
    kept_text = tokenizer.decode([token for token, flag in zip(ids, keep) if flag])
    p(f"ornek sohbet           : {len(example)} karakter, {len(turns)} tur "
      f"({assistant_turns} assistant)")
    p(f"token / EOS            : {len(ids)} token, {eos_count} EOS(248046)")
    p(f"loss'a giren token     : {sum(keep)} / {len(ids)} "
      f"({100.0 * sum(keep) / len(ids):.1f}%)")
    p(f"loss disi 'Kullanici:' : {'Kullanıcı:' in kept_text}")
    p(f"korunan bolge basi     : {kept_text[:80]!r}")
    if eos_count != assistant_turns:
        p(f"FAIL: EOS sayisi assistant tur sayisina esit degil ({eos_count} != {assistant_turns})")
        return 1
    if "Kullanıcı:" in kept_text:
        p("FAIL: kullanici metni loss'a giriyor")
        return 1
    result["example_chat"] = {"turns": len(turns), "assistant_turns": assistant_turns,
                              "tokens": len(ids), "eos": eos_count,
                              "kept_tokens": sum(keep)}

    cpu = torch.device("cpu")
    dataset.reset_sampling_counts()
    kept_total = mask_total = eos_in_y = eos_kept = 0
    for _ in range(4):
        _, y, mask = dataset.sample_batch_masked(
            "train", 2, cpu, category_weights=weights, pin_memory=False,
            eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
        kept_total += int(mask.sum())
        mask_total += mask.numel()
        eos_in_y += int((y == eid).sum())
        eos_kept += int(((y == eid) & mask).sum())
    sampling = dataset.sampling_summary()
    p("")
    p(f"orneklenen 8 pencere   : maskeli token {mask_total - kept_total} / {mask_total} "
      f"(loss'a giren %{100.0 * kept_total / mask_total:.1f})")
    p(f"hedefte EOS            : {eos_in_y}, loss'ta tutulan {eos_kept}")
    p(f"kategori dagilimi      : {sampling['counts']}")
    p(f"belge sonunda biten    : {dataset.train_boundary_windows} / "
      f"{sampling['total_sequences']} pencere")
    result["sample_windows"] = {"masked_fraction": round(1 - kept_total / mask_total, 4),
                                "eos_in_target": eos_in_y, "eos_kept": eos_kept,
                                "category_counts": sampling["counts"],
                                "boundary_windows": dataset.train_boundary_windows,
                                "windows": sampling["total_sequences"]}

    # ------------------------------------------------------------- split check
    train_paths = {str(doc.path) for docs in dataset.train.values() for doc in docs}
    val_paths = {str(doc.path) for docs in dataset.validation.values() for doc in docs}
    overlap = train_paths & val_paths
    missing_val = summary["categories_without_validation"]
    p("")
    p(f"train/val dosya kesisimi: {len(overlap)}")
    p(f"validation'i olmayan kat: {missing_val or 'yok'}")
    if overlap or missing_val:
        p("FAIL: split butunlugu bozuk")
        return 1
    result["split_overlap"] = len(overlap)

    # ------------------------------------------------------------- duplicates
    p("")
    p("=" * 78)
    p("6. TEKRAR OLCUMU (korpus)")
    p("=" * 78)
    paths = sorted((manifest_dir / "data_v2").glob("*.jsonl"))
    dup = duplicate_stats(paths)
    for key, value in dup.items():
        p(f"  {key:28s}: {value}")
    result["duplicates"] = dup

    # ------------------------------------------------------------- checkpoint
    p("")
    p("=" * 78)
    p("7. BASLANGIC CHECKPOINT")
    p("=" * 78)
    checkpoint_path = Path(args.checkpoint)
    p(f"dosya                  : {checkpoint_path}")
    p(f"boyut / sha256         : {checkpoint_path.stat().st_size:,} bayt / "
      f"{sha256_file(checkpoint_path)[:16]}...")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    p(f"anahtarlar             : {list(state)}")
    p(f"kayitli step           : {state.get('step')}")
    p(f"kayitli eos_token_id   : {state.get('eos_token_id')}")
    p(f"config blogu           : {'var' if isinstance(state.get('config'), dict) else 'YOK'}")
    model = EquinoxAI(gradient_checkpointing=False)
    loaded = model.load_state_dict(state["model"], strict=True)
    params = sum(item.numel() for item in model.parameters())
    p(f"strict load            : missing={list(loaded.missing_keys)} "
      f"unexpected={list(loaded.unexpected_keys)}")
    p(f"parametre sayisi       : {params:,}")
    if loaded.missing_keys or loaded.unexpected_keys:
        p("FAIL: strict yukleme temiz degil")
        return 1
    if not isinstance(state.get("config"), dict):
        p("FAIL: checkpoint'te config yok; --init-from reddeder")
        return 1
    if state.get("eos_token_id") not in (None, 248046):
        p(f"FAIL: checkpoint EOS {state.get('eos_token_id')} != 248046")
        return 1
    result.update({"checkpoint_step": state.get("step"), "parameters": params,
                   "checkpoint_sha256": sha256_file(checkpoint_path),
                   "checkpoint_config": state.get("config")})

    # ------------------------------------------------------------------ eval
    if not args.skip_eval:
        p("")
        p("=" * 78)
        p(f"8. BASLANGIC VALIDATION LOSS ({args.eval_windows} sabit pencere, "
          f"batch={config.BATCH_SIZE}, BF16)")
        p("=" * 78)
        if not torch.cuda.is_available():
            p("FAIL: CUDA yok")
            return 1
        device = torch.device("cuda")
        eval_model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
        eval_model.load_state_dict(state["model"], strict=True)
        started = time.time()
        metrics = category_macro_metrics(
            eval_model, dataset, device=device, amp_enabled=True,
            amp_dtype=torch.bfloat16, windows=args.eval_windows,
            batch_size=config.BATCH_SIZE)
        p(f"sure                   : {time.time() - started:.1f}s")
        p(f"assistant_answer_loss  : overall={metrics['assistant_answer']['loss']:.4f} "
          f"ppl={metrics['assistant_answer']['perplexity']:.4g} "
          f"acc={100 * metrics['assistant_answer']['accuracy']:.3f}% "
          f"tokens={metrics['assistant_answer']['tokens']}")
        p(f"all_token_loss         : overall={metrics['all_token']['loss']:.4f} "
          f"ppl={metrics['all_token']['perplexity']:.4g} "
          f"acc={100 * metrics['all_token']['accuracy']:.3f}% "
          f"tokens={metrics['all_token']['tokens']}")
        p(f"macro                  : assistant_answer={metrics['assistant_answer_macro_loss']:.4f} "
          f"all_token={metrics['all_token_macro_loss']:.4f}")
        for name, pair in metrics["per_category"].items():
            item = pair["assistant_answer"]
            p(f"  {name:24s} answer_loss={item['loss']:8.4f} "
              f"all_loss={pair['all_token']['loss']:8.4f} "
              f"acc={100 * item['accuracy']:6.3f}% tokens={item['tokens']}")
        result["baseline_validation"] = {
            "assistant_answer": metrics["assistant_answer"],
            "all_token": metrics["all_token"],
            "assistant_answer_macro_loss": metrics["assistant_answer_macro_loss"],
            "all_token_macro_loss": metrics["all_token_macro_loss"],
            "per_category": {name: {"assistant_answer": pair["assistant_answer"],
                                    "all_token": pair["all_token"]}
                             for name, pair in metrics["per_category"].items()},
        }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    p("")
    p(f"SONUC JSON             : {out_path}")
    p(" Tum kontroller gecti." if not missing else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
