"""K1 milestone evaluation for EquinoxAI.

Evaluates an in-memory model (or a checkpoint) without writing weights and
writes ``stage_k1_<step>.json`` / ``.md`` reports.

Generation prompts deliberately use formats that exist in the corpus:
  * qa_chat dialogues are ``Name: ...`` turn pairs,
  * math documents use ``Problem N: ...`` / ``Çözüm: ...``,
  * prose documents start mid-sentence without any chat template.

No ``Soru:`` / ``Cevap:`` / ``EquinoxAI:`` scaffolding is used: those strings
do not occur anywhere in the training corpus.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config
from dataset import CategoryDataset
from tokenizer import EquinoxaiTokenizer
from evaluate import safe_perplexity

GEN_PROMPTS = [
    {
        "name": "turkish_capital",
        "category": "qa_chat",
        "format": "qa_chat diyalog (Name: ...)",
        "prompt": "Elif: Türkiye'nin başkenti neresidir?\nMehmet:",
        "expect": ["ankara"],
    },
    {
        "name": "water_formula",
        "category": "qa_chat",
        "format": "qa_chat diyalog (Name: ...)",
        "prompt": "Ayla: Suyun kimyasal formülü nedir?\nBurak:",
        "expect": ["h2o", "h₂o"],
    },
    {
        "name": "math_product",
        "category": "mathematics_logic",
        "format": "mathematics_logic (Problem N: ... / Çözüm:)",
        "prompt": "Problem 1: 12 × 8 kaçtır?\nÇözüm:",
        "expect": ["96"],
    },
    {
        "name": "python_print",
        "category": "coding_programming",
        "format": "coding_programming düz metin",
        "prompt": "Python'da ekrana yazı yazdırmak için kullanılan komut",
        "expect": ["print"],
    },
    {
        "name": "javascript_definition",
        "category": "qa_chat",
        "format": "qa_chat diyalog (Name: ...)",
        "prompt": "Deniz: JavaScript nedir?\nSelin:",
        "expect": ["program"],
    },
]


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def load_dataset(data_path) -> CategoryDataset:
    data_path = Path(data_path)
    tokenizer = EquinoxaiTokenizer()
    return CategoryDataset.from_json(
        data_path,
        tokenizer,
        config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=data_path.parent / ".token_cache",
        eos_token_id=(tokenizer.tokenizer.token_to_id("<|im_end|>")
                      or tokenizer.tokenizer.token_to_id("<|endoftext|>")),
    )


# ----------------------------------------------------------------------
# Validation metrics
# ----------------------------------------------------------------------

@torch.no_grad()
def windows_metrics(model, dataset, device, amp_enabled, amp_dtype,
                    windows=20, batch_size=1, category=None):
    # Sabit pencereler: her değerlendirmede aynı örnekler, eğitim
    # örneklemesinden ve kategori ağırlıklarından bağımsız.
    if hasattr(dataset, "validation_windows"):
        batches = [(window[:, :-1].long().to(device), window[:, 1:].long().to(device))
                   for window in dataset.validation_windows(windows, batch_size, category)]
    else:
        dataset.validation_rng.seed(dataset.seed + 1)
        batches = []
        for _ in range(windows):
            weights = {category: 1.0} if category else None
            batches.append(dataset.sample_batch(
                "validation", batch_size, device,
                category_weights=weights, pin_memory=True,
            ))
    loss_sum = 0.0
    correct = 0
    count = 0
    for x, y in batches:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(x)
        loss_sum += float(F.cross_entropy(
            logits.float().reshape(-1, config.VOCAB_SIZE),
            y.reshape(-1),
            reduction="sum",
        ).item())
        correct += int((logits.argmax(-1) == y).sum().item())
        count += y.numel()
    mean = loss_sum / count
    return {
        "loss": mean,
        "perplexity": safe_perplexity(mean),
        "accuracy": correct / count,
        "tokens": count,
        "windows": windows,
    }


def _sum_loss(model, x, y, amp_enabled, amp_dtype):
    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_enabled):
        logits = model(x)
    loss = F.cross_entropy(
        logits.float().reshape(-1, config.VOCAB_SIZE),
        y.reshape(-1),
        reduction="sum",
    )
    return float(loss.item()), int(y.numel())


@torch.no_grad()
def _delta_probe(model, dataset, device, amp_enabled, amp_dtype, windows=20):
    """Shuffle-delta and zero-embedding-delta on identical validation windows.

    shuffle-delta      : aynı pencerelerde giriş token sırası karıştırılır,
                         hedefler aynı kalır. Model sırayı kullanıyorsa loss artar.
    zero-embedding-delta: token embedding çıkışı sıfırlanır (LM head ağırlıkları
                         korunur), yani modele yalnızca konum bilgisi verilir.
                         Değer büyükse içerik temsili gerçekten kullanılıyordur.
    """
    if hasattr(dataset, "validation_windows"):
        pairs = [(window[:, :-1].long().to(device), window[:, 1:].long().to(device))
                 for window in dataset.validation_windows(windows, 1)]
    else:
        dataset.validation_rng.seed(dataset.seed + 1)
        pairs = []
        for _ in range(windows):
            x, y = dataset.sample_batch("validation", 1, device, pin_memory=True)
            pairs.append((x, y))

    base_sum = shuf_sum = zero_sum = 0
    total = 0
    gen = torch.Generator(device="cpu").manual_seed(20261128)

    def zero_hook(module, inputs, output):
        return torch.zeros_like(output)

    # Baseline ve shuffle, sifirlama hook'u KAYITLI DEGILKEN olculur.
    for x, y in pairs:
        s, n = _sum_loss(model, x, y, amp_enabled, amp_dtype)
        base_sum += s
        total += n
        perm = torch.randperm(x.size(1), generator=gen).to(x.device)
        s2, _ = _sum_loss(model, x[:, perm], y, amp_enabled, amp_dtype)
        shuf_sum += s2

    handle = model.embedding.register_forward_hook(zero_hook)
    try:
        for x, y in pairs:
            s3, _ = _sum_loss(model, x, y, amp_enabled, amp_dtype)
            zero_sum += s3
    finally:
        handle.remove()

    base = base_sum / total
    shuffled = shuf_sum / total
    zeroed = zero_sum / total
    return {
        "windows": windows,
        "tokens": total,
        "baseline_loss": base,
        "shuffled_input_loss": shuffled,
        "shuffle_delta": shuffled - base,
        "zero_embedding_loss": zeroed,
        "zero_embedding_delta": zeroed - base,
        "note": ("shuffle-delta: giriş sırası bozulunca loss artışı; "
                 "zero-embedding-delta: token embedding sıfırlanınca loss artışı. "
                 "Her ikisi de aynı 20 validation penceresinde ölçülür."),
    }


# ----------------------------------------------------------------------
# Prompt sensitivity (FP32)
# ----------------------------------------------------------------------

@torch.no_grad()
def prompt_sensitivity(model, tokenizer, device):
    model.eval()
    logits = []
    tokens = []
    for item in GEN_PROMPTS:
        ids = torch.tensor([tokenizer.encode(item["prompt"])], dtype=torch.long, device=device)
        tokens.append(int(ids.size(1)))
        with torch.autocast(device_type=device.type, enabled=False):
            out = model(ids)[0, -1].float()
        logits.append(out)

    def cos(a, b):
        return float(F.cosine_similarity(a, b, dim=0))

    n = len(logits)
    cos_matrix = [[round(cos(logits[i], logits[j]), 6) for j in range(n)] for i in range(n)]
    maxdiff = [[round(float((logits[i] - logits[j]).abs().max()), 6) for j in range(n)]
               for i in range(n)]
    details = []
    for i, item in enumerate(GEN_PROMPTS):
        probs = torch.softmax(logits[i], dim=-1)
        details.append({
            "name": item["name"],
            "tokens": tokens[i],
            "logit_std": round(float(logits[i].std()), 4),
            "entropy": round(float(-(probs * torch.log(probs)).sum()), 4),
            "top1_id": int(logits[i].argmax()),
            "top1_text": tokenizer.decode([int(logits[i].argmax())]),
            "top5": [tokenizer.decode([int(t)]) for t in logits[i].topk(5).indices],
        })
    off = [cos_matrix[i][j] for i in range(n) for j in range(n) if i != j]
    offd = [maxdiff[i][j] for i in range(n) for j in range(n) if i != j]
    return {
        "precision": "fp32",
        "prompts": details,
        "cosine_matrix": cos_matrix,
        "maxdiff_matrix": maxdiff,
        "min_offdiag_cosine": round(min(off), 6),
        "max_offdiag_maxdiff": round(max(offd), 6),
        "mean_offdiag_cosine": round(sum(off) / len(off), 6),
        "reference_before_k1": {"min_offdiag_cosine": 0.999992, "max_maxdiff": 0.4454},
    }


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------

@torch.no_grad()
def generation(model, tokenizer, device, eos_id, max_new_tokens=60):
    model.eval()
    results = []
    for item in GEN_PROMPTS:
        ids = torch.tensor([tokenizer.encode(item["prompt"])], dtype=torch.long, device=device)
        torch.manual_seed(1234)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1234)
        output = model.generate(
            ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40,
            eos_token_id=eos_id,
        )
        completion = tokenizer.decode(output[0, ids.size(1):].tolist())
        folded = completion.casefold()
        hits = [value for value in item.get("expect", []) if value.casefold() in folded]
        results.append({
            "name": item["name"],
            "category": item["category"],
            "format": item["format"],
            "prompt": item["prompt"],
            "completion": completion,
            "expected_any": item.get("expect", []),
            "matched": hits,
            "passed": bool(hits) if item.get("expect") else None,
        })
    return results


# ----------------------------------------------------------------------
# Checkpoint integrity
# ----------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_integrity(path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "exists": False}
    state = torch.load(path, map_location="cpu", weights_only=False)
    weights = state.get("model", {})
    seen = set()
    parameters = 0
    finite = True
    for value in weights.values():
        if not torch.is_tensor(value):
            continue
        storage = value.untyped_storage().data_ptr()
        if storage not in seen:
            seen.add(storage)
            parameters += value.numel()
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            finite = False
    rng = state.get("rng") or {}
    return {
        "path": str(path),
        "exists": True,
        "size_mb": round(path.stat().st_size / (1024 ** 2), 1),
        "sha256": _sha256(path),
        "step": state.get("step"),
        "keys": sorted(state.keys()),
        "model_parameters": parameters,
        "all_weights_finite": finite,
        "has_optimizer": bool(state.get("optimizer")),
        "has_scheduler": bool(state.get("scheduler")),
        "scheduler_total_steps": state.get("scheduler_total_steps"),
        "rng_streams": sorted(rng.keys()) if isinstance(rng, dict) else [],
        "saved_config": state.get("config"),
    }


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

def evaluate_model(model, dataset, tokenizer, device, amp_enabled, amp_dtype,
                   train_loss=None, step=0):
    model.eval()
    eval_windows = int(getattr(config, "VALIDATION_WINDOWS", 20))
    overall = windows_metrics(model, dataset, device, amp_enabled, amp_dtype,
                              windows=eval_windows)
    per_category = {
        name: windows_metrics(model, dataset, device, amp_enabled, amp_dtype,
                              windows=eval_windows, category=name)
        for name in dataset.validation
    }
    deltas = _delta_probe(model, dataset, device, amp_enabled, amp_dtype, windows=20)
    sensitivity = prompt_sensitivity(model, tokenizer, device)
    eos_id = tokenizer.tokenizer.token_to_id("<|im_end|>")
    generations = generation(model, tokenizer, device, eos_id)
    model.train()

    finite = (math.isfinite(overall["loss"])
              and all(math.isfinite(item["loss"]) for item in per_category.values())
              and all(math.isfinite(v) for v in
                      (deltas["baseline_loss"], deltas["shuffle_delta"], deltas["zero_embedding_delta"])))
    passed = sum(1 for item in generations if item["passed"] is True)
    failed = sum(1 for item in generations if item["passed"] is False)

    memory = {}
    if device.type == "cuda":
        memory = {
            "allocated_gb": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
            "reserved_gb": round(torch.cuda.memory_reserved() / (1024 ** 3), 3),
            "max_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "max_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3),
        }

    return {
        "step": step,
        "train_loss_at_milestone": train_loss,
        "overall_validation": overall,
        "per_category_validation": per_category,
        "macro_category_validation": {
            "loss": round(sum(item["loss"] for item in per_category.values())
                          / max(1, len(per_category)), 6),
            "perplexity": safe_perplexity(sum(item["loss"] for item in per_category.values())
                                          / max(1, len(per_category))),
            "categories": len(per_category),
            "note": "Kategori loss'larının eşit ağırlıklı ortalaması; büyük "
                    "kategorilerin küçük kategorilerdeki bozulmayı maskesini engeller.",
        },
        "prompt_sensitivity": sensitivity,
        "deltas": deltas,
        "generation": generations,
        "generation_summary": {"passed": passed, "failed": failed,
                               "skipped": len(generations) - passed - failed},
        "finite": finite,
        "cuda_memory": memory,
        "prompt_format_note": ("Promptlar korpustaki gerçek formatlardan alınmıştır: "
                               "qa_chat diyalogları 'Ad: ...', matematik 'Problem N: ...' / "
                               "'Çözüm:', düz metin cümle başlangıçları. Korpusta 'Soru:', "
                               "'Cevap:' veya 'EquinoxAI:' geçmez."),
    }


def write_reports(report, output_dir, name=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    step = report["step"]
    name = name or f"stage_k1_{step:04d}"
    json_path = output_dir / f"{name}.json"
    md_path = output_dir / f"{name}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    overall = report["overall_validation"]
    deltas = report["deltas"]
    sens = report["prompt_sensitivity"]
    lines = [
        f"# EquinoxAI K1 Aşama Raporu — {step} adım",
        "",
        f"- Checkpoint: `{report.get('checkpoint', '—')}`",
        f"- Train loss (son adım): {report.get('train_loss_at_milestone')}",
        f"- Validation loss: **{overall['loss']:.6f}**",
        f"- Perplexity: **{overall['perplexity']:.6g}**",
        f"- Token accuracy: {overall['accuracy'] * 100:.4f}%",
        f"- Değerlendirilen token: {overall['tokens']}",
        f"- Sonlu (NaN/Inf yok): {report['finite']}",
        "",
        "## Kategori bazında validation",
        "",
        "| Kategori | Loss | Perplexity | Accuracy | Token |",
        "|---|---:|---:|---:|---:|",
    ]
    for category, item in report["per_category_validation"].items():
        lines.append(f"| {category} | {item['loss']:.6f} | {item['perplexity']:.6g} | "
                     f"{item['accuracy'] * 100:.3f}% | {item['tokens']} |")
    lines += [
        "",
        "## Prompt duyarlılığı (FP32 logitler)",
        "",
        f"- Minimum çapraz kosinüs: **{sens['min_offdiag_cosine']}**",
        f"- Ortalama çapraz kosinüs: {sens['mean_offdiag_cosine']}",
        f"- Maksimum çapraz |logit farkı|: {sens['max_offdiag_maxdiff']}",
        "",
        "| Prompt | Token | Logit std | Entropi | Top-1 |",
        "|---|---:|---:|---:|---|",
    ]
    for item in sens["prompts"]:
        lines.append(f"| {item['name']} | {item['tokens']} | {item['logit_std']} | "
                     f"{item['entropy']} | `{item['top1_text']}` |")
    lines += [
        "",
        "## Shuffle-delta ve zero-embedding-delta",
        "",
        f"- Baseline loss: {deltas['baseline_loss']:.6f}",
        f"- Karıştırılmış giriş loss: {deltas['shuffled_input_loss']:.6f} "
        f"(delta **{deltas['shuffle_delta']:+.6f}**)",
        f"- Sıfırlanmış embedding loss: {deltas['zero_embedding_loss']:.6f} "
        f"(delta **{deltas['zero_embedding_delta']:+.6f}**)",
        "",
        "## Üretim testleri",
        "",
    ]
    for item in report["generation"]:
        status = "GEÇTİ" if item["passed"] is True else "BAŞARISIZ" if item["passed"] is False else "KONTROL YOK"
        lines += [f"### {item['name']} — {status}", "",
                  f"Format: {item['format']}", "",
                  f"Prompt: `{item['prompt']}`", "",
                  f"```\n{item['completion'][:600]}\n```", ""]
    lines += ["## Checkpoint bütünlüğü", ""]
    for label, info in (report.get("checkpoints") or {}).items():
        lines += [f"**{label}**", "", "```json",
                  json.dumps(info, ensure_ascii=False, indent=2, default=str), "```", ""]
    if report.get("cuda_memory"):
        lines += ["## CUDA bellek", "",
                  "```json", json.dumps(report["cuda_memory"], indent=2), "```", ""]
    if report.get("comparison"):
        lines += ["## Önceki koşu ile karşılaştırma", "",
                  "```json", json.dumps(report["comparison"], ensure_ascii=False, indent=2,
                                        default=str), "```", ""]
    lines += ["## Not", "", report["prompt_format_note"], ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
