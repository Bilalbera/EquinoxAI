"""Comprehensive milestone evaluation for EquinoxAI staged training.

Runs only on an existing checkpoint. It never trains and never writes model
weights; it writes a JSON + Markdown report under ``training/stage_reports``.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
import chat_format
from dataset import CategoryDataset
from evaluate import load_model_checkpoint, paired_validation_metrics
from tokenizer import EquinoxaiTokenizer

PROMPTS = [
    {
        "name": "turkish_capital",
        "language": "tr",
        "prompt": "Türkiye'nin başkenti neresidir?",
        "expect": "ankara",
        "kind": "contains",
    },
    {
        "name": "turkish_water",
        "language": "tr",
        "prompt": "Suyun kimyasal formülü nedir?",
        "expect": "h2o",
        "kind": "contains",
    },
    {
        "name": "math_product",
        "language": "math",
        "prompt": "12 x 8 =",
        "expect": "96",
        "kind": "contains",
    },
    {
        "name": "python_add",
        "language": "python",
        "prompt": "def topla(a, b):\n    return ",
        "kind": "python",
    },
    {
        "name": "javascript_add",
        "language": "javascript",
        "prompt": "function topla(a, b) {\n    return ",
        "kind": "javascript",
    },
]


def build_generation_prompt(question: str) -> str:
    """İstemi eğitimdeki ``Kullanıcı: ... / EquinoxAI:`` biçimine sarar.

    Daha önce burada ham ``Soru: ... / Cevap:`` metni kullanılıyordu; bu biçim
    eğitim verisinde hiç geçmiyor (934 belgenin 0'ında ``Soru:``/``Cevap:``
    yok) ve üretim sonucu temsil etmiyordu.
    """
    return (chat_format.render_turn_preserving("user", question)
            + "\n" + chat_format.ASSISTANT_PREFIX)


def _load_dataset(data_path: Path, tokenizer) -> CategoryDataset:
    return CategoryDataset.from_json(
        data_path,
        tokenizer,
        config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=data_path.parent / ".token_cache",
        eos_token_id=tokenizer.tokenizer.token_to_id("<|im_end|>"),
    )


@torch.no_grad()
def _windows_metrics(model, dataset, device, amp_enabled, amp_dtype, category=None, windows=20):
    """Aşama değerlendirmesi; eğitimle aynı fonksiyonu kullanır.

    Daha önce burada maskesiz ``sample_batch`` kullanılıyordu ve aynı adım
    için eğitimden farklı bir sayı üretiyordu. Artık ``evaluate`` içindeki
    ``paired_validation_metrics`` çağrılır: ``assistant_answer_loss`` (maskeli)
    ve ``all_token_loss`` (maskesiz) ayrı adlarla döner.
    """
    return paired_validation_metrics(
        model, dataset, device, amp_enabled, amp_dtype,
        windows=windows, batch_size=1, category=category)


def _generation_tests(model, tokenizer, device, eos_id):
    results = []
    model.eval()
    for item in PROMPTS:
        prompt_text = build_generation_prompt(item["prompt"])
        prompt_ids = torch.tensor(
            [tokenizer.encode(prompt_text)], dtype=torch.long, device=device
        )
        torch.manual_seed(1234)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1234)
        output_ids = model.generate(
            prompt_ids, max_new_tokens=60, temperature=0.8, top_k=40, eos_token_id=eos_id
        )
        completion = tokenizer.decode(output_ids[0, prompt_ids.size(1):].tolist())
        text = item["prompt"] + completion
        passed = None
        detail = ""
        if item["kind"] == "contains":
            passed = item["expect"].lower() in completion.casefold()
        elif item["kind"] == "python":
            try:
                ast.parse(text)
                passed = True
            except SyntaxError as error:
                passed = False
                detail = str(error)
        elif item["kind"] == "javascript":
            node = shutil.which("node")
            if node is None:
                passed = None
                detail = "node bulunamadı; sözdizimi doğrulanamadı"
            else:
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                                 encoding="utf-8") as handle:
                    handle.write(text + "\n}")
                    name = handle.name
                try:
                    check = subprocess.run([node, "--check", name], capture_output=True,
                                           text=True, encoding="utf-8", errors="replace",
                                           timeout=20)
                    passed = check.returncode == 0
                    detail = (check.stderr or "").strip()[:300]
                finally:
                    Path(name).unlink(missing_ok=True)
        results.append({
            "name": item["name"],
            "language": item["language"],
            "prompt": item["prompt"],
            "prompt_text": prompt_text,
            "completion": completion,
            "expected": item.get("expect"),
            "passed": passed,
            "detail": detail,
        })
    return results


def _corpus_texts(data_path: Path) -> list[str]:
    manifest = json.loads(data_path.read_text(encoding="utf-8-sig"))
    texts = []
    for entry in manifest["categories"].values():
        for item in entry.get("documents", []):
            path = data_path.parent / item["path"]
            with path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        if isinstance(row.get("text"), str):
                            texts.append(row["text"])
    return texts


def _memorization(generations, data_path, n=10):
    """Share of generated n-grams that appear verbatim in the corpus."""
    words = lambda value: re.findall(r"\w+", value.casefold())
    corpus = set()
    for text in _corpus_texts(data_path):
        tokens = words(text)
        corpus.update(tuple(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1)))
    generated = 0
    matched = 0
    per_prompt = []
    for item in generations:
        tokens = words(item["completion"])
        grams = [tuple(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))]
        hits = sum(1 for gram in grams if gram in corpus)
        generated += len(grams)
        matched += hits
        per_prompt.append({"name": item["name"], "ngrams": len(grams), "matched": hits})
    return {
        "ngram_size": n,
        "generated_ngrams": generated,
        "matched_ngrams": matched,
        "overlap": matched / generated if generated else 0.0,
        "per_prompt": per_prompt,
        "caveat": "Korpus tüm split'leri içerir; bu bir ezber göstergesidir, kesin kanıt değildir.",
    }


def _checkpoint_integrity(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model_state = state.get("model", {})
    finite = all(bool(torch.isfinite(value).all()) for value in model_state.values()
                 if torch.is_tensor(value) and value.is_floating_point())
    seen_storages = set()
    parameters = 0
    for value in model_state.values():
        if not torch.is_tensor(value):
            continue
        storage = value.untyped_storage().data_ptr()
        if storage not in seen_storages:
            seen_storages.add(storage)
            parameters += value.numel()
    return {
        "path": str(path),
        "size_mb": path.stat().st_size / (1024 ** 2),
        "keys": sorted(state.keys()),
        "step": state.get("step"),
        "optimizer_step": state.get("optimizer_step"),
        "has_optimizer": bool(state.get("optimizer")),
        "has_scheduler": bool(state.get("scheduler")),
        "has_rng": bool(state.get("rng")),
        "max_seq_len": (state.get("config") or {}).get("max_seq_len"),
        "parameters": parameters,
        "all_weights_finite": finite,
    }


def run_stage_evaluation(checkpoint_path, data_path, step, device, amp_enabled,
                         amp_dtype, train_loss=None, output_dir=None):
    checkpoint_path = Path(checkpoint_path)
    data_path = Path(data_path)
    output_dir = Path(output_dir or (data_path.parent / "stage_reports"))
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = EquinoxaiTokenizer()
    dataset = _load_dataset(data_path, tokenizer)
    model = load_model_checkpoint(checkpoint_path, device)
    model.eval()
    eos_id = tokenizer.tokenizer.token_to_id("<|im_end|>")

    started = time.time()
    overall = _windows_metrics(model, dataset, device, amp_enabled, amp_dtype, windows=20)
    per_category = {}
    for category in dataset.validation:
        per_category[category] = _windows_metrics(
            model, dataset, device, amp_enabled, amp_dtype, category=category, windows=10
        )

    generations = _generation_tests(model, tokenizer, device, eos_id)
    memorization = _memorization(generations, data_path)

    latest = checkpoint_path
    best = checkpoint_path.with_name(checkpoint_path.stem + "_best" + checkpoint_path.suffix)
    checkpoint_info = {"latest": _checkpoint_integrity(latest)}
    if best.is_file():
        checkpoint_info["best"] = _checkpoint_integrity(best)

    finite = all(
        math.isfinite(pair[key]["loss"])
        for pair in [overall, *per_category.values()]
        for key in ("assistant_answer", "all_token")
    )
    passed_generation = sum(1 for item in generations if item["passed"] is True)
    failed_generation = sum(1 for item in generations if item["passed"] is False)
    skipped_generation = sum(1 for item in generations if item["passed"] is None)

    previous = None
    for candidate in sorted(output_dir.glob("stage_*.json")):
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if value.get("step") != step:
            previous = value
    delta = None
    if previous:
        previous_all = (previous.get("all_token_validation")
                        or previous.get("overall_validation") or {})
        if previous_all.get("loss") is not None:
            delta = overall["all_token"]["loss"] - previous_all["loss"]

    report = {
        "step": step,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "train_loss_last_stage": train_loss,
        "assistant_answer_validation": overall["assistant_answer"],
        "all_token_validation": overall["all_token"],
        "per_category_validation": per_category,
        "all_token_loss_change_vs_previous": delta,
        "finite": finite,
        "generation": generations,
        "generation_summary": {
            "passed": passed_generation,
            "failed": failed_generation,
            "skipped": skipped_generation,
        },
        "memorization": memorization,
        "checkpoint_integrity": checkpoint_info,
        "elapsed_seconds": time.time() - started,
    }

    json_path = output_dir / f"stage_{step:07d}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    answer = overall["assistant_answer"]
    all_tokens = overall["all_token"]
    lines = [
        f"# EquinoxAI Aşama Raporu — {step} adım",
        "",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- assistant_answer_loss (maskeli): **{answer['loss']:.6f}** "
        f"(ppl {answer['perplexity']:.6g}, acc {answer['accuracy'] * 100:.4f}%, "
        f"token {answer['tokens']})",
        f"- all_token_loss (maskesiz): **{all_tokens['loss']:.6f}** "
        f"(ppl {all_tokens['perplexity']:.6g}, acc {all_tokens['accuracy'] * 100:.4f}%, "
        f"token {all_tokens['tokens']})",
        f"- Son aşama train loss: {train_loss if train_loss is not None else '—'}",
        f"- Önceki rapora göre all_token_loss değişimi: {delta if delta is not None else '—'}",
        f"- Sonlu loss: {finite}",
        f"- Üretim testleri: {passed_generation} geçti, {failed_generation} başarısız, "
        f"{skipped_generation} atlandı",
        "",
        "## Kategori bazında validation",
        "",
        "| Kategori | assistant_answer_loss | all_token_loss | Assistant acc | Token |",
        "|---|---:|---:|---:|---:|",
    ]
    for category, pair in per_category.items():
        item = pair["assistant_answer"]
        lines.append(f"| {category} | {item['loss']:.6f} | "
                     f"{pair['all_token']['loss']:.6f} | "
                     f"{item['accuracy'] * 100:.3f}% | {item['tokens']} |")
    lines += ["", "## Üretim testleri", ""]
    for item in generations:
        status = "GEÇTİ" if item["passed"] is True else "BAŞARISIZ" if item["passed"] is False else "ATLANDI"
        lines += [f"### {item['name']} — {status}", "", f"```\n{item['completion'][:400]}\n```", ""]
        if item["detail"]:
            lines.append(f"Not: {item['detail']}")
            lines.append("")
    lines += [
        "## Ezberleme göstergesi",
        "",
        f"{memorization['matched_ngrams']}/{memorization['generated_ngrams']} üretilen "
        f"{memorization['ngram_size']}-gram korpusta bulundu "
        f"(oran {memorization['overlap']:.3f}). {memorization['caveat']}",
        "",
        "## Checkpoint bütünlüğü",
        "",
        f"```json\n{json.dumps(checkpoint_info, ensure_ascii=False, indent=2, default=str)}\n```",
        "",
    ]
    (output_dir / f"stage_{step:07d}.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2, default=str), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=str(ROOT / "training" / "dataset.json"))
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output-dir", default=str(ROOT / "training" / "stage_reports"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    run_stage_evaluation(Path(args.checkpoint), Path(args.data), args.step, device,
                         amp_enabled, amp_dtype, output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()
