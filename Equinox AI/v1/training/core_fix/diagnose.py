"""EquinoxAI 1.0 cekirdek teshis (salt-okunur).

Gerçek tensorler ve gerçek metinlerle dogrular:

* checkpoint kimligi ve adimi (SHA-256),
* tokenizer ozel tokenlari ve Turkce roundtrip,
* egitim maskesinin (chat_token_labels) kullanici/assistant ayrimi,
* dataset orneklemesinde maskenin hedefle hizasi,
* egitim ile inference chat formatinin birebir uyumu,
* sohbet verisindeki assistant cevaplarinin sayi yogunlugu,
* 6 gerçek sohbet testi + 18 istemli benchmark (mevcut varsayilan ayarlarla).

Cikti: training/core_fix/reports/diagnose_before.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tests" / "generation"))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
import test_conversation_benchmark as benchmark  # noqa: E402

CKPT = ROOT / "training" / "checkpoints" / "equinoxai_k3_chat_b_best.pt"
MANIFEST = ROOT / "training" / "dataset_k3.json"


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# (anahtar, soru, gecmis, kabul olcutu)
REAL_TESTS = [
    ("greeting", "Selam, nasılsın?", [],
     lambda t: len(t.split()) >= 3 and sum(c.isalpha() for c in t) > 0 and
     sum(c.isdigit() for c in t) / max(1, len(t)) < 0.2),
    ("self_intro", "Bana kendini tanıtır mısın?", [],
     lambda t: ("equinox" in t.casefold() or "yapay zeka" in t.casefold()
                 or "asistan" in t.casefold() or "model" in t.casefold())
     and len(t.split()) >= 8),
    ("math_25x48", "25 × 48 kaçtır? İşlemini açıkla.", [],
     lambda t: "1200" in t.replace(".", "").replace(",", "")),
    ("capital", "Türkiye'nin başkenti neresidir?", [],
     lambda t: "ankara" in t.casefold()),
    ("python_func", "Python'da iki sayıyı toplayan fonksiyon yaz.", [],
     lambda t: "def " in t and "(" in t and ")" in t and ":" in t),
    ("context_followup", "Bir önceki cevabında hangi programlama dilinden bahsettin?",
     [("Python'da bir liste nedir?", "Python'da liste, birden çok değeri tek bir değişkende tutan sıralı bir veri yapısıdır.")],
     lambda t: "python" in t.casefold()),
]


def load_model(path: Path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


def generate(model, tokenizer, device, amp_dtype, history, message,
             tokens=80, temperature=0.8, top_k=40,
             top_p=None, rep=None, ngram=None):
    budget = config.MAX_SEQ_LEN - tokens - 4
    ids, prompt = chat_format.encode_prompt(tokenizer, history, message, budget)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    torch.manual_seed(1234)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(1234)
    started = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids, max_new_tokens=tokens, temperature=temperature,
                             top_k=top_k, top_p=top_p, repetition_penalty=rep,
                             no_repeat_ngram_size=ngram,
                             eos_token_id=chat_format.eos_token_id(tokenizer))
    elapsed = time.perf_counter() - started
    new_ids = out[0, len(ids):].tolist()
    text = tokenizer.decode(new_ids).strip()
    return {
        "prompt": prompt, "text": text, "tokens": len(new_ids),
        "seconds": round(elapsed, 3),
        "eos": bool(new_ids and new_ids[-1] == chat_format.eos_token_id(tokenizer)),
        "repeat": benchmark.token_4gram_repeat(new_ids),
        "digits": benchmark.digit_share(text),
        "empty": not text.strip(),
    }


def run_real_tests(model, tokenizer, device, amp_dtype, **decoding):
    results = []
    for key, question, history, criterion in REAL_TESTS:
        record = generate(model, tokenizer, device, amp_dtype, history, question, **decoding)
        record.update({"key": key, "question": question,
                       "passed": bool(not record["empty"] and criterion(record["text"]))})
        results.append(record)
        print(f"[real] {'PASS' if record['passed'] else 'FAIL'} {key}: {record['text'][:110]!r}")
    return {
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "meaningful": sum(1 for r in results if not r["empty"]),
        "eos_hits": sum(1 for r in results if r["eos"]),
        "avg_repeat": round(sum(r["repeat"] for r in results) / len(results), 4),
        "avg_digits": round(sum(r["digits"] for r in results) / len(results), 4),
        "results": results,
    }


def mask_demo(tokenizer):
    sample = "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba! Nasılsın?"
    ids, keep = chat_format.chat_token_labels(sample, tokenizer, chat_format.eos_token_id(tokenizer))
    tokens = [tokenizer.decode([i]) for i in ids]
    rows = [{"id": i, "token": t, "keep": bool(k)} for i, t, k in zip(ids, tokens, keep)]
    kept_text = tokenizer.decode([i for i, k in zip(ids, keep) if k])
    masked_text = tokenizer.decode([i for i, k in zip(ids, keep) if not k])
    return {
        "sample": sample, "tokens": rows,
        "kept_text": kept_text, "masked_text": masked_text,
        "keep_count": sum(1 for k in keep if k), "total": len(ids),
    }


def dataset_alignment(dataset, device, tokenizer):
    x, y, mask = dataset.sample_batch_masked("train", 1, device, pin_memory=False,
                                             eos_boundary_fraction=getattr(config, "EOS_BOUNDARY_FRACTION", 0.0))
    kept = int(mask.sum().item())
    total = int(mask.numel())
    supervised_ids = y.masked_fill(~mask.bool(), -100)
    first = supervised_ids[0][supervised_ids[0] != -100][:60].tolist()
    return {
        "mask_shape": list(mask.shape), "target_shape": list(y.shape),
        "aligned": list(mask.shape) == list(y.shape),
        "kept_positions": kept, "total_positions": total,
        "kept_ratio": round(kept / total, 4),
        "first_supervised_text": tokenizer.decode(first),
    }


def format_equality(tokenizer):
    training_text = "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba! Nasılsın?"
    inference_prompt = chat_format.build_prompt([], "Merhaba.")
    return {
        "training_text": training_text,
        "inference_prompt": inference_prompt,
        "inference_is_prefix_of_training": training_text.startswith(inference_prompt),
        "inference_prompt_ids": tokenizer.encode(inference_prompt),
        "training_prefix_ids": tokenizer.encode(training_text)[:len(tokenizer.encode(inference_prompt))],
    }


def numeric_audit(manifest_path: Path, tokenizer):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    base = manifest_path.resolve().parent
    total_answers = 0
    numeric_answers = 0
    worst = []
    for category, entry in manifest["categories"].items():
        for source in entry.get("documents", []):
            path = base / source["path"]
            if path.suffix.lower() not in {".jsonl", ".ndjson"}:
                continue
            with path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    text = json.loads(line).get("text", "")
                    if not chat_format.is_chat_text(text):
                        continue
                    for turn in chat_format.parse_chat_turns(text):
                        if turn.role != "assistant":
                            continue
                        words = turn.body.split()
                        if not words:
                            continue
                        total_answers += 1
                        share = sum(1 for w in words if any(c.isdigit() for c in w)) / len(words)
                        if share > 0.30:
                            numeric_answers += 1
                            worst.append({"share": round(share, 3), "text": turn.body[:120]})
    worst.sort(key=lambda r: -r["share"])
    return {"assistant_answers": total_answers,
            "numeric_answers_over_30pct": numeric_answers,
            "numeric_ratio": round(numeric_answers / total_answers, 4) if total_answers else 0,
            "worst": worst[:5]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(CKPT))
    parser.add_argument("--data", default=str(MANIFEST))
    parser.add_argument("--cache-dir", default=str(ROOT / "training" / ".token_cache_core"))
    parser.add_argument("--out", default=str(ROOT / "training" / "core_fix" / "reports" / "diagnose_before.json"))
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = EquinoxaiTokenizer()

    checkpoint = Path(args.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    report = {
        "checkpoint": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "size": checkpoint.stat().st_size,
        "step": state.get("step"),
        "optimizer_step": state.get("optimizer_step"),
        "scheduler_total_steps": state.get("scheduler_total_steps"),
        "best_macro_val_loss": state.get("best_macro_val_loss"),
    }

    fingerprint = tokenizer.fingerprint()
    fingerprint["eos_id"] = chat_format.eos_token_id(tokenizer)
    fingerprint["special_tokens"] = {
        name: tokenizer.tokenizer.token_to_id(name)
        for name in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
    }
    fingerprint["turkish_roundtrip"] = tokenizer.decode(
        tokenizer.encode("Türkçe karakterler: çğıöşü ÇĞİÖŞÜ, 25 × 48 = 1200."))
    report["tokenizer"] = fingerprint

    report["mask_demo"] = mask_demo(tokenizer)
    report["format_equality"] = format_equality(tokenizer)
    report["numeric_audit"] = numeric_audit(Path(args.data), tokenizer)

    dataset = CategoryDataset.from_json(
        Path(args.data), tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=Path(args.cache_dir),
        eos_token_id=chat_format.eos_token_id(tokenizer),
    )
    report["dataset_summary"] = dataset.summary()
    report["dataset_alignment"] = dataset_alignment(dataset, device, tokenizer)
    del dataset

    model, _ = load_model(checkpoint, device)
    report["real_chat"] = run_real_tests(model, tokenizer, device, amp_dtype)
    dargs = benchmark_args = type("A", (), {
        "tokens": 96, "temperature": 0.7, "top_k": 40, "top_p": None,
        "repetition_penalty": None, "no_repeat_ngram": 0, "quiet": True})()
    report["benchmark_18"] = benchmark.run_with_model(
        model, "before", device, dargs, step=state.get("step"),
        macro_val_loss=state.get("best_macro_val_loss"))
    print(f"[benchmark18] {report['benchmark_18']['passed']}/18 "
          f"meaningful={report['benchmark_18']['meaningful']} "
          f"eos={report['benchmark_18']['eos_hits']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("\n=== OZET ===")
    print(f"checkpoint sha256 : {report['sha256']}")
    print(f"step              : {report['step']} / {report['scheduler_total_steps']}")
    print(f"mask kept ratio   : {report['mask_demo']['keep_count']}/{report['mask_demo']['total']}")
    print(f"kept text         : {report['mask_demo']['kept_text']!r}")
    print(f"masked text       : {report['mask_demo']['masked_text']!r}")
    print(f"batch mask aligned: {report['dataset_alignment']['aligned']} "
          f"kept={report['dataset_alignment']['kept_positions']} "
          f"ratio={report['dataset_alignment']['kept_ratio']}")
    print(f"format prefix ok  : {report['format_equality']['inference_is_prefix_of_training']}")
    print(f"real chat         : {report['real_chat']['passed']}/6")
    print(f"benchmark18       : {report['benchmark_18']['passed']}/18")
    print(f"[diagnose] yazildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
