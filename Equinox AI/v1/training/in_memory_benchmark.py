"""Eğitim sırasında bellek içi generation benchmark'ı (K3 refinement).

Her ``BENCHMARK_EVERY`` adımda, **eğitilmekte olan model nesnesi** üzerinde 18
istemlik sohbet benchmark'ı çalıştırılır. Checkpoint yazılmaz: yalnızca ölçüm
JSON'u kaydedilir.

Korunan durum
-------------
Benchmark öncesi şunlar saklanır, sonrasında aynen geri yüklenir:

* model eğitim/değerlendirme modu (tüm alt modüller),
* Python / torch / CUDA / NumPy RNG durumları (benchmark ``manual_seed(1234)``
  çağırdığı için bu şart),
* CUDA bellek sayaçları yalnızca **okunur** (``reset_peak_memory_stats``
  çağrılmaz; eğitimin kendi tepe ölçümü bozulmaz).

Optimizer, scheduler, scaler ve gradyanlara hiç dokunulmaz; üretim tamamen
``torch.inference_mode`` içinde yapıldığı için gradyan oluşmaz.

Ölçülenler
----------
Aynı 18 istem, seed 1234, 96 token, T=0,7, top-k 40; ham yanıt metinleri ve
tüm istem kayıtları JSON'a yazılır. Ek olarak benchmark süresi, ortalama adım
süresine oranı ve CUDA tepe bellek artışı ölçülür.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_GENERATION_TESTS = str(ROOT / "tests" / "generation")
if _GENERATION_TESTS not in sys.path:
    sys.path.insert(0, _GENERATION_TESTS)

import test_conversation_benchmark as benchmark  # noqa: E402

DEFAULT_TOKENS = 96
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 40
BENCHMARK_SEED = 1234


def benchmark_args(tokens=DEFAULT_TOKENS, temperature=DEFAULT_TEMPERATURE,
                   top_k=DEFAULT_TOP_K, quiet=True):
    """Benchmark modülünün beklediği ayar nesnesi (sabit, tekrarlanabilir)."""
    return argparse.Namespace(
        tokens=tokens, temperature=temperature, top_k=top_k,
        top_p=None, repetition_penalty=None, no_repeat_ngram=0, quiet=quiet,
    )


def greedy_args(tokens=DEFAULT_TOKENS, quiet=True):
    """Ham (argmax) üretim: top-k 1, ek örnekleme ayarı yok."""
    return benchmark_args(tokens=tokens, temperature=1.0, top_k=1, quiet=quiet)


# (ad, ayar üretici) — her değerlendirmede ikisi de çalışır.
VARIANTS = (("raw", greedy_args), ("sampling", benchmark_args))


def benchmark_steps(start_step, total_steps, every):
    """Benchmark'ın çalışacağı adımlar: her ``every`` adımda ve son adımda."""
    if every is None or every <= 0:
        return []
    steps = [step for step in range(start_step + 1, total_steps + 1)
             if step % every == 0]
    if total_steps > start_step and total_steps not in steps:
        steps.append(total_steps)
    return sorted(steps)


# ------------------------------------------------------------
# DURUM KORUMA
# ------------------------------------------------------------

def rng_snapshot():
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [value.clone() for value in torch.cuda.get_rng_state_all()]
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    return state


def rng_restore(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "numpy" in state:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except ImportError:
            pass


def _memory(device):
    if device.type != "cuda":
        return {"allocated": 0, "peak": 0}
    return {
        "allocated": torch.cuda.memory_allocated(device),
        "peak": torch.cuda.max_memory_allocated(device),
    }


# ------------------------------------------------------------
# BENCHMARK
# ------------------------------------------------------------

def run(model, device, *, step, macro_val_loss=None, label="model",
        output_dir=None, avg_step_seconds=None, variants=VARIANTS, runner=None):
    """Bellekteki model üzerinde benchmark çalıştır ve raporu döndür.

    Her değerlendirmede iki kod çözme çalışır: ``raw`` (argmax) ve
    ``sampling`` (T=0,7, top-k 40). ``checkpoint`` dosyası okunmaz/yazılmaz;
    ``output_dir`` verilirse ``benchmark_step{step:04d}.json`` yazılır.
    """
    runner = runner or benchmark.run_with_model

    was_training = model.training
    rng = rng_snapshot()
    before = _memory(device)

    started = time.perf_counter()
    summaries = {}
    try:
        model.eval()
        for name, make_args in variants:
            started_variant = time.perf_counter()
            summary = runner(model, label, device, make_args(), step=step,
                             macro_val_loss=macro_val_loss, checkpoint=None)
            summary["variant_seconds"] = round(time.perf_counter() - started_variant, 3)
            summaries[name] = summary
    finally:
        model.train(was_training)
        rng_restore(rng)
    elapsed = time.perf_counter() - started

    after = _memory(device)
    gb = 1024 ** 3
    report = {
        "step": step,
        "label": label,
        "macro_val_loss": macro_val_loss,
        "variants": {name: summary for name, summary in summaries.items()},
    }
    primary = summaries.get("sampling") or next(iter(summaries.values()))
    report["benchmark"] = {
        "step": step,
        "label": label,
        "seconds": round(elapsed, 3),
        "seconds_per_variant": {name: summary["variant_seconds"]
                                for name, summary in summaries.items()},
        "avg_step_seconds": (round(avg_step_seconds, 3)
                             if avg_step_seconds is not None else None),
        "step_time_ratio": (round(elapsed / avg_step_seconds, 3)
                            if avg_step_seconds else None),
        "cuda_allocated_before_gb": round(before["allocated"] / gb, 3),
        "cuda_allocated_after_gb": round(after["allocated"] / gb, 3),
        "cuda_peak_before_gb": round(before["peak"] / gb, 3),
        "cuda_peak_after_gb": round(after["peak"] / gb, 3),
        "cuda_peak_increase_gb": round(max(0, after["peak"] - before["peak"]) / gb, 3),
        "seed": BENCHMARK_SEED,
        "prompts": len(primary.get("results", [])),
        "primary": "sampling",
    }

    if output_dir is not None:
        path = Path(output_dir) / f"benchmark_step{step:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
        report["benchmark"]["json"] = str(path)

    return report
