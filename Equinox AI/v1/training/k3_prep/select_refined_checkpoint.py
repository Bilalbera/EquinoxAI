"""K3 refinement checkpoint seçim politikası (tekrarlanabilir).

Politika, validation macro loss ile generation davranışını birlikte kullanır.
Sıralama **sözlüksel (lexicographic)** ve önceden tanımlıdır; hiçbir adımda
elle seçim yoktur.

Kabul kapısı (gate):
    macro <= K3_BASELINE_MACRO + MACRO_TOLERANCE   (4.797043 + 0,05)

Sıralama anahtarları (azalan öncelik):
    1. benchmark geçen test sayısı            (yüksek iyi)
    2. EOS ile biten cevap sayısı             (yüksek iyi)
    3. rakam yığını oranı                     (düşük iyi)
    4. 4-gram tekrar oranı                    (düşük iyi)
    5. macro validation loss                  (düşük iyi)
    6. adım                                   (düşük iyi — erken olan tercih)

Eşitlikte (tam aynı ölçümler) daha erken adım seçilir; bu deterministiktir.

Kullanım:
    ../.venv/Scripts/python.exe training/k3_prep/select_refined_checkpoint.py \
        --candidates training/checkpoints/equinoxai_k3_refined.pt \
                     training/checkpoints/equinoxai_k3_refined_best.pt \
        --save training/k3_prep/selection.json

Her aday için benchmark **aynı** ayarlarla çalışır: 96 token, T=0,7, top-k 40,
seed 1234 (benchmark modülü), tek istem seti (18). Eğitim başlatmaz; yalnızca
checkpoint okur ve JSON yazar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(ROOT / "tests" / "generation")]

import test_conversation_benchmark as benchmark  # noqa: E402

K3_BASELINE_MACRO = 4.797043338099889
MACRO_TOLERANCE = 0.05


def benchmark_args() -> argparse.Namespace:
    return argparse.Namespace(tokens=96, temperature=0.7, top_k=40, top_p=None,
                              repetition_penalty=None, no_repeat_ngram=0, quiet=True)


def policy_key(summary: dict) -> tuple:
    """Sözlüksel seçim anahtarı (küçük olan daha iyi)."""
    return (
        -summary["passed"],
        -summary["eos_hits"],
        summary["avg_digits"],
        summary["avg_repeat"],
        summary["macro_val_loss"],
        summary["step"] if summary["step"] is not None else 10 ** 9,
    )


def evaluate_candidate(path: Path, device) -> dict:
    return benchmark.run(path, path.stem, device, benchmark_args())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--save", default=None)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for candidate in args.candidates:
        path = Path(candidate)
        if not path.is_file():
            raise SystemExit(f"aday bulunamadı: {path}")
        summary = evaluate_candidate(path, device)
        macro = summary["macro_val_loss"]
        gate = macro is not None and macro <= K3_BASELINE_MACRO + MACRO_TOLERANCE
        row = {
            "checkpoint": str(path),
            "step": summary["step"],
            "macro_val_loss": macro,
            "gate_passed": gate,
            "passed": summary["passed"],
            "total": summary["total"],
            "eos_hits": summary["eos_hits"],
            "avg_digits": summary["avg_digits"],
            "avg_repeat": summary["avg_repeat"],
            "avg_tokens": summary["avg_tokens"],
            "empty": summary["empty"],
            "ran_to_max": summary["ran_to_max"],
        }
        rows.append(row)
        print(f"{path.name}: step={row['step']} macro={macro:.6f} gate={gate} "
              f"benchmark={row['passed']}/{row['total']} eos={row['eos_hits']} "
              f"digits={row['avg_digits']:.3f} repeat={row['avg_repeat']:.3f}")

    eligible = [row for row in rows if row["gate_passed"]]
    if not eligible:
        print("\nSEÇİM YOK: hiçbir aday macro kapısını geçmedi. Sonuç: mevcut K3 best korunur.")
        chosen = None
    else:
        chosen = min(eligible, key=lambda row: (
            -row["passed"], -row["eos_hits"], row["avg_digits"],
            row["avg_repeat"], row["macro_val_loss"],
            row["step"] if row["step"] is not None else 10 ** 9,
        ))
        print(f"\nSEÇİLEN: {chosen['checkpoint']} (step={chosen['step']}, "
              f"macro={chosen['macro_val_loss']:.6f}, benchmark={chosen['passed']}/"
              f"{chosen['total']}, eos={chosen['eos_hits']})")

    payload = {
        "policy": {
            "baseline_macro": K3_BASELINE_MACRO,
            "macro_tolerance": MACRO_TOLERANCE,
            "gate": "macro <= baseline + tolerance",
            "order": ["passed desc", "eos_hits desc", "avg_digits asc",
                      "avg_repeat asc", "macro asc", "step asc"],
            "settings": {"tokens": 96, "temperature": 0.7, "top_k": 40,
                         "seed": 1234, "prompts": 18},
        },
        "candidates": rows,
        "chosen": chosen,
    }
    if args.save:
        Path(args.save).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"kayıt: {args.save}")
    return 0 if chosen else 1


if __name__ == "__main__":
    raise SystemExit(main())
