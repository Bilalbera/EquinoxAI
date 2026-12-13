"""EquinoxAI 1.0 cekirdek iyilestirme egitim baslaticisi.

train.py'yi degistirmeden, yalnizca bu calistirmaya ozgu kaydetme/degerlendirme
sikligini ayarlar ve egitimi baslatir. Yeni checkpoint adi verilir; mevcut
Stage A/B checkpoint'lerine dokunulmaz (train.py zaten var olan dosyayi
ezmeyi reddeder).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config  # noqa: E402

# Her 200 adimda checkpoint + validation + generation benchmark.
config.SAVE_EVERY = 200
config.BENCHMARK_EVERY = 200
config.EVAL_EVERY = 200
config.EARLY_STOPPING_PATIENCE = 6

import train  # noqa: E402

if __name__ == "__main__":
    print(f"[core_fix] weights={config.TRAIN_CATEGORY_WEIGHTS}", flush=True)
    print(f"[core_fix] save_every={config.SAVE_EVERY} "
          f"benchmark_every={config.BENCHMARK_EVERY} "
          f"eval_every={config.EVAL_EVERY}", flush=True)
    train.main()
