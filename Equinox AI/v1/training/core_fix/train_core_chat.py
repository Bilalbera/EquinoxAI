"""EquinoxAI 1.0 cekirdek iyilestirme — sohbet agirlikli ikinci asama.

Birinci asama (1000 adim) kayip/PPL/EOS'u iyilestirdi ancak soruya kosullama
zayif kaldi. Bu asama, sohbet SFT payini yukseltip dusuk ogrenme oraniyla kisa
bir devam egitimi yapar. Yeni checkpoint adi kullanir; onceki checkpoint'ler
korunur.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import config  # noqa: E402

config.SAVE_EVERY = 200
config.BENCHMARK_EVERY = 200
config.EVAL_EVERY = 200
config.EARLY_STOPPING_PATIENCE = 6
config.TRAIN_CATEGORY_WEIGHTS = {
    "turkish_general_knowledge": 0.08,
    "coding_programming": 0.15,
    "mathematics_logic": 0.12,
    "science_technology": 0.05,
    "qa_chat": 0.45,
    "technical_explanations": 0.10,
    "english_other_languages": 0.05,
}

import train  # noqa: E402

if __name__ == "__main__":
    print(f"[core_fix2] weights={config.TRAIN_CATEGORY_WEIGHTS}", flush=True)
    train.main()
