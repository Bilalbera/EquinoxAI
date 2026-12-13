"""EOS uretimi teshisi: ilk adimda EOS rank/prob + LR egrisi (salt-okunur).

Checkpoint yuklenir, 18 benchmark isteminde yalnizca **ilk** uretim adiminin
logitleri okunur; agirliklar degismez, hicbir dosya yazilmaz (JSON haric).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tests" / "generation"))

import config  # noqa: E402
import chat_format  # noqa: E402
from chat_format import eos_token_id as chat_eos_token_id  # noqa: E402
from evaluate import load_model_checkpoint  # noqa: E402
import test_conversation_benchmark as benchmark  # noqa: E402

PREP = ROOT / "training" / "k3_prep"
LOG_PATH = PREP / "k3_masked_train.log"
OUT_PATH = PREP / "k3_masked_eos_probe.json"

CHECKPOINTS = (
    ("refined_best", ROOT / "training" / "checkpoints" / "equinoxai_k3_refined_best.pt"),
    ("masked_best", ROOT / "training" / "checkpoints" / "equinoxai_k3_masked_best.pt"),
    ("masked_1000", ROOT / "training" / "checkpoints" / "equinoxai_k3_masked.pt"),
)

LR_RE = re.compile(r"^Step (\d+)/\d+ \| Loss: [\d.]+ \| LR: ([\d.]+)")


def parse_lr(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = LR_RE.match(line.strip())
        if match:
            rows.append({"step": int(match.group(1)), "lr": float(match.group(2))})
    return rows


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = benchmark.EquinoxaiTokenizer()
    eos = chat_eos_token_id(tokenizer)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    prompts = [(key, prompt) for key, _g, prompt, _c, _e in benchmark.TESTS]
    payload = {"eos_token_id": eos, "lr_curve": parse_lr(LOG_PATH), "checkpoints": {}}

    for label, path in CHECKPOINTS:
        print(f"-> {label}", flush=True)
        model = load_model_checkpoint(path, device)
        model.eval()
        rows = []
        for key, prompt in prompts:
            ids, _ = chat_format.encode_prompt(tokenizer, [], prompt,
                                               config.MAX_SEQ_LEN - 96 - 4)
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.inference_mode(), torch.autocast(device_type=device.type,
                                                        dtype=amp_dtype, enabled=True):
                logits = model(input_ids)[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            rank = int((logits > logits[eos]).sum().item()) + 1
            top = int(torch.argmax(logits).item())
            rows.append({
                "key": key,
                "eos_rank": rank,
                "eos_prob": round(float(probs[eos].item()), 8),
                "top1_token": top,
                "top1_prob": round(float(probs[top].item()), 6),
            })
        ranks = [row["eos_rank"] for row in rows]
        payload["checkpoints"][label] = {
            "per_prompt": rows,
            "eos_rank_median": sorted(ranks)[len(ranks) // 2],
            "eos_rank_min": min(ranks),
            "eos_rank_max": max(ranks),
            "eos_in_top10": sum(1 for r in ranks if r <= 10),
            "eos_prob_mean": round(sum(row["eos_prob"] for row in rows) / len(rows), 8),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"kayit: {OUT_PATH}", flush=True)
    for label, item in payload["checkpoints"].items():
        print(label, "eos_rank median", item["eos_rank_median"],
              "min", item["eos_rank_min"], "max", item["eos_rank_max"],
              "top10", item["eos_in_top10"], "prob_mean", item["eos_prob_mean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
