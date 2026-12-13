#!/usr/bin/env python3
"""Run the unseen generation benchmark against a checkpoint.

This does not train and does not modify any checkpoint. It loads the model
through ``chat.py`` (ChatSession) and writes one JSONL row per prompt.

Example:
    python training/data_v5_balanced/run_generation_benchmark.py \
        --checkpoint "%LOCALAPPDATA%/EquinoxAI/checkpoints_final/chunk_01800.pt" \
        --out reports/generation_benchmark_results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--out", default=str(HERE / "reports" / "generation_benchmark_results.jsonl"))
    args = parser.parse_args()

    import chat as chat_module
    from tokenizer.tokenizer import EquinoxaiTokenizer

    checkpoint = Path(args.checkpoint) if args.checkpoint else chat_module.DEFAULT_CHECKPOINT
    device = chat_module.select_device()
    amp_enabled, amp_dtype, _label = chat_module.select_amp(device)
    model, state = chat_module.load_checkpoint(checkpoint, device)
    step = state.get("step", state.get("global_step", -1))
    tokenizer = EquinoxaiTokenizer()
    chat_args = chat_module.parse_args([
        "--checkpoint", str(checkpoint),
        "--tokens", str(args.max_new_tokens),
        "--temperature", str(args.temperature),
        "--top-k", str(args.top_k),
    ])
    session = chat_module.ChatSession(model, tokenizer, device, amp_enabled,
                                     amp_dtype, chat_args)

    prompts = [json.loads(line) for line in
               (HERE / "generation_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in prompts:
            answer, new_tokens, elapsed, hit_eos = session.reply(item["prompt"])
            session.remember(item["prompt"], answer)
            handle.write(json.dumps({
                "id": item["id"], "category": item["category"],
                "prompt": item["prompt"], "answer": answer,
                "new_tokens": new_tokens, "seconds": round(elapsed, 3),
                "ended_with_eos": hit_eos,
                "checkpoint": str(checkpoint), "step": step,
            }, ensure_ascii=False) + "\n")
            print(f"{item['id']}: {answer[:120]}")
    print(f"Sonuçlar: {out_path}")


if __name__ == "__main__":
    main()
