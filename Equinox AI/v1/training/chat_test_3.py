"""Üç gerçek sohbet testi — chat.py'nin inference yığınıyla, ham token ID'leriyle.

Model, tokenizer ve sohbet biçimi ``chat.py`` ile birebir aynıdır: aynı
``EquinoxAI`` sınıfı, aynı ``chat_format.encode_prompt`` istemi, aynı
``model.generate`` çağrısı ve aynı varsayılan üretim parametreleri. Çıktı
düzeltilmez; yalnızca ham token ID'leri ve decode edilmiş metin kaydedilir.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import chat as chat_ui  # noqa: E402  (gerçek inference sistemi)
from chat_format import eos_token_id  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

MESSAGES = [
    "Merhaba! Nasılsın?",
    "Türkiye'nin başkenti neresidir?",
    "2 + 2 kaç eder?",
]


def p(msg: str = "") -> None:
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",
                        default=str(ROOT / "training" / "checkpoints"
                                    / "equinoxai_v2_100step_test.pt"))
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--out",
                        default=str(Path(tempfile.gettempdir()) / "eqx_v2_chat_tests.json"))
    args = parser.parse_args()

    device = chat_ui.select_device()
    amp_enabled, amp_dtype, precision = chat_ui.select_amp(device)
    p(f"device={device} precision={precision}")

    model, state = chat_ui.load_checkpoint(args.checkpoint, device)
    tokenizer = EquinoxaiTokenizer()
    eid = eos_token_id(tokenizer)
    params = sum(item.numel() for item in model.parameters())
    p(f"checkpoint : {args.checkpoint}")
    p(f"step={state.get('step')} eos={eid} params={params:,}")
    p(f"generation : tokens={args.tokens} temperature={args.temperature} top_k={args.top_k}")
    p("")

    namespace = argparse.Namespace(
        tokens=args.tokens, temperature=args.temperature, top_k=args.top_k,
        top_p=None, repetition_penalty=None, no_repeat_ngram=None, history_turns=0)
    session = chat_ui.ChatSession(model, tokenizer, device, amp_enabled, amp_dtype, namespace)

    assert session.eos_id == eid == 248046
    results = []
    for index, message in enumerate(MESSAGES, start=1):
        ids, prompt_text = session.encode(message)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.tokens,
                temperature=args.temperature,
                top_k=(args.top_k or None),
                eos_token_id=session.eos_id,
                top_p=None,
                repetition_penalty=None,
                no_repeat_ngram_size=None,
            )
        elapsed = time.perf_counter() - started
        new_ids = output_ids[0, len(ids):].tolist()
        text = tokenizer.decode(new_ids)
        eos_hit = bool(new_ids and new_ids[-1] == session.eos_id)

        p("-" * 78)
        p(f"TEST {index}")
        p(f"Kullanici : {message}")
        p(f"prompt    : {prompt_text!r}")
        p(f"prompt_id : {ids}")
        p(f"cevap_id  : {new_ids}")
        p(f"cevap     : {text!r}")
        p(f"EOS       : {eos_hit} | yeni token={len(new_ids)} | {elapsed:.2f}s")
        results.append({
            "test": index,
            "user": message,
            "prompt": prompt_text,
            "prompt_ids": ids,
            "response_ids": new_ids,
            "response": text,
            "response_stripped": text.strip(),
            "eos_hit": eos_hit,
            "new_tokens": len(new_ids),
            "seconds": round(elapsed, 3),
        })

    out_path = Path(args.out)
    out_path.write_text(json.dumps({
        "checkpoint": args.checkpoint,
        "step": state.get("step"),
        "eos_token_id": eid,
        "parameters": params,
        "generation": {"tokens": args.tokens, "temperature": args.temperature,
                       "top_k": args.top_k, "top_p": None,
                       "repetition_penalty": None, "no_repeat_ngram": None},
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    p("")
    p(f"JSON: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
