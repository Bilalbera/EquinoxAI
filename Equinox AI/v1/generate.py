"""Generate text from an EquinoxAI training checkpoint."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", default=str(ROOT / "training" / "checkpoints" / "equinoxai.pt"))
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = EquinoxAI().to(device)
    model.load_state_dict(state.get("model", state))
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        parser.error("The prompt produced no tokens.")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.tokenizer.token_to_id("<|im_end|>")
    output = model.generate(
        input_ids,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=eos_id,
    )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
