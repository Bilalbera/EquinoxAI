"""Initialize EquinoxAI v1 and report its architecture and device."""

import torch

from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    model = EquinoxAI().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device}")
    print(f"Tokenizer vocabulary: {tokenizer.tokenizer.get_vocab_size():,}")
    print(f"Model vocabulary: {model.vocab_size:,}")
    print(f"Transformer blocks: {len(model.blocks)}")
    print(f"Parameters: {parameter_count:,} ({parameter_count / 1e6:.2f}M)")
    if tokenizer.tokenizer.get_vocab_size() != model.vocab_size:
        raise ValueError("Tokenizer and model vocabulary sizes do not match.")


if __name__ == "__main__":
    main()
