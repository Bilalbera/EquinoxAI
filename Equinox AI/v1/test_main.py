"""EquinoxAI v1 için etkileşimli terminal sohbeti.

K1 sonrası en iyi checkpoint'i yükler.
Eğitim başlatmaz ve model ağırlıklarını değiştirmez.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import MAX_SEQ_LEN, VOCAB_SIZE
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer


DEFAULT_CHECKPOINT = (
    ROOT / "training" / "checkpoints" / "equinoxai_k1_best.pt"
)

EXIT_COMMANDS = {"çıkış", "cıkıs", "exit", "quit"}


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint bulunamadı: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        model_state = checkpoint.get(
            "model",
            checkpoint.get("model_state_dict")
        )
        saved_config = checkpoint.get("config")
        step = checkpoint.get(
            "global_step",
            checkpoint.get("step", "Bilinmiyor")
        )
    else:
        model_state = checkpoint
        saved_config = None
        step = "Bilinmiyor"

    if model_state is None:
        raise ValueError("Checkpoint model ağırlıklarını içermiyor.")

    if isinstance(saved_config, dict):
        saved_seq_len = saved_config.get("max_seq_len")

        if saved_seq_len is not None:
            if int(saved_seq_len) != MAX_SEQ_LEN:
                raise ValueError(
                    f"Checkpoint max_seq_len={saved_seq_len}, "
                    f"mevcut MAX_SEQ_LEN={MAX_SEQ_LEN}"
                )

    model = EquinoxAI(gradient_checkpointing=False)
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    model.eval()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    return model, parameter_count, step


def main():
    parser = argparse.ArgumentParser(
        description="EquinoxAI terminal sohbeti"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Kullanılacak checkpoint."
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=120
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=50
    )

    args = parser.parse_args()

    if args.tokens < 1:
        parser.error("--tokens en az 1 olmalı.")

    if args.temperature <= 0:
        parser.error("--temperature sıfırdan büyük olmalı.")

    if args.top_k < 1:
        parser.error("--top-k en az 1 olmalı.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Cihaz: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"BF16 destekli: "
            f"{torch.cuda.is_bf16_supported()}"
        )
    else:
        print("UYARI: CUDA bulunamadı, CPU kullanılacak.")

    tokenizer = EquinoxaiTokenizer()

    tokenizer_vocab_size = tokenizer.tokenizer.get_vocab_size()

    if tokenizer_vocab_size != VOCAB_SIZE:
        raise ValueError(
            f"Tokenizer vocab={tokenizer_vocab_size}, "
            f"config vocab={VOCAB_SIZE}"
        )

    model, parameter_count, step = load_model(
        args.checkpoint,
        device
    )

    print(f"Checkpoint: {args.checkpoint.resolve()}")
    print(f"Eğitim adımı: {step}")
    print(
        f"Parametre: {parameter_count:,} "
        f"({parameter_count / 1e6:.2f}M)"
    )

    print("\nEquinoxAI sohbeti hazır.")
    print("Çıkmak için 'çıkış' yaz.\n")

    eos_token_id = tokenizer.tokenizer.token_to_id(
        "<|im_end|>"
    )

    while True:
        try:
            user_text = input("Sen: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nSohbet kapatıldı.")
            break

        if not user_text:
            continue

        if user_text.casefold() in EXIT_COMMANDS:
            print("Sohbet kapatıldı.")
            break

        # Model bir sonraki tokenleri doğrudan verilen
        # metinden devam ettirir.
        prompt_ids = tokenizer.encode(user_text)

        if not prompt_ids:
            print("EquinoxAI: Mesaj tokenize edilemedi.\n")
            continue

        prompt_ids = prompt_ids[-MAX_SEQ_LEN:]

        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=device
        )

        try:
            with torch.inference_mode():

                if (
                    device.type == "cuda"
                    and torch.cuda.is_bf16_supported()
                ):
                    with torch.autocast(
                        "cuda",
                        dtype=torch.bfloat16
                    ):
                        output_ids = model.generate(
                            input_ids,
                            max_new_tokens=args.tokens,
                            temperature=args.temperature,
                            top_k=args.top_k,
                            eos_token_id=eos_token_id,
                        )

                else:
                    output_ids = model.generate(
                        input_ids,
                        max_new_tokens=args.tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        eos_token_id=eos_token_id,
                    )

            generated_ids = output_ids[
                0, len(prompt_ids):
            ].tolist()

            if (
                eos_token_id is not None
                and eos_token_id in generated_ids
            ):
                generated_ids = generated_ids[
                    :generated_ids.index(eos_token_id)
                ]

            answer = tokenizer.decode(
                generated_ids
            ).strip()

            print(
                f"EquinoxAI: "
                f"{answer if answer else '[Boş yanıt]'}\n"
            )

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("GPU belleği yetersiz kaldı.\n")

        except Exception as exc:
            print(
                f"Üretim hatası: "
                f"{type(exc).__name__}: {exc}\n"
            )


if __name__ == "__main__":
    main()
