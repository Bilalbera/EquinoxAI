"""EquinoxAI v1 inference module.

Provides a simple interface for text generation from the EquinoxAI model checkpoints.

Önemli: üretim, eğitimdeki sohbet biçimiyle **birebir** aynı prompt'u kullanır
(``chat_format.encode_prompt``). Böylece eğitim ve inference biçim kayması
oluşmaz; ``chat.py`` ile aynı kaynak kullanılır.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Sohbet biçiminin tek kaynağı eğitim tarafında yaşıyor.
sys.path.append(str(ROOT / "training"))

import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

# Varsayılan: çekirdek iyileştirme sonrası model. Orijinal Stage B dosyası
# silinmedi; ``checkpoint=`` ile açıkça verilebilir.
DEFAULT_CHECKPOINT = ROOT / "training" / "checkpoints" / "equinoxai_core_chat_best.pt"

# Geriye dönük uyumluluk için; gerçek EOS tokenizer'dan okunur.
EOS_ID = 248046


def load_checkpoint(
    path: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device | None = None,
) -> tuple[EquinoxAI, dict]:
    """Load a model checkpoint.

    Args:
        path: Path to the .pt checkpoint file.
        device: Optional torch device; default is CUDA when available.

    Returns:
        Tuple of (model, state_dict).
    """
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {path}")

    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(str(path), map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(target)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


def generate(
    prompt: str,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    top_k: int = 40,
    eos_token_id: int = EOS_ID,
    device: str | torch.device | None = None,
) -> str:
    """Generate a single-turn chat reply for ``prompt``.

    Prompt, eğitimdeki ``Kullanıcı: ...\\nEquinoxAI:`` biçimine çevrilir.
    """
    model, _ = load_checkpoint(checkpoint, device=device)
    target = next(model.parameters()).device
    tok = EquinoxaiTokenizer()

    budget = max(8, config.MAX_SEQ_LEN - max_new_tokens - 4)
    ids, _prompt = chat_format.encode_prompt(tok, [], prompt, budget)
    stop_id = chat_format.eos_token_id(tok) or eos_token_id

    input_ids = torch.tensor([ids], dtype=torch.long, device=target)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=stop_id,
        )

    new_ids = output[0, len(ids):].tolist()
    return tok.decode(new_ids).strip()


__all__ = ["load_checkpoint", "generate", "EOS_ID", "DEFAULT_CHECKPOINT"]
