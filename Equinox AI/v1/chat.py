"""EquinoxAI terminal sohbet arayüzü (yalnızca inference).

Eğitim başlatmaz, optimizer çalıştırmaz, ağırlık değiştirmez, checkpoint
yazmaz. Checkpoint yalnızca okunur ve ``strict=True`` ile yüklenir.

Kullanım:
    python chat.py
    python chat.py --checkpoint training/checkpoints/equinoxai_k1_best.pt
    python chat.py --tokens 80 --temperature 0.8 --top-k 40

Sohbet biçimi eğitim verisinden alınmıştır. ``qa_chat`` kategorisindeki K2
diyalogları (``training/data/qa_chat/k2_qa_dialogues.jsonl``) şu biçimdedir::

    Kullanıcı: Merhaba, nasılsın?
    EquinoxAI: İyiyim, teşekkür ederim. Sen nasılsın?

Bu yüzden inference prompt'u da ``Kullanıcı: <mesaj>\\nEquinoxAI:`` biçiminde
kurulur; eğitimde bulunmayan özel token veya şablon eklenmez.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

# Windows konsolu (cp1254 vb.) "\u2192" gibi karakterleri yazamayıp arayüzü
# çökertiyordu; çıktıyı UTF-8'e sabitle. Yalnızca kodlama ayarıdır, davranış
# değişmez; desteklemeyen akışlarda sessizce atlanır.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
# chat_format (tek biçim kaynağı) eğitim tarafında yaşıyor: ``training/chat_format.py``.
# ROOT zaten önde olduğu için eğitim dizinini sona eklemek mevcut modülleri gölgelemez.
sys.path.append(str(ROOT / "training"))

import config  # noqa: E402
from chat_format import (  # noqa: E402  (eğitimle tek kaynak)
    ASSISTANT_TAG,
    USER_TAG,
    completion_is_empty,
    encode_prompt,
    eos_token_id,
)
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

EXIT_COMMANDS = {"exit", "quit", "q", "/exit", "/quit", "çıkış", "cikis"}
RESET_COMMANDS = {"/reset", "/temizle", "/clear"}
HELP_COMMANDS = {"/help", "/yardim", "/yardım", "?"}

# Varsayilan model: training/train_chunks.py ile egitilen guncel V5 modeli.
# Checkpoint'ler OneDrive disinda tutulur; eski konum yedek olarak denenir.
# Eski Stage A/B checkpoint'leri silinmedi; --checkpoint ile geri donulebilir.
_LOCAL_APP = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
_CHECKPOINT_CANDIDATES = [
    _LOCAL_APP / "EquinoxAI" / "checkpoints_final" / "equinoxai_v5_10k_latest.pt",
    ROOT / "training" / "checkpoints_final" / "equinoxai_v5_10k_latest.pt",
    ROOT / "training" / "checkpoints" / "equinoxai_core_chat_best.pt",
]
DEFAULT_CHECKPOINT = next((p for p in _CHECKPOINT_CANDIDATES if p.is_file()), _CHECKPOINT_CANDIDATES[0])

HELP_TEXT = f"""Komutlar:
  /reset          sohbet geçmişini temizle
  /help           bu yardımı göster
  exit | quit     çıkış (Ctrl+C de çalışır)

Sohbet biçimi: "{USER_TAG}: <mesaj>" → "{ASSISTANT_TAG}: <yanıt>"
"""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="EquinoxAI terminal sohbeti (inference only)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="yüklenecek checkpoint (.pt); yalnızca okunur",
    )
    parser.add_argument("--tokens", type=int, default=80, help="en fazla yeni token")
    parser.add_argument("--temperature", type=float, default=0.8, help="örnekleme sıcaklığı")
    parser.add_argument("--top-k", type=int, default=40, help="top-k örnekleme (0 = kapalı)")
    parser.add_argument("--top-p", type=float, default=None, help="nucleus örnekleme (0-1, kapalı = None)")
    parser.add_argument("--repetition-penalty", type=float, default=None,
                        help="tekrar cezası (1.0 = kapalı)")
    parser.add_argument("--no-repeat-ngram", type=int, default=None,
                        help="no-repeat-ngram boyutu (kapalı = None)")
    parser.add_argument(
        "--history-turns",
        type=int,
        default=3,
        help="prompt'a eklenecek önceki konuşma turu sayısı",
    )
    args = parser.parse_args(argv)
    if args.tokens < 1:
        parser.error("--tokens pozitif olmalı")
    if not (args.temperature > 0):
        parser.error("--temperature pozitif olmalı")
    if args.top_k < 0:
        parser.error("--top-k negatif olamaz")
    if args.history_turns < 0:
        parser.error("--history-turns negatif olamaz")
    return args


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def select_amp(device):
    """CUDA + BF16 destekliyse BF16 autocast; değilse kapalı."""
    if device.type != "cuda":
        return False, torch.float32, "kapalı (CPU)"
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, "BF16"
    return True, torch.float16, "FP16"


def load_checkpoint(path, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {path}")

    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint geçersiz formatta: {path}")

    # Support both old format ("model" key) and new V2 format ("model_state_dict" key)
    state_key = "model_state_dict" if "model_state_dict" in state else ("model" if "model" in state else None)
    if state_key is None:
        raise ValueError(f"Checkpoint model ağırlıkları içermiyor: {path}")

    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state[state_key], strict=True)
    model.eval()
    return model, state


class ChatSession:
    """Sohbet geçmişini eğitim biçimine çevirir ve üretimi yönetir."""

    def __init__(self, model, tokenizer, device, amp_enabled, amp_dtype, args):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.amp_enabled = amp_enabled
        self.amp_dtype = amp_dtype
        self.args = args
        self.eos_id = eos_token_id(tokenizer)
        self.turns = []  # [(kullanıcı, asistan), ...]

    # ---------------------------------------------------------------- prompt

    def encode(self, message):
        """Eğitimle birebir aynı biçimde prompt üretir ve bağlama sığdırır."""
        budget = config.MAX_SEQ_LEN - self.args.tokens - 4
        return encode_prompt(self.tokenizer, self.turns, message, budget)

    # ------------------------------------------------------------ generation

    def reply(self, message):
        ids, _prompt = self.encode(message)
        if not ids:
            raise ValueError("Prompt tokenize edilemedi (boş).")
        if len(ids) > config.MAX_SEQ_LEN:
            raise ValueError(
                f"Prompt {len(ids)} token; MAX_SEQ_LEN={config.MAX_SEQ_LEN} sınırını aşıyor."
            )

        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)

        # Logitlerin sonlu olduğunu doğrula (NaN/Inf erken yakalanır).
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            logits = self.model(input_ids)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Model logitlerinde NaN/Inf var; yanıt üretilmedi.")

        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=self.args.tokens,
                temperature=self.args.temperature,
                top_k=(self.args.top_k or None),
                eos_token_id=self.eos_id,
                top_p=self.args.top_p,
                repetition_penalty=self.args.repetition_penalty,
                no_repeat_ngram_size=(self.args.no_repeat_ngram or None),
            )
        elapsed = time.perf_counter() - started

        new_ids = output_ids[0, len(ids):].tolist()
        text = self.tokenizer.decode(new_ids).strip()
        return text, len(new_ids), elapsed, bool(self.eos_id is not None and new_ids and new_ids[-1] == self.eos_id)

    def remember(self, message, answer):
        if self.args.history_turns == 0:
            self.turns = []
            return
        self.turns.append((message, answer))
        if len(self.turns) > self.args.history_turns:
            self.turns = self.turns[-self.args.history_turns:]

    def reset(self):
        self.turns = []


def print_banner(args, device, precision, step):
    print("=" * 62)
    print("EquinoxAI terminal sohbeti — yalnızca inference")
    print("=" * 62)
    print(f"Cihaz        : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Hassasiyet   : {precision}")
    print(f"Checkpoint   : {args.checkpoint} (adım {step})")
    print(f"Üretim       : tokens={args.tokens} temperature={args.temperature} "
          f"top_k={args.top_k} top_p={args.top_p} rep_penalty={args.repetition_penalty} "
          f"no_repeat_ngram={args.no_repeat_ngram}")
    print(f"Geçmiş       : son {args.history_turns} tur")
    print(f"Biçim        : {USER_TAG}: <mesaj>  →  {ASSISTANT_TAG}: <yanıt>")
    print("Çıkış        : exit, quit veya Ctrl+C\n")


def main(argv=None):
    args = parse_args(argv)
    device = select_device()
    amp_enabled, amp_dtype, precision = select_amp(device)

    try:
        model, state = load_checkpoint(args.checkpoint, device)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"[hata] Checkpoint yüklenemedi: {error}", file=sys.stderr)
        return 1

    tokenizer = EquinoxaiTokenizer()
    if tokenizer.tokenizer.get_vocab_size() != config.VOCAB_SIZE:
        print("[hata] Tokenizer sözlüğü config.VOCAB_SIZE ile uyuşmuyor.", file=sys.stderr)
        return 1

    step = state.get("step", "?")
    print_banner(args, device, precision, step)
    session = ChatSession(model, tokenizer, device, amp_enabled, amp_dtype, args)

    while True:
        try:
            message = input(f"{USER_TAG}: ").strip()
        except KeyboardInterrupt:
            print("\nGörüşmek üzere.")
            return 0
        except EOFError:
            print()
            return 0

        if not message:
            continue

        lowered = message.casefold()
        if lowered in EXIT_COMMANDS:
            print("Görüşmek üzere.")
            return 0
        if lowered in RESET_COMMANDS:
            session.reset()
            print("[geçmiş temizlendi]\n")
            continue
        if lowered in HELP_COMMANDS:
            print(HELP_TEXT)
            continue

        try:
            text, token_count, elapsed, hit_eos = session.reply(message)
        except KeyboardInterrupt:
            print("\n[üretim iptal edildi]\n")
            continue
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print("[hata] GPU belleği yetersiz (OOM). Daha küçük --tokens deneyin.\n")
            continue
        except (RuntimeError, ValueError, FloatingPointError) as error:
            print(f"[hata] Yanıt üretilemedi: {error}\n")
            continue

        if not completion_is_empty(text):
            print(f"{ASSISTANT_TAG}: {text}")
        else:
            print(f"{ASSISTANT_TAG}: [boş yanıt]")

        eos_note = ", EOS" if hit_eos else ""
        print(f"  ({token_count} token, {elapsed:.2f} sn{eos_note})\n")

        if not completion_is_empty(text):
            session.remember(message, text)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nGörüşmek üzere.")
        raise SystemExit(0)
