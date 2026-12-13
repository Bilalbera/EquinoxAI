import hashlib
from pathlib import Path

from tokenizers import Tokenizer

# Fingerprint semasi surumu. Algoritma degisirse artirilir; cache kimligi de
# bu sayede degisir ve eski cache'ler yeni tokenizer cache'i olarak kullanilmaz.
TOKENIZER_FINGERPRINT_VERSION = "tokenizer-fingerprint-v1"

# Modelin kullandigi ozel token'lar (tokenizer_config.json ile ayni).
PAD_TOKEN = "<|endoftext|>"
BOS_TOKEN = "<|im_start|>"
EOS_TOKEN = "<|im_end|>"


class EquinoxaiTokenizer:

    def __init__(self, tokenizer_path=None):
        self.path = (Path(tokenizer_path) if tokenizer_path is not None
                     else Path(__file__).parent / "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(str(self.path))

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids)

    # ------------------------------------------------------------------
    # Fingerprint (token cache kimligi icin)
    # ------------------------------------------------------------------

    def file_sha256(self):
        """Tokenizer dosyasinin SHA-256 degeri."""
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def special_token_id(self, content):
        return self.tokenizer.token_to_id(content)

    def fingerprint(self):
        """Tokenizeri tanimlayan deterministik alanlar.

        Ayni tokenizer dosyasi + ayni ozel token'lar icin her cagrida ayni
        sozlugu uretir; dosya degistiginde ``tokenizer_sha256`` degisir.
        """
        return {
            "fingerprint_version": TOKENIZER_FINGERPRINT_VERSION,
            "tokenizer_sha256": self.file_sha256(),
            "vocab_size": self.tokenizer.get_vocab_size(),
            "pad_id": self.special_token_id(PAD_TOKEN),
            "eos_id": self.special_token_id(EOS_TOKEN),
            "bos_id": self.special_token_id(BOS_TOKEN),
        }
