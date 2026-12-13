"""V3 Data Quality - validation for JSONL, chat format, tokens."""
import json
import re
import hashlib
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Equinox AI", "v1"))
from tokenizer import EquinoxaiTokenizer

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = EquinoxaiTokenizer()
    return _tokenizer
