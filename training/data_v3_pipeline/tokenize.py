"""V3 Tokenize - token counting with EquinoxaiTokenizer."""
import json
import sys

sys.path.insert(0, "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1")
from tokenizer import EquinoxaiTokenizer

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = EquinoxaiTokenizer()
    return _tokenizer


def count_tokens(t, tok=None):
    if tok is None:
        tok = get_tokenizer()
    try:
        return len(tok.encode(t))
    except Exception:
        return 0


def count_tokens_file(filepath):
    tok = get_tokenizer()
    total = 0
    if filepath.is_file():
        try:
            with filepath.open("r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            row = json.loads(line)
                            total += len(tok.encode(row.get("text", "")))
                        except (json.JSONDecodeError, KeyError):
                            pass
        except Exception:
            pass
    return total


def estimate_category_tokens(target_docs, min_tokens=50, max_tokens=500, tok=None):
    if tok is None:
        tok = get_tokenizer()
    avg_tokens = (min_tokens + max_tokens) // 2
    return target_docs * avg_tokens, avg_tokens


def verify_token_count(text, expected_range=None, tok=None):
    if tok is None:
        tok = get_tokenizer()
    count = count_tokens(text, tok)
    if expected_range:
        min_exp, max_exp = expected_range
        is_valid = min_exp <= count <= max_exp
        return is_valid, count
    return True, count