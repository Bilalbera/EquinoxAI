#!/usr/bin/env python
import json
import sys

# Try multiple paths
paths = [
    "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Eski tokenizer.json.txt",
    "Eski tokenizer.json.txt",
]

for path in paths:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            raw = f.read()
        # Strip header if present
        if raw.startswith("Eski tokenizer.json:"):
            raw = "\n".join(raw.split("\n")[2:])
        data = json.loads(raw)
        print(f"Success reading: {path}")
        for t in data.get('added_tokens', []):
            print(f"  ID: {t['id']}, Content: {repr(t['content'])}, Special: {t.get('special', False)}")
        # Also get vocab size
        print(f"  Vocab size check needed separately")
        break
    except Exception as e:
        print(f"Failed {path}: {e}")

# Also check current tokenizer
try:
    from tokenizer import EquinoxaiTokenizer
    t = EquinoxaiTokenizer()
    fp = t.fingerprint()
    print(f"\nCurrent tokenizer fingerprint:")
    print(f"  VOCAB_SIZE: {fp['vocab_size']}")
    print(f"  PAD ID: {fp['pad_id']}")
    print(f"  EOS ID: {fp['eos_id']}")
    print(f"  BOS ID: {fp['bos_id']}")
except Exception as e:
    print(f"\nCurrent tokenizer error: {e}")
    # Try Equinox AI/v1 tokenizer
    try:
        sys.path.insert(0, 'Equinox AI/v1')
        from tokenizer import EquinoxaiTokenizer
        t = EquinoxaiTokenizer()
        fp = t.fingerprint()
        print(f"\nEquinox AI/v1 tokenizer fingerprint:")
        print(f"  VOCAB_SIZE: {fp['vocab_size']}")
        print(f"  PAD ID: {fp['pad_id']}")
        print(f"  EOS ID: {fp['eos_id']}")
        print(f"  BOS ID: {fp['bos_id']}")
    except Exception as e2:
        print(f"Equinox AI/v1 tokenizer error: {e2}")