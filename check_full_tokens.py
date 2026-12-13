#!/usr/bin/env python
import json
import sys

# Check current tokenizer
try:
    sys.path.insert(0, 'Equinox AI/v1')
    from tokenizer import EquinoxaiTokenizer
    t = EquinoxaiTokenizer()
    fp = t.fingerprint()
    print("=" * 60)
    print("CURRENT (Equinox AI/v1) TOKENIZER")
    print("=" * 60)
    print(f"VOCAB_SIZE: {fp['vocab_size']}")
    print(f"PAD ID: {fp['pad_id']}")
    print(f"EOS ID: {fp['eos_id']}")
    print(f"BOS ID: {fp['bos_id']}")
    
    # Get token content
    for token_name, token_id in [("PAD", fp['pad_id']), ("EOS", fp['eos_id']), ("BOS", fp['bos_id'])]:
        # Need to decode - let's use the tokenizer's token_to_id and id_to_token
        try:
            content = t.tokenizer.decode([token_id])
            print(f"  {token_name} content: {repr(content)}")
        except:
            print(f"  {token_name} content: decode failed")
    
    # Encode some test tokens
    print("\nEncode tests:")
    for text in ["<|endoftext|>", " ", "  ", "<BEGINOFTEXT>", "<ENDOFTEXT>"]:
        try:
            ids = t.encode(text)
            print(f"  {repr(text)} -> {ids}")
        except:
            print(f"  {repr(text)} -> encode failed")
            
except Exception as e:
    print(f"Current tokenizer error: {e}")

# Check old tokenizer from the .txt file
print("\n" + "=" * 60)
print("OLD TOKENIZER (from Eski tokenizer.json.txt)")
print("=" * 60)

import os
old_path = "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Eski tokenizer.json.txt"
if os.path.exists(old_path):
    try:
        with open(old_path, 'r', encoding='utf-8') as f:
            raw = f.read()
        if raw.startswith("Eski tokenizer.json:"):
            raw = "\n".join(raw.split("\n")[2:])
        data = json.loads(raw)
        print(f"Vocab size from old: need to check")
        for t in data.get('added_tokens', []):
            print(f"  ID: {t['id']}, Content: {repr(t['content'])}, Special: {t.get('special', False)}")
    except Exception as e:
        print(f"Error reading old: {e}")
else:
    print("Old tokenizer file not found at expected path")

# Check checkpoint
print("\n" + "=" * 60)
print("CHECKPOINT INFO")
print("=" * 60)
import torch
ckpt_path = "Equinox AI/v1/training/checkpoints/equinoxai_v2_best.pt"
if os.path.exists(ckpt_path):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"Step: {state.get('step', '?')}")
    print(f"Best val loss: {state.get('best_val_loss', '?')}")
    # Get model state dict keys
    if 'model_state_dict' in state:
        msd = state['model_state_dict']
        print(f"Model state dict keys count: {len(msd)}")
        # Check embedding weight shape
        for key in msd.keys():
            if 'embed' in key.lower() or 'wte' in key.lower() or 'lm_head' in key.lower() or 'weight' in key.lower():
                print(f"  Key: {key}, shape: {msd[key].shape}")
                break
else:
    print("Checkpoint not found at expected path")