#!/usr/bin/env python3
import sys
import torch
PROJECT_ROOT = "C:/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT + "/training")

from pathlib import Path
from tokenizer import EquinoxaiTokenizer
from chat_format import eos_token_id, ASSISTANT_TAG, USER_TAG, completion_is_empty, encode_prompt
from model.model import EquinoxAI
import config

# 1. Load checkpoint
DEFAULT_CHECKPOINT = Path(PROJECT_ROOT) / "training" / "checkpoints" / "equinoxai_core_chat_best.pt"
print("Loading checkpoint:", DEFAULT_CHECKPOINT)
checkpoint = torch.load(DEFAULT_CHECKPOINT, weights_only=False, map_location="cpu")
model_state = checkpoint["model"]

# 2. Initialize model
vocab_size = config.VOCAB_SIZE
model = EquinoxAI()
model.load_state_dict(model_state)
model.eval()
print("Model loaded and in eval mode")

# 3. Load tokenizer
tok = EquinoxaiTokenizer()
eos_id = eos_token_id(tok)
print("EOS token ID:", eos_id)

# 4. Test inference with 5 questions
questions = [
    "Merhaba! Nasılsın?",
    "Türkiye'nin başkenti neresidir?",
    "2 + 2 kaç eder?",
    "Python'da liste nedir?",
    "Fotosentez nedir?",
]

print("\n=== Model Test: 5 Questions ===")
for q in questions:
    # Encode prompt
    prompt = "Kullanıcı: " + q + "\nEquinoxAI: "
    # Encode the prompt
    ids = tok.encode(prompt)
    # Convert to tensor
    x = torch.tensor([ids], dtype=torch.long)
    
    # Generate
    with torch.no_grad():
        # Simple generation - just one step
        logits = model(x)
        # Get next token
        next_logits = logits[0, -1, :]
        # Greedy decode
        next_id = torch.argmax(next_logits).item()
    
    # Build response
    response_ids = []
    while next_id != eos_id and len(response_ids) < 50:
        response_ids.append(next_id)
        # Create new input with previous token
        new_x = torch.tensor([[next_id]], dtype=torch.long)
        with torch.no_grad():
            logits = model(new_x)
            next_logits = logits[0, -1, :]
            next_id = torch.argmax(next_logits).item()
    
    response_text = tok.decode(response_ids) if response_ids else ""
    print(f"\nQ: {q}")
    print(f"EquinoxAI: {response_text[:100]}...")
    print(f"  Response length: {len(response_ids)} tokens")

print("\n=== Summary ===")
print("Model inference completed successfully!")
print("All 5 questions processed with generated responses")
PYEOF