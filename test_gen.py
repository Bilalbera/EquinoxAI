import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'Equinox AI/v1')

import torch
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer
from config import *
from training.chat_format import build_prompt

tokenizer = EquinoxaiTokenizer()

checkpoint_path = 'Equinox AI/v1/training/checkpoints/equinoxai_v2_best.pt'
state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
if 'model' in state: model_weights = state['model']
elif 'model_state_dict' in state: model_weights = state['model_state_dict']
else: model_weights = state

model = EquinoxAI()
model.load_state_dict(model_weights)
model.eval()

prompt = 'Kullanıcı: Selam'
formatted = build_prompt([], prompt)
print(f'Formatted: {formatted}')

ids = tokenizer.encode(formatted)
ids_tensor = torch.tensor([ids], dtype=torch.long)

with torch.no_grad():
    generated = model.generate(ids_tensor, max_new_tokens=20, temperature=0.8, eos_token_id=248044)
gen_text = tokenizer.decode(generated[0].tolist())
print(f'Generated: {gen_text}')