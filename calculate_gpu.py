import torch
import time
from Equinox AI.v1.model.model import EquinoxAI
from Equinox AI.v1.tokenizer.tokenizer import EquinoxaiTokenizer
from Equinox AI.v1.config import config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = EquinoxAI().to(device)
tokenizer = EquinoxaiTokenizer()

VOCAB_SIZE = config.VOCAB_SIZE
MAX_SEQ_LEN = config.MAX_SEQ_LEN
BATCH_SIZE = 12

# Count parameters
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Test forward/backward pass
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

# Create a sample batch
sample_text = "Kullanıcı: Merhaba nasılsın EquinoxAI:"
encoded = tokenizer.encode(sample_text)
# Pad or truncate to max_seq_len
if len(encoded) > MAX_SEQ_LEN:
    encoded = encoded[:MAX_SEQ_LEN]
else:
    encoded = encoded + [tokenizer.special_token_id("<|endoftext|>")] * (MAX_SEQ_LEN - len(encoded)) + [tokenizer.special_token_id("<|endoftext|>")]

# Create batch
input_ids = torch.tensor([encoded] * BATCH_SIZE, dtype=torch.long).to(device)
target_ids = input_ids.clone()

# Memory before
gpu_mem_before = torch.cuda.memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0
print(f"GPU memory before: {gpu_mem_before:.2f} GB")

# Forward pass
start = time.time()
with torch.autocast(device_type=device.type, dtype=torch.float16):
    logits = model(input_ids)
loss = torch.nn.functional.cross_entropy(
    logits.reshape(-1, VOCAB_SIZE), 
    target_ids.reshape(-1), 
    ignore_index=-100
)
forward_time = time.time() - start

# Backward pass
start = time.time()
loss.backward()
backward_time = time.time() - start

# Optimizer step
start = time.time()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
optimizer_time = time.time() - start

# Memory after
gpu_mem_after = torch.cuda.memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0
peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0

print(f"Forward time: {forward_time:.4f}s")
print(f"Backward time: {backward_time:.4f}s")
print(f"Optimizer step time: {optimizer_time:.4f}s")
print(f"GPU memory before: {gpu_mem_before:.2f} GB")
print(f"GPU memory after: {gpu_mem_after:.2f} GB")
print(f"Peak allocated memory: {peak_mem:.2f} GB")
print(f"Loss: {loss.item():.4f}")

# Cleanup
del input_ids, target_ids, logits, loss
torch.cuda.empty_cache()