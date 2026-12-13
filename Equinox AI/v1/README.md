# EquinoxAI v1 — First Experimental Release

## Overview

EquinoxAI is a Turkish-language decoder-only Transformer model trained on diverse Turkish knowledge domains. This release presents the K3 Stage B checkpoint, a refined model built upon Stage A initialization with 200 optimizer steps of further training.

## Model

- **Checkpoint**: `equinoxai_k3_chat_b_best.pt`
- **SHA-256 prefix**: `8241cbcc5f1365f8`
- **Model parameters**: 145,930,752 (model) / 272,946,176 (total including optimizer state)
- **Tokenizer SHA-256**: `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e`
- **Vocabulary size**: 248,077
- **Architecture**: 512-dimensional embeddings, 6 Transformer layers, 8 attention heads, FFN dimension 2048, maximum sequence length 1000
- **Training steps**: 200 optimizer steps (from Stage A best initialization)
- **Best macro validation loss**: 5.8151
- **Overall validation loss**: 5.8844
- **Perplexity**: 359.37

## Performance

### Generation Benchmark (18 prompts, T=0.8, top-k=40)

| Metric | Stage A | Stage B | Change |
|--------|---------|---------|--------|
| Generation passed/18 | 3/18 | 7/18 | +4 |
| EOS hits/18 | 6/18 | 10/18 | +4 |
| Meaningful/18 | 18/18 | 15/18 | -3 |

Sample generations cover domains including:
- Greetings and daily conversation
- Turkish knowledge questions
- Mathematics, logic, and coding
- Science, translation, and Q&A
- Short answers and summarization

## Dataset

- **Manifest**: `training/dataset_k3.json`
- **Categories**: 7 (turkish_general_knowledge, coding_programming, mathematics_logic, science_technology, qa_chat, technical_explanations, english_other_languages)
- **Training documents**: 1,449 across 7 categories (~1.84M tokens)
- **Validation documents**: 144 across 7 categories (~213K tokens)
- **License terms**: CC BY-SA 4.0 for Wikipedia-sourced content; project-internal original content for remaining categories
- **Data splits**: 144 train + 16 validation per category (K3 splits)

## Training

- **Framework**: PyTorch 2.6+, BF16 mixed precision
- **Device**: NVIDIA GeForce RTX 5060 Ti
- **Batch size**: 2, gradient accumulation: 8
- **Learning rate**: 2e-5 with 10 warmup steps, cosine decay horizon 200
- **Gradient clipping**: 1.0
- **Evaluation**: every 50 steps, 100 evaluation batches
- **No benchmark mode**: Disabled

## Citation

```bibtex
@misc{equinoxai2026,
  title={EquinoxAI v1 First Experimental Release},
  author={EquinoxAI Community},
  year={2026},
  note={K3 Stage B checkpoint, Turkish-language Transformer},
}
```

## Quick Start

```bash
# Chat interface
python chat.py --checkpoint training/checkpoints/equinoxai_k3_chat_b_best.pt --tokens 60 --temperature 0.8 --top-k 40

# Single prompt generation
python -c "
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer
import torch

checkpoint = torch.load('training/checkpoints/equinoxai_k3_chat_b_best.pt', weights_only=False)
model = EquinoxAI(gradient_checkpointing=False)
model.load_state_dict(checkpoint['model'], strict=True)
model.eval()
tok = EquinoxaiTokenizer()

prompt = 'Merhaba, nasılsın?'
input_ids = tok.encode(prompt)
with torch.inference_mode():
    output = model.generate(torch.tensor([input_ids], dtype=torch.long), max_new_tokens=60, temperature=0.8, top_k=40, eos_token_id=248046)
print(tok.decode(output[0].tolist()))
"
```