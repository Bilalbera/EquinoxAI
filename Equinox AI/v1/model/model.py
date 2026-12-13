"""Decoder-only Transformer used by EquinoxAI v1."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math

import config


class PositionalEncoding(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(config.DROPOUT)
        position = torch.arange(config.MAX_SEQ_LEN, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, config.D_MODEL, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / config.D_MODEL)
        )
        pe = torch.zeros(config.MAX_SEQ_LEN, config.D_MODEL)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        if x.ndim != 3 or x.size(-1) != config.D_MODEL:
            raise ValueError("PositionalEncoding expects [batch, sequence, D_MODEL].")
        if x.size(1) < 1 or x.size(1) > config.MAX_SEQ_LEN:
            raise ValueError(f"Sequence length exceeds MAX_SEQ_LEN={config.MAX_SEQ_LEN}.")
        return self.dropout(x + self.pe[:, : x.size(1)].to(dtype=x.dtype))


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        if config.D_MODEL % config.N_HEADS:
            raise ValueError("D_MODEL must be divisible by N_HEADS.")
        self.n_heads = config.N_HEADS
        self.head_dim = config.D_MODEL // config.N_HEADS
        self.qkv = nn.Linear(config.D_MODEL, 3 * config.D_MODEL)
        self.output_projection = nn.Linear(config.D_MODEL, config.D_MODEL)
        self.attention_dropout = config.DROPOUT
        self.output_dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, length, self.n_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        x = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=True,
        )
        x = x.transpose(1, 2).contiguous().view(batch, length, width)
        return self.output_dropout(self.output_projection(x))


class FeedForwardNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(config.D_MODEL, config.FFN_DIM)
        self.linear2 = nn.Linear(config.FFN_DIM, config.D_MODEL)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x):
        return self.dropout(self.linear2(F.gelu(self.linear1(x))))


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.D_MODEL)
        self.layer_norm2 = nn.LayerNorm(config.D_MODEL)
        self.attention = CausalSelfAttention()
        self.feed_forward = FeedForwardNetwork()

    def forward(self, x):
        x = x + self.attention(self.layer_norm1(x))
        return x + self.feed_forward(self.layer_norm2(x))


class EquinoxAI(nn.Module):
    def __init__(self, gradient_checkpointing=False):
        super().__init__()
        self.vocab_size = config.VOCAB_SIZE
        self.embedding = nn.Embedding(config.VOCAB_SIZE, config.D_MODEL)
        self.positional_encoding = PositionalEncoding()
        self.blocks = nn.ModuleList([TransformerBlock() for _ in range(config.N_LAYERS)])
        self.final_layer_norm = nn.LayerNorm(config.D_MODEL)
        self.lm_head = nn.Linear(config.D_MODEL, config.VOCAB_SIZE, bias=False)
        if config.TIE_EMBEDDINGS:
            self.lm_head.weight = self.embedding.weight
        self.gradient_checkpointing = gradient_checkpointing
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if config.TIE_EMBEDDINGS and module is self.lm_head:
            return
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids):
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence].")
        if token_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("token_ids must use an integer dtype.")
        if token_ids.numel() == 0 or token_ids.size(1) < 1 or token_ids.size(1) > config.MAX_SEQ_LEN:
            raise ValueError("token_ids must contain at least one token and respect MAX_SEQ_LEN.")
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.vocab_size):
            raise ValueError("token_ids contain IDs outside the configured vocabulary.")
        # Classic Transformer scaling: token embeddings are multiplied by
        # sqrt(D_MODEL) so their magnitude is comparable to the sinusoidal
        # positional encoding instead of being dominated by it (~3% content).
        # PE itself is left unscaled on purpose.
        x = self.positional_encoding(self.embedding(token_ids) * math.sqrt(config.D_MODEL))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and x.requires_grad:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.lm_head(self.final_layer_norm(x))

    @staticmethod
    def _apply_repetition_penalty(logits, token_ids, penalty):
        """CTRL tarzı tekrar cezası: görülen tokenların olasılığını azaltır."""
        if penalty is None or float(penalty) == 1.0:
            return logits
        for row in range(logits.size(0)):
            for token_id in torch.unique(token_ids[row]).tolist():
                if logits[row, token_id] > 0:
                    logits[row, token_id] = logits[row, token_id] / penalty
                else:
                    logits[row, token_id] = logits[row, token_id] * penalty
        return logits

    @staticmethod
    def _ban_repeated_ngrams(logits, token_ids, ngram_size):
        """no-repeat-ngram: mevcut bağlamın tekrarını yasaklar."""
        if not ngram_size:
            return logits
        for row in range(logits.size(0)):
            ids = token_ids[row].tolist()
            if len(ids) < ngram_size:
                continue
            banned = set()
            if ngram_size == 1:
                banned.update(ids)
            else:
                prefix = tuple(ids[-(ngram_size - 1):])
                for start in range(len(ids) - ngram_size + 1):
                    gram = tuple(ids[start:start + ngram_size])
                    if gram[:-1] == prefix:
                        banned.add(gram[-1])
            if banned:
                logits[row, list(banned)] = float("-inf")
        return logits

    @torch.inference_mode()
    def generate(self, token_ids, max_new_tokens=100, temperature=1.0, top_k=None, eos_token_id=None,
                 top_p=None, repetition_penalty=None, no_repeat_ngram_size=None):
        """Örneklemeli üretim; EOS'a ulaşınca satır bazında durur.

        ``top_p`` (nucleus), ``repetition_penalty`` ve ``no_repeat_ngram_size``
        isteğe bağlıdır; ``None`` verildiğinde davranış eskisiyle aynıdır.
        """
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be finite and greater than zero.")
        if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
            raise ValueError("top_k must be a positive integer or None.")
        if top_p is not None and not (0 < float(top_p) <= 1):
            raise ValueError("top_p must be in (0, 1] or None.")
        if repetition_penalty is not None and (
                not math.isfinite(float(repetition_penalty)) or repetition_penalty <= 0):
            raise ValueError("repetition_penalty must be a positive number or None.")
        if no_repeat_ngram_size is not None and (
                not isinstance(no_repeat_ngram_size, int) or no_repeat_ngram_size < 1):
            raise ValueError("no_repeat_ngram_size must be a positive integer or None.")
        if eos_token_id is not None and not 0 <= int(eos_token_id) < self.vocab_size:
            raise ValueError("eos_token_id is outside the configured vocabulary.")
        if token_ids.ndim != 2 or token_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("token_ids must be a 2-D integer tensor.")
        if token_ids.size(1) == 0 or torch.any(token_ids < 0) or torch.any(token_ids >= self.vocab_size):
            raise ValueError("prompt IDs are empty or outside the configured vocabulary.")
        was_training = self.training
        self.eval()
        try:
            finished = torch.zeros(token_ids.size(0), dtype=torch.bool, device=token_ids.device)
            for _ in range(max_new_tokens):
                context = token_ids[:, -config.MAX_SEQ_LEN :]
                logits = self(context)[:, -1, :].float() / temperature
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite logits detected during generation.")
                logits = self._apply_repetition_penalty(logits, token_ids, repetition_penalty)
                logits = self._ban_repeated_ngrams(logits, token_ids, no_repeat_ngram_size)
                if top_k is not None:
                    k = min(max(1, int(top_k)), logits.size(-1))
                    cutoff = torch.topk(logits, k, dim=-1).values[:, -1, None]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                if top_p is not None:
                    ordered, order = torch.sort(logits, descending=True, dim=-1)
                    probs = torch.softmax(ordered, dim=-1)
                    cumulative = probs.cumsum(dim=-1)
                    drop = (cumulative - probs) > float(top_p)
                    ordered = ordered.masked_fill(drop, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, order, ordered)
                probs = torch.softmax(logits, dim=-1)
                if not torch.isfinite(probs).all() or bool((probs.sum(dim=-1) <= 0).any()):
                    raise ValueError("Invalid probability distribution during generation.")
                next_token = torch.multinomial(probs, 1)
                if eos_token_id is not None:
                    next_token = torch.where(finished[:, None], int(eos_token_id), next_token)
                token_ids = torch.cat((token_ids, next_token), dim=1)
                if eos_token_id is not None:
                    finished |= next_token[:, 0] == int(eos_token_id)
                    if torch.all(finished):
                        break
            return token_ids
        finally:
            self.train(was_training)
