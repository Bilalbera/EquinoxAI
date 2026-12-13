"""K1 ve K2 checkpoint'lerinin üretim kalitesini karşılaştırır (yalnızca inference).

Eğitim başlatmaz, optimizer çalıştırmaz, ağırlık değiştirmez, checkpoint
yazmaz. Her iki model aynı istem, aynı sıcaklık/top-k, aynı maksimum yeni
token sayısı ve aynı tohumla çalıştırılır.

Çalıştırma:
    cd "Equinox AI/v1"
    ../.venv/Scripts/python.exe tests/generation/test_k1_k2_generation.py

Çıktı: istem başına K1/K2 yanıtları, süre/token/tekrar metrikleri ve
makine okunur tek satırlık ``SUMMARY_JSON:`` özeti. Ek dosya yazmaz.
"""

from __future__ import annotations

import json
import re
import sys
import time
import unittest
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CHECKPOINTS = {
    "K1": ROOT / "training" / "checkpoints" / "equinoxai_k1_best.pt",
    "K2": ROOT / "training" / "checkpoints" / "equinoxai_k2_best.pt",
}

# İki model için birebir aynı üretim ayarları.
MAX_NEW_TOKENS = 60
TEMPERATURE = 0.8
TOP_K = 40
SEED = 1234

USER_TAG = "Kullanıcı"
ASSISTANT_TAG = "EquinoxAI"
EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")

# İstemler eğitimdeki "Kullanıcı: ... / EquinoxAI:" biçimine sarılır.
PROMPTS = [
    ("tr_greeting", "Türkçe selamlaşma", "Merhaba, nasılsın?"),
    ("tr_daily", "Türkçe günlük sohbet", "Bugün biraz yorgunum, bana ne önerirsin?"),
    ("tr_turkey", "Türkiye hakkında genel bilgi", "Türkiye'nin başkenti neresidir?"),
    ("tr_history", "Dünya tarihi", "İkinci Dünya Savaşı ne zaman sona erdi?"),
    ("math_simple", "Basit matematik", "12 × 8 kaçtır?"),
    ("logic", "Mantık sorusu", "Bütün insanlar ölümlüdür. Sokrates bir insandır. Buradan ne sonuç çıkar?"),
    ("python", "Python kodlama", "Python'da ekrana yazı yazdırmak için hangi komut kullanılır?"),
    ("html_css", "HTML/CSS açıklaması", "HTML ve CSS arasındaki fark nedir?"),
    ("science", "Bilim ve teknoloji", "Suyun kimyasal formülü nedir?"),
    ("english", "İngilizce soru", "What is the capital of France?"),
    ("instruction", "Talimat takip etme", "Şu cümleyi İngilizceye çevir: Bugün hava çok güzel."),
    ("summary", "Bir metni özetleme",
     "Şu metni özetle: Ankara, Türkiye'nin başkentidir. Şehir İç Anadolu Bölgesi'nde yer alır "
     "ve ülkenin ikinci en kalabalık şehridir. Kurtuluş Savaşı'ndan sonra başkent olmuştur."),
]


def build_prompt(question: str) -> str:
    """Eğitim verisindeki diyalog biçimi (uydurma token yok)."""
    return f"{USER_TAG}: {question}\n{ASSISTANT_TAG}:"


def eos_token_id(tokenizer):
    for name in EOS_TOKENS:
        token_id = tokenizer.tokenizer.token_to_id(name)
        if token_id is not None:
            return token_id
    return None


def repetition_stats(token_ids, text):
    """Token ve kelime düzeyinde tekrar ölçümleri."""
    def ngram_ratio(sequence, n):
        if len(sequence) < n:
            return 0.0, 0
        grams = [tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1)]
        counts = Counter(grams)
        repeated = sum(count for count in counts.values() if count > 1)
        return repeated / len(grams), max(counts.values()) if counts else 0

    tok_ratio, tok_max = ngram_ratio(token_ids, 4)
    words = re.findall(r"\w+", text.casefold())
    word_ratio, word_max = ngram_ratio(words, 4)
    distinct_1 = len(set(token_ids)) / len(token_ids) if token_ids else 0.0
    distinct_2 = (len({tuple(token_ids[i:i + 2]) for i in range(len(token_ids) - 1)})
                  / max(1, len(token_ids) - 1)) if len(token_ids) > 1 else 0.0
    return {
        "token_4gram_repeat": round(tok_ratio, 4),
        "token_4gram_max_count": tok_max,
        "word_4gram_repeat": round(word_ratio, 4),
        "word_4gram_max_count": word_max,
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "max_token_run": _max_run(token_ids),
        "words": len(words),
    }


def _max_run(values):
    best = run = 0
    previous = None
    for value in values:
        if value == previous:
            run += 1
        else:
            run = 1
            previous = value
        best = max(best, run)
    return best


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


def generate_one(model, tokenizer, device, amp_enabled, amp_dtype, eos_id, question):
    prompt = build_prompt(question)
    ids = tokenizer.encode(prompt)
    if len(ids) > config.MAX_SEQ_LEN - MAX_NEW_TOKENS - 4:
        raise ValueError("Prompt + üretim MAX_SEQ_LEN sınırını aşıyor.")

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
    ):
        logits = model(input_ids)
    finite = bool(torch.isfinite(logits).all())

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            eos_token_id=eos_id,
        )
    elapsed = time.perf_counter() - started

    new_ids = output_ids[0, len(ids):].tolist()
    text = tokenizer.decode(new_ids).strip()
    hit_eos = bool(eos_id is not None and new_ids and new_ids[-1] == eos_id)
    stats = repetition_stats(new_ids, text)
    return {
        "prompt_text": prompt,
        "completion": text,
        "prompt_tokens": len(ids),
        "generated_tokens": len(new_ids),
        "elapsed_seconds": round(elapsed, 3),
        "empty": not text,
        "degenerate": len(text) < 3 or stats["distinct_1"] < 0.15,
        "hit_eos": hit_eos,
        "logits_finite": finite,
        "contains_replacement_char": "\ufffd" in text,
        **stats,
    }


def run_all(verbose=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
                 else torch.float16 if amp_enabled else torch.float32)

    tokenizer = EquinoxaiTokenizer()
    if tokenizer.tokenizer.get_vocab_size() != config.VOCAB_SIZE:
        raise RuntimeError("Tokenizer sözlüğü config.VOCAB_SIZE ile uyuşmuyor.")
    eos_id = eos_token_id(tokenizer)

    results = {}
    checkpoint_info = {}
    for label, path in CHECKPOINTS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint bulunamadı: {path}")
        model, state = load_model(path, device)
        checkpoint_info[label] = {
            "path": str(path),
            "step": state.get("step"),
            "best_macro_val_loss": state.get("best_macro_val_loss"),
            "best_val_loss": state.get("best_val_loss"),
            "size_mb": round(path.stat().st_size / 2 ** 20, 1),
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        per_prompt = {}
        for key, title, question in PROMPTS:
            outcome = generate_one(model, tokenizer, device, amp_enabled, amp_dtype,
                                   eos_id, question)
            outcome["title"] = title
            outcome["question"] = question
            per_prompt[key] = outcome
            if verbose:
                print(f"[{label}] {key}: {outcome['generated_tokens']} token, "
                      f"{outcome['elapsed_seconds']}s, empty={outcome['empty']}, "
                      f"tok4gram_rep={outcome['token_4gram_repeat']}")
                print("  " + (outcome["completion"][:300].replace("\n", " ⏎ ") or "[boş]"))
        results[label] = per_prompt
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = build_summary(results, checkpoint_info, device, amp_dtype, amp_enabled)
    return results, summary


def build_summary(results, checkpoint_info, device, amp_dtype, amp_enabled):
    def aggregate(per_prompt):
        items = list(per_prompt.values())
        count = len(items)
        return {
            "prompts": count,
            "empty": sum(1 for item in items if item["empty"]),
            "degenerate": sum(1 for item in items if item["degenerate"]),
            "errors": sum(1 for item in items if not item["logits_finite"]
                          or item["contains_replacement_char"]),
            "total_tokens": sum(item["generated_tokens"] for item in items),
            "avg_tokens": round(sum(item["generated_tokens"] for item in items) / count, 1),
            "total_seconds": round(sum(item["elapsed_seconds"] for item in items), 3),
            "avg_seconds": round(sum(item["elapsed_seconds"] for item in items) / count, 3),
            "avg_token_4gram_repeat": round(
                sum(item["token_4gram_repeat"] for item in items) / count, 4),
            "avg_word_4gram_repeat": round(
                sum(item["word_4gram_repeat"] for item in items) / count, 4),
            "avg_distinct_1": round(sum(item["distinct_1"] for item in items) / count, 4),
            "max_token_run": max(item["max_token_run"] for item in items),
            "eos_hits": sum(1 for item in items if item["hit_eos"]),
        }

    return {
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "precision": ("BF16" if amp_dtype is torch.bfloat16
                          else "FP16" if amp_dtype is torch.float16 else "FP32"),
            "amp_enabled": amp_enabled,
            "vocab_size": config.VOCAB_SIZE,
            "max_seq_len": config.MAX_SEQ_LEN,
        },
        "settings": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
            "seed": SEED,
            "prompt_format": f"{USER_TAG}: <soru>\\n{ASSISTANT_TAG}:",
        },
        "checkpoints": checkpoint_info,
        "prompts": [{"key": key, "title": title, "question": question}
                    for key, title, question in PROMPTS],
        "models": {label: {"aggregate": aggregate(per_prompt),
                           "per_prompt": per_prompt}
                   for label, per_prompt in results.items()},
    }


class GenerationComparisonTest(unittest.TestCase):
    """Yapısal doğrulamalar; anlamsal kalite iddiası içermez."""

    @classmethod
    def setUpClass(cls):
        cls.results, cls.summary = run_all(verbose=False)

    def test_both_models_produced_a_result_for_every_prompt(self):
        for label in CHECKPOINTS:
            self.assertEqual(set(self.results[label]), {key for key, _, _ in PROMPTS})

    def test_identical_settings_for_both_models(self):
        settings = self.summary["settings"]
        self.assertEqual(settings["max_new_tokens"], MAX_NEW_TOKENS)
        self.assertEqual(settings["temperature"], TEMPERATURE)
        self.assertEqual(settings["top_k"], TOP_K)
        for label in CHECKPOINTS:
            for item in self.results[label].values():
                self.assertGreaterEqual(item["generated_tokens"], 1)
                self.assertLessEqual(item["generated_tokens"], MAX_NEW_TOKENS)

    def test_no_nan_or_inf_and_no_replacement_characters(self):
        for label in CHECKPOINTS:
            for key, item in self.results[label].items():
                self.assertTrue(item["logits_finite"], f"{label}/{key}: NaN/Inf logits")
                self.assertFalse(item["contains_replacement_char"],
                                 f"{label}/{key}: U+FFFD üretimde")

    def test_models_do_not_produce_mostly_empty_output(self):
        for label in CHECKPOINTS:
            aggregate = self.summary["models"][label]["aggregate"]
            self.assertGreaterEqual(aggregate["prompts"] - aggregate["empty"], 6,
                                    f"{label}: yanıtların çoğu boş")

    def test_token_counts_and_timings_are_recorded(self):
        for label in CHECKPOINTS:
            aggregate = self.summary["models"][label]["aggregate"]
            self.assertGreater(aggregate["total_tokens"], 0)
            self.assertGreater(aggregate["total_seconds"], 0.0)


if __name__ == "__main__":
    verbose = "--quiet" not in sys.argv
    results, summary = run_all(verbose=verbose)
    print("\n=== ÖZET ===")
    for label, payload in summary["models"].items():
        print(f"{label}: {json.dumps(payload['aggregate'], ensure_ascii=False)}")
    print("SUMMARY_JSON: " + json.dumps(summary, ensure_ascii=False, default=str))
