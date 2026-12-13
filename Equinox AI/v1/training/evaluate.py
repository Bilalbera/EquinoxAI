"""Evaluate EquinoxAI checkpoints on categorized held-out text."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from chat_format import chat_token_labels, is_chat_text
from chat_format import eos_token_id as chat_eos_token_id
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

IGNORE_INDEX = -100
DEFAULT_TARGETS = {
    "turkish_general_knowledge": 95, "coding_programming": 85,
    "mathematics_logic": 80, "science_technology": 90, "qa_chat": 95,
    "technical_explanations": 85, "english_other_languages": 15,
}


def read_categories(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read evaluation manifest {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("categories"), dict):
        raise ValueError("Manifest must contain a categories object.")
    result = {}
    for name, entry in data["categories"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Category '{name}' must be an object.")
        docs = entry.get("documents", [])
        files = entry.get("files", [])
        if not isinstance(docs, list) or not isinstance(files, list):
            raise ValueError(f"Category '{name}' documents/files must be lists.")
        texts, skipped = [], 0
        for doc in docs:
            text = doc if isinstance(doc, str) else doc.get("text") if isinstance(doc, dict) else None
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
            else:
                skipped += 1
        for item in files:
            p = Path(item)
            if not p.is_absolute():
                p = path.parent / p
            if not p.is_file():
                raise FileNotFoundError(f"Category '{name}' source not found: {p}")
            from dataset import CategoryDataset
            try:
                file_docs = list(CategoryDataset._read_file(p))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Category '{name}' invalid source {p}: {exc}") from exc
            for text in file_docs:
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
                else:
                    skipped += 1
        target = entry.get("target_score_percent", DEFAULT_TARGETS.get(name))
        if target is not None and (not isinstance(target, (int, float)) or not math.isfinite(target) or not 0 <= target <= 100):
            raise ValueError(f"Category '{name}' has invalid target_score_percent.")
        result[name] = {"target": target, "documents": texts, "skipped": skipped}
    return result


def load_model_checkpoint(checkpoint_path, device):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Could not load checkpoint {path}: {exc}") from exc
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a state dictionary.")
    saved_config = state.get("config")
    expected = {"vocab_size": config.VOCAB_SIZE, "d_model": config.D_MODEL,
                "n_layers": config.N_LAYERS, "n_heads": config.N_HEADS,
                "ffn_dim": config.FFN_DIM, "max_seq_len": config.MAX_SEQ_LEN}
    if saved_config is not None:
        mismatches = {key: (saved_config.get(key), value)
                      for key, value in expected.items()
                      if saved_config.get(key) != value}
        if mismatches:
            raise ValueError(f"Checkpoint model configuration does not match current model: {mismatches}")
    weights = state.get("model", state)
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Checkpoint has no model weights.")
    model = EquinoxAI().to(device)
    try:
        model.load_state_dict(weights, strict=True)
    except (RuntimeError, KeyError) as exc:
        raise ValueError(f"Checkpoint weights are incompatible: {exc}") from exc
    return model


def batch_metrics(logits, targets, valid_mask=None, ignore_index=IGNORE_INDEX):
    """Compute loss, correct predictions, and token count for a batch.
    
    If valid_mask is provided, positions where valid_mask is False are set to ignore_index
    (-100) before computing loss and accuracy. This enables role-based masking:
    user tokens, metadata tokens, etc. are excluded from loss calculation.
    
    Args:
        logits: [batch, seq_len, vocab_size] model output
        targets: [batch, seq_len] target token IDs
        valid_mask: [batch, seq_len] boolean tensor, True = keep for loss/accuracy
        ignore_index: target value that means "ignore this token in loss"
    
    Returns:
        (loss, correct, count) tuple
    """
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
        raise ValueError("Expected logits [batch, seq, vocab] and matching targets [batch, seq].")
    if targets.numel() == 0:
        raise ValueError("Evaluation batch contains no target tokens.")
    target = targets.clone()
    if valid_mask is not None:
        if valid_mask.shape != targets.shape:
            raise ValueError("valid_mask shape must match targets.")
        # Positions where valid_mask is False are set to ignore_index
        target = target.masked_fill(~valid_mask.bool(), ignore_index)
    valid = target != ignore_index
    count = int(valid.sum().item())
    if count == 0:
        return 0.0, 0, 0
    loss_sum = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), target.reshape(-1),
                               ignore_index=ignore_index, reduction="sum")
    correct = int(((logits.argmax(-1) == target) & valid).sum().item())
    return float(loss_sum.item()), correct, count


def add_document_metrics(model, tokenizer, text, device, amp_dtype, amp_enabled, pad_token_id=None):
    """Tek belge için (loss, doğru, token) döndürür.

    Sohbet belgelerinde loss maskesi yapısal ayrıştırmadan üretilir (kullanıcı
    turları loss dışı); düz metinde tüm tokenlar loss'a girer. Hizalama
    eğitimdekiyle aynıdır: ``x = ids[:-1]``, ``y = ids[1:]``, ``mask = keep[1:]``.
    """
    if is_chat_text(text):
        token_ids, keep = chat_token_labels(text, tokenizer, chat_eos_token_id(tokenizer))
    else:
        token_ids = tokenizer.encode(text)
        keep = [True] * len(token_ids)
    if len(token_ids) < 2:
        return 0.0, 0, 0
    total_loss = correct = count = 0
    was_training = model.training
    model.eval()
    try:
        seq_len = config.MAX_SEQ_LEN
        for start in range(0, len(token_ids) - 1, seq_len):
            chunk = token_ids[start:min(start + seq_len + 1, len(token_ids))]
            if len(chunk) < 2:
                continue
            chunk_keep = keep[start:start + len(chunk)]
            x = torch.tensor(chunk[:-1], dtype=torch.long, device=device).unsqueeze(0)
            y = torch.tensor(chunk[1:], dtype=torch.long, device=device).unsqueeze(0)
            valid_mask = torch.tensor(chunk_keep[1:], dtype=torch.bool,
                                      device=device).unsqueeze(0)
            # Padding hedefi loss'a girmez. Pencere birleştirme kullandığı için
            # normalde PAD oluşmaz; yine de açık bir kural olarak maskelenir.
            if pad_token_id is not None:
                valid_mask = valid_mask & (y != pad_token_id)
            if not bool(valid_mask.any()):
                continue
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
            loss, hits, tokens = batch_metrics(logits, y, valid_mask=valid_mask)
            total_loss += loss; correct += hits; count += tokens
    finally:
        model.train(was_training)
    return total_loss, correct, count


def validation_metrics(model, dataset, device, amp_enabled, amp_dtype,
                       windows=20, batch_size=1, category=None,
                       token_set="assistant_answer"):
    """Sabit validation pencereleri üzerinden loss/perplexity/accuracy.

    ``token_set`` hangi tokenların ölçüme girdiğini belirler ve iki metrik
    hiçbir zaman aynı ad altında raporlanmaz:

    * ``"assistant_answer"`` (varsayılan): yalnızca assistant cevap tokenları.
      Kullanıcı turu, ``EquinoxAI:`` öneki ve padding loss dışıdır.
    * ``"all_token"``: tüm geçerli tokenlar (assistant + kullanıcı); padding
      yok, çünkü pencereler padding kullanmaz. Bu, eski ``stage_eval``
      davranışıdır ve cevap maskesiyle karıştırılmamalıdır.

    ``dataset.validation_windows`` varsa aynı pencereler her çağrıda yeniden
    kullanılır; eğitim RNG'sinden ve eğitim kategori ağırlıklarından bağımsızdır.
    """
    if token_set not in {"assistant_answer", "all_token"}:
        raise ValueError(
            "token_set must be 'assistant_answer' or 'all_token'")

    if hasattr(dataset, "validation_batches"):
        batches = [(x.long().to(device), y.long().to(device), mask.to(device))
                   for x, y, mask in dataset.validation_batches(windows, batch_size, category)]
    elif hasattr(dataset, "sample_batch_masked"):
        dataset.validation_rng.seed(dataset.seed + 1)
        batches = []
        for _ in range(windows):
            weights = {category: 1.0} if category else None
            x, y, mask = dataset.sample_batch_masked(
                "validation", batch_size, device, category_weights=weights, pin_memory=True)
            batches.append((x, y, mask))
    else:
        dataset.validation_rng.seed(dataset.seed + 1)
        batches = []
        for _ in range(windows):
            weights = {category: 1.0} if category else None
            x, y = dataset.sample_batch("validation", batch_size, device,
                                        category_weights=weights, pin_memory=True)
            batches.append((x, y, torch.ones_like(y, dtype=torch.bool)))
    was_training = model.training
    model.eval()
    loss_sum = correct = count = 0
    use_mask = token_set == "assistant_answer"
    for x, y, valid_mask in batches:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(x)
        loss, hits, tokens = batch_metrics(
            logits, y, valid_mask=valid_mask if use_mask else None)
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss detected.")
        # Tamamen maskeli pencere güvenli biçimde atlanır (0 katkı).
        if tokens == 0:
            continue
        loss_sum += loss
        correct += hits
        count += tokens
    model.train(was_training)
    mean = loss_sum / max(1, count)
    return {
        "token_set": token_set,
        "loss": mean,
        "perplexity": safe_perplexity(mean),
        "accuracy": correct / max(1, count),
        "tokens": count,
        "windows": windows,
    }


def paired_validation_metrics(model, dataset, device, amp_enabled, amp_dtype,
                             windows=20, batch_size=1, category=None):
    """Aynı pencerelerde iki loss metriğini birlikte hesaplar.

    Tek bir pencere turu kullanılır; ``assistant_answer_loss`` (maskeli) ve
    ``all_token_loss`` (maskesiz) aynı veri üzerinde üretilir. İki değer
    ayrı adlarla döner ve raporda ayrı gösterilir.
    """
    assistant = validation_metrics(
        model, dataset, device, amp_enabled, amp_dtype, windows=windows,
        batch_size=batch_size, category=category, token_set="assistant_answer")
    all_token = validation_metrics(
        model, dataset, device, amp_enabled, amp_dtype, windows=windows,
        batch_size=batch_size, category=category, token_set="all_token")
    return {"assistant_answer": assistant, "all_token": all_token}


def category_macro_metrics(model, dataset, device, amp_enabled, amp_dtype,
                           windows=20, batch_size=1):
    """Overall + kategori bazlı + makro validation metrikleri.

    İki metrik ayrı adlarla döner ve hiçbir zaman karıştırılmaz:

    * ``assistant_answer``: yalnızca assistant cevap tokenları (maskeli).
    * ``all_token``: tüm geçerli tokenlar (maskesiz).

    Makro loss, kategori loss'larının eşit ağırlıklı ortalamasıdır. Best
    checkpoint seçimi ``all_token_macro_loss`` üzerinden yapılır; maskeli
    skor tek cevaplı kategorilerde ezberi ödüllendiriyordu.
    """
    if not dataset.validation:
        raise ValueError("Validation split has no categories")
    missing = [name for name, docs in dataset.validation.items() if not docs]
    if missing:
        raise ValueError(f"Categories without validation documents: {missing}")
    per_category = {
        name: paired_validation_metrics(model, dataset, device, amp_enabled,
                                        amp_dtype, windows=windows,
                                        batch_size=batch_size, category=name)
        for name in dataset.validation
    }
    overall = paired_validation_metrics(model, dataset, device, amp_enabled,
                                        amp_dtype, windows=windows,
                                        batch_size=batch_size)
    for name, pair in per_category.items():
        for key in ("assistant_answer", "all_token"):
            if not math.isfinite(pair[key]["loss"]):
                raise ValueError(
                    f"Non-finite {key} loss for category '{name}': {pair[key]['loss']}")
    for key in ("assistant_answer", "all_token"):
        if not math.isfinite(overall[key]["loss"]):
            raise ValueError(f"Non-finite {key} loss: {overall[key]['loss']}")

    def macro(field):
        values = [pair[field]["loss"] for pair in per_category.values()]
        return sum(values) / len(values)

    assistant_macro = macro("assistant_answer")
    all_macro = macro("all_token")
    return {
        "assistant_answer": overall["assistant_answer"],
        "all_token": overall["all_token"],
        "per_category": per_category,
        "assistant_answer_macro_loss": assistant_macro,
        "assistant_answer_macro_perplexity": safe_perplexity(assistant_macro),
        "all_token_macro_loss": all_macro,
        "all_token_macro_perplexity": safe_perplexity(all_macro),
        "categories": len(per_category),
    }


def safe_perplexity(mean_loss):
    if not math.isfinite(mean_loss) or mean_loss < 0:
        raise ValueError("Mean loss must be finite and non-negative.")
    if mean_loss > math.log(sys.float_info.max):
        return float("inf")
    value = math.exp(mean_loss)
    return value if math.isfinite(value) else float("inf")


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Held-out categorized validation JSON")
    parser.add_argument("--checkpoint", default=str(ROOT / "training" / "checkpoints" / "equinoxai_best.pt"))
    parser.add_argument("--max-documents-per-category", type=int, default=0)
    args = parser.parse_args(argv)
    if args.max_documents_per_category < 0:
        parser.error("max-documents-per-category cannot be negative")
    data_path = Path(args.data).resolve()
    if data_path == (ROOT / "training" / "dataset.json").resolve():
        parser.error("Use independent held-out data, not the training manifest.")
    categories = read_categories(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    if tokenizer.tokenizer.get_vocab_size() != config.VOCAB_SIZE:
        raise ValueError("Tokenizer vocabulary does not match config.VOCAB_SIZE.")
    model = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if amp_enabled else torch.float32
    pad_id = tokenizer.tokenizer.token_to_id("<|endoftext|>")
    print(f"Device: {device}")
    print("Targets are reference goals; next-token accuracy is not task quality.")
    print("category | target | documents | skipped | assistant_answer_loss | perplexity | accuracy | tokens")
    print("Not: bu tablo yalnızca assistant cevap tokenlarını ölçer (maskeli).")
    all_loss = all_hits = all_tokens = 0
    for name, entry in categories.items():
        docs = entry["documents"][:args.max_documents_per_category] if args.max_documents_per_category else entry["documents"]
        loss_sum = hits = tokens = used = 0
        for text in docs:
            loss, correct, count = add_document_metrics(model, tokenizer, text, device, amp_dtype, amp_enabled, pad_id)
            if count:
                loss_sum += loss; hits += correct; tokens += count; used += 1
            target = "—" if entry["target"] is None else f"{entry['target']:.0f}%"
            if tokens:
                mean = loss_sum / tokens
                print(f"{name} | {target} | {used} | {entry['skipped']} | {mean:.6f} | {safe_perplexity(mean):.6g} | {100*hits/tokens:.4f}% | {tokens}")
                all_loss += loss_sum; all_hits += hits; all_tokens += tokens
            else:
                print(f"{name} | {target} | 0 | {entry['skipped']} | no valid tokens")
    if all_tokens == 0:
        raise ValueError("Validation dataset has no usable next-token targets.")
    mean = all_loss / all_tokens
    print(f"overall | — | — | — | {mean:.6f} | {safe_perplexity(mean):.6g} | {100*all_hits/all_tokens:.4f}% | {all_tokens}")


if __name__ == "__main__":
    main()