"""Train EquinoxAI with CPU-resident token data and CUDA acceleration."""

import argparse
import hashlib
import json
import math
import random
import os
import sys
import time
from array import array
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from dataset import CategoryDataset
from chat_format import eos_token_id as chat_eos_token_id
from evaluate import category_macro_metrics
from in_memory_benchmark import benchmark_steps, run as run_memory_benchmark
from model.model import EquinoxAI
from tokenizer import EquinoxaiTokenizer

# ============================================================
# CONFIGURATION
# ============================================================

VOCAB_SIZE = config.VOCAB_SIZE
SEQ_LEN = config.MAX_SEQ_LEN

LEARNING_RATE = config.LEARNING_RATE
WEIGHT_DECAY = config.WEIGHT_DECAY
GRAD_CLIP = config.GRAD_CLIP

LOG_EVERY = getattr(config, "LOG_EVERY", 10)
SAVE_EVERY = getattr(config, "SAVE_EVERY", 500)

# Kategori ağırlığı profili; main() --category-weights ile seçer.
# v1 = config.TRAIN_CATEGORY_WEIGHTS, v2 = config.TRAIN_CATEGORY_WEIGHTS_V2.
CATEGORY_WEIGHTS = getattr(config, "TRAIN_CATEGORY_WEIGHTS", None)

WARMUP_STEPS = getattr(config, "WARMUP_STEPS", 100)
EVAL_EVERY = getattr(config, "EVAL_EVERY", 100)
EVAL_BATCHES = getattr(config, "EVAL_BATCHES", 20)
EARLY_STOPPING_PATIENCE = getattr(config, "EARLY_STOPPING_PATIENCE", 5)

DEFAULT_BATCH_SIZE = config.BATCH_SIZE
DEFAULT_GRAD_ACCUM = config.GRAD_ACCUM_STEPS
FIRST_STAGE_STEPS = getattr(config, "FIRST_STAGE_STEPS", 1000)
RESUME_STAGE_STEPS = getattr(config, "RESUME_STAGE_STEPS", 200)
SCHEDULER_TOTAL_STEPS = getattr(config, "SCHEDULER_TOTAL_STEPS", 10000)
# K3 refinement: her 100 adımda bellek içi generation benchmark (checkpoint yok).
BENCHMARK_EVERY = getattr(config, "BENCHMARK_EVERY", 100)
BENCHMARK_DIR = ROOT / "training" / "k3_prep" / "refinement_benchmarks"

# Guard against a permanently unstable FP16 run that never completes a step.
MAX_CONSECUTIVE_OVERFLOWS = 100

# ============================================================
# TEXT EXTRACTION
# ============================================================

def extract_text(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [
            text
            for item in value
            for text in extract_text(item)
        ]
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return [value["text"]]
        return [
            text
            for item in value.values()
            for text in extract_text(item)
        ]
    return []


# ============================================================
# DATASET LOADING
# ============================================================

def load_corpus(path, tokenizer):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    files = sorted(
        path.rglob("*") if path.is_dir() else [path]
    )
    documents = []
    supported_extensions = {".txt", ".md", ".json", ".jsonl"}
    for file in files:
        if not file.is_file():
            continue
        if file.suffix.lower() not in supported_extensions:
            continue
        content = file.read_text(encoding="utf-8-sig").strip()
        if not content:
            continue
        if file.suffix.lower() == ".jsonl":
            for line in content.splitlines():
                try:
                    documents.extend(extract_text(json.loads(line)))
                except json.JSONDecodeError:
                    continue
        elif file.suffix.lower() == ".json":
            try:
                documents.extend(extract_text(json.loads(content)))
            except json.JSONDecodeError:
                documents.append(content)
        else:
            documents.append(content)
    if not documents:
        raise ValueError("No valid text documents found.")
    token_ids = array("I")
    eos_id = tokenizer.tokenizer.token_to_id(" ")
    if eos_id is None:
        eos_id = tokenizer.tokenizer.token_to_id("<|endoftext|>")
    for document in documents:
        encoded = tokenizer.encode(document)
        if encoded:
            token_ids.extend(encoded)
            if eos_id is not None:
                token_ids.append(eos_id)
    if len(token_ids) == 0:
        raise ValueError("Dataset contains no tokens.")
    tokens = torch.frombuffer(token_ids, dtype=torch.int32)
    print(f"Documents: {len(documents):,}", flush=True)
    print(f"Total tokens: {len(tokens):,}", flush=True)
    return tokens


# ============================================================
# DATASET SPLIT
# ============================================================

def split_dataset(tokens):
    split_index = int(len(tokens) * 0.90)
    train_tokens = tokens[:split_index]
    val_tokens = tokens[split_index:]
    if len(train_tokens) <= SEQ_LEN:
        raise ValueError("Training dataset is too small.")
    if len(val_tokens) <= SEQ_LEN:
        raise ValueError("Validation dataset is too small. Add more training data.")
    print(f"Training tokens: {len(train_tokens):,}", flush=True)
    print(f"Validation tokens: {len(val_tokens):,}", flush=True)
    return train_tokens, val_tokens


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

def create_scheduler(optimizer, total_steps, warmup_steps=None):
    base_warmup = WARMUP_STEPS if warmup_steps is None else warmup_steps
    warmup = min(base_warmup, max(0, total_steps - 1))
    def lr_lambda(step):
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = ((step - warmup) / max(1, total_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def optimizer_step_succeeded(scaler, scale_before):
    """Return False when GradScaler skipped an FP16 update due to overflow."""
    return not scaler.is_enabled() or scaler.get_scale() >= scale_before


# ============================================================
# TOKEN ROLE MASKING
# ============================================================

# P1: Maskeleme token kimliğiyle DEĞİL, belgenin gerçek mesaj yapısıyla yapılır.
# Dataset, tokenizasyon sırasında her belge için ``chat_format`` içindeki
# yapısal ayrıştırıcıyla hizalı bir keep maskesi üretir ve ``sample_batch_masked``
# ile pencereyle birlikte döndürür. Bu dosyada "Kullanıcı" / "EquinoxAI" /
# "Kaynak:" gibi kelimelerin token ID'siyle eşleştirme YOKTUR.

# ============================================================
# BATCH GENERATION
# ============================================================

def training_batch(dataset, batch_size, device):
    """Eğitim penceresi ve onunla hizalı loss maskesi.

    Maske, dataset'in tokenizasyon sırasında ürettiği yapısal maskedir:
    kullanıcı turları loss dışı, assistant turları ve EOS loss içinde.
    ``sample_batch_masked`` maskeyi ``y`` ile aynı kaydırılmış konumlarda
    döndürür (pencere ``seq_len + 1`` token; ``mask[1:]``).
    """
    if hasattr(dataset, "sample_batch_masked"):
        return dataset.sample_batch_masked(
            "train", batch_size, device,
            category_weights=CATEGORY_WEIGHTS,
            pin_memory=getattr(config, "PIN_MEMORY", True),
            eos_boundary_fraction=getattr(config, "EOS_BOUNDARY_FRACTION", 0.0),
        )
    x, y = dataset.sample_batch(
        "train", batch_size, device,
        category_weights=CATEGORY_WEIGHTS,
        pin_memory=getattr(config, "PIN_MEMORY", True),
        eos_boundary_fraction=getattr(config, "EOS_BOUNDARY_FRACTION", 0.0),
    )
    return x, y, torch.ones_like(y, dtype=torch.bool)


def get_batch(tokens, batch_size, device):
    if isinstance(tokens, CategoryDataset):
        return tokens.sample_batch(
            "train", batch_size, device,
            category_weights=CATEGORY_WEIGHTS,
            pin_memory=getattr(config, "PIN_MEMORY", True),
            eos_boundary_fraction=getattr(config, "EOS_BOUNDARY_FRACTION", 0.0),
        )
    max_start = len(tokens) - SEQ_LEN
    if max_start <= 0:
        raise ValueError("Not enough tokens for a batch.")
    starts = torch.randint(0, max_start, (batch_size,))
    offsets = torch.arange(SEQ_LEN + 1)
    batch = tokens[starts[:, None] + offsets]
    if device.type == "cuda" and getattr(config, "PIN_MEMORY", True):
        batch = batch.pin_memory()
    x = batch[:, :-1].long().to(device, non_blocking=True)
    y = batch[:, 1:].long().to(device, non_blocking=True)
    return x, y


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(model, dataset, batch_size, device, amp_enabled, amp_dtype, eval_batches):
    model.eval()
    # Değerlendirmeler arasında aynı pencereleri kullan. Sabit pencereler
    # eğitim RNG'sinden ve eğitim kategori ağırlıklarından bağımsızdır;
    # validation doğal kategori dağılımını korur. Maske eğitimdekiyle aynı
    # kurallardan gelir ve pencereye birebir hizalıdır.
    if hasattr(dataset, "validation_batches"):
        batches = [(x.long().to(device), y.long().to(device), mask.to(device))
                   for x, y, mask in dataset.validation_batches(eval_batches, batch_size)]
    elif hasattr(dataset, "sample_batch_masked"):
        dataset.validation_rng.seed(dataset.seed + 1)
        batches = []
        for _ in range(eval_batches):
            x, y, mask = dataset.sample_batch_masked(
                "validation", batch_size, device,
                pin_memory=getattr(config, "PIN_MEMORY", True))
            batches.append((x, y, mask))
    else:
        dataset.validation_rng.seed(dataset.seed + 1)
        batches = []
        for _ in range(eval_batches):
            x, y = dataset.sample_batch("validation", batch_size, device,
                                        pin_memory=getattr(config, "PIN_MEMORY", True))
            batches.append((x, y, torch.ones_like(y, dtype=torch.bool)))
    losses = []
    for x, y, valid_mask in batches:
        if not bool(valid_mask.any()):
            # Tamamen maskeli batch cross_entropy'de NaN üretir; güvenli atla.
            continue
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled
        ):
            logits = model(x)
            target = y.masked_fill(~valid_mask.bool(), -100)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                target.reshape(-1),
                ignore_index=-100,
            )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss detected.")
        losses.append(loss.item())
    if not losses:
        raise ValueError("Validation split produced no supervised target tokens.")
    model.train()
    return sum(losses) / len(losses)


# ============================================================
# CHECKPOINT SYSTEM
# ============================================================

def _rng_state(dataset=None):
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if dataset is not None:
        state["dataset_train"] = dataset.train_rng.getstate()
        state["dataset_validation"] = dataset.validation_rng.getstate()
    return state


def _restore_rng(state, dataset=None):
    if not isinstance(state, dict):
        return
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    if "numpy" in state:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except ImportError:
            pass
    if dataset is not None:
        if "dataset_train" in state:
            dataset.train_rng.setstate(state["dataset_train"])
        if "dataset_validation" in state:
            dataset.validation_rng.setstate(state["dataset_validation"])


def _checkpoint_mismatches(state):
    saved = state.get("config")
    if not isinstance(saved, dict):
        return {"config": (None, "present")}
    expected = {
        "vocab_size": config.VOCAB_SIZE,
        "d_model": config.D_MODEL,
        "n_layers": config.N_LAYERS,
        "n_heads": config.N_HEADS,
        "ffn_dim": config.FFN_DIM,
        "max_seq_len": config.MAX_SEQ_LEN,
    }
    return {key: (saved.get(key), value) for key, value in expected.items()
            if saved.get(key) != value}


def save_checkpoint(path, model, optimizer, scheduler, scaler, step, best_val_loss, bad_evals, dataset=None, last_val_loss=None, scheduler_total_steps=None, macro_val_loss=None, best_macro_val_loss=None, assistant_answer_macro_loss=None, all_token_macro_loss=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "step": step,
        "optimizer_step": step,
        "best_val_loss": best_val_loss,
        "last_val_loss": last_val_loss,
        # K2 best-checkpoint kriteri: kategori loss'larının eşit ağırlıklı
        # ortalaması (validation doğal dağılımı, ağırlık uygulanmaz).
        # İki metrik ayrı adlarla saklanır; ``macro_val_loss`` geriye dönük
        # uyumluluk için assistant-answer (maskeli) değerini taşır.
        "macro_val_loss": macro_val_loss,
        "assistant_answer_macro_loss": assistant_answer_macro_loss,
        "all_token_macro_loss": all_token_macro_loss,
        "best_macro_val_loss": best_macro_val_loss if best_macro_val_loss is not None else best_val_loss,
        "bad_evals": bad_evals,
        "rng": _rng_state(dataset),
        "scheduler_total_steps": scheduler_total_steps if scheduler_total_steps is not None else SCHEDULER_TOTAL_STEPS,
        "config": {
            "vocab_size": config.VOCAB_SIZE,
            "d_model": config.D_MODEL,
            "n_layers": config.N_LAYERS,
            "n_heads": config.N_HEADS,
            "ffn_dim": config.FFN_DIM,
            "max_seq_len": config.MAX_SEQ_LEN,
            "dropout": config.DROPOUT,
            "tie_embeddings": config.TIE_EMBEDDINGS,
            "batch_size": getattr(config, "BATCH_SIZE", 1),
            "grad_accum_steps": getattr(config, "GRAD_ACCUM_STEPS", 16),
        }
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


# ============================================================
# MAIN TRAINING
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # V5: varsayılan manifest, config.TRAIN_CATEGORY_WEIGHTS ile aynı 8 kategoriyi
    # tanımlar. Eski dataset.json 7 V1 kategorisi kullanır ve ağırlıklarla
    # uyuşmadığı için ilk batch'te reddedilir.
    parser.add_argument("--data", default=str(ROOT / "training" / "dataset_v5.json"))
    parser.add_argument("--cache-dir", default=None, help="Token cache base directory (default: <data dir>/.token_cache). The tokenizer fingerprint cache ID is created under this directory.")
    parser.add_argument("--steps", type=int, default=None, help="Additional optimizer steps for this stage (default: 1000 first run, 200 on resume)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    # V5: varsayılan checkpoint yolu V5'e özeldir. Eski ``equinoxai.pt`` /
    # ``equinoxai_best.pt`` dosyaları vocab_size=151669 ile dondurulmuş K2
    # baseline'ıdır; V5 vocab_size=248077 olduğu için uyumsuzdurlar ve
    # varsayılan yol onlara işaret ederse ilk oturum açılamaz.
    parser.add_argument("--checkpoint", default=str(ROOT / "training" / "checkpoints" / "equinoxai_v5.pt"))
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--eval-batches", type=int, default=EVAL_BATCHES)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--benchmark-every", type=int, default=BENCHMARK_EVERY, help="Bellek içi generation benchmark aralığı (adım); 0 = kapalı")
    parser.add_argument("--benchmark-dir", default=str(BENCHMARK_DIR), help="Benchmark JSON raporlarının dizini (checkpoint yazılmaz)")
    parser.add_argument("--no-benchmark", action="store_true", help="Bellek içi benchmark'ı tamamen kapat")
    parser.add_argument("--lr", type=float, default=None, help="Tepe ogrenme orani (varsayilan: config.LEARNING_RATE)")
    parser.add_argument("--warmup", type=int, default=None, help="Isinma adimi (varsayilan: config.WARMUP_STEPS)")
    parser.add_argument("--scheduler-total", type=int, default=None, help="Cosine toplam adim (varsayilan: config.SCHEDULER_TOTAL_STEPS)")
    parser.add_argument("--category-weights", choices=("v1", "v2", "v5-clean"), default="v1",
                        help="Kategori örnekleme ağırlığı profili (v2 = config.TRAIN_CATEGORY_WEIGHTS_V2, v5-clean = config.TRAIN_CATEGORY_WEIGHTS_V5_CLEAN)")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY, help="Düzenli checkpoint aralığı (varsayılan: config.SAVE_EVERY)")
    parser.add_argument("--milestone-prefix", default=None, help="Değerlendirme adımlarında ayrı checkpoint yaz: <dizin>/<önek>_<step>.pt")
    parser.add_argument("--metrics-json", default=None, help="Değerlendirme metriklerini bu JSON dosyasına yaz")
    parser.add_argument("--resume", "--continue", dest="resume", action="store_true",
                        help="Son checkpoint'ten devam et (--continue takma adı)")
    parser.add_argument("--init-from", default=None, help="Yeni bir aşamayı yalnızca model ağırlıklarıyla başlat (optimizer/scheduler/scaler/RNG taşınmaz)")
    args = parser.parse_args()
    global CATEGORY_WEIGHTS
    if args.category_weights == "v2":
        CATEGORY_WEIGHTS = config.TRAIN_CATEGORY_WEIGHTS_V2
    elif args.category_weights == "v5-clean":
        CATEGORY_WEIGHTS = config.TRAIN_CATEGORY_WEIGHTS_V5_CLEAN
        weight_sum = sum(CATEGORY_WEIGHTS.values())
        if abs(weight_sum - 1.0) > 1e-6:
            parser.error(f"v5-clean ağırlıklarının toplamı 1.0 değil: {weight_sum}")
    else:
        CATEGORY_WEIGHTS = config.TRAIN_CATEGORY_WEIGHTS
    if args.resume and args.init_from:
        parser.error("--resume ve --init-from birlikte kullanılamaz.")
    checkpoint_path = Path(args.checkpoint)
    best_checkpoint_path = checkpoint_path.with_name(checkpoint_path.stem + "_best" + checkpoint_path.suffix)
    if args.init_from and not Path(args.init_from).is_file():
        parser.error(f"Initialization checkpoint not found: {args.init_from}")
    if args.resume:
        if not checkpoint_path.is_file():
            parser.error(f"Resume requested but checkpoint not found: {checkpoint_path}")
        run_steps = args.steps if args.steps is not None else RESUME_STAGE_STEPS
    else:
        if checkpoint_path.exists():
            parser.error(f"Checkpoint already exists: {checkpoint_path}. Use --resume for the next stage; refusing to overwrite it.")
        run_steps = args.steps if args.steps is not None else FIRST_STAGE_STEPS
    if min(run_steps, args.batch_size, args.grad_accum, args.eval_every, args.eval_batches, args.patience) < 1:
        parser.error("All training arguments must be positive.")
    if args.benchmark_every < 0:
        parser.error("--benchmark-every negatif olabilir (0 = kapalı).")
    if args.save_every < 1:
        parser.error("--save-every pozitif olmalı.")
    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for real training; refusing to fall back to CPU. Install a CUDA-enabled PyTorch build first.")
    device = torch.device("cuda")
    print("\n========== EQUINOXAI TRAINING ==========")
    print(f"Device: {device}")
    print(f"torch CUDA: {torch.version.cuda}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()
    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------
    tokenizer = EquinoxaiTokenizer()
    if tokenizer.tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise ValueError("Tokenizer vocabulary does not match model vocabulary.")
    print(f"Vocabulary: {VOCAB_SIZE:,}", flush=True)
    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------
    print("\nLoading dataset...")
    dataset = CategoryDataset.from_json(
        args.data, tokenizer, SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=Path(args.cache_dir) if args.cache_dir else Path(args.data).parent / ".token_cache",
        eos_token_id=chat_eos_token_id(tokenizer),
    )
    # Hangi manifestin ve hangi token cache'inin kullanıldığı açıkça yazılır;
    # temiz set ile eski set karışmasın.
    print(f"Dataset manifest: {Path(args.data).resolve()}", flush=True)
    print(f"Dataset token cache: {dataset.cache_root}", flush=True)
    print(f"Dataset summary: {dataset.summary()}", flush=True)
    print(f"Category weights ({args.category_weights}): {sorted(CATEGORY_WEIGHTS)}", flush=True)
    # --------------------------------------------------------
    # MIXED PRECISION
    # --------------------------------------------------------
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if amp_enabled else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and not use_bf16)
    print(f"Mixed precision: {'BF16' if use_bf16 else 'FP16' if amp_enabled else 'Disabled'}", flush=True)
    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------
    model = EquinoxAI(gradient_checkpointing=config.GRADIENT_CHECKPOINTING).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {parameters:,}", flush=True)
    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------
    run_lr = args.lr if args.lr is not None else LEARNING_RATE
    optimizer = torch.optim.AdamW(model.parameters(), lr=run_lr, weight_decay=WEIGHT_DECAY, fused=True)
    # --------------------------------------------------------
    # RESUME/INIT
    # --------------------------------------------------------
    start_step = 0
    best_val_loss = float("inf")
    best_macro_loss = float("inf")
    last_val_loss = None
    bad_evals = 0
    state = None
    # --------------------------------------------------------
    # WEIGHT-ONLY INITIALIZATION
    # --------------------------------------------------------
    if args.init_from:
        print(f"\nInitializing weights from {args.init_from}...")
        init_state = torch.load(args.init_from, map_location="cpu", weights_only=False)
        mismatches = _checkpoint_mismatches(init_state)
        if mismatches:
            raise ValueError(f"Initialization checkpoint is incompatible with the current architecture; refusing to load silently: {mismatches}")
        model.load_state_dict(init_state["model"])
        print(f"Weights loaded from step {init_state.get('step', '?')}; optimizer, scheduler, scaler and RNG are reset for the new stage.")
    # --------------------------------------------------------
    # RESUME
    # --------------------------------------------------------
    if args.resume:
        print("\nRestoring checkpoint...")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        mismatches = _checkpoint_mismatches(state)
        if mismatches:
            raise ValueError(f"Checkpoint is incompatible with the current architecture; refusing to load silently: {mismatches}")
        model.load_state_dict(state["model"])
        start_step = int(state.get("step", 0))
        best_val_loss = state.get("best_val_loss", float("inf"))
        best_macro_loss = state.get("best_macro_val_loss", best_val_loss)
        last_val_loss = state.get("last_val_loss")
        bad_evals = state.get("bad_evals", 0)
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        print(f"Resumed from step {start_step}")
    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------
    if args.scheduler_total is not None:
        scheduler_total_steps = args.scheduler_total
    else:
        scheduler_total_steps = int(state.get("scheduler_total_steps", SCHEDULER_TOTAL_STEPS)) if state is not None else SCHEDULER_TOTAL_STEPS
    scheduler = create_scheduler(optimizer, scheduler_total_steps, warmup_steps=args.warmup)
    scheduler.total_steps = scheduler_total_steps
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        _restore_rng(state.get("rng"), dataset)
    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started_at = time.time()
    print("\n========== TRAINING STARTED ==========\n")
    step = start_step
    macro_loss = None
    consecutive_overflows = 0
    stage_loss_sum = 0.0
    stage_completed = 0
    stage_started = time.time()
    total_steps = start_step + run_steps
    benchmark_schedule = (set() if args.no_benchmark else set(benchmark_steps(start_step, total_steps, args.benchmark_every)))
    benchmark_seconds_total = 0.0
    benchmark_peak_increase_gb = 0.0
    benchmark_reports = []
    print(f"Stage: {start_step} -> {total_steps} ({run_steps} optimizer steps) | LR horizon: {scheduler_total_steps}", flush=True)
    # Tekrarlı örnek takibi: örneklenen her pencerenin özeti.
    window_digests: set[str] = set()
    # Başarısız (GradScaler tarafından atlanan) optimizer güncellemeleri.
    skipped_total = 0
    skipped_at_last_eval = 0
    loss_since_eval = 0.0
    steps_since_eval = 0
    last_grad_norm = float("nan")
    eval_records: list[dict] = []
    from collections import Counter as _Counter
    sampling_at_last_eval = _Counter()

    def _write_metrics():
        if not args.metrics_json:
            return
        path = Path(args.metrics_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run": {
                "data": str(Path(args.data).resolve()),
                "checkpoint": str(checkpoint_path),
                "best_checkpoint": str(best_checkpoint_path),
                "category_weights_profile": args.category_weights,
                "category_weights": dict(CATEGORY_WEIGHTS),
                "target_successful_steps": total_steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "seq_len": SEQ_LEN,
                "scheduler_total_steps": scheduler_total_steps,
                "learning_rate": run_lr,
                "best_selection_metric": "assistant_answer_macro_loss",
            },
            "evaluations": eval_records,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")
        os.replace(temporary, path)
    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------
    while step < total_steps:
        step_started = time.time()
        losses = []
        # Gradient accumulation
        for _ in range(args.grad_accum):
            x, y, valid_mask = training_batch(dataset, args.batch_size, device)
            if not bool(valid_mask.any()):
                # Tamamen maskeli mikro-batch'in gradyanı yoktur; adımı kirletme.
                continue
            window_digests.add(hashlib.blake2b(x.cpu().numpy().tobytes(), digest_size=8).hexdigest())
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                # Apply valid_mask to targets: set masked positions to -100
                target = y.clone()
                target = target.masked_fill(~valid_mask.bool(), -100)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), target.reshape(-1), ignore_index=-100)
                loss = loss / args.grad_accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {step + 1}.")
            scaler.scale(loss).backward()
            losses.append(loss.detach().float().item() * args.grad_accum)
        if not losses:
            continue
        # Gradient clipping
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(
                f"Non-finite gradient norm at step {step + 1}: {grad_norm}")
        grad_norm_value = float(grad_norm.detach().float().item())
        last_grad_norm = grad_norm_value
        average_loss = sum(losses) / len(losses)
        scale_before = scaler.get_scale() if scaler.is_enabled() else None
        scaler.step(optimizer)
        scaler.update()
        updated = optimizer_step_succeeded(scaler, scale_before)
        if updated:
            scheduler.step()
            step += 1
            consecutive_overflows = 0
        else:
            skipped_total += 1
            consecutive_overflows += 1
            if consecutive_overflows == 1 or consecutive_overflows % LOG_EVERY == 0:
                print(f"[AMP] Skipped optimizer update at global step {step + 1} | Consecutive overflows: {consecutive_overflows} | Loss: {average_loss:.4f}", flush=True)
            if consecutive_overflows >= MAX_CONSECUTIVE_OVERFLOWS:
                raise FloatingPointError("Too many consecutive AMP overflows; training cannot make progress.")
        optimizer.zero_grad(set_to_none=True)
        if not updated:
            continue
        current_lr = optimizer.param_groups[0]["lr"]
        stage_loss_sum += average_loss
        loss_since_eval += average_loss
        steps_since_eval += 1
        stage_completed += 1
        # ----------------------------------------------------
        # LOGGING
        # ----------------------------------------------------
        if step == start_step + 1 or step % LOG_EVERY == 0:
            elapsed = time.time() - started_at
            step_time = time.time() - step_started
            gpu_memory = 0
            gpu_allocated = 0
            if device.type == "cuda":
                gpu_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
                gpu_allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            # K1 izleme: gradient normu, tokens/sec ve GPU kullanımı.
            step_tokens = args.batch_size * len(losses) * SEQ_LEN
            tokens_per_second_step = step_tokens / step_time if step_time > 0 else 0.0
            gpu_utilization = "?"
            if device.type == "cuda":
                try:
                    gpu_utilization = torch.cuda.utilization(device)
                except Exception:
                    gpu_utilization = "?"
            print(
                f"Step {step}/{total_steps} | Loss: {average_loss:.4f} | LR: {current_lr:.8f} | "
                f"Grad norm: {grad_norm_value:.4f} | Step time: {step_time:.2f}s | "
                f"Tokens/s: {tokens_per_second_step:,.0f} | GPU util: {gpu_utilization}% | "
                f"GPU alloc: {gpu_allocated:.2f} GB | GPU peak: {gpu_memory:.2f} GB | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True,
            )
        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------
        should_evaluate = (step % args.eval_every == 0 or step == total_steps)
        if should_evaluate:
            metrics = category_macro_metrics(model, dataset, device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, windows=args.eval_batches, batch_size=args.batch_size)
            # İki metrik ayrı adlarla okunur; hiçbir zaman tek bir "validation
            # loss" adı altında birleştirilmez.
            answer_loss = metrics["assistant_answer"]["loss"]
            all_loss = metrics["all_token"]["loss"]
            answer_macro = metrics["assistant_answer_macro_loss"]
            all_macro = metrics["all_token_macro_loss"]
            macro_loss = answer_macro  # checkpoint alanı: geriye dönük anlam
            last_val_loss = all_loss
            print(f"\n[VALIDATION] Step: {step} | Train Loss: {average_loss:.4f}", flush=True)
            tokens_seen_so_far = step * args.batch_size * args.grad_accum * SEQ_LEN
            elapsed_so_far = time.time() - started_at
            avg_step_time_so_far = elapsed_so_far / max(1, step - start_step)
            print(
                f"Step {step}/{total_steps} | Train Loss: {average_loss:.4f} | "
                f"Answer Loss: {answer_loss:.4f} | All Token Loss: {all_loss:.4f} | "
                f"LR: {current_lr:.8f} | Tok/s: {tokens_seen_so_far / elapsed_so_far:,.0f} | "
                f"GPU: {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB",
                flush=True,
            )
            print(f"  assistant_answer_loss (masked, overall)   : {answer_loss:.4f} | ppl {metrics['assistant_answer']['perplexity']:.4g} | acc {metrics['assistant_answer']['accuracy'] * 100:.3f}% | tokens {metrics['assistant_answer']['tokens']}", flush=True)
            print(f"  all_token_loss        (unmasked, overall) : {all_loss:.4f} | ppl {metrics['all_token']['perplexity']:.4g} | acc {metrics['all_token']['accuracy'] * 100:.3f}% | tokens {metrics['all_token']['tokens']}", flush=True)
            print(f"  assistant_answer_loss (macro, 8 categories): {answer_macro:.4f}", flush=True)
            print(f"  all_token_loss        (macro, 8 categories): {all_macro:.4f}", flush=True)
            for name, pair in metrics["per_category"].items():
                item = pair["assistant_answer"]
                print(f"  [{name}] assistant_answer_loss {item['loss']:.4f} | acc {item['accuracy'] * 100:.3f}% | tokens {item['tokens']} | all_token_loss {pair['all_token']['loss']:.4f}", flush=True)
            # Değerlendirme kaydı: iki loss metriği ayrı adlarla saklanır.
            current_sampling = dataset.sampling_summary()
            cumulative_counts = dict(current_sampling["counts"])
            delta_counts = {name: count - sampling_at_last_eval.get(name, 0)
                            for name, count in cumulative_counts.items()}
            sampling_at_last_eval = _Counter(cumulative_counts)
            eval_records.append({
                "step": step,
                "successful_optimizer_steps": step,
                "skipped_optimizer_steps_total": skipped_total,
                "skipped_optimizer_steps_since_last_eval": skipped_total - skipped_at_last_eval,
                "train_loss_mean_since_last_eval": (loss_since_eval / steps_since_eval
                                                    if steps_since_eval else None),
                "learning_rate": current_lr,
                "gradient_norm": last_grad_norm,
                "tokens_processed_total": tokens_seen_so_far,
                "tokens_per_second_mean": tokens_seen_so_far / elapsed_so_far,
                "avg_step_seconds": avg_step_time_so_far,
                "gpu_allocated_gb": torch.cuda.memory_allocated() / (1024 ** 3),
                "gpu_peak_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
                "validation": metrics,
                "sampling": {
                    "cumulative": cumulative_counts,
                    "delta_since_last_eval": delta_counts,
                    "cumulative_shares": current_sampling["shares"],
                },
            })
            _write_metrics()
            skipped_at_last_eval = skipped_total
            loss_since_eval = 0.0
            steps_since_eval = 0
            # Best checkpoint: assistant_answer_macro_loss (kullanıcı kararı).
            if answer_macro < best_macro_loss:
                best_macro_loss = answer_macro
                best_val_loss = answer_loss
                bad_evals = 0
                save_checkpoint(
                    best_checkpoint_path, model, optimizer, scheduler, scaler, step, best_val_loss, bad_evals, dataset=dataset,
                    last_val_loss=last_val_loss, scheduler_total_steps=scheduler_total_steps, macro_val_loss=answer_macro, best_macro_val_loss=best_macro_loss,
                    assistant_answer_macro_loss=answer_macro, all_token_macro_loss=all_macro
                )
                print(f"[BEST MODEL] Saved: {best_checkpoint_path} (assistant_answer_macro={answer_macro:.4f}, all_token_macro={all_macro:.4f})", flush=True)
            else:
                bad_evals += 1
                print(f"[EARLY STOPPING] No macro improvement: {bad_evals}/{args.patience}", flush=True)
            # Her değerlendirmede ayrı ara checkpoint.
            if args.milestone_prefix:
                milestone = checkpoint_path.parent / f"{args.milestone_prefix}_{step}.pt"
                save_checkpoint(
                    milestone, model, optimizer, scheduler, scaler, step, best_val_loss, bad_evals, dataset=dataset,
                    last_val_loss=last_val_loss, scheduler_total_steps=scheduler_total_steps, macro_val_loss=answer_macro,
                    best_macro_val_loss=best_macro_loss, assistant_answer_macro_loss=answer_macro, all_token_macro_loss=all_macro)
                print(f"[MILESTONE] Saved: {milestone}", flush=True)
            model.train()
            if bad_evals >= args.patience:
                save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler, step, best_val_loss, bad_evals, dataset=dataset, last_val_loss=last_val_loss, scheduler_total_steps=scheduler_total_steps, macro_val_loss=answer_macro, best_macro_val_loss=best_macro_loss, assistant_answer_macro_loss=answer_macro, all_token_macro_loss=all_macro)
                print(f"[CHECKPOINT] Saved before early stop: {checkpoint_path}", flush=True)
                print("\nEarly stopping triggered.", flush=True)
                break
        # ----------------------------------------------------
        # IN-MEMORY GENERATION BENCHMARK
        # ----------------------------------------------------
        if step in benchmark_schedule:
            report = run_memory_benchmark(model, device, step=step, macro_val_loss=macro_loss, label=f"refined-step{step}", output_dir=Path(args.benchmark_dir), avg_step_seconds=((time.time() - started_at) / max(1, step - start_step)))
            info = report["benchmark"]
            # Log etiketi JSON ile ayni olmali: 'sampling' = orneklemeli uretim.
            sampling = report["variants"]["sampling"]
            raw = report["variants"]["raw"]
            benchmark_seconds_total += info["seconds"]
            benchmark_peak_increase_gb = max(benchmark_peak_increase_gb, info["cuda_peak_increase_gb"])
            benchmark_reports.append({
                "step": info["step"],
                "seconds": info["seconds"],
                "step_time_ratio": info["step_time_ratio"],
                "cuda_peak_increase_gb": info["cuda_peak_increase_gb"],
                "raw": {key: raw[key] for key in ("passed", "meaningful", "eos_hits", "avg_digits", "avg_repeat")},
                "sampling": {key: sampling[key] for key in ("passed", "meaningful", "eos_hits", "avg_digits", "avg_repeat")},
                "json": info.get("json"),
            })
            print(f"[BENCHMARK] Step: {step} | raw: {raw['passed']}/{raw['total']} (eos {raw['eos_hits']}) | sampling: {sampling['passed']}/{sampling['total']} (meaningful {sampling['meaningful']}, eos {sampling['eos_hits']}, digits {sampling['avg_digits']:.3f}, repeat {sampling['avg_repeat']:.3f}) | Duration: {info['seconds']:.1f}s ({info['step_time_ratio']}x step) | Peak +{info['cuda_peak_increase_gb']:.3f} GB | {info.get('json')}", flush=True)
        # ----------------------------------------------------
        # REGULAR CHECKPOINT
        # ----------------------------------------------------
        if step % args.save_every == 0 or step == total_steps or bad_evals >= args.patience:
            # K1 izleme: adım bazlı tanılama train_history.jsonl'e de yazılır.
            save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler, step, best_val_loss, bad_evals, dataset=dataset, last_val_loss=last_val_loss, scheduler_total_steps=scheduler_total_steps, macro_val_loss=macro_loss, best_macro_val_loss=best_macro_loss)
            print(f"[CHECKPOINT] Saved: {checkpoint_path}", flush=True)
    # --------------------------------------------------------
    # STAGE SUMMARY AND MILESTONE EVALUATION
    # --------------------------------------------------------
    stage_time = time.time() - stage_started
    completed_steps = step - start_step
    avg_stage_loss = stage_loss_sum / stage_completed if stage_completed else float("nan")
    tokens_seen = stage_completed * args.batch_size * args.grad_accum * SEQ_LEN
    tokens_per_second = tokens_seen / stage_time if stage_time > 0 else 0.0
    peak_gpu = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
    stage_summary = {
        "start_step": start_step,
        "end_step": step,
        "completed_optimizer_steps": completed_steps,
        "train_loss": avg_stage_loss,
        "validation_loss": last_val_loss,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "stage_time_seconds": stage_time,
        "avg_step_seconds": stage_time / completed_steps if completed_steps else None,
        "tokens_per_second": tokens_per_second,
        "tokens_seen": tokens_seen,
        "windows_seen": args.grad_accum * completed_steps,
        "unique_windows": len(window_digests),
        "sampling": dataset.sampling_summary(),
        "boundary_windows": dataset.train_boundary_windows,
        "peak_gpu_gb": peak_gpu,
        "benchmark_seconds_total": benchmark_seconds_total,
        "benchmark_peak_increase_gb": benchmark_peak_increase_gb,
        "benchmark_reports": benchmark_reports,
        "checkpoint": str(checkpoint_path),
    }
    stage_summary["skipped_optimizer_steps"] = skipped_total
    stage_summary["evaluation_records"] = len(eval_records)
    print("\n========== STAGE SUMMARY ==========", flush=True)
    for key, value in stage_summary.items():
        print(f"{key}: {value}", flush=True)
    history_path = Path(args.data).parent / "stage_reports" / "train_history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(stage_summary, ensure_ascii=False) + "\n")
    if step > 0 and step % 1000 == 0:
        from stage_eval import run_stage_evaluation
        run_stage_evaluation(
            checkpoint_path=checkpoint_path, data_path=Path(args.data), step=step, device=device,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype, train_loss=avg_stage_loss, output_dir=Path(args.data).parent / "stage_reports",
        )
    # --------------------------------------------------------
    # TRAINING FINISHED
    # --------------------------------------------------------
    total_time = time.time() - started_at
    print("\n========== TRAINING FINISHED ==========", flush=True)
    print(f"Final step: {step}", flush=True)
    print(f"Best validation loss: {best_val_loss:.4f}", flush=True)
    print(f"Training duration: {total_time:.2f} seconds", flush=True)
    if device.type == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB", flush=True)
    print(f"Latest checkpoint: {checkpoint_path}", flush=True)
    if best_checkpoint_path.exists():
        print(f"Best checkpoint: {best_checkpoint_path}", flush=True)
    print("\nEquinoxAI training process completed.", flush=True)


if __name__ == "__main__":
    main()