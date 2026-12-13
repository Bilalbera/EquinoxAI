# EquinoxAI v1 Training Log and Plan

## Training History

### Stage A (Initial Training)
- **Checkpoint**: `equinoxai_k3_chat_a_best.pt`
- **Steps**: 200 optimizer steps
- **Best macro validation loss**: 5.8648
- **Overall validation loss**: 5.9356
- **Perplexity**: 378.26
- **Generation**: 3/18 prompts passed, 18/18 meaningful

### Stage B (This Release)
- **Checkpoint**: `equinoxai_k3_chat_b_best.pt`
- **Steps**: 200 optimizer steps (from Stage A best initialization)
- **Best macro validation loss**: 5.8151 (Δ -0.0497 vs Stage A)
- **Overall validation loss**: 5.8844 (Δ -0.0512 vs Stage A)
- **Perplexity**: 359.37 (Δ -18.89 vs Stage A)
- **Generation**: 7/18 prompts passed (improved from 3/18), 10/18 EOS hits (improved from 6/18), 15/18 meaningful

### K2 Baseline
- **Checkpoint**: `equinoxai_k2_best.pt`
- **Macro validation loss**: 5.9540
- **Generation**: 3/18 prompts passed

## Training Configuration (from stageB.log)

- **Device**: NVIDIA GeForce RTX 5060 Ti
- **PyTorch CUDA**: 13.4
- **GPU memory**: BF16 mixed precision
- **Model parameters**: 145,930,752
- **Dataset**: `training/dataset_k3.json` with train/validation split
- **Initialization**: Weights loaded from `equinoxai_k3_chat_a_best.pt`; optimizer/scheduler/Global step/RNG reset for new stage
- **Training horizon**: 200 optimizer steps (steps 0→200)
- **LR schedule**: Cosine decay from 2e-5 with 10 warmup steps, horizon 200
- **Batch size**: 2, gradient accumulation: 8
- **Gradient clipping**: 1.0
- **No benchmark mode**: Disabled
- **Evaluation**: every 50 steps, 100 evaluation batches
- **Warmup steps**: 10
- **Scheduler total steps**: 200

## Training Plan (K3 Refinement)

### Phase 1: K1/K2 Baseline (Already Completed)
- K1: 1,000 steps from random initialization
- K2: 1,000 steps from K1 checkpoint

### Phase 2: K3 Refinement (Current)
- **Starting point**: `equinoxai_k3_chat_a_best.pt` (Stage A best)
- **Steps**: 200 optimizer steps
- **Learning rate**: 8e-5 (default, per config.py §4)
- **Warmup steps**: 100 (per config.py: "budget'in %10'u")
- **Cosine horizon**: 1,000 steps (LR reaches ~3.4e-5 at horizon)
- **Evaluation every**: 100 steps (per config.py BENCHMARK_EVERY = 100)
- **Save every**: 500 steps (per config.py SAVE_EVERY = 500)
- **Early stopping**: patience 8 steps without improvement

### Phase 3: Further Refinement (Planned)
- Additional 200-step resume from best K3 checkpoint
- Learning rate adjustment and schedule tuning
- Dataset quality improvements

## Checkpoint Management

### Existing Checkpoints

| Checkpoint | Steps | Macro Loss | Notes |
|------------|-------|------------|-------|
| `equinoxai_k3_chat_a_best.pt` | 200 | 5.8648 | Stage A best, baseline |
| `equinoxai_k3_chat_b_best.pt` | 200 (scheduler) / 50 (step) | 5.8151 | Stage B best, this release |
| `equinoxai_k2_best.pt` | - | 5.9540 | K2 baseline |
| `equinoxai.pt` / `equinoxai_best.pt` | - | - | Untrained/untracked |

### Checkpoint Format
- Contains: `model`, `optimizer`, `scheduler`, `scaler`, `step`, `optimizer_step`, `best_val_loss`, `last_val_loss`, `macro_val_loss`, `best_macro_val_loss`, `bad_evals`, `rng`, `scheduler_total_steps`, `config`
- Strict state_dict load verified compatible
- Requires `weights_only=False` for PyTorch 2.6+ (numpy globals present)

## Evaluation

### Validation Procedure
- **Validation windows**: 100 fixed windows (per config.py VALIDATION_WINDOWS = 100)
- **Evaluation batches**: 1 batch per window (per config.py VALIDATION_EVAL_BATCHES = 1)
- **Evaluation every**: 100 optimizer steps (per config.py EVAL_EVERY = 100)
- **Metric tracking**: loss, perplexity, accuracy, per-category losses

### Generation Benchmark
- **Prompts**: 18 diverse Turkish prompts
- **Parameters**: T=0.8, top-k=40, 60 token budget, seed=1234
- **Measurement**: passed/18, EOS hits/18, meaningful/18, avg tokens, avg repeat rate

### In-Memory Benchmark (Every 100 steps)
- Runs 18-prompt generation without disk I/O
- Logs macro loss, validation loss, token accuracy
- Used for early stopping decisions
