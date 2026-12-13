"""1.000 başarılı optimizer step ve checkpoint devam sistemi — sentetik testler.

Bu dosya GERÇEK ``train.main()`` döngüsünü çalıştırır; yalnızca model, tokenizer,
dataset ve değerlendirme fonksiyonu sentetik nesnelerle değiştirilir. Böylece
adım sayacı, GradScaler atlama koruması, scheduler/optimizer durumu, checkpoint
kaydetme ve ``--continue`` ile devam etme davranışı üretim kodu üzerinden
doğrulanır.

Güvenlik: gerçek veri, gerçek checkpoint, GPU veya gerçek eğitim kullanılmaz.
Her koşu kendi geçici dizininde çalışır; ``torch.device`` yalnızca train modülü
için CPU'ya yönlendirilir (global torch monkeypatch edilmez).
"""

import contextlib
import io
import random
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
sys.path[:0] = [str(ROOT), str(TRAINING)]

import config  # noqa: E402
import train as T  # noqa: E402

TEST_HOME = Path(tempfile.gettempdir()) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)

VOCAB = 64
SEQ = 8
SESSIONS = (1000, 2000, 3000)


# ---------------------------------------------------------------------------
# Sentetik bileşenler
# ---------------------------------------------------------------------------

class TinyLM(nn.Module):
    """Küçük, CPU'da hızlı, checkpoint'lenebilir model."""

    def __init__(self, gradient_checkpointing=False):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.head = nn.Linear(16, VOCAB)

    def forward(self, token_ids):
        return self.head(self.embed(token_ids))


class StubTokenizer:
    def __init__(self):
        self.tokenizer = self

    def get_vocab_size(self):
        return VOCAB

    def token_to_id(self, name):
        return VOCAB - 1 if name == "<|im_end|>" else None


class FakeDataset:
    """train.main()'in kullandığı tüm dataset arayüzünü karşılar."""

    def __init__(self, seed=42):
        self.seed = seed
        self.train_rng = random.Random(seed)
        self.validation_rng = random.Random(seed + 1)
        self.train_boundary_windows = 0
        self.train_category_counts = {}

    @classmethod
    def from_json(cls, *args, **kwargs):
        return cls()

    def sample_batch_masked(self, split, batch_size, device, category_weights=None,
                            pin_memory=True, eos_boundary_fraction=None):
        shape = (batch_size, SEQ)
        return (torch.randint(0, VOCAB, shape),
                torch.randint(0, VOCAB, shape),
                torch.ones(shape, dtype=torch.bool))

    def validation_batches(self, count, batch_size=1, category=None):
        return [self.sample_batch_masked("validation", batch_size, torch.device("cpu"))
                for _ in range(count)]

    def summary(self):
        return {"synthetic": True, "train_documents": {"qa_chat": 1}}

    def sampling_summary(self):
        return {"total_sequences": 0, "counts": {}, "shares": {}}


def fake_metrics(model, dataset, device=None, amp_enabled=False, amp_dtype=None,
                 windows=1, batch_size=1):
    return {"overall": {"loss": 1.0}, "macro_loss": 1.0,
            "per_category": {"qa_chat": {"loss": 1.0, "perplexity": 2.0,
                                         "accuracy": 0.5, "tokens": SEQ}}}


class _CudaProxy:
    is_available = staticmethod(lambda: True)
    get_rng_state_all = staticmethod(lambda: [])
    set_rng_state_all = staticmethod(lambda states: None)

    def __getattr__(self, name):
        return getattr(torch.cuda, name)


class _OptimProxy:
    @staticmethod
    def AdamW(params, **kwargs):
        # fused=True yalnızca CUDA'da desteklenir; sentetik koşu CPU'dadır.
        return torch.optim.AdamW(params, **{k: v for k, v in kwargs.items()
                                            if k != "fused"})

    def __getattr__(self, name):
        return getattr(torch.optim, name)


class _AmpProxy:
    @staticmethod
    def GradScaler(device, enabled=True):
        return torch.amp.GradScaler("cpu", enabled=False)

    def __getattr__(self, name):
        return getattr(torch.amp, name)


class _TorchProxy:
    cuda = _CudaProxy()
    optim = _OptimProxy()
    amp = _AmpProxy()

    def __getattr__(self, name):
        if name == "device":
            return lambda value: torch.device("cpu")
        return getattr(torch, name)


PATCHED_NAMES = ("EquinoxAI", "CategoryDataset", "EquinoxaiTokenizer", "VOCAB_SIZE",
                 "category_macro_metrics", "LOG_EVERY", "SAVE_EVERY", "torch",
                 "optimizer_step_succeeded", "save_checkpoint")


@contextlib.contextmanager
def synthetic_train_module(overrides=None):
    """train modülünün global bağımlılıklarını geçici olarak değiştirir."""
    saved = {name: getattr(T, name) for name in PATCHED_NAMES}
    stage_stub = types.ModuleType("stage_eval")
    stage_stub.run_stage_evaluation = lambda **kwargs: None
    old_stage = sys.modules.get("stage_eval")
    sys.modules["stage_eval"] = stage_stub

    T.EquinoxAI = TinyLM
    T.CategoryDataset = FakeDataset
    T.EquinoxaiTokenizer = StubTokenizer
    T.VOCAB_SIZE = VOCAB
    T.category_macro_metrics = fake_metrics
    T.LOG_EVERY = 1000
    T.SAVE_EVERY = 500
    T.torch = _TorchProxy()
    for name, value in (overrides or {}).items():
        if name not in PATCHED_NAMES:
            raise AssertionError(f"Bilinmeyen override: {name}")
        setattr(T, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(T, name, value)
        if old_stage is None:
            sys.modules.pop("stage_eval", None)
        else:
            sys.modules["stage_eval"] = old_stage


def run_session(directory, steps, resume=False, scheduler_total=SESSIONS[-1],
                overrides=None):
    """Gerçek train.main()'i sentetik ortamda çalıştırır.

    Dönen değer: ``(stdout, hata)``; hata yoksa ``None``.
    """
    directory = Path(directory)
    argv = sys.argv
    sys.argv = [
        "train.py",
        "--data", str(directory / "manifest.json"),
        "--checkpoint", str(directory / "equinoxai.pt"),
        "--cache-dir", str(directory / "cache"),
        "--steps", str(steps),
        "--batch-size", "1",
        "--grad-accum", "1",
        "--eval-every", "1000",
        "--eval-batches", "1",
        "--patience", "5",
        "--no-benchmark",
    ]
    if scheduler_total is not None:
        sys.argv += ["--scheduler-total", str(scheduler_total)]
    if resume:
        sys.argv.append("--continue")
    buffer = io.StringIO()
    error = None
    try:
        with synthetic_train_module(overrides):
            with contextlib.redirect_stdout(buffer):
                T.main()
    except BaseException as exc:  # noqa: BLE001 - testte hata raporlanır
        error = exc
    finally:
        sys.argv = argv
    return buffer.getvalue(), error


def load_checkpoint(directory):
    return torch.load(Path(directory) / "equinoxai.pt", map_location="cpu",
                      weights_only=False)


def summary_value(stdout, key):
    match = re.search(rf"^{re.escape(key)}: (.+)$", stdout, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# 1) Üç oturum: 0 → 1000 → 2000 → 3000
# ---------------------------------------------------------------------------

class ThreeSessionContinuation(unittest.TestCase):
    def test_three_sessions_complete_1000_successful_steps_each(self):
        temp = Path(tempfile.mkdtemp(prefix="sessions_", dir=TEST_HOME))
        weights = []
        for index, expected in enumerate(SESSIONS):
            text, error = run_session(temp, steps=1000, resume=index > 0)
            self.assertIsNone(error, f"Oturum {index + 1} hata verdi: {error}")

            state = load_checkpoint(temp)
            # Global step yalnızca başarılı optimizer adımlarıyla artar.
            self.assertEqual(state["step"], expected)
            self.assertEqual(state["optimizer_step"], expected)
            self.assertEqual(state["scheduler"]["last_epoch"], expected)
            self.assertEqual(state["scheduler_total_steps"], SESSIONS[-1])
            # Oturum özeti gerçekten 1000 başarılı adım bildirir.
            self.assertEqual(summary_value(text, "completed_optimizer_steps"), "1000")
            self.assertEqual(summary_value(text, "start_step"),
                             str(expected - 1000))
            self.assertEqual(summary_value(text, "end_step"), str(expected))
            self.assertIn("========== TRAINING FINISHED ==========", text)

            # İlk oturum 1'den, devam oturumları önceki step + 1'den başlar.
            self.assertIn(f"Step {expected - 999}/{expected}", text)
            if index:
                self.assertNotIn(f"Step 1/{expected}", text)
            weights.append({k: v.clone() for k, v in state["model"].items()})

        # Devam eden oturumlar modeli sıfırdan başlatmaz: ağırlıklar ilerler.
        self.assertFalse(torch.equal(weights[0]["head.weight"],
                                     weights[2]["head.weight"]))
        self.assertFalse(torch.equal(weights[0]["embed.weight"],
                                     weights[2]["embed.weight"]))

    def test_ten_thousand_step_horizon_is_used_and_restored(self):
        """10.000 adımlık hedefte cosine horizon ilk oturumda kurulur ve devam eder."""
        temp = Path(tempfile.mkdtemp(prefix="horizon10k_", dir=TEST_HOME))
        text, error = run_session(temp, steps=1000, scheduler_total=10000)
        self.assertIsNone(error)
        self.assertIn("LR horizon: 10000", text)
        state = load_checkpoint(temp)
        self.assertEqual(state["scheduler_total_steps"], 10000)
        # Horizon 1000 olsaydı LR sıfıra inerdi; 10.000'de tepeye yakın kalır.
        lr = state["optimizer"]["param_groups"][0]["lr"]
        self.assertGreater(lr, config.LEARNING_RATE * 0.9)

        text, error = run_session(temp, steps=1000, resume=True, scheduler_total=None)
        self.assertIsNone(error)
        self.assertIn("LR horizon: 10000", text)
        state = load_checkpoint(temp)
        self.assertEqual(state["step"], 2000)
        self.assertEqual(state["scheduler"]["last_epoch"], 2000)
        self.assertGreater(state["optimizer"]["param_groups"][0]["lr"],
                           config.LEARNING_RATE * 0.8)

    def test_global_step_equals_successful_optimizer_steps(self):
        temp = Path(tempfile.mkdtemp(prefix="global_step_", dir=TEST_HOME))
        text, error = run_session(temp, steps=100, scheduler_total=1000)
        self.assertIsNone(error)
        state = load_checkpoint(temp)
        self.assertEqual(state["step"], 100)
        self.assertEqual(state["scheduler"]["last_epoch"], 100)
        self.assertEqual(summary_value(text, "completed_optimizer_steps"), "100")
        self.assertEqual(summary_value(text, "end_step"), "100")


# ---------------------------------------------------------------------------
# 2) Checkpoint içeriği ve geri yükleme
# ---------------------------------------------------------------------------

class CheckpointState(unittest.TestCase):
    def test_checkpoint_contains_all_training_state(self):
        temp = Path(tempfile.mkdtemp(prefix="state_", dir=TEST_HOME))
        text, error = run_session(temp, steps=100, scheduler_total=1000)
        self.assertIsNone(error)
        state = load_checkpoint(temp)

        for key in ("model", "optimizer", "scheduler", "scaler", "step",
                    "optimizer_step", "best_val_loss", "last_val_loss",
                    "macro_val_loss", "best_macro_val_loss", "bad_evals", "rng",
                    "scheduler_total_steps", "config"):
            self.assertIn(key, state, key)

        # Model ve eğitim yapılandırması eksiksiz.
        saved_config = state["config"]
        self.assertEqual(saved_config["vocab_size"], config.VOCAB_SIZE)
        self.assertEqual(saved_config["d_model"], config.D_MODEL)
        self.assertEqual(saved_config["n_layers"], config.N_LAYERS)
        self.assertEqual(saved_config["n_heads"], config.N_HEADS)
        self.assertEqual(saved_config["ffn_dim"], config.FFN_DIM)
        self.assertEqual(saved_config["max_seq_len"], config.MAX_SEQ_LEN)
        self.assertIn("batch_size", saved_config)
        self.assertIn("grad_accum_steps", saved_config)

        # Veri konumu: dataset train/validation RNG durumları kaydedilir.
        self.assertIn("dataset_train", state["rng"])
        self.assertIn("dataset_validation", state["rng"])
        self.assertIn("torch", state["rng"])
        self.assertIn("python", state["rng"])

        # Geri yükleme: taze nesneler checkpoint durumunu birebir alır.
        model = TinyLM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
        scheduler = T.create_scheduler(optimizer, 1000)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        self.assertEqual(scheduler.last_epoch, state["step"])
        for key, value in state["model"].items():
            self.assertTrue(torch.equal(model.state_dict()[key], value), key)
        restored_steps = [int(item["step"]) for item in optimizer.state.values()]
        self.assertTrue(restored_steps)
        self.assertTrue(all(step == state["step"] for step in restored_steps))

        # Devam bir sonraki adımdan sürer; scheduler sıfırlanmaz.
        optimizer.zero_grad()
        model(torch.zeros(1, SEQ, dtype=torch.long)).sum().backward()
        optimizer.step()
        scheduler.step()
        self.assertEqual(scheduler.last_epoch, state["step"] + 1)

    def test_scheduler_horizon_is_restored_from_checkpoint(self):
        temp = Path(tempfile.mkdtemp(prefix="horizon_", dir=TEST_HOME))
        _, error = run_session(temp, steps=100, scheduler_total=3000)
        self.assertIsNone(error)
        state = load_checkpoint(temp)
        self.assertEqual(state["scheduler_total_steps"], 3000)
        text, error = run_session(temp, steps=100, resume=True, scheduler_total=None)
        self.assertIsNone(error)
        # --scheduler-total verilmese bile checkpoint'teki horizon kullanılır.
        self.assertEqual(load_checkpoint(temp)["scheduler_total_steps"], 3000)
        self.assertIn("LR horizon: 3000", text)


class ScalerState(unittest.TestCase):
    class FakeScaler:
        def __init__(self):
            self.restored = None

        def is_enabled(self):
            return True

        def state_dict(self):
            return {"scale": 1024.0, "growth_factor": 2.0}

        def load_state_dict(self, state):
            self.restored = state

    def test_gradscaler_state_is_saved_and_restored(self):
        temp = Path(tempfile.mkdtemp(prefix="scaler_state_", dir=TEST_HOME))
        model = TinyLM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = T.create_scheduler(optimizer, 10)
        scaler = self.FakeScaler()
        path = temp / "scaler.pt"
        T.save_checkpoint(path, model, optimizer, scheduler, scaler, 3, 1.0, 0)
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(state["scaler"], {"scale": 1024.0, "growth_factor": 2.0})
        restored = self.FakeScaler()
        restored.load_state_dict(state["scaler"])
        self.assertEqual(restored.restored, {"scale": 1024.0, "growth_factor": 2.0})

    @unittest.skipUnless(torch.cuda.is_available(), "Gerçek GradScaler state için CUDA gerekli")
    def test_real_cuda_gradscaler_state_round_trip(self):
        temp = Path(tempfile.mkdtemp(prefix="cuda_scaler_", dir=TEST_HOME))
        model = TinyLM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = T.create_scheduler(optimizer, 10)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        path = temp / "cuda_scaler.pt"
        T.save_checkpoint(path, model, optimizer, scheduler, scaler, 1, 1.0, 0)
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.assertIsNotNone(state["scaler"])
        restored = torch.amp.GradScaler("cuda", enabled=True)
        before = restored.state_dict()
        restored.load_state_dict(state["scaler"])
        self.assertEqual(restored.state_dict(), scaler.state_dict())
        self.assertIsInstance(before, dict)


# ---------------------------------------------------------------------------
# 3) GradScaler atlanan adım → global step artmaz
# ---------------------------------------------------------------------------

class FakeScaler:
    def __init__(self, enabled=True, scale=1024.0):
        self.enabled = enabled
        self.scale = scale

    def is_enabled(self):
        return self.enabled

    def get_scale(self):
        return self.scale


class OverflowDetection(unittest.TestCase):
    def test_overflow_detection_helper(self):
        self.assertTrue(T.optimizer_step_succeeded(FakeScaler(False, 0.0), None))
        self.assertTrue(T.optimizer_step_succeeded(FakeScaler(True, 1024.0), 1024.0))
        self.assertFalse(T.optimizer_step_succeeded(FakeScaler(True, 512.0), 1024.0))

    def test_skipped_optimizer_steps_do_not_advance_global_step(self):
        temp = Path(tempfile.mkdtemp(prefix="overflow_", dir=TEST_HOME))
        calls = {"count": 0}
        real = T.optimizer_step_succeeded

        def skip_every_third(scaler, scale_before):
            calls["count"] += 1
            if calls["count"] % 3 == 0:
                return False
            return real(scaler, scale_before)

        text, error = run_session(temp, steps=100, scheduler_total=1000,
                                  overrides={"optimizer_step_succeeded": skip_every_third})
        self.assertIsNone(error)
        state = load_checkpoint(temp)
        self.assertEqual(state["step"], 100)
        self.assertEqual(state["scheduler"]["last_epoch"], 100)
        # Atlanan adımlar 1.000 hedefine sayılmadı: 100 başarı için >100 deneme.
        self.assertGreater(calls["count"], 100)
        self.assertEqual(summary_value(text, "completed_optimizer_steps"), "100")
        self.assertEqual(summary_value(text, "end_step"), "100")
        self.assertIn("Step 1/100", text)


# ---------------------------------------------------------------------------
# 4) Kesinti ve son güvenli checkpoint'ten devam
# ---------------------------------------------------------------------------

class InterruptionAndFailure(unittest.TestCase):
    def test_interrupted_session_resumes_from_last_safe_checkpoint(self):
        temp = Path(tempfile.mkdtemp(prefix="interrupt_", dir=TEST_HOME))
        calls = {"count": 0}

        def crash_at_620(scaler, scale_before):
            calls["count"] += 1
            if calls["count"] == 620:
                raise RuntimeError("simulated session crash")
            return True

        text, error = run_session(temp, steps=1000,
                                  overrides={"optimizer_step_succeeded": crash_at_620})
        self.assertIsInstance(error, RuntimeError)
        self.assertNotIn("TRAINING FINISHED", text)
        state = load_checkpoint(temp)
        # En son güvenli checkpoint 500. adımda yazıldı (SAVE_EVERY=500).
        self.assertEqual(state["step"], 500)
        self.assertEqual(state["scheduler"]["last_epoch"], 500)

        text, error = run_session(temp, steps=500, resume=True)
        self.assertIsNone(error)
        self.assertIn("Step 501/1000", text)
        resumed = load_checkpoint(temp)
        self.assertEqual(resumed["step"], 1000)
        self.assertEqual(resumed["scheduler"]["last_epoch"], 1000)
        self.assertEqual(summary_value(text, "completed_optimizer_steps"), "500")

    def test_checkpoint_failure_never_reports_success(self):
        temp = Path(tempfile.mkdtemp(prefix="save_fail_", dir=TEST_HOME))

        def failing_save(*args, **kwargs):
            raise OSError("simulated disk failure")

        text, error = run_session(temp, steps=10,
                                  overrides={"save_checkpoint": failing_save})
        self.assertIsInstance(error, OSError)
        self.assertNotIn("TRAINING FINISHED", text)
        self.assertFalse((temp / "equinoxai.pt").exists())

    def test_atomic_save_leaves_no_partial_or_temporary_file(self):
        temp = Path(tempfile.mkdtemp(prefix="atomic_", dir=TEST_HOME))
        model = TinyLM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = T.create_scheduler(optimizer, 10)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        path = temp / "atomic.pt"

        T.save_checkpoint(path, model, optimizer, scheduler, scaler, 1, 1.0, 0)
        self.assertTrue(path.is_file())
        self.assertEqual(list(temp.glob("*.tmp")), [])

        failing = temp / "failing.pt"
        with mock.patch.object(torch, "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                T.save_checkpoint(failing, model, optimizer, scheduler, scaler, 2, 1.0, 0)
        self.assertFalse(failing.exists())
        self.assertEqual(list(temp.glob("*.tmp")), [])


# ---------------------------------------------------------------------------
# 5) CLI: --continue takma adı
# ---------------------------------------------------------------------------

class ContinueCli(unittest.TestCase):
    def test_continue_alias_is_recognized_without_starting_training(self):
        temp = Path(tempfile.mkdtemp(prefix="cli_", dir=TEST_HOME))
        missing = temp / "missing.pt"
        result = subprocess.run(
            [sys.executable, str(TRAINING / "train.py"), "--continue",
             "--checkpoint", str(missing)],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Resume requested but checkpoint not found", result.stderr)
        self.assertNotIn("unrecognized arguments", result.stderr)
        self.assertFalse(missing.exists())

    def test_help_lists_continue_alias(self):
        result = subprocess.run(
            [sys.executable, str(TRAINING / "train.py"), "--help"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("--continue", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
