"""K3 refinement eğitim hattı testleri.

Kapsam:
  * scheduler sabitleri ve cosine eğrisi (son LR sıfıra iner, warmup = 100)
  * bellek içi generation benchmark (checkpoint yazmaz, JSON yazar,
    18 istem/seed 1234/96 token/T=0,7/top-k 40)
  * model train/eval modu ve RNG durumunun geri yüklenmesi
  * optimizer durumu ve gradyanların bozulmaması
  * checkpoint güvenliği (SHA sabit, üzerine yazma reddi, snapshot yok)

Hiçbir eğitim başlatılmaz; checkpoint'e yazılmaz.
"""

import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(ROOT / "tests" / "generation")]

import config  # noqa: E402
import in_memory_benchmark as memory_benchmark  # noqa: E402
import train as train_module  # noqa: E402
from test_conversation_benchmark import TESTS  # noqa: E402

K3_BEST = ROOT / "training" / "checkpoints" / "equinoxai_k3_best.pt"

# Bu oturumda ölçülen ve eğitim boyunca değişmemesi gereken SHA-256 değerleri.
FROZEN_CHECKPOINTS = {
    "equinoxai_k1_best.pt": "899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941",
    "equinoxai_k2_best.pt": "7cf40a2ef50caf079ab346170670d322f7872dcf95ecda96db531f83253532b8",
    "equinoxai_k3.pt": "573ef713c23a85d782abb9ca83aeca042922935654488023ff838b5ee1c8ef22",
    "equinoxai_k3_best.pt": "659e4e6ecea82494ed6733358e2354630d37b0ae5c34ad4dbc2a342669f642e7",
}


class SchedulerTests(unittest.TestCase):
    def test_refinement_schedule_constants(self):
        self.assertEqual(config.WARMUP_STEPS, 100)
        self.assertEqual(config.SCHEDULER_TOTAL_STEPS, 1000)
        self.assertEqual(config.TRAIN_STEPS, 1000)
        self.assertEqual(config.FIRST_STAGE_STEPS, config.TRAIN_STEPS)

    def test_train_module_reads_same_values(self):
        self.assertEqual(train_module.WARMUP_STEPS, config.WARMUP_STEPS)
        self.assertEqual(train_module.SCHEDULER_TOTAL_STEPS,
                         config.SCHEDULER_TOTAL_STEPS)
        self.assertEqual(train_module.FIRST_STAGE_STEPS,
                         config.FIRST_STAGE_STEPS)

    def test_cosine_curve_peaks_at_warmup_and_reaches_zero(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
        scheduler = train_module.create_scheduler(
            optimizer, config.SCHEDULER_TOTAL_STEPS)

        lrs = []
        for _ in range(config.SCHEDULER_TOTAL_STEPS):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()

        # Warmup: 100. adımda tam learning rate'e çıkış, ilk adım 1/100.
        self.assertAlmostEqual(lrs[0], config.LEARNING_RATE / config.WARMUP_STEPS)
        self.assertAlmostEqual(lrs[config.WARMUP_STEPS - 1], config.LEARNING_RATE)
        self.assertEqual(max(lrs), config.LEARNING_RATE)
        # Warmup sonrası monoton azalan cosine.
        self.assertTrue(all(lrs[i] >= lrs[i + 1]
                            for i in range(config.WARMUP_STEPS - 1, len(lrs) - 1)))
        # Eğri horizon sonunda gerçekten sıfıra iner (horizon 2000 olsaydı
        # 1000. adımda ~3,4e-5'te kalırdı).
        self.assertLess(lrs[-1], 1e-8)
        self.assertGreater(lrs[250], config.LEARNING_RATE * 0.9)
        self.assertLess(lrs[650], config.LEARNING_RATE * 0.4)
        self.assertEqual(scheduler.last_epoch, config.SCHEDULER_TOTAL_STEPS)


class _StubModel(torch.nn.Module):
    """Benchmark'ı 96M parametreli model olmadan çalıştırmak için küçük model."""

    def __init__(self, vocab=64):
        super().__init__()
        self.vocab = vocab
        self.projection = torch.nn.Linear(8, vocab)
        self.generate_calls = 0

    def forward(self, token_ids):
        batch, length = token_ids.shape
        return self.projection(torch.ones(batch, length, 8,
                                          dtype=self.projection.weight.dtype))

    def generate(self, token_ids, **kwargs):
        self.generate_calls += 1
        extra = torch.tensor([[7, 8, 9]], dtype=torch.long,
                             device=token_ids.device)
        return torch.cat([token_ids, extra.expand(token_ids.size(0), -1)], dim=1)


class InMemoryBenchmarkTests(unittest.TestCase):
    def test_benchmark_settings_and_prompt_set(self):
        args = memory_benchmark.benchmark_args()
        self.assertEqual(args.tokens, 96)
        self.assertEqual(args.temperature, 0.7)
        self.assertEqual(args.top_k, 40)
        self.assertEqual(len(TESTS), 18)
        self.assertEqual(memory_benchmark.BENCHMARK_SEED, 1234)
        self.assertEqual(config.BENCHMARK_EVERY, 100)

    def test_schedule_hits_every_100_steps(self):
        steps = memory_benchmark.benchmark_steps(0, 1000, config.BENCHMARK_EVERY)
        self.assertEqual(steps, [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
        self.assertEqual(memory_benchmark.benchmark_steps(0, 1000, 0), [])
        # Son adım her zaman değerlendirilir.
        self.assertIn(1050, memory_benchmark.benchmark_steps(1000, 1050, 100))

    def test_runs_on_live_model_writes_json_and_restores_state(self):
        model = _StubModel()
        model.train()
        weights_before = {key: value.clone() for key, value in model.state_dict().items()}

        torch.manual_seed(7)
        random.seed(7)
        torch_state = torch.get_rng_state().clone()
        python_state = random.getstate()

        with tempfile.TemporaryDirectory() as tmp:
            report = memory_benchmark.run(model, torch.device("cpu"), step=200,
                                         macro_val_loss=4.75, output_dir=Path(tmp))
            path = Path(tmp) / "benchmark_step0200.json"
            self.assertTrue(path.is_file())
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("*.pt")), [])
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertTrue(model.training)
        # 2 kod çözme × 18 istem = 36 üretim.
        self.assertEqual(model.generate_calls, 36)
        self.assertEqual(sorted(payload["variants"]), ["raw", "sampling"])
        self.assertEqual(payload["benchmark"]["seed"], 1234)
        self.assertEqual(payload["benchmark"]["prompts"], 18)
        self.assertEqual(payload["benchmark"]["step"], 200)
        self.assertEqual(payload["benchmark"]["primary"], "sampling")
        self.assertEqual(payload["step"], 200)
        self.assertAlmostEqual(payload["macro_val_loss"], 4.75)

        sampling = payload["variants"]["sampling"]
        raw = payload["variants"]["raw"]
        self.assertEqual(sampling["total"], 18)
        self.assertEqual(raw["total"], 18)
        self.assertEqual(sampling["settings"]["tokens"], 96)
        self.assertEqual(sampling["settings"]["temperature"], 0.7)
        self.assertEqual(sampling["settings"]["top_k"], 40)
        self.assertEqual(raw["settings"]["top_k"], 1)
        for summary in (sampling, raw):
            self.assertIn("results", summary)
            self.assertIn("eos_hits", summary)
            self.assertIn("meaningful", summary)
            self.assertIn("avg_digits", summary)
            self.assertIn("avg_repeat", summary)
            for record in summary["results"]:
                for field in ("key", "prompt", "text", "tokens", "repeat", "digits",
                              "hit_eos", "passed"):
                    self.assertIn(field, record)
        self.assertEqual(report["variants"]["sampling"]["total"], 18)
        self.assertEqual(sorted(report["benchmark"]["seconds_per_variant"]),
                         ["raw", "sampling"])

        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        self.assertEqual(random.getstate(), python_state)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, weights_before[key]), key)
        for parameter in model.parameters():
            self.assertIsNone(parameter.grad)

    def test_restores_eval_mode_when_model_was_evaluating(self):
        model = _StubModel()
        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            memory_benchmark.run(model, torch.device("cpu"), step=100,
                                output_dir=Path(tmp))
            self.assertEqual(len(list(Path(tmp).glob("benchmark_step0100.json"))), 1)
        self.assertFalse(model.training)

    def test_optimizer_state_and_grads_are_untouched(self):
        model = _StubModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        logits = model.forward(torch.zeros(1, 4, dtype=torch.long))
        logits.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps_before = [state["step"] for state in optimizer.state.values()]
        exp_avg_before = [state["exp_avg"].clone() for state in optimizer.state.values()]

        memory_benchmark.run(model, torch.device("cpu"), step=100)

        self.assertEqual([state["step"] for state in optimizer.state.values()],
                         steps_before)
        for before, state in zip(exp_avg_before, optimizer.state.values()):
            self.assertTrue(torch.equal(before, state["exp_avg"]))
        for parameter in model.parameters():
            self.assertIsNone(parameter.grad)

    def test_benchmark_reports_time_and_memory(self):
        model = _StubModel()
        report = memory_benchmark.run(model, torch.device("cpu"), step=100,
                                     avg_step_seconds=2.0)
        info = report["benchmark"]
        self.assertGreaterEqual(info["seconds"], 0.0)
        self.assertEqual(info["avg_step_seconds"], 2.0)
        self.assertIsNotNone(info["step_time_ratio"])
        self.assertEqual(sorted(info["seconds_per_variant"]), ["raw", "sampling"])
        self.assertIn("variant_seconds", report["variants"]["raw"])
        self.assertEqual(info["cuda_peak_increase_gb"], 0.0)
        self.assertEqual(info["cuda_allocated_before_gb"], 0.0)


class TrainingBatchTests(unittest.TestCase):
    def test_loop_batch_applies_eos_boundary_and_weights(self):
        calls = {}

        class Recorder:
            def sample_batch(self, split, batch_size, device, **kwargs):
                calls["split"] = split
                calls.update(kwargs)
                return (torch.zeros(1, 2, dtype=torch.long),
                        torch.zeros(1, 2, dtype=torch.long))

        train_module.training_batch(Recorder(), 2, torch.device("cpu"))
        self.assertEqual(calls["split"], "train")
        self.assertEqual(calls["eos_boundary_fraction"], config.EOS_BOUNDARY_FRACTION)
        self.assertEqual(calls["eos_boundary_fraction"], 0.75)
        self.assertEqual(calls["category_weights"], config.TRAIN_CATEGORY_WEIGHTS)

    def test_loop_uses_the_helper(self):
        import inspect
        source = inspect.getsource(train_module.main)
        self.assertIn("training_batch(dataset, args.batch_size, device)", source)
        self.assertNotIn('dataset.sample_batch(\n                "train"', source)


class CheckpointSafetyTests(unittest.TestCase):
    def test_frozen_checkpoints_unchanged(self):
        for name, digest in FROZEN_CHECKPOINTS.items():
            path = ROOT / "training" / "checkpoints" / name
            self.assertTrue(path.is_file(), name)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest, name)

    def test_refinement_outputs_are_separate_files(self):
        checkpoint = train_module.ROOT / "training" / "checkpoints" / "equinoxai_k3_refined.pt"
        best = checkpoint.with_name(checkpoint.stem + "_best" + checkpoint.suffix)
        self.assertEqual(checkpoint.name, "equinoxai_k3_refined.pt")
        self.assertEqual(best.name, "equinoxai_k3_refined_best.pt")
        self.assertNotEqual(checkpoint, K3_BEST)
        self.assertNotEqual(best, K3_BEST)

    def test_train_refuses_to_overwrite_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "equinoxai_k3_refined.pt"
            existing.write_bytes(b"existing")
            result = subprocess.run(
                [sys.executable, str(ROOT / "training" / "train.py"),
                 "--init-from", str(K3_BEST),
                 "--checkpoint", str(existing),
                 "--steps", "1"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("refusing to overwrite", result.stderr)
            self.assertEqual(existing.read_bytes(), b"existing")

    def test_benchmark_output_dir_is_not_checkpoint_dir(self):
        self.assertNotEqual(Path(train_module.BENCHMARK_DIR).resolve(),
                            (ROOT / "training" / "checkpoints").resolve())

    def test_total_steps_defined_before_benchmark_schedule(self):
        """Başlatma çökmesi regresyonu: total_steps kullanılmadan önce atanmalı."""
        source = (ROOT / "training" / "train.py").read_text(encoding="utf-8")
        self.assertLess(source.index("total_steps = start_step + run_steps"),
                        source.index("benchmark_steps(start_step, total_steps"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
