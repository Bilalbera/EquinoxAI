"""Persistent synthetic regression tests for EquinoxAI training utilities."""
import ast
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
sys.path[:0] = [str(ROOT), str(TRAINING)]
import config
from dataset import CategoryDataset
from tokenizer import EquinoxaiTokenizer
import train
from model.model import EquinoxAI

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)
TEXT = "Synthetic validation document for Turkish coding science math. " * 80


class DataChanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.temp = Path(tempfile.mkdtemp(prefix="dataset_", dir=TEST_HOME))
        cls.manifest = cls.temp / "manifest.json"

    def dataset(self, categories, name):
        return CategoryDataset(categories, self.tokenizer, 8, seed=7,
                               cache_dir=self.temp / name,
                               manifest_dir=self.temp,
                               eos_token_id=self.tokenizer.tokenizer.token_to_id("<|im_end|>"))

    def test_weight_boundaries(self):
        ds = self.dataset({k: {"documents": [{"text": TEXT + str(i)} for i in range(12)]}
                           for k in ("a", "b")}, "weights")
        for weights in ({"a": -1}, {"a": float("nan")}, {"a": float("inf")},
                        {"a": -float("inf")}, {"a": 0, "b": 0}, {"unknown": 1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                ds.sample_batch("train", 1, torch.device("cpu"), weights)
        # Explicit zero must exclude that category; omitted known category means zero.
        x, _ = ds.sample_batch("train", 16, torch.device("cpu"), {"a": 0, "b": 1})
        self.assertEqual(x.shape, (16, 8))

    def test_category_cache_names_do_not_collide(self):
        docs = [{"text": TEXT + str(i)} for i in range(10)]
        ds = self.dataset({"a-b": {"documents": docs}, "a_b": {"documents": docs}}, "collision")
        names = [d.path.name for group in ds.train.values() for d in group]
        self.assertEqual(len(names), len(set(names)))

    def test_source_count_vs_usable_document_count(self):
        ds = self.dataset({"c": {"documents": ["", "short", TEXT, TEXT + " valid"]}}, "usable_ratio")
        self.assertEqual(ds.invalid_documents, 1)
        self.assertEqual(ds.short_documents, 1)
        usable = sum(map(len, ds.train.values())) + sum(map(len, ds.validation.values()))
        # Short documents are kept and concatenated inside the same split.
        self.assertEqual(usable, 3)

    def test_source_integrity_and_usable_ratio(self):
        p = self.temp / "source.jsonl"
        p.write_text("\n".join(json.dumps({"text": TEXT + str(i)}) for i in range(12)), encoding="utf-8")
        ds = self.dataset({"c": {"files": ["source.jsonl", "missing.jsonl"],
                                  "documents": ["", "tiny"]}}, "source_integrity")
        # One source file remains wholly in one split; source groups must not leak.
        self.assertTrue(ds.train["c"] or ds.validation["c"])
        self.assertEqual(ds.invalid_documents, 2)
        train_groups = {doc.group for doc in ds.train["c"]}
        validation_groups = {doc.group for doc in ds.validation["c"]}
        self.assertEqual(train_groups & validation_groups, set())


class TrainState(unittest.TestCase):
    def test_validation_sampling_is_deterministic(self):
        import random

        class TinyModel(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(x.size(0), x.size(1), config.VOCAB_SIZE)

        class FakeDataset:
            seed = 42

            def __init__(self):
                self.validation_rng = random.Random(999)
                self.calls = []

            def sample_batch(self, split, batch_size, device, **kwargs):
                self.calls.append(self.validation_rng.random())
                return (torch.zeros(batch_size, 4, dtype=torch.long),
                        torch.zeros(batch_size, 4, dtype=torch.long))

        dataset = FakeDataset()
        model = TinyModel()
        model.train()
        train.evaluate(model, dataset, 1, torch.device("cpu"), False,
                       torch.float32, 3)
        first = list(dataset.calls)
        train.evaluate(model, dataset, 1, torch.device("cpu"), False,
                       torch.float32, 3)
        self.assertEqual(first, dataset.calls[3:])
        self.assertTrue(model.training)

    def test_evaluator_cli_checkpoint_and_bad_args(self):
        temp = Path(tempfile.mkdtemp(prefix="evaluator_", dir=TEST_HOME))
        checkpoint = temp / "synthetic.pt"
        torch.save({"model": EquinoxAI().state_dict()}, checkpoint)
        manifest = temp / "validation.json"
        manifest.write_text(json.dumps({"categories": {"synthetic": {
            "documents": [TEXT]}}}), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPYCACHEPREFIX"] = str(Path(tempfile.gettempdir()) / "EquinoxAI_PythonCache")
        cli = subprocess.run([sys.executable, str(TRAINING / "evaluate.py"), "--data", str(manifest),
                              "--checkpoint", str(checkpoint)], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=180)
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertIn("synthetic", cli.stdout)
        self.assertIn("perplexity", cli.stdout)
        self.assertIn("next-token accuracy", cli.stdout)
        self.assertNotIn("inf", cli.stdout.lower())
        bad_args = subprocess.run([sys.executable, str(TRAINING / "evaluate.py"), "--bad-flag"],
                                  cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(bad_args.returncode, 2)
        bad_ckpt = subprocess.run([sys.executable, str(TRAINING / "evaluate.py"), "--data", str(manifest),
                                   "--checkpoint", str(temp / "missing.pt")], cwd=ROOT, env=env,
                                  capture_output=True, text=True, timeout=30)
        self.assertNotEqual(bad_ckpt.returncode, 0)

    def test_resume_optimizer_scheduler_and_step(self):
        temp = Path(tempfile.mkdtemp(prefix="resume_", dir=TEST_HOME))
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = train.create_scheduler(optimizer, 6)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        for _ in range(2):
            optimizer.zero_grad(); model(torch.ones(2, 3)).square().mean().backward()
            optimizer.step(); scheduler.step()
        checkpoint = temp / "resume.pt"
        train.save_checkpoint(checkpoint, model, optimizer, scheduler, scaler, 2, .8, 0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        resumed = torch.nn.Linear(3, 2)
        opt2 = torch.optim.AdamW(resumed.parameters(), lr=.01)
        sch2 = train.create_scheduler(opt2, 6)
        resumed.load_state_dict(state["model"]); opt2.load_state_dict(state["optimizer"])
        sch2.load_state_dict(state["scheduler"])
        self.assertEqual(state["step"], 2); self.assertTrue(opt2.state)
        self.assertEqual(sch2.last_epoch, scheduler.last_epoch)
        opt2.zero_grad(); resumed(torch.ones(2, 3)).sum().backward(); opt2.step(); sch2.step()
        self.assertEqual(sch2.last_epoch, scheduler.last_epoch + 1)

    def test_early_stop_best_and_last(self):
        temp = Path(tempfile.mkdtemp(prefix="early_", dir=TEST_HOME))
        model = torch.nn.Linear(1, 1); opt = torch.optim.AdamW(model.parameters())
        scheduler = train.create_scheduler(opt, 5); scaler = torch.amp.GradScaler("cuda", enabled=False)
        best, bad, patience = float("inf"), 0, 2
        for step, loss in enumerate((1.0, .8, .9, 1.0), 1):
            if loss < best:
                best, bad = loss, 0
                train.save_checkpoint(temp / "best.pt", model, opt, scheduler, scaler, step, best, bad)
            else:
                bad += 1
            if bad >= patience:
                train.save_checkpoint(temp / "last.pt", model, opt, scheduler, scaler, step, best, bad)
                break
        b = torch.load(temp / "best.pt", weights_only=False)
        last = torch.load(temp / "last.pt", weights_only=False)
        self.assertEqual(b["step"], 2); self.assertEqual(last["step"], 4)
        self.assertEqual(last["bad_evals"], patience)


class ValidationCallSite(unittest.TestCase):
    """train.py içindeki gerçek ``category_macro_metrics`` çağrısının bağlanması.

    Eğitim döngüsü çalıştırılmaz: çağrı ifadesi kaynak dosyadan AST ile alınır,
    sahte bir fonksiyonla değerlendirilir ve toplanan argümanlar gerçek fonksiyon
    imzasına ``inspect.signature(...).bind(...)`` ile bağlanır. Model, dataset ve
    device yerine sentetik nesneler kullanılır; hiçbir ileri geçiş yapılmaz.
    """

    @staticmethod
    def _train_source_calls():
        source = (TRAINING / "train.py").read_text(encoding="utf-8")
        tree = ast.parse(source, filename="train.py")
        return [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "category_macro_metrics"
        ]

    def test_signature_parameter_order(self):
        signature = inspect.signature(train.category_macro_metrics)
        self.assertEqual(
            list(signature.parameters),
            ["model", "dataset", "device", "amp_enabled", "amp_dtype",
             "windows", "batch_size"],
        )

    def test_call_site_arguments_bind_without_type_error(self):
        calls = self._train_source_calls()
        self.assertEqual(len(calls), 1, "train.py içinde tam olarak bir çağrı bekleniyor")

        captured = {}

        def recorder(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return captured

        device = object()
        amp_dtype = object()
        namespace = {
            "category_macro_metrics": recorder,
            "model": object(),
            "dataset": object(),
            "device": device,
            "amp_enabled": True,
            "amp_dtype": amp_dtype,
            "args": types.SimpleNamespace(eval_batches=100, batch_size=2),
        }
        expression = ast.Expression(body=calls[0])
        ast.fix_missing_locations(expression)
        eval(compile(expression, "train.py", "eval"), namespace)

        positional, keyword = captured["args"], captured["kwargs"]
        self.assertEqual(len(positional), 2, "model ve dataset konumsal olmalı")
        self.assertEqual(set(keyword), {"device", "amp_enabled", "amp_dtype",
                                        "windows", "batch_size"})

        # Gerçek imzaya bağlama: eski konumsal çağrı burada TypeError verirdi.
        bound = inspect.signature(train.category_macro_metrics).bind(
            *positional, **keyword)
        self.assertIs(bound.arguments["device"], device)
        self.assertIs(bound.arguments["amp_enabled"], True)
        self.assertIs(bound.arguments["amp_dtype"], amp_dtype)
        self.assertEqual(bound.arguments["windows"], 100)
        self.assertEqual(bound.arguments["batch_size"], 2)

    def test_old_positional_form_raised_type_error(self):
        # Eski hatalı çağrı biçimi: batch_size ikinci konumda, windows ayrıca kwarg.
        with self.assertRaises(TypeError) as caught:
            inspect.signature(train.category_macro_metrics).bind(
                None, None, 2, None, False, None, windows=100)
        self.assertIn("windows", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
