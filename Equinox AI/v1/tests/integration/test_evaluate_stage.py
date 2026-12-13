"""Focused synthetic tests for the evaluate.py stage.

Fixture'lar bu dosyada, kendi geçici dizininde üretilir: sentetik checkpoint
rastgele başlatılmış bir ``EquinoxAI`` modelidir (gerçek checkpoint kullanılmaz,
hiçbir checkpoint dosyasına yazılmaz). Daha önce bu testler ``EQUINOXAI_SYNTH_*``
değişkenlerinin dışarıdan sağlandığını varsayıyordu; depoda böyle bir fixture
betiği olmadığı için testler ortamdan bağımsız çalışamıyordu.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import config
import evaluate
from model.model import EquinoxAI

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)
ENV_KEYS = ("EQUINOXAI_SYNTH_CHECKPOINT", "EQUINOXAI_BAD_CHECKPOINT",
            "EQUINOXAI_MISMATCH_CHECKPOINT", "EQUINOXAI_SYNTH_MANIFEST",
            "EQUINOXAI_EMPTY_MANIFEST")
_FIXTURE_DIR = None


def setUpModule():
    """Sentetik fixture'ları kendi kontrollü geçici ortamında üret."""
    global _FIXTURE_DIR
    _FIXTURE_DIR = Path(tempfile.mkdtemp(prefix="eval_stage_", dir=TEST_HOME))
    model = EquinoxAI(gradient_checkpointing=False).eval()
    model_config = {"vocab_size": config.VOCAB_SIZE, "d_model": config.D_MODEL,
                    "n_layers": config.N_LAYERS, "n_heads": config.N_HEADS,
                    "ffn_dim": config.FFN_DIM, "max_seq_len": config.MAX_SEQ_LEN}
    good = _FIXTURE_DIR / "synth_checkpoint.pt"
    torch.save({"model": model.state_dict(), "config": model_config, "step": 0}, good)
    del model

    # Reddedilmesi gereken iki checkpoint: uyumsuz ağırlıklar ve config uyuşmazlığı.
    torch.save({"model": {"dummy.weight": torch.zeros(1)}}, _FIXTURE_DIR / "bad_checkpoint.pt")
    torch.save({"config": {**model_config, "vocab_size": config.VOCAB_SIZE * 2},
                "model": {"dummy.weight": torch.zeros(1)}},
               _FIXTURE_DIR / "mismatch_checkpoint.pt")

    manifest = _FIXTURE_DIR / "synth_manifest.json"
    manifest.write_text(json.dumps({"categories": {"qa_chat": {"documents": [
        {"text": "Merhaba dünya, bu sentetik bir değerlendirme belgesidir."},
        {"text": "İkinci belge: birkaç sözcük ve sayı 12 34."},
    ]}}}, ensure_ascii=False), encoding="utf-8")
    empty = _FIXTURE_DIR / "empty_manifest.json"
    empty.write_text(json.dumps({"categories": {"qa_chat": {"documents": []}}}),
                     encoding="utf-8")

    os.environ.update({
        "EQUINOXAI_SYNTH_CHECKPOINT": str(good),
        "EQUINOXAI_BAD_CHECKPOINT": str(_FIXTURE_DIR / "bad_checkpoint.pt"),
        "EQUINOXAI_MISMATCH_CHECKPOINT": str(_FIXTURE_DIR / "mismatch_checkpoint.pt"),
        "EQUINOXAI_SYNTH_MANIFEST": str(manifest),
        "EQUINOXAI_EMPTY_MANIFEST": str(empty),
    })


def tearDownModule():
    for key in ENV_KEYS:
        os.environ.pop(key, None)
    if _FIXTURE_DIR is not None:
        shutil.rmtree(_FIXTURE_DIR, ignore_errors=True)


class IntegerModel(torch.nn.Module):
    def __init__(self, vocab=4):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, 3)
        self.projection = torch.nn.Linear(3, vocab)

    def forward(self, token_ids):
        return self.projection(self.embedding(token_ids))


class TinyTokenizer:
    def encode(self, text):
        return [1, 2, 3, 2]


class EvaluationUnitTests(unittest.TestCase):
    def test_manual_loss_padding_and_ignore(self):
        logits = torch.tensor([[[2., 0., 0.], [0., 2., 0.], [100., 0., 0.]]])
        targets = torch.tensor([[0, 1, 0]])
        mask = torch.tensor([[True, True, False]])
        loss_sum, correct, count = evaluate.batch_metrics(logits, targets, mask)
        expected = (torch.nn.functional.cross_entropy(logits[:, :2].reshape(-1, 3), targets[:, :2].reshape(-1), reduction="sum")).item()
        print(f"manual loss expected={expected:.8f} actual={loss_sum:.8f}; count={count}")
        self.assertAlmostEqual(loss_sum, expected, places=6)
        self.assertEqual(count, 2)
        targets_ignore = torch.tensor([[0, evaluate.IGNORE_INDEX, 1]])
        _, _, count_ignore = evaluate.batch_metrics(logits, targets_ignore)
        self.assertEqual(count_ignore, 2)

    def test_invalid_batch_and_zero_valid_tokens(self):
        with self.assertRaises(ValueError):
            evaluate.batch_metrics(torch.zeros(1, 2, 3), torch.zeros(1, 3, dtype=torch.long))
        _, _, count = evaluate.batch_metrics(torch.zeros(1, 2, 3),
                                              torch.full((1, 2), evaluate.IGNORE_INDEX))
        self.assertEqual(count, 0)

    def test_model_mode_restoration(self):
        for initial_mode in (True, False):
            model = IntegerModel()
            model.train(initial_mode)
            evaluate.add_document_metrics(model, TinyTokenizer(), "synthetic", torch.device("cpu"), torch.float32, False)
            print(f"mode expected={initial_mode} actual={model.training}")
            self.assertEqual(model.training, initial_mode)

    def test_perplexity_and_overflow(self):
        self.assertAlmostEqual(evaluate.safe_perplexity(math.log(2)), 2.0)
        self.assertTrue(math.isinf(evaluate.safe_perplexity(1000.0)))
        with self.assertRaises(ValueError):
            evaluate.safe_perplexity(float("nan"))

    def test_checkpoint_load_and_rejections(self):
        good = Path(os.environ["EQUINOXAI_SYNTH_CHECKPOINT"])
        loaded = evaluate.load_model_checkpoint(good, torch.device("cpu"))
        self.assertIsInstance(loaded, evaluate.EquinoxAI)
        with self.assertRaises(ValueError):
            evaluate.load_model_checkpoint(Path(os.environ["EQUINOXAI_BAD_CHECKPOINT"]), torch.device("cpu"))
        with self.assertRaises(ValueError):
            evaluate.load_model_checkpoint(Path(os.environ["EQUINOXAI_MISMATCH_CHECKPOINT"]), torch.device("cpu"))

    def test_cli_metrics_empty_data_and_bad_args(self):
        manifest = Path(os.environ["EQUINOXAI_SYNTH_MANIFEST"])
        checkpoint = Path(os.environ["EQUINOXAI_SYNTH_CHECKPOINT"])
        env = os.environ.copy()
        cli = subprocess.run([sys.executable, str(ROOT / "training" / "evaluate.py"), "--data", str(manifest),
                              "--checkpoint", str(checkpoint)], cwd=ROOT, env=env, capture_output=True, text=True)
        print(f"CLI expected exit=0 actual={cli.returncode}")
        self.assertEqual(cli.returncode, 0, cli.stderr)
        for metric in ("loss", "perplexity", "next-token accuracy"):
            self.assertIn(metric, cli.stdout)
        bad = subprocess.run([sys.executable, str(ROOT / "training" / "evaluate.py"), "--bad"], cwd=ROOT,
                             env=env, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        empty = Path(os.environ["EQUINOXAI_EMPTY_MANIFEST"])
        cmd = subprocess.run([sys.executable, str(ROOT / "training" / "evaluate.py"), "--data", str(empty),
                              "--checkpoint", str(checkpoint)], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(cmd.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
