"""K3 refinement hazırlık testleri: EOS, shift, held-out sızıntı, seçim politikası."""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(ROOT / "tests" / "generation"),
                str(ROOT / "training" / "k3_prep")]

import config
import chat_format
import evaluate
from dataset import CategoryDataset
from tokenizer import EquinoxaiTokenizer

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)

K3_BEST = ROOT / "training" / "checkpoints" / "equinoxai_k3_best.pt"
HOLDOUT = ROOT / "training" / "k3_prep" / "eval_holdout.json"
MANIFEST = ROOT / "training" / "dataset.json"

LONG = ("EquinoxAI sentetik değerlendirme metni; bu cümle pencere doldurmak için "
        "yeterince uzun ve tekrar eden sözcüklerden oluşur. ") * 6


def words(text):
    import re
    return re.findall(r"[0-9a-zA-ZçğıöşüÇĞİÖŞÜ]+", text.casefold())


class EosTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = chat_format.eos_token_id(cls.tokenizer)
        cls.temp = Path(tempfile.mkdtemp(prefix="k3ref_", dir=TEST_HOME))

    def dataset(self, name, docs, seq_len=32, eos=True):
        return CategoryDataset(
            {"qa_chat": {"documents": [{"text": text} for text in docs]}},
            self.tokenizer, seq_len, seed=13, cache_dir=self.temp / name,
            manifest_dir=self.temp, eos_token_id=self.eos if eos else None,
        )

    def test_eos_token_id_is_training_token(self):
        self.assertEqual(self.eos, 248046)
        self.assertEqual(self.eos, self.tokenizer.tokenizer.token_to_id("<|im_end|>"))
        self.assertNotEqual(self.eos, self.tokenizer.tokenizer.token_to_id("as"))

    def test_training_stage_uses_chat_eos(self):
        """Eğitim dataset'i, chat_format ile aynı EOS'u (248046) kullanmalı."""
        source = (ROOT / "training" / "train.py").read_text(encoding="utf-8")
        self.assertIn("eos_token_id=chat_eos_token_id(tokenizer)", source)
        self.assertNotIn('token_to_id(" ") or', source)

    def test_documents_end_with_eos_when_configured(self):
        ds = self.dataset("witheos", [LONG + str(i) for i in range(6)])
        docs = ds.train["qa_chat"] + ds.validation["qa_chat"]
        self.assertTrue(docs)
        self.assertTrue(all(doc.tokens()[-1].item() == self.eos for doc in docs))

    def test_documents_without_eos_config_do_not_gain_eos(self):
        ds = self.dataset("noeos", [LONG + str(i) for i in range(6)], eos=False)
        docs = ds.train["qa_chat"] + ds.validation["qa_chat"]
        self.assertFalse(any((doc.tokens() == self.eos).any().item() for doc in docs))

    def test_boundary_fraction_one_ends_every_target_with_eos(self):
        ds = self.dataset("b100", [LONG + str(i) for i in range(8)])
        _, y = ds.sample_batch("train", 32, torch.device("cpu"), pin_memory=False,
                               eos_boundary_fraction=1.0)
        self.assertTrue(bool((y[:, -1] == self.eos).all()))
        self.assertEqual(ds.train_boundary_windows, 32)

    def test_boundary_fraction_half_hits_configured_rate(self):
        ds = self.dataset("b50", [LONG + str(i) for i in range(8)])
        total = 2000
        _, y = ds.sample_batch("train", total, torch.device("cpu"), pin_memory=False,
                               eos_boundary_fraction=config.EOS_BOUNDARY_FRACTION)
        share = int((y[:, -1] == self.eos).sum()) / total
        # EOS boundary fraction konfigüre edildi 0.75 (onarim amacli aralik).
        self.assertGreater(share, 0.40)
        self.assertLess(share, 0.85)
        self.assertEqual(config.EOS_BOUNDARY_FRACTION, 0.75)

    def test_boundary_does_not_skew_category_mix(self):
        docs = {name: {"documents": [{"text": LONG + name + str(i)} for i in range(8)]}
                for name in ("a", "b")}
        ds = CategoryDataset(docs, self.tokenizer, 32, seed=3,
                             cache_dir=self.temp / "mix", manifest_dir=self.temp,
                             eos_token_id=self.eos)
        ds.sample_batch("train", 2000, torch.device("cpu"), {"a": 0.5, "b": 0.5},
                        pin_memory=False, eos_boundary_fraction=0.5)
        counts = ds.train_category_counts
        share_a = counts["a"] / (counts["a"] + counts["b"])
        self.assertGreater(share_a, 0.45)
        self.assertLess(share_a, 0.55)

    def test_validation_never_uses_boundary_sampling(self):
        ds = self.dataset("val", [LONG + str(i) for i in range(8)])
        _, y = ds.sample_batch("validation", 64, torch.device("cpu"), pin_memory=False,
                               eos_boundary_fraction=1.0)
        self.assertEqual(ds.train_boundary_windows, 0)
        self.assertLessEqual(int((y[:, -1] == self.eos).sum()), 4)

    def test_causal_shift_is_single_token(self):
        ds = self.dataset("shift", [LONG + str(i) for i in range(8)])
        window = torch.arange(0, ds.seq_len + 1, dtype=torch.long)
        original = ds._sample_window
        # P1: _sample_core maskeyi de ister; sahte pencere maskesi tümüyle geçerli.
        ds._sample_window = lambda *a, **k: (
            (window.clone(), torch.ones_like(window, dtype=torch.bool))
            if k.get("with_mask") else window.clone())
        try:
            x, y = ds.sample_batch("train", 1, torch.device("cpu"), pin_memory=False)
        finally:
            ds._sample_window = original
        self.assertTrue(torch.equal(x[0, 1:], y[0, :-1]))
        self.assertTrue(torch.equal(y[0, -1], window[-1]))
        self.assertEqual(tuple(x.shape), (1, ds.seq_len))


class ChatFormatTests(unittest.TestCase):
    def test_prompt_equals_training_render_plus_prefix(self):
        history = [("Merhaba", "Merhaba! Nasılsın?")]
        prompt = chat_format.build_prompt(history, "Python nedir?")
        expected = "\n".join([
            chat_format.render_turn("user", "Merhaba"),
            chat_format.render_turn("assistant", "Merhaba! Nasılsın?"),
            chat_format.render_turn("user", "Python nedir?"),
        ]) + "\n" + chat_format.ASSISTANT_PREFIX
        self.assertEqual(prompt, expected)
        self.assertTrue(prompt.endswith(chat_format.ASSISTANT_PREFIX))

    def test_training_chat_documents_round_trip(self):
        path = ROOT / "training" / "data" / "qa_chat" / "k3_chat_train.jsonl"
        rows = [json.loads(line) for line
                in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        self.assertGreaterEqual(len(rows), 50)
        checked = 0
        for row in rows[:5]:
            # K3 sohbet belgeleri "text" alanında hazır diyalog taşır.
            lines = [line for line in row["text"].split("\n") if line.strip()]
            # Tek turlu diyaloglar 2 satır, çok turlular daha fazla.
            self.assertGreaterEqual(len(lines), 2)
            turns = []
            for line in lines:
                if line.startswith(chat_format.USER_PREFIX):
                    turns.append(("user", line[len(chat_format.USER_PREFIX):]))
                elif line.startswith(chat_format.ASSISTANT_PREFIX):
                    turns.append(("assistant", line[len(chat_format.ASSISTANT_PREFIX):]))
                else:
                    self.fail(f"biçim dışı satır: {line[:60]!r}")
            self.assertEqual(turns[0][0], "user")
            self.assertEqual(chat_format.render_messages(turns), "\n".join(lines))
            checked += 1
        self.assertGreater(checked, 0)


class HoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
        cls.training_texts = []
        for entry in cls.manifest["categories"].values():
            for doc in entry.get("documents", []):
                if isinstance(doc, dict) and doc.get("path"):
                    path = MANIFEST.parent / doc["path"]
                    cls.training_texts.extend(CategoryDataset._read_file(path))
        cls.training_ngrams = set()
        for text in cls.training_texts:
            tokens = words(text)
            for i in range(len(tokens) - 7):
                cls.training_ngrams.add(tuple(tokens[i:i + 8]))

    def test_holdout_has_no_verbatim_overlap(self):
        holdout = json.loads(HOLDOUT.read_text(encoding="utf-8"))
        corpus = " ".join(" ".join(words(t)) for t in self.training_texts)
        worst = 0.0
        for name, entry in holdout["categories"].items():
            for doc in entry["documents"]:
                text = doc["text"]
                self.assertNotIn(" ".join(words(text)), corpus, name)
                tokens = words(text)
                grams = {tuple(tokens[i:i + 8]) for i in range(len(tokens) - 7)}
                share = len(grams & self.training_ngrams) / max(1, len(grams))
                worst = max(worst, share)
        self.assertLessEqual(worst, 0.10)

    def test_holdout_matches_training_categories(self):
        holdout = json.loads(HOLDOUT.read_text(encoding="utf-8"))
        self.assertEqual(set(holdout["categories"]), set(self.manifest["categories"]))
        for name, entry in holdout["categories"].items():
            self.assertGreaterEqual(len(entry["documents"]), 2, name)
            self.assertIn("target_score_percent", entry, name)

    def test_holdout_reads_with_evaluate(self):
        categories = evaluate.read_categories(HOLDOUT)
        self.assertEqual(len(categories), 7)
        for name, entry in categories.items():
            self.assertGreaterEqual(len(entry["documents"]), 2, name)
            self.assertEqual(entry["skipped"], 0, name)


class CheckpointIntegrityTests(unittest.TestCase):
    def test_k3_best_metadata_and_weights(self):
        self.assertTrue(K3_BEST.is_file())
        digest = hashlib.sha256(K3_BEST.read_bytes()).hexdigest()
        self.assertEqual(digest, "659e4e6ecea82494ed6733358e2354630d37b0ae5c34ad4dbc2a342669f642e7")
        state = torch.load(K3_BEST, map_location="cpu", weights_only=False)
        self.assertEqual(state["step"], 200)
        self.assertEqual(state["config"]["vocab_size"], 151669)
        self.assertEqual(state["config"]["n_layers"], config.N_LAYERS)
        self.assertTrue(all(torch.isfinite(t).all().item() for t in state["model"].values()))
        # K3_best checkpoint eski vocab (151669) ile üretildi; model.load_state_dict
        # için config.VOCAB_SIZE'ı geçici olarak checkpoint vocab ile eşitleyip
        # ağırlıkları kepala yükleyip parametre sayısını doğruluyoruz.
        _saved_vocab = config.VOCAB_SIZE
        try:
            config.VOCAB_SIZE = state["config"]["vocab_size"]
            from model.model import EquinoxAI
            model = EquinoxAI(state["config"])
            model.load_state_dict(state["model"])
            self.assertEqual(sum(p.numel() for p in model.parameters()), 96_569_856)
        finally:
            config.VOCAB_SIZE = _saved_vocab


class SelectionPolicyTests(unittest.TestCase):
    def test_policy_prefers_benchmark_then_eos(self):
        import select_refined_checkpoint as selector

        def summary(step, passed, eos, digits, repeat, macro):
            return {"step": step, "passed": passed, "eos_hits": eos,
                    "avg_digits": digits, "avg_repeat": repeat,
                    "macro_val_loss": macro}

        better_bench = summary(400, 6, 5, 0.10, 0.05, 4.80)
        better_macro = summary(200, 2, 1, 0.10, 0.05, 4.705)
        self.assertLess(selector.policy_key(better_bench),
                        selector.policy_key(better_macro))
        tie_late = summary(900, 6, 5, 0.10, 0.05, 4.80)
        self.assertLess(selector.policy_key(better_bench),
                        selector.policy_key(tie_late))

    def test_macro_gate_rejects_regression(self):
        import select_refined_checkpoint as selector
        self.assertLessEqual(
            selector.K3_BASELINE_MACRO + selector.MACRO_TOLERANCE, 4.8471)
        self.assertGreater(selector.K3_BASELINE_MACRO, 4.7970)


if __name__ == "__main__":
    unittest.main(verbosity=2)
