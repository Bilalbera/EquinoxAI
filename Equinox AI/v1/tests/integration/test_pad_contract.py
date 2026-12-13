"""PAD / BOS / EOS sözleşmesi testleri.

Amaç: V5'te PAD=248044, BOS=248045, EOS=248046 olduğunu; 0 kimliğinin PAD
olmadığını; eğitim verisinde PAD/BOS bulunmadığını; padding'in loss'a
girmediğini; değişken uzunluklu belgelerin padding ile değil birleştirme ile
işlendiğini ve eğitim ile inference'ın aynı EOS kimliğini kullandığını
gerçek assertion'larla doğrulamak.

Eğitim başlatmaz, checkpoint yazmaz. Veri seti yalnızca okunur.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import chat_format  # noqa: E402
import evaluate  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from tokenizer.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN  # noqa: E402

PAD_ID = 248044
BOS_ID = 248045
EOS_ID = 248046
VOCAB = 248077
EXPANDED = ROOT / "training" / "data_v5_balanced_expanded"


class TokenizerIds(unittest.TestCase):
    def setUp(self):
        self.tokenizer = EquinoxaiTokenizer()
        self.inner = self.tokenizer.tokenizer

    def test_special_token_ids(self):
        self.assertEqual(self.inner.get_vocab_size(), VOCAB)
        self.assertEqual(self.inner.token_to_id(PAD_TOKEN), PAD_ID)
        self.assertEqual(self.inner.token_to_id(BOS_TOKEN), BOS_ID)
        self.assertEqual(self.inner.token_to_id(EOS_TOKEN), EOS_ID)
        self.assertEqual(chat_format.eos_token_id(self.tokenizer), EOS_ID)

    def test_encode_special_text_gives_special_id(self):
        self.assertEqual(self.tokenizer.encode(PAD_TOKEN), [PAD_ID])
        self.assertEqual(self.tokenizer.encode(BOS_TOKEN), [BOS_ID])
        self.assertEqual(self.tokenizer.encode(EOS_TOKEN), [EOS_ID])

    def test_zero_is_a_real_token_not_pad(self):
        token = self.inner.id_to_token(0)
        self.assertIsNotNone(token)
        self.assertNotEqual(token, PAD_TOKEN)
        self.assertNotEqual(0, PAD_ID)
        self.assertEqual(self.inner.decode([0]), "!")

    def test_pad_is_never_used_as_eos(self):
        class OnlyPad:
            """EOS tokenı olmayan sahte tokenizer: yalnızca PAD tanımlı."""

            def __init__(self):
                self.tokenizer = self

            def token_to_id(self, content):
                return PAD_ID if content == PAD_TOKEN else None

        with self.assertRaises(ValueError):
            chat_format.eos_token_id(OnlyPad())


class DataHasNoPadding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()

    def test_shipped_datasets_contain_no_pad_or_bos(self):
        """Genişletilmiş ve temel sette PAD/BOS tokenı geçmez."""
        paths = []
        for name in ("data_v5_balanced_expanded", "data_v5_balanced"):
            root = ROOT / "training" / name
            if not root.is_dir():
                continue
            paths.extend(sorted(root.glob("*/*.jsonl")))
        self.assertTrue(paths, "Veri seti bulunamadı")

        pad_hits = bos_hits = eos_hits = documents = 0
        for path in paths:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    documents += 1
                    if documents % 97:          # hızlı örnekleme
                        continue
                    ids = self.tokenizer.encode(row["text"])
                    pad_hits += ids.count(PAD_ID)
                    bos_hits += ids.count(BOS_ID)
                    eos_hits += ids.count(EOS_ID)
        self.assertGreaterEqual(documents, 9_000)
        self.assertEqual(pad_hits, 0)
        self.assertEqual(bos_hits, 0)


class PaddingAndMasking(unittest.TestCase):
    def setUp(self):
        self.tokenizer = EquinoxaiTokenizer()

    def make_dataset(self, tmp, texts):
        categories = {"qa_chat": {"documents": [
            {"text": text, "url": f"https://synthetic.local/{index}"}
            for index, text in enumerate(texts)]}}
        return CategoryDataset(categories, self.tokenizer, 32, seed=42,
                               validation_fraction=0.5, cache_dir=tmp,
                               eos_token_id=EOS_ID)

    def test_variable_length_documents_are_concatenated_not_padded(self):
        """Kısa ve uzun belgeler karışınca pencere dolmaz, PAD eklenmez."""
        tmp = Path(tempfile.mkdtemp(prefix="pad_contract_"))
        texts = ["Kullanıcı: Kısa?\nEquinoxAI: Evet." for _ in range(3)] + [
            "Kullanıcı: Uzun soru metni.\nEquinoxAI: " + ("uzun cevap " * 40)
            for _ in range(3)]
        ds = self.make_dataset(tmp, texts)
        self.assertIn("qa_chat", ds.train)
        for split in ("train", "validation"):
            x, y, mask = ds.sample_batch_masked(split, 2, torch.device("cpu"))
            self.assertEqual(tuple(x.shape), (2, 32))
            self.assertEqual(tuple(mask.shape), (2, 32))
            self.assertFalse(bool((x == PAD_ID).any()))
            self.assertFalse(bool((y == PAD_ID).any()))
            self.assertTrue(bool(mask.any()))
            self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))

    def test_padding_targets_are_excluded_from_loss(self):
        """PAD hedefi loss maskesine takılır; tamamen maskeli batch güvenlidir."""
        logits = torch.zeros(1, 3, VOCAB)
        targets = torch.tensor([[PAD_ID, 5, 7]])
        mask = targets != PAD_ID
        loss_sum, correct, count = evaluate.batch_metrics(logits, targets,
                                                          valid_mask=mask)
        self.assertEqual(count, 2)
        self.assertTrue(loss_sum == loss_sum)  # NaN değil

        empty = torch.zeros(1, 3, dtype=torch.bool)
        self.assertEqual(evaluate.batch_metrics(logits, targets, valid_mask=empty),
                         (0.0, 0, 0))

    def test_add_document_metrics_ignores_pad(self):
        """add_document_metrics PAD kimliğini loss'a katmaz."""
        import torch.nn as nn
        import config

        class FlatModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(1, 1)

            def forward(self, x):
                return torch.zeros(x.shape[0], x.shape[1], config.VOCAB_SIZE)

        model = FlatModel()
        text = "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba!"
        loss, correct, count = evaluate.add_document_metrics(
            model, self.tokenizer, text, torch.device("cpu"),
            torch.float32, False, pad_token_id=PAD_ID)
        ids, keep = chat_format.chat_token_labels(
            text, self.tokenizer, chat_format.eos_token_id(self.tokenizer))
        # PAD yok; pad_token_id vermek gerçek hedefleri düşürmemeli.
        self.assertEqual(count, sum(keep[1:]))
        self.assertTrue(loss == loss)
        self.assertGreaterEqual(correct, 0)

    def test_fully_masked_batch_is_safe(self):
        """Tamamen maskeli hedefte loss NaN değil, sıfır sayılır."""
        logits = torch.zeros(1, 4, VOCAB)
        targets = torch.zeros(1, 4, dtype=torch.long)
        mask = torch.zeros(1, 4, dtype=torch.bool)
        self.assertEqual(evaluate.batch_metrics(logits, targets, valid_mask=mask),
                         (0.0, 0, 0))


class TrainInferenceConsistency(unittest.TestCase):
    def test_train_and_inference_use_the_same_eos(self):
        tokenizer = EquinoxaiTokenizer()
        eos = chat_format.eos_token_id(tokenizer)
        self.assertEqual(eos, EOS_ID)
        self.assertNotEqual(eos, PAD_ID)

        ids, keep = chat_format.chat_token_labels(
            "Kullanıcı: Merhaba.\nEquinoxAI: Selam!", tokenizer, eos)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertTrue(keep[-1])

        # inference/__init__.py aynı çözümleyiciyi kullanır.
        import inference
        source = (ROOT / "inference" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("chat_format.eos_token_id(tok)", source)
        self.assertEqual(inference.EOS_ID, eos)


if __name__ == "__main__":
    unittest.main(verbosity=2)
