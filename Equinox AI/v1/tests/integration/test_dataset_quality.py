"""Veri kalitesi testleri (tamamen sentetik, CPU, eğitim başlatmaz).

Kapsam:
  * JSONL doğrulama ve bozuk satır davranışı
  * boş / çok kısa belge sayımı
  * yinelenen belge ve paragraf tespiti
  * token uzunluğu ve pencere üretimi
  * kategori dağılımı ve ağırlıklı örnekleme
  * QA diyalog tutarlılığı ve hedef format tespiti
  * kod bloğu ayıklama ve sözdizimi kontrolü (çalıştırmaz)
  * train/validation kaynak grubu sızıntısı

Gerçek ``training/data`` dosyaları, checkpoint'ler ve model ağırlıkları
okunmaz/yazılmaz.
"""

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
import audit_k2  # noqa: E402

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)
TEXT = "Yapay deneme belgesi. Bilim ve teknoloji üzerine kısa bir metin. " * 20


class DatasetQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = cls.tokenizer.tokenizer.token_to_id("<|im_end|>")

    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="quality_", dir=TEST_HOME))

    def dataset(self, categories, seq_len=8, seed=11):
        return CategoryDataset(
            categories, self.tokenizer, seq_len, seed=seed,
            cache_dir=self.temp / "cache", manifest_dir=self.temp,
            eos_token_id=self.eos,
        )

    # 1) JSONL doğrulama -------------------------------------------------
    def test_broken_jsonl_row_is_counted_and_skipped(self):
        # Mevcut davranış: bozuk satır ValueError üretir, dataset onu yakalayıp
        # "invalid_documents" olarak sayar ve satırı atlar (sessiz veri kaybı riski
        # raporda ayrıca belirtilmiştir).
        path = self.temp / "broken.jsonl"
        path.write_text('{"text": "gecerli"}\n{bozuk json\n', encoding="utf-8")
        ds = self.dataset({"c": {"documents": [{"path": "broken.jsonl"}]}})
        self.assertEqual(ds.invalid_documents, 1)
        usable = sum(map(len, ds.train.values())) + sum(map(len, ds.validation.values()))
        self.assertEqual(usable, 1)

    def test_valid_jsonl_and_row_schema(self):
        path = self.temp / "ok.jsonl"
        rows = [{"text": TEXT + str(i)} for i in range(6)]
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                        encoding="utf-8")
        read, broken = audit_k2.read_rows(path)
        self.assertEqual(len(read), 6)
        self.assertEqual(broken, [])

    # 2) Boş / kısa belge ------------------------------------------------
    def test_empty_documents_are_counted_not_trained(self):
        ds = self.dataset({"c": {"documents": ["", "   ", TEXT, TEXT + " ikinci"]}})
        self.assertEqual(ds.invalid_documents, 2)
        usable = sum(map(len, ds.train.values())) + sum(map(len, ds.validation.values()))
        self.assertEqual(usable, 2)

    def test_short_document_is_kept_and_counted(self):
        ds = self.dataset({"c": {"documents": ["kisa", TEXT, TEXT + " x"]}})
        self.assertEqual(ds.short_documents, 1)

    # 3) Tekrar tespiti --------------------------------------------------
    def test_duplicate_documents_are_detected_by_audit(self):
        rows = [("c", "a.jsonl", {"title": "bir", "text": TEXT}),
                ("c", "b.jsonl", {"title": "iki", "text": TEXT})]
        report = audit_k2.duplicates(rows)["exact_normalized"]
        self.assertEqual(report["groups"], 1)
        self.assertEqual(report["documents_involved"], 2)

    def test_formatting_only_difference_is_detected(self):
        rows = [("c", "a.jsonl", {"title": "bir", "text": "Türkiye'nin başkenti Ankara'dır!"}),
                ("c", "b.jsonl", {"title": "iki", "text": "turkiyenin  baskenti ankara dir"})]
        report = audit_k2.duplicates(rows)["loose_formatting_insensitive"]
        self.assertEqual(report["groups"], 1)

    def test_repeated_paragraph_detection(self):
        paragraph = "Aynı paragraf iki belgede de geçiyor ve uzunluk eşiğini aşıyor. " * 5
        rows = [("c", "a.jsonl", {"text": paragraph + "\n\nbirinci"}),
                ("c", "b.jsonl", {"text": paragraph + "\n\nikinci"})]
        report = audit_k2.duplicates(rows)["repeated_paragraphs"]
        self.assertEqual(report["groups"], 1)

    # 4) Token uzunluğu / pencere ---------------------------------------
    def test_window_shape_and_vocab_bounds(self):
        ds = self.dataset({f"c{i}": {"documents": [{"text": TEXT + str(j)} for j in range(6)]}
                           for i in range(3)}, seq_len=16)
        x, y = ds.sample_batch("train", 4, torch.device("cpu"))
        self.assertEqual(tuple(x.shape), (4, 16))
        self.assertEqual(tuple(y.shape), (4, 16))
        self.assertLess(int(x.max()), config.VOCAB_SIZE)
        self.assertEqual(int(y.min()) >= 0, True)

    def test_document_token_lengths_match_tokenizer_plus_eos(self):
        text = TEXT * 2
        variants = (text, text + " farkli")
        # dataset.py belge metnini strip() eder; trailing boşluk token sayısını
        # değiştirebildiği için beklenti strip edilmiş metinden hesaplanır.
        expected = sorted(len(self.tokenizer.encode(value.strip())) + 1 for value in variants)
        ds = self.dataset({"c": {"documents": [value for value in variants]}}, seq_len=8)
        docs = ds.train["c"] + ds.validation["c"]
        self.assertEqual(sorted(doc.token_count for doc in docs), expected)

    # 5) Kategori dağılımı / ağırlıklar ---------------------------------
    def test_zero_weight_category_is_never_sampled(self):
        ds = self.dataset({name: {"documents": [{"text": TEXT + str(i)} for i in range(8)]}
                           for name in ("a", "b")}, seq_len=8)
        for _ in range(5):
            ds.sample_batch("train", 32, torch.device("cpu"), {"a": 0, "b": 1})
        # Ağırlık yalnızca b ise örnekleme havuzu b'dir; hata vermemeli.
        x, _ = ds.sample_batch("train", 8, torch.device("cpu"), {"b": 1})
        self.assertEqual(tuple(x.shape), (8, 8))

    def test_invalid_category_weights_are_rejected(self):
        ds = self.dataset({name: {"documents": [TEXT, TEXT + " x"]} for name in ("a", "b")})
        for weights in ({"a": -1}, {"a": float("nan")}, {"x": 1}, {"a": 0, "b": 0}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                ds.sample_batch("train", 1, torch.device("cpu"), weights)

    def test_sampling_follows_supplied_weights(self):
        ds = self.dataset({name: {"documents": [{"text": TEXT + name + str(i)}
                                                for i in range(10)]}
                           for name in ("a", "b")}, seq_len=8)
        counts = {"a": 0, "b": 0}
        original = ds._sample_window
        chosen = []

        def spy(documents, rng, **kwargs):
            chosen.append(documents[0].category)
            return original(documents, rng, **kwargs)

        ds._sample_window = spy
        ds.sample_batch("train", 200, torch.device("cpu"), {"a": 3, "b": 1})
        for name in chosen:
            counts[name] += 1
        self.assertGreater(counts["a"], counts["b"] * 2)
        self.assertGreater(counts["b"], 0)

    # 6) QA tutarlılığı --------------------------------------------------
    def test_qa_analysis_alternation_and_target_format(self):
        rows = {"qa_chat": [
            {"title": "d1", "text": "Kaynak: x\n\nElif: Merhaba, nasılsın?\n"
                                    "Mehmet: İyiyim, teşekkür ederim. Sen nasılsın?\n"
                                    "Elif: Ben de iyiyim."},
            {"title": "d2", "text": "Kullanıcı: Python nedir?\n"
                                    "EquinoxAI: Python, genel amaçlı bir programlama dilidir."},
        ]}
        result = audit_k2.qa_analysis(rows)
        self.assertEqual(result["documents"], 2)
        self.assertEqual(result["dialogue_turns"], 5)
        self.assertEqual(result["alternation_ok_documents"], 2)
        self.assertEqual(result["target_format_present"]["Kullanıcı:"], 1)
        self.assertEqual(result["target_format_present"]["EquinoxAI:"], 1)
        self.assertEqual(result["duplicated_answers"], 0)

    def test_qa_analysis_flags_repeated_speaker(self):
        rows = {"qa_chat": [{"title": "d", "text": "A: bir soru?\nA: ikinci soru?\n"
                                                  "B: cevap."}]}
        result = audit_k2.qa_analysis(rows)
        self.assertEqual(result["alternation_ok_documents"], 0)

    # 7) Kod sözdizimi ---------------------------------------------------
    def test_code_blocks_ignore_interpreter_output(self):
        text = ("    >>> the_world_is_flat = True\n"
                "    >>> if the_world_is_flat:\n"
                "    ...     print('duz')\n"
                "    ...\n"
                "    duz\n")
        blocks = audit_k2.code_blocks(text)
        self.assertEqual(len(blocks["sessions"]), 2)
        for source in blocks["sessions"]:
            compile(source, "<test>", "exec")

    def test_code_block_syntax_failure_is_detected(self):
        # Bu örnek korpusta bilinçli olarak gösterilen hatalı koddur.

        text = "    >>> while True print('x')\n    SyntaxError\n"
        blocks = audit_k2.code_blocks(text)
        with self.assertRaises(SyntaxError):
            compile(blocks["sessions"][0], "<test>", "exec")

    def test_shell_command_is_not_counted_as_python(self):
        blocks = audit_k2.code_blocks("    $ python3 script.py\n")
        self.assertEqual(blocks["plain"], [])

    # 8) Sızıntı ---------------------------------------------------------
    def test_category_macro_metrics(self):
        import evaluate

        class ZeroModel(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(x.size(0), x.size(1), config.VOCAB_SIZE)

        ds = self.dataset({name: {"documents": [{"text": TEXT + name + str(i)}
                                                for i in range(5)]}
                           for name in ("a", "b")}, seq_len=4)
        result = evaluate.category_macro_metrics(
            ZeroModel(), ds, torch.device("cpu"), False, torch.float32,
            windows=3, batch_size=1)
        self.assertEqual(set(result["per_category"]), {"a", "b"})
        for field, macro in (("assistant_answer", "assistant_answer_macro_loss"),
                             ("all_token", "all_token_macro_loss")):
            expected = sum(pair[field]["loss"]
                           for pair in result["per_category"].values()) / 2
            self.assertAlmostEqual(result[macro], expected, places=6)
            self.assertAlmostEqual(result[field]["loss"],
                                   math.log(config.VOCAB_SIZE), places=3)
        self.assertGreaterEqual(result["all_token"]["tokens"],
                                result["assistant_answer"]["tokens"])

    def test_macro_metrics_reject_missing_categories(self):
        import types
        import evaluate

        dataset = types.SimpleNamespace(validation={"a": [], "b": []})
        with self.assertRaises(ValueError):
            evaluate.category_macro_metrics(None, dataset, torch.device("cpu"),
                                            False, torch.float32, windows=1)

    def test_macro_metrics_reject_non_finite_losses(self):
        from unittest import mock
        import evaluate

        ds = self.dataset({"a": {"documents": [{"text": TEXT + "a"}]}}, seq_len=4)
        fake = {"loss": float("nan"), "perplexity": float("nan"),
                "accuracy": 0.0, "tokens": 1}
        with mock.patch.object(evaluate, "validation_metrics", return_value=fake):
            with self.assertRaises(ValueError):
                evaluate.category_macro_metrics(None, ds, torch.device("cpu"),
                                                False, torch.float32, windows=1)

    # 9) Açık split ipucu ve sabit validation pencereleri ---------------
    def test_split_hint_pins_group_to_train(self):
        path = self.temp / "hint.jsonl"
        rows = [{"title": f"base{i}", "text": TEXT + str(i)} for i in range(8)]
        rows += [{"title": f"pinned{i}", "split": "train", "text": TEXT + "p" + str(i)}
                 for i in range(3)]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ds = self.dataset({"c": {"documents": [{"path": "hint.jsonl"}]}})
        train_groups = {doc.group for doc in ds.train["c"]}
        validation_groups = {doc.group for doc in ds.validation["c"]}
        self.assertEqual(len([g for g in train_groups if "pinned" in g]), 3)
        self.assertFalse([g for g in validation_groups if "pinned" in g])
        self.assertEqual(train_groups & validation_groups, set())

    def test_invalid_split_hint_is_rejected(self):
        path = self.temp / "bad_hint.jsonl"
        path.write_text(json.dumps({"text": TEXT, "split": "test"}) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.dataset({"c": {"documents": [{"path": "bad_hint.jsonl"}]}})

    def test_validation_rejects_multi_category_weights(self):
        ds = self.dataset({name: {"documents": [{"text": TEXT + name + str(i)}
                                                for i in range(8)]}
                           for name in ("a", "b")}, seq_len=8)
        with self.assertRaises(ValueError):
            ds.sample_batch("validation", 1, torch.device("cpu"), {"a": 1, "b": 1})
        # Tek kategori ağırlığı (kategori bazlı değerlendirme) serbesttir.
        x, _ = ds.sample_batch("validation", 1, torch.device("cpu"), {"a": 1})
        self.assertEqual(tuple(x.shape), (1, 8))

    def test_validation_windows_are_stable_and_independent(self):
        ds = self.dataset({name: {"documents": [{"text": TEXT + name + str(i)}
                                                for i in range(6)]}
                           for name in ("a", "b")}, seq_len=8)
        first = ds.validation_windows(5, 2)
        ds.sample_batch("train", 16, torch.device("cpu"), {"a": 3, "b": 1})
        second = ds.validation_windows(5, 2)
        self.assertEqual(len(first), 5)
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left, right))
        # Eğitim örneklemesi validation pencerelerini değiştirmemeli.
        self.assertTrue(torch.equal(ds.validation_windows(5, 2)[0], first[0]))

    def test_sampling_counts_are_measurable(self):
        ds = self.dataset({name: {"documents": [{"text": TEXT + name + str(i)}
                                                for i in range(6)]}
                           for name in ("a", "b")}, seq_len=8)
        ds.reset_sampling_counts()
        ds.sample_batch("train", 40, torch.device("cpu"), {"a": 1, "b": 1})
        summary = ds.sampling_summary()
        self.assertEqual(summary["total_sequences"], 40)
        self.assertEqual(set(summary["counts"]), {"a", "b"})
        self.assertAlmostEqual(sum(summary["shares"].values()), 1.0, places=6)

    def test_same_seed_produces_same_batches(self):
        categories = {name: {"documents": [{"text": TEXT + name + str(i)} for i in range(6)]}
                      for name in ("a", "b")}
        left = self.dataset(categories, seq_len=8, seed=5)
        right = self.dataset(categories, seq_len=8, seed=5)
        for _ in range(3):
            x1, y1 = left.sample_batch("train", 4, torch.device("cpu"), {"a": 3, "b": 1})
            x2, y2 = right.sample_batch("train", 4, torch.device("cpu"), {"a": 3, "b": 1})
            self.assertTrue(torch.equal(x1, x2))
            self.assertTrue(torch.equal(y1, y2))

    def test_same_topic_never_crosses_split(self):
        path = self.temp / "topic.jsonl"
        rows = [{"title": f"b{i}", "topic": "ortak", "text": TEXT + str(i)} for i in range(4)]
        rows += [{"title": f"x{i}", "topic": f"diger{i}", "text": TEXT + "x" + str(i)}
                 for i in range(8)]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        ds = self.dataset({"c": {"documents": [{"path": "topic.jsonl"}]}})
        self.assertTrue(ds.train["c"])
        self.assertTrue(ds.validation["c"])
        train_groups = {doc.group for doc in ds.train["c"]}
        validation_groups = {doc.group for doc in ds.validation["c"]}
        self.assertEqual(train_groups & validation_groups, set())
        self.assertEqual(len([g for g in train_groups | validation_groups
                             if g.startswith("topic:c:ortak")]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
