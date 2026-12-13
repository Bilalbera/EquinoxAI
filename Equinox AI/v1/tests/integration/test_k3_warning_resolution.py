# -*- coding: utf-8 -*-
"""K3 entegrasyon uyarılarının giderildiğini doğrulayan testler.

Kapsam:
  * cache kimliği: kaynak içerik SHA-256'sı, dosya sırası bağımsızlığı,
    tokenizer değişimi, eski cache'lerin korunması
  * deterministik 144/16 split, kategori kotası, çok turlu belge bütünlüğü
  * tekrar sızıntısı (tam + yakın) ve belge tekilliği
  * kategori eşleme (8 staging kategorisi -> qa_chat) ve ağırlık hesaplama

Hiçbir test eğitim başlatmaz, checkpoint yazmaz, mevcut veriyi değiştirmez.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "training" / "k3_prep" / "data_development"
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "training")]

import torch  # noqa: E402

import config  # noqa: E402
from dataset import (  # noqa: E402
    CACHE_METADATA_FILENAME,
    CategoryDataset,
    cache_identity,
    source_files_fingerprint,
)
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from k3_split_manifest import (  # noqa: E402
    MANIFEST_PATH,
    STAGING,
    TRAIN_PATH,
    VALIDATION_PATH,
    compute_split,
    duplicate_groups,
    load_rows,
    normalize_weights,
    sha256_file,
    source_paths,
    sqrt_token_weights,
)

PROPOSAL_PATH = HERE / "_k3_weight_proposal.json"


class StubTokenizer:
    def __init__(self, sha256="a" * 64, eos=248046, pad=248044, bos=248045, vocab=248077):
        self._sha = sha256
        self._ids = {"<|endoftext|>": pad, "<|im_start|>": bos, "<|im_end|>": eos}
        self._vocab = vocab
        self.tokenizer = self

    def file_sha256(self):
        return self._sha

    def get_vocab_size(self):
        return self._vocab

    def token_to_id(self, content):
        return self._ids.get(content)


class SourceFileCacheIdentity(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="k3_cache_source_"))
        self.a = self.temp / "a.jsonl"
        self.b = self.temp / "b.jsonl"
        self.write_rows(self.a, ["Ankara başkenttir. " * 4, "İzmir Ege'dedir. " * 4])
        self.write_rows(self.b, ["Python bir dildir. " * 4])
        self.tokenizer = StubTokenizer()

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    @staticmethod
    def write_rows(path, texts):
        path.write_text("".join(json.dumps({"text": text}, ensure_ascii=False) + "\n"
                                for text in texts), encoding="utf-8")

    def categories(self, order=("a.jsonl", "b.jsonl")):
        return {"c": {"files": list(order)}}

    def identity(self, categories=None, tokenizer=None):
        return cache_identity(categories or self.categories(), 64,
                              tokenizer or self.tokenizer, eos_token_id=248046,
                              seed=42, validation_fraction=0.1,
                              source_root=self.temp)

    def test_same_content_same_id_twice(self):
        self.assertEqual(self.identity()[0], self.identity()[0])

    def test_file_order_change_keeps_id(self):
        self.assertEqual(self.identity(self.categories(("a.jsonl", "b.jsonl")))[0],
                         self.identity(self.categories(("b.jsonl", "a.jsonl")))[0])

    def test_one_character_change_changes_id(self):
        before = self.identity()[0]
        self.write_rows(self.a, ["Ankara başkenttir. " * 4, "İzmir Ege'dedir! " * 4])
        self.assertNotEqual(before, self.identity()[0])

    def test_size_and_sha256_are_in_fingerprint(self):
        fingerprint = source_files_fingerprint(self.categories(), self.temp)
        self.assertEqual(fingerprint["count"], 2)
        self.assertEqual(fingerprint["version"], "source-files-v1")
        paths = [entry["path"] for entry in fingerprint["files"]]
        self.assertEqual(paths, ["a.jsonl", "b.jsonl"])
        for entry in fingerprint["files"]:
            source = self.temp / entry["path"]
            self.assertEqual(entry["size"], source.stat().st_size)
            self.assertEqual(entry["sha256"], sha256_file(source))
        self.assertEqual(fingerprint["combined_sha256"],
                         source_files_fingerprint(
                             self.categories(("b.jsonl", "a.jsonl")), self.temp
                         )["combined_sha256"])

    def test_tokenizer_change_changes_id(self):
        self.assertNotEqual(self.identity()[0],
                            self.identity(tokenizer=StubTokenizer("b" * 64))[0])

    def test_payload_has_existing_fields_and_source_files(self):
        _, payload, fingerprint = self.identity()
        for field in ("categories", "seq_len", "eos", "seed", "validation_fraction",
                      "masking", "cache_version", "tokenizer", "source_files"):
            self.assertIn(field, payload)
        self.assertEqual(payload["tokenizer"], fingerprint)
        self.assertEqual(payload["source_files"]["count"], 2)


class CacheDirectorySafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = cls.tokenizer.special_token_id("<|im_end|>")

    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="k3_cache_dir_"))
        self.source = self.temp / "docs.jsonl"
        texts = [f"Belge {index}: " + ("içerik " * 30) for index in range(8)]
        self.write_rows(texts)

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def write_rows(self, texts):
        self.source.write_text("".join(
            json.dumps({"text": text, "title": f"b{index}"}, ensure_ascii=False) + "\n"
            for index, text in enumerate(texts)), encoding="utf-8")

    def dataset(self):
        return CategoryDataset(
            {"c": {"documents": [{"path": str(self.source)}]}}, self.tokenizer, 32,
            seed=42, validation_fraction=0.1, cache_dir=self.temp / "cache",
            eos_token_id=self.eos, manifest_dir=self.temp)

    def test_content_change_uses_new_cache_and_keeps_old(self):
        first = self.dataset()
        self.assertEqual(first.cache_metadata_status, "missing")
        old_root = first.cache_root
        old_snapshot = {path.name: path.read_bytes()
                        for path in sorted(old_root.iterdir()) if path.is_file()}
        self.assertTrue(old_snapshot)

        # Aynı yol, tek karakter değişikliği.
        self.write_rows([f"Belge {index}: " + ("içerik " * 30) + ("X" if index == 0 else "")
                         for index in range(8)])
        second = self.dataset()
        self.assertNotEqual(first.cache_id, second.cache_id)
        self.assertNotEqual(first.cache_root, second.cache_root)
        self.assertTrue(old_root.is_dir())
        self.assertEqual(old_snapshot, {path.name: path.read_bytes()
                                        for path in sorted(old_root.iterdir())
                                        if path.is_file()})
        self.assertTrue((second.cache_root / CACHE_METADATA_FILENAME).is_file())

    def test_legacy_directory_is_not_reused_or_modified(self):
        legacy_root = self.temp / "cache" / "0123456789abcdef"
        legacy_root.mkdir(parents=True)
        legacy_file = legacy_root / "old_train_0000000.i32"
        legacy_file.write_bytes(b"\x07\x00\x00\x00")
        dataset = self.dataset()
        self.assertNotEqual(dataset.cache_root, legacy_root)
        self.assertEqual(legacy_file.read_bytes(), b"\x07\x00\x00\x00")
        self.assertTrue(list(dataset.cache_root.glob("*.i32")))


class DeterministicSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows()
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.split = compute_split(cls.rows)
        cls.by_id = {row["id"]: row for row in cls.rows}

    def test_totals_and_categories(self):
        assignments = self.split["assignments"]
        self.assertEqual(sum(1 for value in assignments.values() if value == "train"), 144)
        self.assertEqual(sum(1 for value in assignments.values()
                             if value == "validation"), 16)
        self.assertEqual(self.split["train_total"], 144)
        self.assertEqual(self.split["validation_total"], 16)
        for category, stats in self.split["per_category"].items():
            self.assertGreater(stats["train"], 0, category)
            self.assertGreater(stats["validation"], 0, category)
            self.assertEqual(stats["train"] + stats["validation"], stats["documents"])

    def test_same_seed_same_result_and_order_independent(self):
        self.assertEqual(self.split["assignments"],
                         compute_split(self.rows)["assignments"])
        self.assertEqual(self.split["assignments"],
                         compute_split(list(reversed(self.rows)))["assignments"])
        self.assertEqual(self.split["per_category"],
                         compute_split(list(reversed(self.rows)))["per_category"])

    def test_no_document_in_both_splits(self):
        train = {row["id"] for row in self.rows
                 if self.split["assignments"][row["id"]] == "train"}
        validation = {row["id"] for row in self.rows
                      if self.split["assignments"][row["id"]] == "validation"}
        self.assertEqual(train | validation, set(self.by_id))
        self.assertFalse(train & validation)
        self.assertEqual(len(train), 144)
        self.assertEqual(len(validation), 16)

    def test_multiturn_documents_are_atomic(self):
        multi = [row for row in self.rows if row["category"] == "cok_turlu_konusma"]
        self.assertEqual(len(multi), 20)
        split_rows = {}
        for path in (TRAIN_PATH, VALIDATION_PATH):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    split_rows[row["id"]] = row
        self.assertEqual(set(split_rows), set(self.by_id))
        manifest_by_id = {entry["id"]: entry for entry in self.manifest["documents"]}
        for row in multi:
            copy = split_rows[row["id"]]
            self.assertEqual(copy["text"], row["text"])
            self.assertEqual(copy["split"], self.split["assignments"][row["id"]])
            self.assertGreater(manifest_by_id[row["id"]]["assistant_turns"], 1)
        # Her çok turlu belge tam olarak bir split'te.
        for row in multi:
            self.assertIn(self.split["assignments"][row["id"]], {"train", "validation"})

    def test_split_files_load_as_144_16_with_complete_documents(self):
        tokenizer = EquinoxaiTokenizer()
        eos = tokenizer.special_token_id("<|im_end|>")
        temp = Path(tempfile.mkdtemp(prefix="k3_split_dataset_"))
        try:
            dataset = CategoryDataset(
                {"qa_chat": {"documents": [
                    {"path": str(TRAIN_PATH)}, {"path": str(VALIDATION_PATH)}]}},
                tokenizer, 1000, seed=42, validation_fraction=0.1,
                cache_dir=temp, eos_token_id=eos, manifest_dir=ROOT)
            summary = dataset.summary()
            self.assertEqual(summary["train_documents"]["qa_chat"], 144)
            self.assertEqual(summary["validation_documents"]["qa_chat"], 16)
            manifest_by_id = {entry["id"]: entry for entry in self.manifest["documents"]}
            seen = set()
            for split_name, pools in (("train", dataset.train),
                                      ("validation", dataset.validation)):
                for document in pools["qa_chat"]:
                    doc_id = document.group.rsplit(":", 1)[-1]
                    self.assertEqual(manifest_by_id[doc_id]["split"], split_name)
                    self.assertEqual(document.token_count,
                                     manifest_by_id[doc_id]["tokens"])
                    self.assertNotIn(doc_id, seen)
                    seen.add(doc_id)
            self.assertEqual(seen, set(manifest_by_id))
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_duplicate_leakage(self):
        self.assertEqual(self.split["duplicate_groups"], [])
        self.assertEqual(self.split["groups_spanning_categories"], [])
        # Aynı metnin bir karakter farklı hali aynı gruba düşer.
        rows = [{"id": "a1", "text": "Ankara Türkiye'nin başkentidir." * 3},
                {"id": "a2", "text": "Ankara Türkiye'nin başkentidir." * 3 + "!"}]
        self.assertEqual(duplicate_groups(rows), [["a1", "a2"]])

    def test_source_jsonl_unchanged(self):
        before = {path.name: sha256_file(path) for path in source_paths()}
        self.assertEqual(before, self.manifest["source_sha256"])
        self.assertTrue(self.manifest["source_integrity"]["unchanged"])


class CategoryMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.dataset = json.loads((ROOT / "training" / "dataset.json")
                                 .read_text(encoding="utf-8-sig"))

    def test_all_eight_categories_map_to_qa_chat(self):
        self.assertEqual(len(self.manifest["category_stats"]), 8)
        for category, stats in self.manifest["category_stats"].items():
            self.assertEqual(stats["documents"], self.manifest["per_category"][category]["documents"])
            self.assertNotIn(category, self.dataset["categories"])
            self.assertNotIn(category, config.TRAIN_CATEGORY_WEIGHTS)
        self.assertEqual({entry["dataset_category"] for entry in self.manifest["documents"]},
                         {"qa_chat"})
        self.assertIn("qa_chat", self.dataset["categories"])
        self.assertGreater(config.TRAIN_CATEGORY_WEIGHTS["qa_chat"], 0)

    def test_separate_top_level_categories_would_get_zero_weight(self):
        # dataset.py: verilmeyen kategori 0.0 ağırlık alır.
        for category in self.manifest["category_stats"]:
            self.assertEqual(config.TRAIN_CATEGORY_WEIGHTS.get(category, 0.0), 0.0)

    def test_config_weights_are_normalized(self):
        self.assertAlmostEqual(sum(config.TRAIN_CATEGORY_WEIGHTS.values()), 1.0, places=9)
        self.assertTrue(all(value > 0 for value in config.TRAIN_CATEGORY_WEIGHTS.values()))


class WeightCalculation(unittest.TestCase):
    def test_sqrt_formula(self):
        weights = sqrt_token_weights({"a": 100, "b": 400})
        self.assertAlmostEqual(weights["a"], 1 / 3)
        self.assertAlmostEqual(weights["b"], 2 / 3)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_more_tokens_more_weight(self):
        base = sqrt_token_weights({"a": 100, "b": 100})
        grown = sqrt_token_weights({"a": 400, "b": 100})
        self.assertGreater(grown["a"], base["a"])
        self.assertLess(grown["b"], base["b"])

    def test_normalize_rounds_to_exact_one(self):
        values = normalize_weights({"a": 0.3333333, "b": 0.3333333, "c": 0.3333334})
        self.assertEqual(round(sum(values.values()), 6), 1.0)
        self.assertTrue(all(isinstance(value, float) for value in values.values()))

    def test_proposal_is_consistent_and_normalized(self):
        proposal = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))
        weights = proposal["weights"]["proposed"]
        self.assertTrue(all(value > 0 for value in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        expected = sqrt_token_weights(proposal["combined"]["train_tokens"])
        for category, value in expected.items():
            self.assertAlmostEqual(weights[category], value, places=5)
        self.assertGreater(weights["qa_chat"], proposal["weights"]["old"]["qa_chat"])
        self.assertEqual(set(weights), set(config.TRAIN_CATEGORY_WEIGHTS))

    def test_split_and_proposal_totals_agree(self):
        proposal = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(proposal["split"]["train"], 144)
        self.assertEqual(proposal["split"]["validation"], 16)
        self.assertEqual(proposal["combined"]["qa_chat_train_documents"], 272)
        self.assertEqual(proposal["combined"]["qa_chat_validation_documents"], 27)


if __name__ == "__main__":
    unittest.main(verbosity=2)
