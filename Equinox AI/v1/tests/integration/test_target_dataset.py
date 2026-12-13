"""build_target_dataset.py testleri (sentetik, eğitim başlatmaz).

Kapsam:
  * raporlama sırasında NameError oluşmaması
  * ana belgelerin doğru train/validation split'ine yazılması
  * validation belgelerinin train'e kopyalanmaması
  * aynı belgenin iki kez eklenmemesi
  * split ipucu çelişkisinin reddedilmesi
  * üretilen JSONL kaynaklarının geçerli olması
  * 740.000 supervised hedefinin değişmemesi
"""

import json
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training"),
                str(ROOT / "training" / "k3_prep" / "data_development")]

import build_target_dataset as builder  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TOKENIZER = EquinoxaiTokenizer()
EOS = TOKENIZER.tokenizer.token_to_id("<|im_end|>")

PLAIN = "Ankara Türkiye'nin başkentidir ve İç Anadolu Bölgesi'nde yer alır. " * 8
CHAT_TRAIN = "Kullanıcı: Merhaba, nasılsın?\nEquinoxAI: İyiyim, teşekkür ederim."
CHAT_VALIDATION = "Kullanıcı: Python nedir?\nEquinoxAI: Python genel amaçlı bir programlama dilidir."


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")


def read_tokens(path):
    values = array("i")
    with Path(path).open("rb") as handle:
        values.fromfile(handle, Path(path).stat().st_size // 4)
    return list(values)


def token_files(cache_dir):
    return sorted(Path(cache_dir).glob("*.i32"))


def split_files(cache_dir, split):
    return [path for path in token_files(cache_dir) if f"_{split}_" in path.name]


class TargetDatasetBuild(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="target_dataset_"))
        self.manifest = self.temp / "dataset.json"
        manifest = {"schema_version": 1, "categories": {
            "plain": {"documents": [{"path": "plain.jsonl", "title": "duz metin"}]},
        }}
        self.manifest.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        write_jsonl(self.temp / "plain.jsonl",
                    [{"title": f"d{i}", "text": PLAIN + f" {i}"} for i in range(12)])
        self.staging = self.temp / "staging"
        write_jsonl(self.staging / "train.jsonl", [
            {"category": "chat_single", "split": "train", "text": CHAT_TRAIN},
            {"category": "chat_single", "split": "train", "text": CHAT_TRAIN},  # yinelenen
        ])
        write_jsonl(self.staging / "validation.jsonl", [
            {"category": "chat_single", "split": "validation", "text": CHAT_VALIDATION},
        ])
        self.cache = self.temp / "cache"
        self.report = self.temp / "report.md"

    def build(self):
        return builder.build(self.manifest, self.staging, self.cache, self.report)

    def test_report_is_written_without_name_error(self):
        summary = self.build()
        self.assertTrue(self.report.is_file())
        content = self.report.read_text(encoding="utf-8")
        self.assertIn("validation", content)
        self.assertIn("Supervised token", content)
        self.assertEqual(summary["stats"]["documents"], summary["documents_written"])

    def test_main_documents_keep_their_split(self):
        summary = self.build()
        main = summary["main_stats"]
        self.assertGreater(main["per_split"]["train"]["documents"], 0)
        self.assertGreater(main["per_split"]["validation"]["documents"], 0)
        self.assertEqual(main["documents"], 12)
        self.assertTrue(split_files(self.cache, "train"))
        self.assertTrue(split_files(self.cache, "validation"))

    def test_validation_tokens_are_not_written_as_train(self):
        summary = self.build()
        expected = tuple(TOKENIZER.encode(CHAT_VALIDATION) + [EOS])
        validation_tokens = {tuple(read_tokens(path))
                            for path in split_files(self.cache, "validation")}
        train_tokens = {tuple(read_tokens(path)) for path in split_files(self.cache, "train")}
        self.assertIn(expected, validation_tokens)
        self.assertNotIn(expected, train_tokens)
        self.assertEqual(summary["split_conflicts"], [])

    def test_duplicate_document_is_written_once(self):
        summary = self.build()
        self.assertEqual(summary["duplicates_skipped"], 1)
        tokens = [tuple(read_tokens(path)) for path in token_files(self.cache)]
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertEqual(summary["staging_stats"]["documents"], 2)

    def test_conflicting_split_hint_is_rejected(self):
        write_jsonl(self.staging / "validation.jsonl", [
            {"category": "chat_single", "split": "train", "text": CHAT_VALIDATION},
        ])
        with self.assertRaises(ValueError):
            self.build()

    def test_staging_jsonl_sources_are_valid(self):
        for name in ("train.jsonl", "validation.jsonl"):
            path = self.staging / name
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
            self.assertTrue(rows)
            self.assertTrue(all(isinstance(row.get("text"), str) and row["text"].strip()
                                for row in rows))

    def test_target_is_unchanged(self):
        self.assertEqual(builder.TARGET_SUPERVISED_TOKENS, 740000)

    def test_written_masks_align_with_tokens(self):
        self.build()
        for path in token_files(self.cache):
            mask = path.with_suffix(".i8")
            self.assertTrue(mask.is_file())
            self.assertEqual(mask.stat().st_size, path.stat().st_size // 4)
            self.assertTrue(set(mask.read_bytes()) <= {0, 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
