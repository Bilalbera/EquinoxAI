"""Ayırt edici olmayan grup anahtarı (V5 ``title``) split regresyonu.

V5 JSONL satırlarının tamamı kategori düzeyi tek bir ``title`` taşır
(ör. "V5 qa_chat"). Grup anahtarı bu başlıktan üretildiğinde kategori tek
gruba düşüyor ve validation hiç belge almıyordu; eğitim 100. adımdaki
değerlendirmede "Categories without validation documents" ile duruyordu.

Bu testler tamamen sentetiktir: gerçek V5 dosyaları, checkpoint'ler ve model
ağırlıkları okunmaz/yazılmaz, eğitim başlatılmaz.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TEXT = "Yapay deneme belgesi. Bilim ve teknoloji uzerine kisa bir metin. " * 20


class DegenerateGroupSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = cls.tokenizer.tokenizer.token_to_id("<|im_end|>")

    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="split_degenerate_"))

    def build(self, rows, seq_len=8, title="V5 c"):
        path = self.temp / "rows.jsonl"
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                        encoding="utf-8")
        return CategoryDataset(
            {"c": {"documents": [{"path": "rows.jsonl", "title": title}]}},
            self.tokenizer, seq_len, seed=42,
            cache_dir=self.temp / "cache", manifest_dir=self.temp,
            eos_token_id=self.eos,
        )

    def test_shared_category_title_still_produces_validation(self):
        rows = [{"id": f"d{index}", "title": "V5 c", "text": TEXT + str(index)}
                for index in range(40)]
        dataset = self.build(rows)
        self.assertGreater(len(dataset.train["c"]), 0)
        self.assertGreater(len(dataset.validation["c"]), 0)
        train_files = {document.path.name for document in dataset.train["c"]}
        validation_files = {document.path.name for document in dataset.validation["c"]}
        self.assertFalse(train_files & validation_files)

    def test_split_is_deterministic_across_cache_rebuild(self):
        rows = [{"id": f"d{index}", "title": "V5 c", "text": TEXT + str(index)}
                for index in range(40)]
        first = self.build(rows)
        counts = (len(first.train["c"]), len(first.validation["c"]))
        second = self.build(rows)
        self.assertEqual((len(second.train["c"]), len(second.validation["c"])), counts)
        self.assertEqual(second.cache_metadata_status, "reused")
        self.assertEqual(second.cache_index_status, "loaded")

    def test_single_document_category_stays_in_train(self):
        dataset = self.build([{"text": TEXT}])
        self.assertEqual(len(dataset.train["c"]), 1)
        self.assertEqual(len(dataset.validation["c"]), 0)


if __name__ == "__main__":
    unittest.main()
