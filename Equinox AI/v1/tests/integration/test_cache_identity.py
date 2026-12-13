"""Token cache kimliği ve metadata güvenliği testleri.

Kapsam:
  * aynı tokenizer + aynı ayarlar -> aynı cache ID
  * farklı tokenizer SHA-256 -> farklı cache ID
  * farklı EOS ID -> farklı cache ID
  * eski cache yeni tokenizer cache'i olarak kullanılmaz
  * metadata eksik/uyumsuzsa güvenli yeniden oluşturma
  * fingerprint alanları gerçek tokenizer dosyasıyla eşleşir

Hiçbir test eğitim başlatmaz, checkpoint okumaz/yazmaz.
"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import torch  # noqa: E402

from dataset import (  # noqa: E402
    CACHE_METADATA_FILENAME,
    MASKING_SCHEMA_VERSION,
    TOKEN_CACHE_VERSION,
    CategoryDataset,
    cache_identity,
    tokenizer_fingerprint,
)
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TEXT = "Ankara Türkiye'nin başkentidir ve İç Anadolu Bölgesi'nde yer alır. " * 6
CATEGORIES = {"c": {"documents": [{"text": TEXT + str(i), "title": f"belge{i}"}
                                  for i in range(8)]}}


class StubTokenizer:
    """Yalnızca kimlik testleri için: dosya hash'i ve özel token id'leri."""

    def __init__(self, sha256, eos=248046, pad=248044, bos=248045, vocab=248077):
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


class CacheIdentity(unittest.TestCase):
    def identity(self, tokenizer, eos=248046, seed=42):
        return cache_identity(CATEGORIES, 64, tokenizer, eos_token_id=eos,
                              seed=seed, validation_fraction=0.1)

    def test_same_tokenizer_same_cache_id(self):
        tokenizer = StubTokenizer("a" * 64)
        first = self.identity(tokenizer)[0]
        second = self.identity(tokenizer)[0]
        self.assertEqual(first, second)

    def test_different_tokenizer_hash_changes_cache_id(self):
        self.assertNotEqual(self.identity(StubTokenizer("a" * 64))[0],
                            self.identity(StubTokenizer("b" * 64))[0])

    def test_different_eos_changes_cache_id(self):
        tokenizer = StubTokenizer("a" * 64)
        self.assertNotEqual(self.identity(tokenizer, eos=248046)[0],
                            self.identity(tokenizer, eos=151645)[0])

    def test_identity_contains_all_fingerprint_fields(self):
        _, payload, fingerprint = self.identity(StubTokenizer("c" * 64))
        self.assertEqual(payload["cache_version"], TOKEN_CACHE_VERSION)
        self.assertEqual(payload["masking"], MASKING_SCHEMA_VERSION)
        self.assertEqual(payload["tokenizer"], fingerprint)
        for field in ("tokenizer_sha256", "vocab_size", "pad_id", "eos_id", "bos_id"):
            self.assertIn(field, fingerprint)
        self.assertEqual(fingerprint["pad_id"], 248044)
        self.assertEqual(fingerprint["eos_id"], 248046)
        self.assertEqual(fingerprint["bos_id"], 248045)

    def test_real_tokenizer_fingerprint_matches_file(self):
        tokenizer = EquinoxaiTokenizer()
        fingerprint = tokenizer_fingerprint(tokenizer, 248046)
        expected = hashlib.sha256(tokenizer.path.read_bytes()).hexdigest()
        self.assertEqual(fingerprint["tokenizer_sha256"], expected)
        self.assertEqual(fingerprint["sha256_source"], "file")
        self.assertEqual(fingerprint["vocab_size"], 248077)
        self.assertEqual(fingerprint["pad_id"], 248044)
        self.assertEqual(fingerprint["eos_id"], 248046)
        self.assertEqual(fingerprint["bos_id"], 248045)


class CacheSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = cls.tokenizer.tokenizer.token_to_id("<|im_end|>")

    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="cache_identity_"))

    def dataset(self, cache_dir):
        return CategoryDataset(CATEGORIES, self.tokenizer, 64, seed=42,
                               validation_fraction=0.1, cache_dir=cache_dir,
                               eos_token_id=self.eos)

    def cache_root_for(self, cache_dir):
        cache_id = cache_identity(CATEGORIES, 64, self.tokenizer,
                                  eos_token_id=self.eos, seed=42,
                                  validation_fraction=0.1)[0]
        return Path(cache_dir) / cache_id

    def test_old_style_cache_directory_is_not_reused(self):
        # Eski kimlik algoritması: tokenizer parmak izi yok.
        legacy_identity = json.dumps({"categories": CATEGORIES, "seq_len": 64,
                                      "eos": self.eos, "seed": 42,
                                      "validation_fraction": 0.1,
                                      "masking": MASKING_SCHEMA_VERSION},
                                     ensure_ascii=False, sort_keys=True,
                                     default=str).encode("utf-8")
        legacy_id = hashlib.sha256(legacy_identity).hexdigest()[:16]
        legacy_root = self.temp / "cache" / legacy_id
        legacy_root.mkdir(parents=True)
        legacy_file = legacy_root / "legacy_train_0000000.i32"
        legacy_file.write_bytes(b"\x01\x00\x00\x00")

        ds = self.dataset(self.temp / "cache")
        self.assertNotEqual(ds.cache_id, legacy_id)
        self.assertNotEqual(ds.cache_root, legacy_root)
        # Eski cache silinmez ve yeni cache olarak kullanılmaz.
        self.assertTrue(legacy_file.is_file())
        self.assertEqual(legacy_file.read_bytes(), b"\x01\x00\x00\x00")
        self.assertTrue(list(ds.cache_root.glob("*.i32")))

    def test_missing_metadata_rebuilds_safely(self):
        cache_dir = self.temp / "cache"
        root = self.cache_root_for(cache_dir)
        root.mkdir(parents=True)
        stale = root / "c_validation_0000000.i32"
        stale.write_bytes(b"\x01\x00\x00\x00")
        self.assertFalse((root / CACHE_METADATA_FILENAME).is_file())

        ds = self.dataset(cache_dir)
        self.assertEqual(ds.cache_root, root)
        self.assertEqual(ds.cache_metadata_status, "missing")
        self.assertEqual(ds.stale_cache_files_discarded, 1)
        self.assertFalse(stale.exists())
        metadata = json.loads((root / CACHE_METADATA_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(metadata["cache_id"], ds.cache_id)
        self.assertEqual(metadata["cache_version"], TOKEN_CACHE_VERSION)
        self.assertEqual(metadata["masking_schema_version"], MASKING_SCHEMA_VERSION)
        self.assertEqual(metadata["tokenizer_fingerprint"], ds.tokenizer_fingerprint)
        for path in root.glob("*.i32"):
            self.assertEqual(path.stat().st_size % 4, 0)

    def test_compatible_metadata_is_reused(self):
        cache_dir = self.temp / "cache"
        first = self.dataset(cache_dir)
        second = self.dataset(cache_dir)
        self.assertEqual(first.cache_id, second.cache_id)
        self.assertEqual(second.cache_metadata_status, "reused")
        self.assertEqual(second.stale_cache_files_discarded, 0)

    def test_mismatched_metadata_is_rebuilt(self):
        cache_dir = self.temp / "cache"
        ds = self.dataset(cache_dir)
        metadata_path = ds.cache_root / CACHE_METADATA_FILENAME
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["tokenizer_fingerprint"]["tokenizer_sha256"] = "0" * 64
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        rebuilt = self.dataset(cache_dir)
        self.assertEqual(rebuilt.cache_metadata_status, "mismatch")
        restored = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(restored["tokenizer_fingerprint"], rebuilt.tokenizer_fingerprint)

    def test_batches_still_use_new_cache(self):
        ds = self.dataset(self.temp / "cache")
        x, y = ds.sample_batch("train", 2, torch.device("cpu"))
        self.assertEqual(tuple(x.shape), (2, 64))
        self.assertEqual(tuple(y.shape), (2, 64))
        self.assertLess(int(x.max()), 248077)


if __name__ == "__main__":
    unittest.main(verbosity=2)
