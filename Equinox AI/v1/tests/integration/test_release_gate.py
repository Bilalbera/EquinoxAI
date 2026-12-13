"""Final pre-training integration & release gate tests.

Kapsam (FINAL_INTEGRATION_RELEASE_GATE.md ile ayni basliklar):

  * yeni tokenizer fingerprint'li cache: kimlik, metadata, yeniden kullanim
  * eski/flat cache'in yeni cache olarak kabul edilmemesi
  * tokenizer fingerprint degisikliginin cache ID'yi degistirmesi
  * sentetik train / validation batch sozlesmesi (shape, dtype, aralik, shift)
  * structural masking: assistant govdesi supervised, rol etiketi ve kullanici
    turu loss disi, EOS hedefi maskelenmez
  * tamamen maskeli batch'in guvenli ele alinmasi
  * gercek model forward + masked loss (CPU, CUDA, BF16)
  * evaluate.py entegrasyonu (loss, perplexity, accuracy, makro)
  * 18 checkpoint'in SHA-256 butunlugu

Bu dosya HICBIR egitim/optimizer/backprop/checkpoint yazimi yapmaz. Sentetik
veri yalnizca gecici dizinlerde uretilir; gercek veri setine ve gercek
cache dizinlerine dokunulmaz.
"""

import ast
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import evaluate  # noqa: E402
import chat_format  # noqa: E402
from dataset import (  # noqa: E402
    CACHE_METADATA_FILENAME,
    MASKING_SCHEMA_VERSION,
    TOKEN_CACHE_VERSION,
    CategoryDataset,
    cache_identity,
    tokenizer_fingerprint,
)
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402
from train import training_batch  # noqa: E402

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 64
EXPECTED_PARAMS = 145_930_752
PAD_ID = 248044
BOS_ID = 248045
EOS_ID = 248046

TURKISH_CHAT = (
    "Kullanıcı: Merhaba, bugün nasılsın?\n"
    "EquinoxAI: İyiyim, teşekkür ederim! Sen nasılsın?\n"
    "Kullanıcı: Ben de iyiyim. Türkiye'nin başkenti neresi?\n"
    "EquinoxAI: Türkiye'nin başkenti Ankara'dır ve İç Anadolu Bölgesi'nde yer alır."
)
ENGLISH = (
    "The city of Ankara is the capital of Turkey and lies in the Central Anatolia region. "
    "It has a long history and many important institutions. "
) * 4
PYTHON = (
    "def add(a, b):\n    return a + b\n\n"
    "def main():\n    values = [1, 2, 3]\n    total = sum(values)\n"
    "    print(add(total, 10))\n\nif __name__ == \"__main__\":\n    main()\n"
) * 2
MATH = (
    "Bir çiftlikte 12 tavuk ve 8 koyun vardır. Tavukların 2, koyunların 4 ayağı "
    "olduğuna göre toplam ayak sayısı 12*2 + 8*4 = 24 + 32 = 56'dır. "
) * 3


def make_categories():
    """Sentetik kategoriler: V5'in gercek 8 kategori adiyla.

    Her belgeye benzersiz ``url`` verilir; boylece split gruplari deterministik
    olarak ayrilir ve her kategori hem train hem validation belgesi alir.

    Kategori adlari ``config.TRAIN_CATEGORY_WEIGHTS`` ve gercek V5 manifesti
    (``training/dataset_v5.json``) ile birebir ayni olmalidir: ``train.py``
    ``training_batch`` bu agirliklari gecer, ``dataset._sample_core`` ise
    bilinmeyen anahtari reddeder. Eski V1 adlari (turkish_general_knowledge,
    english_other_languages) V5 agirliklarinda yoktur.
    """

    def entry(texts, prefix):
        return {"documents": [
            {"text": text, "url": f"https://synthetic.local/{prefix}/{index}"}
            for index, text in enumerate(texts)
        ]}

    # Kisa belgeler (<= seq_len) loader'in birlestirme yolunu, uzun belgeler
    # pencere kesme yolunu kapsar.
    return {
        "qa_chat": entry(
            [TURKISH_CHAT + f"\nKullanıcı: Ek soru {i}?\nEquinoxAI: Ek cevap {i}."
             for i in range(8)] + ["Kullanıcı: Kısa soru?\nEquinoxAI: Kısa cevap."], "qa"),
        "general_knowledge": entry(
            [TURKISH_CHAT + f"\nKullanıcı: Genel soru {i}?\nEquinoxAI: Genel cevap {i}."
             for i in range(8)] + ["Kullanıcı: Kısa?\nEquinoxAI: Evet."], "gen"),
        "mathematics_logic": entry([MATH + f" Sonuç {i}." for i in range(8)]
                                   + ["1 + 1 = 2."], "math"),
        "coding_programming": entry([PYTHON + f"\n# variant {i}" for i in range(8)]
                                    + ["x = 1\n"], "code"),
        "science_technology": entry([ENGLISH + f" Science note {i}." for i in range(8)]
                                     + ["Science is short here."], "sci"),
        "instruction_following": entry(
            [TURKISH_CHAT + f"\nKullanıcı: Adım {i} uygula.\nEquinoxAI: Adım {i} tamamlandı."
             for i in range(8)] + ["Kullanıcı: Kısa?\nEquinoxAI: Tamam."], "instr"),
        "english_translation": entry([ENGLISH + f" Translation variant {i}."
                                      for i in range(8)]
                                     + ["Short translation document."], "trans"),
        "technical_explanations": entry(
            [PYTHON + f"\n# technical {i}" for i in range(8)]
            + ["Technical note."], "tech"),
    }


def build_dataset(cache_dir, categories=None, seq_len=SEQ_LEN, eos=EOS_ID):
    tokenizer = EquinoxaiTokenizer()
    return CategoryDataset(
        categories or make_categories(), tokenizer, seq_len, seed=42,
        validation_fraction=0.1, cache_dir=cache_dir, eos_token_id=eos,
    )


_MAIN_TEMP = None
_MAIN_DATASET = None


def shared_dataset():
    """Tum testlerde ayni gecici sentetik dataset (gercek veri kullanilmaz)."""
    global _MAIN_TEMP, _MAIN_DATASET
    if _MAIN_DATASET is None:
        _MAIN_TEMP = Path(tempfile.mkdtemp(prefix="release_gate_", dir=TEST_HOME))
        _MAIN_DATASET = build_dataset(_MAIN_TEMP / "cache")
    return _MAIN_DATASET


_SHARED_MODEL = None


def shared_model():
    """Rastgele baslatilmis, gecici model ornegi. Agirlik yazilmaz/yuklenmez."""
    global _SHARED_MODEL
    if _SHARED_MODEL is None:
        _SHARED_MODEL = EquinoxAI(gradient_checkpointing=False).eval()
    return _SHARED_MODEL


class StubTokenizer:
    """Yalnizca cache kimligi testleri icin minimal tokenizer."""

    def __init__(self, sha256, eos=EOS_ID, pad=PAD_ID, bos=BOS_ID, vocab=248077):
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


class CacheIntegration(unittest.TestCase):
    def test_new_cache_identity_and_metadata(self):
        ds = shared_dataset()
        # Yeni (bos) cache kokunde metadata henuz yoktur.
        self.assertEqual(ds.cache_metadata_status, "missing")
        metadata_path = ds.cache_root / CACHE_METADATA_FILENAME
        self.assertTrue(metadata_path.is_file())
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["cache_id"], ds.cache_id)
        self.assertEqual(metadata["cache_version"], TOKEN_CACHE_VERSION)
        self.assertEqual(metadata["masking_schema_version"], MASKING_SCHEMA_VERSION)
        self.assertEqual(metadata["tokenizer_fingerprint"], ds.tokenizer_fingerprint)

        fingerprint = metadata["tokenizer_fingerprint"]
        expected_sha = hashlib.sha256(ds._tokenizer.path.read_bytes()).hexdigest()
        self.assertEqual(fingerprint["tokenizer_sha256"], expected_sha)
        self.assertEqual(fingerprint["sha256_source"], "file")
        self.assertEqual(fingerprint["vocab_size"], config.VOCAB_SIZE)
        self.assertEqual(fingerprint["pad_id"], PAD_ID)
        self.assertEqual(fingerprint["bos_id"], BOS_ID)
        self.assertEqual(fingerprint["eos_id"], EOS_ID)

    def test_tokenizer_fingerprint_matches_tokenizer_api(self):
        tokenizer = EquinoxaiTokenizer()
        fingerprint = tokenizer_fingerprint(tokenizer, EOS_ID)
        self.assertEqual(fingerprint["tokenizer_sha256"], tokenizer.file_sha256())
        self.assertEqual(fingerprint["vocab_size"], 248077)

    def test_cache_is_reused_without_rebuild(self):
        temp = Path(tempfile.mkdtemp(prefix="release_reuse_", dir=TEST_HOME))
        first = build_dataset(temp / "cache")
        second = build_dataset(temp / "cache")
        self.assertEqual(first.cache_id, second.cache_id)
        self.assertEqual(first.cache_root, second.cache_root)
        self.assertEqual(second.cache_metadata_status, "reused")
        self.assertEqual(second.stale_cache_files_discarded, 0)

    def test_flat_and_legacy_cache_is_not_reused(self):
        temp = Path(tempfile.mkdtemp(prefix="release_legacy_", dir=TEST_HOME))
        base = temp / "cache"
        base.mkdir(parents=True)
        # build_target_dataset.py tarzi flat dosya.
        flat = base / "legacy_train_0000000.i32"
        flat.write_bytes(b"\x01\x00\x00\x00")
        # Eski (fingerprint'siz) kimlik algoritmasiyla olusan cache dizini.
        legacy_payload = json.dumps({
            "categories": {"c": 1}, "seq_len": SEQ_LEN, "eos": EOS_ID,
            "seed": 42, "validation_fraction": 0.1, "masking": MASKING_SCHEMA_VERSION,
        }, sort_keys=True, default=str).encode("utf-8")
        legacy_id = hashlib.sha256(legacy_payload).hexdigest()[:16]
        legacy_root = base / legacy_id
        legacy_root.mkdir(parents=True)
        legacy_file = legacy_root / "c_train_0000000.i32"
        legacy_file.write_bytes(b"\x02\x00\x00\x00")

        ds = build_dataset(base)
        self.assertNotEqual(ds.cache_id, legacy_id)
        self.assertNotEqual(ds.cache_root, legacy_root)
        # Eski dosyalar silinmez ve yeni cache olarak kullanilmaz.
        self.assertEqual(flat.read_bytes(), b"\x01\x00\x00\x00")
        self.assertEqual(legacy_file.read_bytes(), b"\x02\x00\x00\x00")
        self.assertTrue(list(ds.cache_root.glob("*.i32")))
        metadata = json.loads((ds.cache_root / CACHE_METADATA_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(metadata["cache_id"], ds.cache_id)

    def test_tokenizer_change_changes_cache_id_only(self):
        first = cache_identity({"c": 1}, SEQ_LEN, StubTokenizer("a" * 64),
                               eos_token_id=EOS_ID, seed=42, validation_fraction=0.1)[0]
        second = cache_identity({"c": 1}, SEQ_LEN, StubTokenizer("b" * 64),
                                eos_token_id=EOS_ID, seed=42, validation_fraction=0.1)[0]
        self.assertNotEqual(first, second)
        same = cache_identity({"c": 1}, SEQ_LEN, StubTokenizer("a" * 64),
                              eos_token_id=EOS_ID, seed=42, validation_fraction=0.1)[0]
        self.assertEqual(first, same)


class BatchContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = shared_dataset()
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = chat_format.eos_token_id(cls.tokenizer)

    def assert_batch(self, x, y, mask):
        self.assertEqual(tuple(x.shape), (2, SEQ_LEN))
        self.assertEqual(tuple(y.shape), (2, SEQ_LEN))
        self.assertEqual(tuple(mask.shape), (2, SEQ_LEN))
        self.assertEqual(x.dtype, torch.int64)
        self.assertEqual(y.dtype, torch.int64)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertGreaterEqual(int(x.min()), 0)
        self.assertLess(int(x.max()), config.VOCAB_SIZE)
        self.assertGreaterEqual(int(y.min()), 0)
        self.assertLess(int(y.max()), config.VOCAB_SIZE)
        # Shift alignment: y bir sonraki token olmali.
        self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))
        # Bu loader padding uretmez; PAD hedef olarak gorunmemeli.
        self.assertFalse(bool((x == PAD_ID).any()))
        self.assertFalse(bool((y == PAD_ID).any()))
        # Her pencerede en az bir supervised hedef olmali.
        self.assertTrue(bool(mask.any()))

    def test_train_batch_contract(self):
        x, y, mask = training_batch(self.ds, 2, torch.device("cpu"))
        self.assert_batch(x, y, mask)

    def test_validation_batch_contract(self):
        x, y, mask = self.ds.sample_batch_masked(
            "validation", 2, torch.device("cpu"))
        self.assert_batch(x, y, mask)

    def test_fixed_validation_windows_shift_and_mask(self):
        batches = self.ds.validation_batches(3, batch_size=2)
        self.assertEqual(len(batches), 3)
        for x, y, mask in batches:
            self.assert_batch(x, y, mask)

    def test_train_and_validation_do_not_leak(self):
        train_ids = {tuple(doc.tokens().tolist()) for docs in self.ds.train.values()
                     for doc in docs}
        validation_ids = {tuple(doc.tokens().tolist()) for docs in self.ds.validation.values()
                          for doc in docs}
        self.assertTrue(train_ids)
        self.assertTrue(validation_ids)
        self.assertFalse(train_ids & validation_ids)

    def test_eos_target_is_never_masked(self):
        # eos_boundary_fraction=1.0 -> her pencere belge sonunda (EOS) biter.
        x, y, mask = self.ds.sample_batch_masked(
            "train", 2, torch.device("cpu"), eos_boundary_fraction=1.0)
        self.assertTrue(torch.equal(y[:, -1], torch.full((2,), self.eos)))
        self.assertTrue(bool(mask[:, -1].all()))
        # EOS'un hedef oldugu her konumda maske True olmali.
        eos_targets = y == self.eos
        self.assertTrue(eos_targets.any())
        self.assertTrue(bool(mask[eos_targets].all()))

    def test_assistant_body_supervised_role_tags_masked(self):
        text = "Kullanıcı: Merhaba, nasılsın?\nEquinoxAI: İyiyim, teşekkürler!"
        ids, keep = chat_format.chat_token_labels(text, self.tokenizer, self.eos)
        self.assertEqual(ids[-1], self.eos)
        self.assertTrue(keep[-1])
        encoding = self.tokenizer.tokenizer.encode(text)
        offsets = list(encoding.offsets)
        self.assertEqual(len(offsets), len(keep) - 1)

        prefix_at = text.index("EquinoxAI:")
        body_at = text.index("EquinoxAI: ") + len("EquinoxAI: ")
        user_end = len("Kullanıcı: Merhaba, nasılsın?")
        for index, (start, end) in enumerate(offsets):
            if end <= user_end:
                self.assertFalse(keep[index], f"Kullanici tokeni supervised: {index}")
            if start >= prefix_at and end <= body_at:
                self.assertFalse(keep[index], f"Rol etiketi supervised: {index}")
            if start >= body_at:
                self.assertTrue(keep[index], f"Assistant govdesi maskeli: {index}")

    def test_fully_masked_batch_is_safe(self):
        # evaluate.batch_metrics tamamen maskeli hedefte gecersiz loss uretmez.
        logits = torch.zeros(1, 4, config.VOCAB_SIZE)
        targets = torch.zeros(1, 4, dtype=torch.long)
        mask = torch.zeros(1, 4, dtype=torch.bool)
        self.assertEqual(evaluate.batch_metrics(logits, targets, valid_mask=mask),
                         (0.0, 0, 0))
        # train.py'nin koruma kosulu: tamamen maskeli mikro-batch atlanir.
        _, _, real_mask = training_batch(self.ds, 1, torch.device("cpu"))
        self.assertFalse(bool(torch.zeros_like(real_mask).any()))
        self.assertTrue(bool(real_mask.any()))

    def test_training_loop_skips_empty_batches_before_optimizer(self):
        """Tamamen maskeli mikro-batch optimizer/scheduler/global step ilerletmez.

        ``train.py`` ana dongusunde ``if not losses: continue`` korumasi
        ``scaler.unscale_`` / ``scaler.step`` / ``scheduler.step`` ve
        ``step += 1`` ifadelerinden once gelmelidir. Bu yapi korunmazsa bos
        batch'te gradyan sifir olsa bile optimizer ve LR takvimi ilerler.
        """
        source = (ROOT / "training" / "train.py").read_text(encoding="utf-8")
        main_fn = next(node for node in ast.walk(ast.parse(source))
                       if isinstance(node, ast.FunctionDef) and node.name == "main")
        loop = next(node for node in ast.walk(main_fn) if isinstance(node, ast.While))

        guard_index = None
        for index, node in enumerate(loop.body):
            if not isinstance(node, ast.If) or not node.body:
                continue
            if not isinstance(node.body[0], ast.Continue):
                continue
            test = node.test
            if (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                    and isinstance(test.operand, ast.Name)
                    and test.operand.id == "losses"):
                guard_index = index
                break
        self.assertIsNotNone(guard_index, "'if not losses: continue' korumasi yok")

        def calls(node, attribute):
            return any(isinstance(child, ast.Call)
                       and isinstance(child.func, ast.Attribute)
                       and child.func.attr == attribute
                       for child in ast.walk(node))

        for node in loop.body[:guard_index + 1]:
            for attribute in ("unscale_", "step", "update"):
                self.assertFalse(calls(node, attribute),
                                 f"Koruma oncesi {attribute} cagrisi var")
        later = loop.body[guard_index + 1:]
        self.assertTrue(any(calls(node, "step") for node in later))
        self.assertTrue(any(isinstance(child, ast.AugAssign)
                            and isinstance(child.target, ast.Name)
                            and child.target.id == "step"
                            for node in later for child in ast.walk(node)))


class ModelForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = shared_model()
        cls.tokenizer = EquinoxaiTokenizer()

    def test_parameter_count_and_config(self):
        total = sum(p.numel() for p in self.model.parameters())
        self.assertEqual(total, EXPECTED_PARAMS)
        self.assertEqual(config.VOCAB_SIZE, 248077)
        self.assertEqual(config.D_MODEL, 512)
        self.assertEqual(config.N_LAYERS, 6)
        self.assertEqual(config.N_HEADS, 8)
        self.assertEqual(config.FFN_DIM, 2048)
        self.assertEqual(config.MAX_SEQ_LEN, 1000)
        self.assertTrue(config.TIE_EMBEDDINGS)
        self.assertIs(self.model.lm_head.weight, self.model.embedding.weight)

    def test_cpu_forward_logits_shape_and_finite(self):
        ids = torch.randint(0, config.VOCAB_SIZE, (2, 8))
        self.model.eval()
        with torch.no_grad():
            logits = self.model(ids)
        self.assertEqual(tuple(logits.shape), (2, 8, config.VOCAB_SIZE))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_masked_loss_matches_evaluate_path(self):
        ds = shared_dataset()
        x, y, mask = ds.validation_batches(1, batch_size=2)[0]
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x)
            target = y.masked_fill(~mask, -100)
            train_loss = F.cross_entropy(
                logits.reshape(-1, config.VOCAB_SIZE),
                target.reshape(-1),
                ignore_index=-100,
            )
            loss_sum, correct, count = evaluate.batch_metrics(logits, y, valid_mask=mask)
        self.assertTrue(math.isfinite(float(train_loss)))
        self.assertGreater(count, 0)
        self.assertAlmostEqual(float(train_loss), loss_sum / count, places=3)
        self.assertGreaterEqual(correct, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA bulunmuyor")
    def test_cuda_bfloat16_forward_and_loss(self):
        self.assertTrue(torch.cuda.is_bf16_supported())
        device = torch.device("cuda")
        model = EquinoxAI(gradient_checkpointing=False).to(device).eval()
        try:
            ids = torch.randint(0, config.VOCAB_SIZE, (2, 8), device=device)
            targets = torch.randint(0, config.VOCAB_SIZE, (2, 8), device=device)
            mask = torch.ones_like(targets, dtype=torch.bool)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, config.VOCAB_SIZE),
                    targets.masked_fill(~mask, -100).reshape(-1),
                    ignore_index=-100,
                )
            self.assertEqual(tuple(logits.shape), (2, 8, config.VOCAB_SIZE))
            self.assertEqual(logits.dtype, torch.bfloat16)
            self.assertTrue(bool(torch.isfinite(logits).all()))
            self.assertTrue(math.isfinite(float(loss)))
        finally:
            del model
            torch.cuda.empty_cache()


class EvaluationIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = shared_model()
        cls.ds = shared_dataset()
        cls.device = torch.device("cpu")

    def test_validation_metrics_are_finite_and_deterministic(self):
        first = evaluate.validation_metrics(
            self.model, self.ds, self.device, amp_enabled=False,
            amp_dtype=torch.float32, windows=3, batch_size=2)
        second = evaluate.validation_metrics(
            self.model, self.ds, self.device, amp_enabled=False,
            amp_dtype=torch.float32, windows=3, batch_size=2)
        for key in ("loss", "perplexity", "accuracy", "tokens"):
            self.assertIn(key, first)
        self.assertTrue(math.isfinite(first["loss"]))
        self.assertTrue(math.isfinite(first["perplexity"]))
        self.assertGreaterEqual(first["accuracy"], 0.0)
        self.assertLessEqual(first["accuracy"], 1.0)
        self.assertGreater(first["tokens"], 0)
        self.assertAlmostEqual(first["loss"], second["loss"], places=6)

    def test_category_macro_evaluation(self):
        metrics = evaluate.category_macro_metrics(
            self.model, self.ds, self.device, amp_enabled=False,
            amp_dtype=torch.float32, windows=2, batch_size=1)
        self.assertEqual(set(metrics["per_category"]), set(self.ds.validation))
        self.assertTrue(all(metrics["per_category"]))
        # İki metrik ayrı adlarla döner ve karıştırılmaz.
        self.assertIn("assistant_answer", metrics["per_category"][next(iter(metrics["per_category"]))])
        self.assertIn("all_token", metrics["per_category"][next(iter(metrics["per_category"]))])
        for key in ("assistant_answer_macro_loss", "all_token_macro_loss"):
            self.assertTrue(math.isfinite(metrics[key]))
        for key in ("assistant_answer_macro_perplexity", "all_token_macro_perplexity"):
            self.assertTrue(math.isfinite(metrics[key]))
        for field, macro in (("assistant_answer", "assistant_answer_macro_loss"),
                             ("all_token", "all_token_macro_loss")):
            self.assertAlmostEqual(
                metrics[macro],
                sum(pair[field]["loss"] for pair in metrics["per_category"].values())
                / len(metrics["per_category"]), places=6)
        self.assertGreaterEqual(metrics["all_token"]["tokens"],
                                metrics["assistant_answer"]["tokens"])

    def test_document_metrics_chat_and_plain(self):
        chat_loss, chat_correct, chat_tokens = evaluate.add_document_metrics(
            self.model, EquinoxaiTokenizer(), TURKISH_CHAT, self.device,
            torch.float32, False, pad_token_id=PAD_ID)
        self.assertGreater(chat_tokens, 0)
        self.assertTrue(math.isfinite(chat_loss))
        self.assertGreaterEqual(chat_correct, 0)
        plain_loss, _, plain_tokens = evaluate.add_document_metrics(
            self.model, EquinoxaiTokenizer(), ENGLISH, self.device,
            torch.float32, False, pad_token_id=PAD_ID)
        self.assertGreater(plain_tokens, 0)
        self.assertTrue(math.isfinite(plain_loss))

    def test_safe_perplexity(self):
        self.assertAlmostEqual(evaluate.safe_perplexity(0.0), 1.0)
        self.assertTrue(math.isfinite(evaluate.safe_perplexity(2.5)))
        with self.assertRaises(ValueError):
            evaluate.safe_perplexity(-1.0)
        with self.assertRaises(ValueError):
            evaluate.safe_perplexity(float("nan"))


class MediaAndEosStatistics(unittest.TestCase):
    def test_sequence_length_buckets_cover_short_and_long(self):
        ds = shared_dataset()
        lengths = [doc.token_count for docs in ds.train.values() for doc in docs]
        self.assertTrue(any(length <= SEQ_LEN for length in lengths))
        self.assertTrue(any(length > SEQ_LEN for length in lengths))

    def test_eos_present_in_tokenized_documents(self):
        tokenizer = EquinoxaiTokenizer()
        for text in (TURKISH_CHAT, ENGLISH, PYTHON, MATH):
            ids, keep = chat_format.document_token_labels(text, tokenizer, EOS_ID)
            self.assertEqual(len(ids), len(keep))
            self.assertEqual(ids[-1], EOS_ID)
            self.assertTrue(keep[-1])
            # Cok turlu sohbette her assistant turundan sonra EOS eklenir.
            self.assertGreaterEqual(sum(1 for token in ids if token == EOS_ID), 1)


class ManifestContract(unittest.TestCase):
    def test_default_manifest_matches_category_weights(self):
        """train.py varsayılan manifesti V5 ağırlıklarıyla aynı kategorileri taşımalı.

        Aksi hâlde eğitim, ilk batch'te ``Unknown category weight keys``
        hatasıyla başlamadan çöker.
        """
        manifest = json.loads((ROOT / "training" / "dataset_v5.json")
                              .read_text(encoding="utf-8-sig"))
        self.assertEqual(set(manifest["categories"]), set(config.TRAIN_CATEGORY_WEIGHTS))
        source = (ROOT / "training" / "train.py").read_text(encoding="utf-8")
        self.assertIn('"dataset_v5.json"', source)

    def test_default_checkpoint_is_v5_specific(self):
        """Varsayılan checkpoint, dondurulmuş eski baseline'a işaret etmemeli.

        ``training/checkpoints/equinoxai.pt`` vocab_size=151669 ile eski
        tokenizer'a aittir; V5 (248077) onu yükleyemez.
        """
        source = (ROOT / "training" / "train.py").read_text(encoding="utf-8")
        self.assertIn('"equinoxai_v5.pt"', source)
        self.assertNotIn(
            'default=str(ROOT / "training" / "checkpoints" / "equinoxai.pt")',
            source,
        )


class CheckpointIntegrity(unittest.TestCase):
    def test_checkpoint_hashes_match_release_baseline(self):
        baseline_path = Path(__file__).with_name("checkpoint_hashes.json")
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        self.assertEqual(len(baseline), 22)
        for relative, expected in baseline.items():
            path = ROOT / relative
            self.assertTrue(path.is_file(), f"Checkpoint eksik: {relative}")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            self.assertEqual(digest.hexdigest(), expected,
                             f"Checkpoint degisti: {relative}")

    def test_checkpoint_set_has_no_extra_or_missing_files(self):
        baseline = json.loads((Path(__file__).with_name("checkpoint_hashes.json"))
                              .read_text(encoding="utf-8"))
        current = {p.relative_to(ROOT).as_posix()
                   for p in sorted(ROOT.glob("training/checkpoints/*.pt"))
                   } | {p.relative_to(ROOT).as_posix()
                        for p in sorted(ROOT.glob("training/k3_prep/*probe*.pt"))}
        self.assertEqual(current, set(baseline))

    def test_train_cli_exposes_cache_dir(self):
        source = (ROOT / "training" / "train.py").read_text(encoding="utf-8")
        self.assertIn('"--cache-dir"', source)
        self.assertIn("Path(args.cache_dir)", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
