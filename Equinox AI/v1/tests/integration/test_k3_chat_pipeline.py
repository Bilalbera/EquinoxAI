"""K3 sohbet hattı testleri: format, EOS, hizalama, örnekleme, generation.

Sentetik veri + küçük gerçek veri örnekleri kullanır. Eğitim başlatmaz,
optimizer adımı atmaz, checkpoint yazmaz (yalnızca geçici sentetik dosyalar).
"""

import ast
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
sys.path[:0] = [str(ROOT), str(TRAINING)]

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)

CHAT_TRAIN = TRAINING / "data" / "qa_chat" / "k3_chat_train.jsonl"
CHAT_VALID = TRAINING / "data" / "qa_chat" / "k3_chat_validation.jsonl"
LONG_TEXT = ("Ankara Türkiye'nin başkentidir ve İç Anadolu Bölgesi'nde yer alır. "
             "Bu cümle sentetik test belgesi için tekrar edilir. ") * 40


def read_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_turns(text):
    turns = []
    for line in text.split("\n"):
        if line.startswith(chat_format.USER_PREFIX):
            turns.append(("user", line[len(chat_format.USER_PREFIX):]))
        elif line.startswith(chat_format.ASSISTANT_PREFIX):
            turns.append(("assistant", line[len(chat_format.ASSISTANT_PREFIX):]))
        elif line.strip():
            raise ValueError(f"Beklenmeyen satır: {line[:60]!r}")
    return turns


def split_turns(text):
    """Ham "rol: metin" satırlarını ayrıştırır (yedek dosyalar için)."""
    turns, other = [], []
    for line in text.split("\n"):
        if not line.strip():
            continue
        role, sep, body = line.partition(":")
        if sep:
            turns.append((role.strip(), body.strip()))
        else:
            other.append(line)
    return turns, other


class ChatFormat(unittest.TestCase):
    def setUp(self):
        self.tokenizer = EquinoxaiTokenizer()

    def test_renders_training_format(self):
        messages = [("user", "Merhaba."), ("assistant", "Merhaba! Nasılsın?")]
        self.assertEqual(chat_format.render_messages(messages),
                         "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba! Nasılsın?")

    def test_prompt_ends_with_assistant_prefix(self):
        prompt = chat_format.build_prompt([("Merhaba.", "Selam!")], "Nasılsın?")
        self.assertTrue(prompt.endswith("EquinoxAI:"))
        self.assertFalse(prompt.endswith(" "))
        self.assertFalse(prompt.endswith("\n"))
        self.assertIn("Kullanıcı: Nasılsın?", prompt)
        self.assertIn("Kullanıcı: Merhaba.\nEquinoxAI: Selam!", prompt)

    def test_prompt_last_token_is_not_bare_space(self):
        """P0-1: istem sonundaki boşluk 220 tokenına dönüşmemeli."""
        space_id = self.tokenizer.encode(" ")[0]
        self.assertEqual(space_id, 220)
        prompt = chat_format.build_prompt([("Merhaba.", "Selam!")], "Nasılsın?")
        ids = self.tokenizer.encode(prompt)
        self.assertNotEqual(ids[-1], space_id)
        self.assertEqual(ids[-1], self.tokenizer.encode("EquinoxAI:")[-1])

    def test_prompt_ids_are_prefix_of_training_ids(self):
        """Eğitim ve çıkarım aynı token dizisini kullanmalı."""
        history = [("Merhaba.", "Selam!")]
        message = "Nasılsın?"
        prompt_ids = self.tokenizer.encode(chat_format.build_prompt(history, message))
        training_text = chat_format.render_messages([
            ("user", "Merhaba."),
            ("assistant", "Selam!"),
            ("user", message),
            ("assistant", "İyiyim, teşekkürler."),
        ])
        training_ids = self.tokenizer.encode(training_text)
        self.assertEqual(training_ids[:len(prompt_ids)], prompt_ids)
        self.assertEqual(self.tokenizer.decode(prompt_ids).splitlines()[-1], "EquinoxAI:")

    def test_training_render_keeps_separator_space(self):
        """Eğitimde cevap öncesi ayırıcı boşluk korunmalı."""
        self.assertEqual(chat_format.ASSISTANT_PREFIX, "EquinoxAI:")
        self.assertEqual(chat_format.ASSISTANT_TURN_PREFIX, "EquinoxAI: ")
        self.assertEqual(chat_format.render_turn("assistant", "Merhaba!"),
                         "EquinoxAI: Merhaba!")

    def test_prompt_preserves_turkish_and_message(self):
        message = "Türkiye'nin başkenti neresidir? ÇĞİÖŞÜ"
        prompt = chat_format.build_prompt([("İyi günler", "Merhaba, hoş geldin!")], message)
        self.assertIn(message, prompt)
        self.assertIn("Kullanıcı: İyi günler", prompt)
        self.assertIn("EquinoxAI: Merhaba, hoş geldin!", prompt)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(prompt)), prompt)

    def test_multi_turn_prompt_format(self):
        prompt = chat_format.build_prompt([("Bir", "Bir cevap"), ("İki", "İki cevap")], "Üç")
        self.assertEqual(prompt.count("EquinoxAI:"), 3)
        self.assertEqual(prompt.count("Kullanıcı:"), 3)
        self.assertTrue(prompt.startswith("Kullanıcı: Bir\nEquinoxAI: Bir cevap\n"))
        self.assertTrue(prompt.endswith("Kullanıcı: Üç\nEquinoxAI:"))

    def test_prompt_truncation_keeps_tags_and_budget(self):
        history = [(f"eski mesaj {i} " + "dolgu " * 40, "cevap " * 40) for i in range(5)]
        ids, _ = chat_format.encode_prompt(self.tokenizer, history, "son soru", 120)
        self.assertLessEqual(len(ids), 120)
        decoded = self.tokenizer.decode(ids)
        self.assertIn("EquinoxAI:", decoded)
        self.assertIn("son soru", decoded)

    def test_eos_id_matches_training_token(self):
        eos = chat_format.eos_token_id(self.tokenizer)
        self.assertEqual(eos, self.tokenizer.tokenizer.token_to_id("<|im_end|>"))
        self.assertIsNotNone(eos)

    def test_chat_py_uses_shared_template(self):
        source = (ROOT / "chat.py").read_text(encoding="utf-8")
        self.assertIn("from chat_format import", source)
        # Biçim metni chat.py içinde ikinci kez tanımlanmamalı.
        self.assertNotIn('"Kullanıcı: ', source)
        self.assertNotIn("f\"{USER_TAG}: {message}", source)

    def test_invalid_roles_and_empty_turns_rejected(self):
        with self.assertRaises(ValueError):
            chat_format.render_turn("system", "x")
        with self.assertRaises(ValueError):
            chat_format.render_turn("user", "   ")


class ChatDataQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = read_rows(CHAT_TRAIN)
        cls.valid = read_rows(CHAT_VALID)

    def test_files_are_valid_jsonl_with_provenance(self):
        for row in self.train + self.valid:
            for key in ("id", "title", "category", "text", "source_type",
                        "license", "provenance", "split", "doc_type"):
                self.assertIn(key, row)
            self.assertEqual(row["category"], "qa_chat")
            self.assertEqual(row["doc_type"], "dialogue")
            self.assertEqual(row["source_type"], "authored_for_k3")

    def test_split_values_and_no_id_overlap(self):
        self.assertTrue(all(row["split"] == "train" for row in self.train))
        self.assertTrue(all(row["split"] == "validation" for row in self.valid))
        self.assertEqual({row["id"] for row in self.train} & {row["id"] for row in self.valid}, set())

    def test_turn_order_and_completion(self):
        for row in self.train + self.valid:
            turns = parse_turns(row["text"])
            self.assertGreaterEqual(len(turns), 2, row["id"])
            # Sıra: user, assistant, user, assistant...
            self.assertEqual([role for role, _ in turns],
                             ["user", "assistant"] * (len(turns) // 2), row["id"])
            self.assertEqual(turns[-1][0], "assistant", row["id"])
            for _, text in turns:
                self.assertTrue(text.strip(), row["id"])

    def test_no_duplicate_dialogues(self):
        normalized = [" ".join(row["text"].split()).casefold() for row in self.train + self.valid]
        self.assertEqual(len(normalized), len(set(normalized)))

    def test_no_turn_repeats_within_dialogue(self):
        for row in self.train:
            turns = [" ".join(text.split()).casefold() for _, text in parse_turns(row["text"])]
            self.assertEqual(len(turns), len(set(turns)), row["id"])

    def test_dialogue_types_cover_requested_groups(self):
        types = Counter(row["dialogue_type"] for row in self.train)
        for expected in ("daily", "context", "explain", "knowledge",
                         "math", "code", "instruction", "reliability"):
            self.assertGreaterEqual(types[expected], 5, f"{expected}: {types[expected]}")

    def test_multi_turn_share(self):
        multi = sum(1 for row in self.train if len(parse_turns(row["text"])) >= 4)
        self.assertGreaterEqual(multi, 12, "çok turlu diyalog sayısı yetersiz")

    def test_key_facts_present(self):
        corpus = "\n".join(row["text"] for row in self.train + self.valid).casefold()
        for fact in ("ankara", "1945", "96", "h2o", "paris", "print(", "console.log"):
            self.assertIn(fact, corpus)

    def test_no_validation_topic_leak(self):
        train_text = "\n".join(row["title"] for row in self.train).casefold()
        for row in self.valid:
            self.assertNotIn(row["title"].casefold(), train_text)


class QaChatCorpus(unittest.TestCase):
    """P0-2: tüm qa_chat kayıtları K3 chat formatında ve split korunmuş olmalı."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = chat_format.eos_token_id(cls.tokenizer)
        cls.files = sorted((TRAINING / "data" / "qa_chat").glob("*.jsonl"))
        cls.rows = []
        for path in cls.files:
            with path.open(encoding="utf-8-sig") as handle:
                for index, line in enumerate(handle):
                    if line.strip():
                        cls.rows.append((path.name, index, json.loads(line)))
        cls.backup = TRAINING / "k3_prep" / "backup_before_p0_2"

    def test_every_line_uses_chat_format(self):
        for name, index, row in self.rows:
            for line in row["text"].split("\n"):
                if not line.strip():
                    continue
                with self.subTest(file=name, index=index):
                    self.assertTrue(line.startswith(chat_format.USER_PREFIX)
                                    or line.startswith(chat_format.ASSISTANT_TURN_PREFIX),
                                    f"biçim dışı satır: {line[:60]!r}")

    def test_roles_alternate_and_start_with_user(self):
        for name, index, row in self.rows:
            turns = parse_turns(row["text"])
            with self.subTest(file=name, index=index):
                self.assertGreaterEqual(len(turns), 2)
                self.assertEqual([role for role, _ in turns],
                                 ["user", "assistant"] * (len(turns) // 2))
                self.assertEqual(turns[-1][0], "assistant")
                for _, body in turns:
                    self.assertTrue(body.strip())

    def test_no_provenance_header_or_character_roles(self):
        for name, index, row in self.rows:
            text = row["text"]
            with self.subTest(file=name, index=index):
                self.assertNotIn("Kaynak:", text)
                self.assertNotIn("Lisans:", text)
                self.assertNotIn("EquinoxAI:", [line.strip() for line in text.split("\n")],
                                 "assistant cevabı boş olamaz")

    def test_quarantined_record_is_not_ingested(self):
        titles = {row["title"] for _, _, row in self.rows}
        self.assertNotIn("Mahallede ilk gün", titles)
        self.assertEqual(len(self.rows), 139)

    def test_message_bodies_are_preserved_from_originals(self):
        if not self.backup.is_dir():
            self.skipTest("P0-2 yedeği yok")
        original = {}
        for path in sorted(self.backup.glob("qa_chat_0*.jsonl")):
            with path.open(encoding="utf-8-sig") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        original[(path.name, row["title"])] = row["text"]
        checked = 0
        for name, index, row in self.rows:
            key = (name, row["title"])
            if key not in original:
                continue
            before, _ = split_turns(original[key])
            after, _ = split_turns(row["text"])
            before_bodies = [" ".join(body.split()) for _, body in before[1:]]
            after_bodies = [" ".join(body.split()) for _, body in after]
            with self.subTest(file=name, index=index):
                self.assertEqual(after_bodies, before_bodies)
            checked += 1
        self.assertEqual(checked, 31)

    def test_prompt_is_prefix_of_training_ids(self):
        for name, index, row in self.rows:
            first = row["text"].split("\n")[0]
            message = first[len(chat_format.USER_PREFIX):]
            prompt_ids = self.tokenizer.encode(chat_format.build_prompt([], message))
            doc_ids = self.tokenizer.encode(row["text"])
            with self.subTest(file=name, index=index):
                self.assertEqual(doc_ids[:len(prompt_ids)], prompt_ids)
                self.assertNotEqual(prompt_ids[-1], 220)

    def test_split_hints_match_dataset_assignment(self):
        temp = Path(tempfile.mkdtemp(prefix="k3_p0_2_", dir=TEST_HOME))
        ds = CategoryDataset.from_json(
            TRAINING / "dataset.json", self.tokenizer, config.MAX_SEQ_LEN,
            seed=42, validation_fraction=0.1, cache_dir=temp, eos_token_id=self.eos)
        side = {}
        for split, docs in (("train", ds.train["qa_chat"]),
                            ("validation", ds.validation["qa_chat"])):
            for doc in docs:
                side[doc.group] = split
        narrative = [row for name, _, row in self.rows if name.startswith("qa_chat_0")]
        self.assertTrue(all("split" in row for row in narrative))
        for row in narrative:
            group = (f"topic:qa_chat:{row['topic'].strip().casefold()}" if row.get("topic")
                     else f"title:qa_chat:{row['title'].strip().casefold()}")
            with self.subTest(title=row["title"]):
                self.assertEqual(side[group], row["split"])

    def test_no_text_overlap_between_splits(self):
        temp = Path(tempfile.mkdtemp(prefix="k3_p0_2_split_", dir=TEST_HOME))
        ds = CategoryDataset.from_json(
            TRAINING / "dataset.json", self.tokenizer, config.MAX_SEQ_LEN,
            seed=42, validation_fraction=0.1, cache_dir=temp, eos_token_id=self.eos)
        train_groups = {doc.group for doc in ds.train["qa_chat"]}
        validation_groups = {doc.group for doc in ds.validation["qa_chat"]}
        self.assertEqual(train_groups & validation_groups, set())
        self.assertEqual(len(ds.train["qa_chat"]) + len(ds.validation["qa_chat"]), 139)

    def test_every_document_ends_with_eos(self):
        temp = Path(tempfile.mkdtemp(prefix="k3_p0_2_eos_", dir=TEST_HOME))
        ds = CategoryDataset.from_json(
            TRAINING / "dataset.json", self.tokenizer, config.MAX_SEQ_LEN,
            seed=42, validation_fraction=0.1, cache_dir=temp, eos_token_id=self.eos)
        for split, docs in (("train", ds.train["qa_chat"]),
                            ("validation", ds.validation["qa_chat"])):
            for doc in docs:
                tokens = doc.tokens()
                with self.subTest(split=split, group=doc.group):
                    self.assertEqual(int(tokens[-1]), self.eos)


class DatasetBoundarySampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = chat_format.eos_token_id(cls.tokenizer)
        cls.temp = Path(tempfile.mkdtemp(prefix="k3_boundary_", dir=TEST_HOME))

    def make_dataset(self, name, n=40):
        docs = [{"text": LONG_TEXT + f" belge{i}"} for i in range(n)]
        return CategoryDataset({"qa_chat": {"documents": docs}}, self.tokenizer, 32,
                               seed=11, cache_dir=self.temp / name, manifest_dir=self.temp,
                               eos_token_id=self.eos)

    def test_boundary_fraction_produces_eos_ending_windows(self):
        ds = self.make_dataset("all")
        x, y = ds.sample_batch("train", 64, torch.device("cpu"), None,
                               pin_memory=False, eos_boundary_fraction=1.0)
        self.assertEqual(x.shape, (64, 32))
        self.assertTrue(bool((y[:, -1] == self.eos).all()))
        self.assertEqual(ds.train_boundary_windows, 64)

    def test_zero_fraction_keeps_old_behaviour(self):
        ds = self.make_dataset("none")
        _, y = ds.sample_batch("train", 64, torch.device("cpu"), None,
                               pin_memory=False, eos_boundary_fraction=0.0)
        ends = int((y[:, -1] == self.eos).sum())
        self.assertLess(ends, 64)

    def test_validation_never_uses_boundary_mode(self):
        ds = self.make_dataset("val")
        _, y = ds.sample_batch("validation", 32, torch.device("cpu"), None,
                               pin_memory=False, eos_boundary_fraction=1.0)
        self.assertEqual(ds.train_boundary_windows, 0)

    def test_causal_shift_alignment(self):
        ds = self.make_dataset("shift")
        x, y = ds.sample_batch("train", 8, torch.device("cpu"), None,
                               pin_memory=False, eos_boundary_fraction=0.5)
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

    def test_short_documents_still_pack(self):
        short = [{"text": "Kısa belge. " * 6 + str(i)} for i in range(12)]
        ds = CategoryDataset({"qa_chat": {"documents": short}}, self.tokenizer, 32,
                             seed=5, cache_dir=self.temp / "short", manifest_dir=self.temp,
                             eos_token_id=self.eos)
        x, y = ds.sample_batch("train", 4, torch.device("cpu"), None,
                               pin_memory=False, eos_boundary_fraction=1.0)
        self.assertEqual(x.shape, (4, 32))
        self.assertTrue(bool((y[:, -1] == self.eos).all()))


class RealManifestIntegration(unittest.TestCase):
    """Gerçek dataset.json + gerçek tokenizer ile küçük entegrasyon kontrolü."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.temp = Path(tempfile.mkdtemp(prefix="k3_manifest_", dir=TEST_HOME))
        cls.ds = CategoryDataset.from_json(
            TRAINING / "dataset.json", cls.tokenizer, config.MAX_SEQ_LEN,
            seed=42, validation_fraction=0.1, cache_dir=cls.temp,
            eos_token_id=chat_format.eos_token_id(cls.tokenizer),
        )

    def test_new_chat_files_are_ingested_with_correct_split(self):
        # P0-2: qa_chat_01'deki eksik assistant yanıtlı kayıt karantinaya alındı.
        self.assertEqual(len(self.ds.train["qa_chat"]), 73 + 55)
        self.assertEqual(len(self.ds.validation["qa_chat"]), 3 + 8)

    def test_no_group_leak_between_splits(self):
        train_groups = {doc.group for doc in self.ds.train["qa_chat"]}
        validation_groups = {doc.group for doc in self.ds.validation["qa_chat"]}
        self.assertEqual(train_groups & validation_groups, set())

    def test_summary_reports_tokens_for_chat(self):
        summary = self.ds.summary()
        self.assertGreater(summary["train_tokens"]["qa_chat"], 18891)
        self.assertGreater(summary["validation_tokens"]["qa_chat"], 2222)

    def test_training_windows_now_can_end_with_eos(self):
        _, y = self.ds.sample_batch("train", 40, torch.device("cpu"), None,
                                    pin_memory=False, eos_boundary_fraction=0.5)
        eos = chat_format.eos_token_id(self.tokenizer)
        self.assertGreater(int((y[:, -1] == eos).sum()), 0)


class GenerationFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = EquinoxAI().eval()
        cls.tokenizer = EquinoxaiTokenizer()
        cls.prompt = torch.tensor([cls.tokenizer.encode("Kullanıcı: Merhaba\nEquinoxAI:")])

    def generate(self, **kwargs):
        return self.model.generate(self.prompt, max_new_tokens=8, **kwargs)

    def test_baseline_signature_still_works(self):
        out = self.generate(temperature=0.8, top_k=40)
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out.shape[1], self.prompt.shape[1] + 8)

    def test_top_p_limits_candidates(self):
        torch.manual_seed(1)
        out = self.generate(temperature=1.0, top_p=0.5)
        self.assertEqual(out.shape[1], self.prompt.shape[1] + 8)

    def test_repetition_penalty_and_ngram(self):
        out = self.generate(temperature=0.8, top_k=40, repetition_penalty=1.3,
                            no_repeat_ngram_size=3)
        new_tokens = out[0, self.prompt.shape[1]:].tolist()
        grams = [tuple(new_tokens[i:i + 3]) for i in range(len(new_tokens) - 2)]
        self.assertEqual(len(grams), len(set(grams)), "no-repeat-ngram ihlali")

    def test_eos_stops_generation(self):
        eos = chat_format.eos_token_id(self.tokenizer)
        out = self.model.generate(self.prompt, max_new_tokens=8, temperature=0.01,
                                  top_k=1, eos_token_id=eos)
        self.assertLessEqual(out.shape[1], self.prompt.shape[1] + 8)
        if out[0, -1].item() == eos:
            self.assertLess(out.shape[1], self.prompt.shape[1] + 8)

    def test_invalid_arguments_rejected(self):
        for kwargs in ({"top_p": 0.0}, {"top_p": 1.5}, {"repetition_penalty": 0.0},
                       {"repetition_penalty": float("nan")}, {"no_repeat_ngram_size": 0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.generate(**kwargs)

    def test_cpu_forward_and_generate_finite(self):
        out = self.model.generate(self.prompt, max_new_tokens=3, temperature=1.0, top_k=5)
        self.assertTrue(bool((out >= 0).all() and (out < config.VOCAB_SIZE).all()))

    def test_generate_restores_training_mode(self):
        self.model.train()
        self.model.generate(self.prompt, max_new_tokens=2)
        self.assertTrue(self.model.training)
        self.model.eval()


class CheckpointLoading(unittest.TestCase):
    def test_strict_loading_detects_missing_weights(self):
        model = EquinoxAI()
        state = model.state_dict()
        key = next(iter(state))
        broken = {k: v for k, v in state.items() if k != key}
        with self.assertRaises(RuntimeError):
            model.load_state_dict(broken, strict=True)

    def test_chat_load_checkpoint_contract(self):
        source = (ROOT / "chat.py").read_text(encoding="utf-8")
        self.assertIn("strict=True", source)
        self.assertIn("map_location=\"cpu\"", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
