"""P1 yapısal loss maskeleme testleri — gerçek tokenizer ile.

Maskeleme token kimliğiyle değil, mesaj yapısıyla yapılır: metin ``chat_format``
tarafından turlara ayrılır, tokenizer'ın gerçek karakter offset'leri alınır ve
bir token ancak kapladığı aralığın tamamı assistant bölgesindeyse loss'a girer.

Hiçbir test eğitim başlatmaz, optimizer adımı atmaz veya gerçek checkpoint
yazmaz; yalnızca geçici sentetik dosyalar kullanılır.
"""

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
sys.path[:0] = [str(ROOT), str(TRAINING)]

import chat_format  # noqa: E402
import config  # noqa: E402
import evaluate  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TEST_HOME = Path(os.environ.get("EQUINOXAI_TEST_HOME", tempfile.gettempdir())) / "EquinoxAI_Tests"
TEST_HOME.mkdir(parents=True, exist_ok=True)

SINGLE_TURN = "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba! Nasılsın?"
MULTI_TURN = (
    "Kullanıcı: Merhaba, adın ne?\n"
    "EquinoxAI: Merhaba! Ben EquinoxAI, bir yapay zekâ asistanıyım.\n"
    "Kullanıcı: Python nedir?\n"
    "EquinoxAI: Python, genel amaçlı bir programlama dilidir.\n"
    "Kullanıcı: Teşekkürler.\n"
    "EquinoxAI: Rica ederim, iyi çalışmalar!"
)


def token_spans(tokenizer, text):
    encoding = tokenizer.tokenizer.encode(text)
    return list(encoding.ids), list(encoding.offsets)


def indices_inside(offsets, start, end):
    """Aralığın tamamen içinde kalan (boş olmayan) token indeksleri."""
    return [index for index, (left, right) in enumerate(offsets)
            if left >= start and right <= end and right > left]


def labels(text, tokenizer, eos):
    return chat_format.chat_token_labels(text, tokenizer, eos)


def document_labels(text, tokenizer, eos):
    """Sohbet/düz metin ayrımını yapan üretim yolu."""
    return chat_format.document_token_labels(text, tokenizer, eos)


class MaskingCore(unittest.TestCase):
    """Yapısal maskeleme kuralları (gerçek tokenizer, gerçek offset'ler)."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = chat_format.eos_token_id(cls.tokenizer)

    def expected_sequence(self, text, base_ids):
        """Tur-başı EOS eklenmiş beklenen id dizisi ve orig→yeni indeks eşlemesi."""
        positions = chat_format.assistant_eos_positions(text, self.tokenizer)
        insert_before = {}
        for pos in positions:
            insert_before[pos] = insert_before.get(pos, 0) + 1
        expected = []
        mapping = {}
        for index in range(len(base_ids) + 1):
            for _ in range(insert_before.get(index, 0)):
                expected.append(self.eos)
            if index < len(base_ids):
                mapping[index] = len(expected)
                expected.append(base_ids[index])
        if not expected or expected[-1] != self.eos:
            expected.append(self.eos)
        return expected, mapping, len(positions)

    def check_turn_masks(self, text):
        turns = chat_format.parse_chat_turns(text)
        ids, keep = labels(text, self.tokenizer, self.eos)
        base_ids, offsets = token_spans(self.tokenizer, text)
        expected, mapping, n_asst = self.expected_sequence(text, base_ids)
        self.assertEqual(ids, expected)
        # Tur başına bir EOS eklenir (her assistant turu için).
        self.assertEqual(ids.count(self.eos), n_asst)
        self.assertEqual(ids[-1], self.eos)
        self.assertEqual(len(keep), len(ids))
        seen_user = seen_assistant = 0
        for turn in turns:
            inside = [mapping[i] for i in indices_inside(offsets, turn.start, turn.end)]
            self.assertTrue(inside, f"{turn.role} turunda token yok")
            if turn.role == "assistant":
                seen_assistant += len(inside)
                prefix_len = len("EquinoxAI:")
                prefix_end = turn.start + prefix_len
                has_body = len(turn.body.strip()) > 0
                if has_body:
                    # Prefix tokenları maskeli, gövde tokenları kept.
                    prefix_inside = [mapping[i] for i in indices_inside(offsets, turn.start, prefix_end)]
                    body_inside = [mapping[i] for i in indices_inside(offsets, prefix_end, turn.end)]
                    for index in prefix_inside:
                        self.assertFalse(keep[index],
                                        f"assistant prefix tokenı loss'ta: {self.tokenizer.decode([ids[index]])!r}")
                    for index in body_inside:
                        self.assertTrue(keep[index],
                                        f"assistant gövde tokenı maskeli: {self.tokenizer.decode([ids[index]])!r}")
                else:
                    # Gövde yoksa prefix kept (boş assistant turn).
                    for index in inside:
                        self.assertTrue(keep[index],
                                        f"assistant tokenı maskeli: {self.tokenizer.decode([ids[index]])!r}")
            else:
                seen_user += len(inside)
                for index in inside:
                    self.assertFalse(keep[index],
                                     f"kullanıcı tokenı loss'ta: {self.tokenizer.decode([ids[index]])!r}")
        self.assertGreater(seen_user, 0)
        self.assertGreater(seen_assistant, 0)
        return ids, keep, offsets, turns

    def test_single_turn_user_masked_assistant_kept(self):
        ids, keep, offsets, turns = self.check_turn_masks(SINGLE_TURN)
        self.assertEqual([turn.role for turn in turns], ["user", "assistant"])
        self.assertEqual(turns[0].body, "Merhaba.")
        self.assertEqual(turns[1].body, "Merhaba! Nasılsın?")
        # EOS hedefin son elemanı ve loss içinde.
        self.assertEqual(ids[-1], self.eos)
        self.assertTrue(keep[-1])

    def test_multi_turn_every_user_body_masked(self):
        ids, keep, _, turns = self.check_turn_masks(MULTI_TURN)
        self.assertEqual(len(turns), 6)
        # Her assistant turu en az bir kept token üretmeli.
        base_ids, offsets = token_spans(self.tokenizer, MULTI_TURN)
        for turn in turns:
            inside = indices_inside(offsets, turn.start, turn.end)
            if turn.role == "assistant":
                self.assertTrue(any(keep[index] for index in inside))
        self.assertTrue(keep[-1])

    def test_eos_inserted_after_each_assistant_turn(self):
        """Tur-başı EOS: her assistant turundan sonra bir EOS hedefi (regresyon)."""
        turns = chat_format.parse_chat_turns(MULTI_TURN)
        n_asst = sum(1 for t in turns if t.role == "assistant")
        self.assertGreater(n_asst, 1)
        ids, keep = labels(MULTI_TURN, self.tokenizer, self.eos)
        self.assertEqual(ids.count(self.eos), n_asst)
        for index, token in enumerate(ids):
            if token == self.eos:
                self.assertTrue(keep[index], "tur-başı EOS loss içinde olmalı")
        # İlk EOS belgenin sonunda DEĞİL (ilk assistant turundan sonra).
        first_eos = ids.index(self.eos)
        self.assertLess(first_eos, len(ids) - 1)

    def test_eos_positions_match_assistant_turns(self):
        text = MULTI_TURN
        positions = chat_format.assistant_eos_positions(text, self.tokenizer)
        n_asst = sum(1 for t in chat_format.parse_chat_turns(text) if t.role == "assistant")
        self.assertEqual(len(positions), n_asst)
        self.assertEqual(positions, sorted(positions))

    def test_empty_user_body_is_accepted_and_masked(self):
        text = "Kullanıcı:\nEquinoxAI: Merhaba."
        turns = chat_format.parse_chat_turns(text)
        self.assertEqual(turns[0].body, "")
        _, keep, _, _ = self.check_turn_masks(text)
        self.assertTrue(keep[-1])

    def test_empty_assistant_body_is_accepted_and_prefix_kept(self):
        text = "Kullanıcı: Soru\nEquinoxAI:"
        turns = chat_format.parse_chat_turns(text)
        self.assertEqual(turns[1].body, "")
        ids, keep, offsets, _ = self.check_turn_masks(text)
        # Cevap gövdesi boş olsa da "EquinoxAI:" etiketi loss içinde kalmalı.
        tag_start = text.index("EquinoxAI")
        inside = indices_inside(offsets, tag_start, len(text))
        self.assertTrue(inside)
        for index in inside:
            self.assertTrue(keep[index])
        self.assertEqual(ids[-1], self.eos)
        self.assertTrue(keep[-1])

    def test_equinoxai_word_in_user_body_is_masked(self):
        text = ("Kullanıcı: EquinoxAI kimsin?\n"
                "EquinoxAI: Ben EquinoxAI'yım, bir asistanım.")
        _, keep, offsets, turns = self.check_turn_masks(text)
        start = text.index("EquinoxAI")  # ilk geçiş kullanıcı gövdesinde
        end = start + len("EquinoxAI")
        inside = indices_inside(offsets, start, end)
        self.assertTrue(inside, "kullanıcı gövdesindeki kelime tokenize edilemedi")
        self.assertTrue(all(not keep[index] for index in inside))
        # İkinci geçiş assistant gövdesinde ve loss içinde.
        # Prefix (EquinoxAI:) masked, body EquinoxAI kept.
        body_start = text.index("Ben")
        third = text.index("EquinoxAI", body_start)
        inside_assistant = indices_inside(offsets, third, third + len("EquinoxAI"))
        self.assertTrue(inside_assistant)
        self.assertTrue(all(keep[index] for index in inside_assistant))

    def test_kullanici_word_in_assistant_body_is_kept(self):
        text = ("Kullanıcı: Rolünü açıkla.\n"
                "EquinoxAI: Kullanıcı mesajını okur ve yanıtlarım. Kullanıcı benim içindir.")
        _, keep, offsets, _ = self.check_turn_masks(text)
        second = text.index("Kullanıcı", text.index("\n"))
        inside = indices_inside(offsets, second, second + len("Kullanıcı"))
        self.assertTrue(inside)
        self.assertTrue(all(keep[index] for index in inside))

    def test_wiki_style_plain_text_fully_kept(self):
        text = ("Ankara Türkiye'nin başkentidir ve İç Anadolu Bölgesi'nde yer alır. "
                "Su iki hidrojen ve bir oksijen atomundan oluşur.")
        self.assertFalse(chat_format.is_chat_text(text))
        ids, keep = document_labels(text, self.tokenizer, self.eos)
        self.assertEqual(len(keep), len(ids))
        self.assertTrue(all(keep[:-1]))
        self.assertEqual(ids[-1], self.eos)
        self.assertTrue(keep[-1])

    def test_plain_text_word_pair_not_treated_as_chat(self):
        text = "Kullanıcı ve EquinoxAI iki kelimedir, bir diyalog değildir."
        self.assertFalse(chat_format.is_chat_text(text))
        ids, keep = document_labels(text, self.tokenizer, self.eos)
        self.assertEqual(len(ids), len(keep_all(text, self.tokenizer)) + 1)
        self.assertTrue(all(keep))

    def test_metadata_words_in_plain_text_are_kept(self):
        text = ("Kaynak: Python Software Foundation. Lisans: PSF License 2.0. "
                "URL: https://docs.python.org/3/\n\n"
                "Bu belge normal causal-LM metnidir; başlık bilgisi loss'a girer.")
        self.assertFalse(chat_format.is_chat_text(text))
        _, keep = document_labels(text, self.tokenizer, self.eos)
        self.assertTrue(all(keep), "düz metindeki Kaynak:/Lisans:/URL: maskelenmemeli")

    def test_python_and_math_documents_fully_kept(self):
        for text in (
            "def topla(a, b):\n    return a + b\n\nprint(topla(2, 3))",
            "Bir üçgenin iç açıları toplamı 180 derecedir. 2 + 2 = 4 eder.",
        ):
            with self.subTest(text=text[:20]):
                self.assertFalse(chat_format.is_chat_text(text))
                ids, keep = document_labels(text, self.tokenizer, self.eos)
                self.assertEqual(ids[-1], self.eos)
                self.assertTrue(all(keep), f"düz metin maskelendi: {text[:30]!r}")

    def test_eos_is_appended_once_and_kept(self):
        ids, keep = labels(SINGLE_TURN, self.tokenizer, self.eos)
        self.assertEqual(ids.count(self.eos), 1)
        self.assertEqual(ids[-1], self.eos)
        self.assertTrue(keep[-1])
        # EOS'suz çağrı yeni token eklemez.
        ids_without, keep_without = chat_format.chat_token_labels(
            MULTI_TURN, self.tokenizer, None)
        self.assertNotIn(self.eos, ids_without)
        self.assertEqual(len(ids_without), len(keep_without))

    def test_unparseable_chat_is_rejected_not_treated_as_plain_text(self):
        cases = (
            "EquinoxAI: Cevap önce geliyor.\nKullanıcı: Soru sonra.",
            "Kullanıcı: Bir.\nKullanıcı: İki.",
            "Kullanıcı: Soru\nEquinoxAI: Cevap\nEquinoxAI: İkinci cevap",
        )
        for text in cases:
            with self.subTest(text=text[:30]):
                self.assertTrue(chat_format.is_chat_text(text))
                with self.assertRaises(chat_format.ChatFormatError):
                    chat_format.parse_chat_turns(text)
                with self.assertRaises(chat_format.ChatFormatError):
                    chat_format.document_token_labels(text, self.tokenizer, self.eos)


def keep_all(text, tokenizer):
    return [True] * len(tokenizer.encode(text))


class BatchSafety(unittest.TestCase):
    """Kare maske, padding ve tamamen maskeli batch davranışı."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = chat_format.eos_token_id(cls.tokenizer)
        cls.temp = Path(tempfile.mkdtemp(prefix="p1_masking_", dir=TEST_HOME))

    def test_padding_positions_are_excluded_from_loss(self):
        logits = torch.randn(1, 5, config.VOCAB_SIZE)
        targets = torch.tensor([[5, 6, 7, 0, 0]])  # son iki konum padding
        mask = torch.tensor([[True, True, True, False, False]])
        loss, correct, count = evaluate.batch_metrics(logits, targets, valid_mask=mask)
        self.assertEqual(count, 3)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertLessEqual(correct, count)
        # Yalnızca gerçek tokenlar üzerinden hesaplanan kayıp ile aynı olmalı.
        manual = torch.nn.functional.cross_entropy(
            logits[:, :3].float().reshape(-1, config.VOCAB_SIZE),
            targets[:, :3].reshape(-1), reduction="sum").item()
        self.assertAlmostEqual(loss, manual, places=5)

    def test_fully_masked_batch_returns_zero_without_nan(self):
        logits = torch.randn(2, 4, config.VOCAB_SIZE)
        targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        mask = torch.zeros_like(targets, dtype=torch.bool)
        loss, correct, count = evaluate.batch_metrics(logits, targets, valid_mask=mask)
        self.assertEqual((loss, correct, count), (0.0, 0, 0))

    def make_dataset(self, name, docs, seq_len=64):
        return CategoryDataset({"qa_chat": {"documents": docs}}, self.tokenizer, seq_len,
                               seed=7, validation_fraction=0.1,
                               cache_dir=self.temp / name, manifest_dir=self.temp,
                               eos_token_id=self.eos)

    def test_window_mask_is_shifted_with_targets(self):
        text = MULTI_TURN
        ds = self.make_dataset("shift", [{"text": text, "title": "t", "split": "train"}])
        doc = ds.train["qa_chat"][0]
        tokens = doc.tokens()
        stored_mask = doc.masks()
        expected_ids, expected_keep = labels(text, self.tokenizer, self.eos)
        self.assertEqual(tokens.tolist(), expected_ids)
        self.assertEqual(stored_mask.tolist(), [int(flag) for flag in expected_keep])
        window, window_mask = ds._sample_window(
            [doc], random.Random(0), end_at_boundary=True, with_mask=True)
        self.assertEqual(window.tolist(), expected_ids[-len(window):])
        self.assertEqual(window_mask.tolist(), [int(f) for f in expected_keep[-len(window_mask):]])
        x, y, mask = ds.sample_batch_masked("train", 2, torch.device("cpu"),
                                            pin_memory=False)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(mask.shape, y.shape)
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
        # Kaydırılmış maske hedefle aynı konumlarda.
        self.assertTrue(bool(mask.any(dim=1).all()))
        self.assertEqual(int((y[0] == self.eos).sum()), int((mask[0] & (y[0] == self.eos)).sum()))

    def test_same_text_with_conflicting_split_hints_is_rejected(self):
        # Aynı metin iki split'e dağıtılamaz: içerik düzeyinde split kuralı
        # gereği grup birleşir ve çelişen ipuçları açık hata üretir.
        text = MULTI_TURN
        with self.assertRaises(ValueError):
            self.make_dataset("splits", [
                {"text": text, "title": "aynı metin train", "split": "train"},
                {"text": text, "title": "aynı metin validation", "split": "validation"},
            ])

    def test_masks_are_identical_for_same_text_across_datasets(self):
        text = MULTI_TURN
        first = self.make_dataset("mask_a", [
            {"text": text, "title": "a", "split": "train"}])
        second = self.make_dataset("mask_b", [
            {"text": text, "title": "b", "split": "train"}])
        train_mask = first.train["qa_chat"][0].masks().tolist()
        other_mask = second.train["qa_chat"][0].masks().tolist()
        self.assertEqual(train_mask, other_mask)
        self.assertIn(1, train_mask)
        self.assertIn(0, train_mask)
        self.assertTrue(torch.equal(first.train["qa_chat"][0].tokens(),
                                    second.train["qa_chat"][0].tokens()))

    def test_unparseable_chat_document_is_rejected_by_dataset(self):
        ds = self.make_dataset("reject", [
            {"text": "EquinoxAI: Cevap.\nKullanıcı: Soru.", "title": "bozuk",
             "split": "train"},
            {"text": SINGLE_TURN, "title": "sağlam", "split": "train"},
        ])
        self.assertEqual(ds.invalid_documents, 1)
        groups = [doc for doc in ds.train["qa_chat"]]
        self.assertEqual(len(groups), 1)
        # Reddedilen belge sessizce düz metin olarak eklenmedi.
        tokens = groups[0].tokens().tolist()
        self.assertEqual(tokens, labels(SINGLE_TURN, self.tokenizer, self.eos)[0])

    def test_manifest_chat_masks_keep_answer_tokens(self):
        """Gerçek dataset.json'da sohbet belgeleri hem 0 hem 1 içerir."""
        temp = Path(tempfile.mkdtemp(prefix="p1_manifest_", dir=TEST_HOME))
        ds = CategoryDataset.from_json(
            TRAINING / "dataset.json", self.tokenizer, 256, seed=42,
            validation_fraction=0.1, cache_dir=temp,
            eos_token_id=self.eos)
        checked = 0
        for split_docs in (ds.train["qa_chat"], ds.validation["qa_chat"]):
            for doc in split_docs[:10]:
                mask = doc.masks()
                tokens = doc.tokens()
                with self.subTest(group=doc.group):
                    self.assertEqual(len(mask), len(tokens))
                    self.assertGreater(int(mask.sum()), 0)
                    self.assertLess(int(mask.sum()), len(mask))
                    self.assertEqual(int(tokens[-1]), self.eos)
                    self.assertEqual(int(mask[-1]), 1)
                checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
