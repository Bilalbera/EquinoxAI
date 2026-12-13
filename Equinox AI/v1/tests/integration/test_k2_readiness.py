"""K2 hazırlık doğrulama testleri (gerçek manifest, salt okunur).

Kapsam:
  * QA hazırlık setinin manifestten yalnızca bir kez yüklenmesi
  * QA rol sırası, zorunlu alanlar, boş mesaj ve tekrar kontrolü
  * QA setinin yalnızca train tarafına sabitlenmesi
  * introduction.html içeriğinin birebir aynı olmadığının kanıtlanması
  * kategori ağırlıklarının toplamı ve token dağılımına uygunluğu
  * eğitim örnekleme oranlarının ölçülmesi
  * validation doğal dağılımı ve sabit pencereler
  * train/validation sızıntısı
  * model parametre sayısının değişmemesi

Hiçbir eğitim başlatılmaz, checkpoint okunmaz/yazılmaz, veri değiştirilmez.
"""

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import audit_k2  # noqa: E402
from chat_format import document_token_labels  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

MANIFEST = ROOT / "training" / "dataset.json"
QA_PREP = ROOT / "training" / "k2_prep" / "qa_chat_k2_dialogues.jsonl"
QA_DATA = ROOT / "training" / "data" / "qa_chat" / "k2_qa_dialogues.jsonl"
EXPECTED_PARAMETERS = 145_930_752

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class K2Readiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = EquinoxaiTokenizer()
        cls.eos = cls.tokenizer.tokenizer.token_to_id(" ")
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
        cls.cache = Path(tempfile.mkdtemp(prefix="k2_readiness_"))
        cls.dataset = CategoryDataset.from_json(
            MANIFEST, cls.tokenizer, config.MAX_SEQ_LEN,
            seed=getattr(config, "DATASET_SEED", 42),
            validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
            cache_dir=cls.cache, eos_token_id=cls.eos,
        )
        cls.qa_rows = [json.loads(line) for line in
                       QA_DATA.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    # 1) Manifest entegrasyonu ------------------------------------------
    def test_qa_file_is_listed_exactly_once(self):
        paths = [item["path"] for entry in self.manifest["categories"].values()
                 for item in entry.get("documents", [])]
        matches = [path for path in paths if Path(path).name == QA_DATA.name]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0], "data/qa_chat/k2_qa_dialogues.jsonl")
        self.assertIn("qa_chat", self.manifest["categories"])

    def test_qa_entry_metadata_and_count(self):
        entry = [item for item in self.manifest["categories"]["qa_chat"]["documents"]
                 if Path(item["path"]).name == QA_DATA.name][0]
        self.assertEqual(entry["document_count"], len(self.qa_rows))
        self.assertEqual(entry["document_count"], 45)
        self.assertEqual(entry["split"], "train")
        self.assertEqual(entry["provenance"], "k2_prep/qa_chat_k2_dialogues.jsonl")
        self.assertIn("license", entry)

    def test_qa_prep_source_is_preserved(self):
        self.assertEqual(sha256(QA_PREP), sha256(QA_DATA))

    def test_dataset_uses_qa_rows_once(self):
        # K3 sohbet verisi (55 train + 8 validation) eklendikten sonraki sayılar;
        # her belge bir kez sayılır (duplicate_sources = 0).
        summary = self.dataset.summary()
        # P0-2: eksik assistant yanıtlı qa_chat_01 kaydı karantinaya alındı.
        self.assertEqual(summary["train_documents"]["qa_chat"], 73 + 55)
        self.assertEqual(summary["validation_documents"]["qa_chat"], 3 + 8)
        self.assertEqual(summary["duplicate_sources"], 0)
        self.assertEqual(summary["invalid_documents"], 0)

    # 2) QA içerik kontrolü ---------------------------------------------
    def test_qa_rows_have_required_fields(self):
        for row in self.qa_rows:
            for field in ("id", "title", "source_type", "based_on", "text"):
                self.assertIn(field, row)
            self.assertIsInstance(row["based_on"], list)
            self.assertTrue(row["based_on"], row["id"])
        self.assertEqual(len({row["id"] for row in self.qa_rows}), len(self.qa_rows))

    def test_qa_roles_alternate_and_start_with_user(self):
        empty = 0
        for row in self.qa_rows:
            lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
            self.assertTrue(lines)
            expected = "Kullanıcı:"
            for line in lines:
                self.assertTrue(line.startswith(expected), f"{row['id']}: {line[:40]}")
                message = line.split(":", 1)[1].strip()
                if not message:
                    empty += 1
                expected = "EquinoxAI:" if expected == "Kullanıcı:" else "Kullanıcı:"
        self.assertEqual(empty, 0)

    def test_qa_dialogues_are_unique_and_turkish(self):
        texts = [audit_k2.normalize(row["text"]) for row in self.qa_rows]
        self.assertEqual(len(texts), len(set(texts)))
        joined = "\n".join(row["text"] for row in self.qa_rows)
        self.assertTrue(any(ch in joined for ch in "çğıöşüÇĞİÖŞÜ"))
        self.assertNotIn("\ufffd", joined)

    def test_qa_documents_fit_context_or_are_windowing_safe(self):
        lengths = []
        for row in self.qa_rows:
            ids = list(self.tokenizer.encode(row["text"]))
            lengths.append(len(ids) + 1)
            self.assertLess(len(ids), 20_000)
        self.assertLessEqual(max(lengths), config.MAX_SEQ_LEN)
        self.assertGreater(min(lengths), 10)

    def test_qa_is_train_only(self):
        manifest_titles = {row["title"] for row in self.qa_rows}
        train_groups = {doc.group for doc in self.dataset.train["qa_chat"]}
        validation_groups = {doc.group for doc in self.dataset.validation["qa_chat"]}
        # Grup anahtarı başlık tabanlıdır.
        for title in manifest_titles:
            self.assertIn(f"title:qa_chat:{title.casefold()}", train_groups)
            self.assertNotIn(f"title:qa_chat:{title.casefold()}", validation_groups)

    # 3) introduction.html karşılaştırması ------------------------------
    def test_introduction_documents_are_not_identical(self):
        base = ROOT / "training" / "data" / "coding_programming"

        def rows(path):
            return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()]

        def parts(text):
            blocks = [audit_k2.normalize(part) for part in text.split("\n\n")]
            return [b for b in blocks if b and not b.startswith(("#", "> Kaynak:"))
                    and len(b) >= 40]

        old = [row for row in rows(base / "coding_python_01.jsonl")
               if "gayri resmi" in (row.get("title") or "")][0]["text"]
        chunks = [row["text"] for row in rows(base / "coding_python_advanced.jsonl")
                  if (row.get("topic") or "").startswith("Python'e giriş ve gayri resmî anlatım")]

        def body(text):
            return "\n".join(line for line in text.splitlines()
                             if not line.strip().startswith(("Kaynak:", "> Kaynak:")))

        def paragraphs(text):
            return [audit_k2.normalize(part) for part in text.split("\n\n")
                    if audit_k2.normalize(part)]

        old_body = audit_k2.normalize(body(old))
        chunk_body = audit_k2.normalize("\n".join(body(chunk) for chunk in chunks))
        self.assertNotEqual(old_body, chunk_body)
        old_paras = set(paragraphs(body(old)))
        chunk_paras = set(paragraphs("\n".join(body(chunk) for chunk in chunks)))
        shared = old_paras & chunk_paras
        self.assertGreater(len(shared), 0)
        # Her iki tarafta da yalnızca birinde bulunan içerik vardır; bu yüzden
        # birebir olmayan belgeler otomatik silinmedi.
        self.assertTrue(old_paras - chunk_paras)
        self.assertTrue(chunk_paras - old_paras)

    def test_no_exact_duplicate_documents_in_corpus(self):
        docs = []
        for path in sorted((ROOT / "training" / "data").rglob("*.jsonl")):
            rows, broken = audit_k2.read_rows(path)
            self.assertEqual(broken, [], str(path))
            docs += [(path.parent.name, path.name, row) for row in rows]
        report = audit_k2.duplicates(docs)
        self.assertEqual(report["exact_normalized"]["groups"], 0)
        self.assertEqual(report["loose_formatting_insensitive"]["groups"], 0)

    # 4) Ağırlıklar ve örnekleme ----------------------------------------
    def test_weights_sum_to_one_and_cover_categories(self):
        weights = config.TRAIN_CATEGORY_WEIGHTS
        self.assertEqual(set(weights), set(self.dataset.train))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertTrue(all(value > 0 for value in weights.values()))

    def test_weights_match_sqrt_token_distribution(self):
        # V5: sqrt-token ağırlıkları V5 train JSONL dosyalarından hesapla
        # weight_i = sqrt(token_count_i) / sum(sqrt(token_count_all))
        # Token sayları raw JSONL dosyalarından len(tokenizer.encode(text)) ile alınır
        import torch
        from tokenizer import EquinoxaiTokenizer
        tok = EquinoxaiTokenizer()

        # Sadece kategori dosyalarını işle; train.jsonl ve val.jsonl hariç
        tokens = {}
        data_dir = Path(__file__).resolve().parents[2] / "training" / "data_v5"
        for cat_file in sorted(data_dir.glob("*.jsonl")):
            # train.jsonl ve val.jsonl hariç kategori dosyalarını al
            if cat_file.name in ("train.jsonl", "val.jsonl"):
                continue
            cat = cat_file.stem
            total = 0
            with open(cat_file, 'r', encoding='utf-8') as f:
                for line in f:
                    doc = json.loads(line.strip())
                    total += len(tok.encode(doc["text"]))
            tokens[cat] = total

        roots = {name: math.sqrt(value) for name, value in tokens.items()}
        total = sum(roots.values())
        for name, weight in config.TRAIN_CATEGORY_WEIGHTS.items():
            self.assertAlmostEqual(weight, roots[name] / total, delta=2e-3, msg=name)

    def test_training_sampling_follows_weights(self):
        dataset = self.dataset
        dataset.reset_sampling_counts()
        draws = 5000
        batch = 100
        for _ in range(draws // batch):
            dataset.sample_batch("train", batch, torch.device("cpu"),
                                 config.TRAIN_CATEGORY_WEIGHTS)
        summary = dataset.sampling_summary()
        self.assertEqual(summary["total_sequences"], draws)
        for name, expected in config.TRAIN_CATEGORY_WEIGHTS.items():
            share = summary["shares"].get(name, 0.0)
            self.assertAlmostEqual(share, expected, delta=0.03, msg=name)
        dataset.reset_sampling_counts()

    def test_invalid_weights_are_rejected_on_real_dataset(self):
        for weights in ({"unknown": 1}, {"qa_chat": -1}, {"qa_chat": float("nan")},
                        {name: 0 for name in self.dataset.train}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.dataset.sample_batch("train", 1, torch.device("cpu"), weights)

    def test_validation_keeps_natural_distribution(self):
        plan = self.dataset.validation_plan(1400)
        counts = {name: 0 for name in self.dataset.validation}
        for name in plan:
            counts[name] += 1
        names = [name for name, docs in self.dataset.validation.items() if docs]
        self.assertEqual(len(plan), 1400)
        # Ağırlıklı eğitim dağılımından farklı olarak validation eşit dağılır.
        for name, count in counts.items():
            self.assertAlmostEqual(count / 1400, 1 / len(names), delta=0.05, msg=name)
        # Kategori ağırlıkları validation'a uygulanamaz.
        with self.assertRaises(ValueError):
            self.dataset.sample_batch("validation", 1, torch.device("cpu"),
                                      config.TRAIN_CATEGORY_WEIGHTS)

    def test_validation_windows_are_fixed(self):
        first = self.dataset.validation_windows(10, 2)
        self.dataset.sample_batch("train", 8, torch.device("cpu"),
                                  config.TRAIN_CATEGORY_WEIGHTS)
        second = self.dataset.validation_windows(10, 2)
        self.assertEqual(len(first), 10)
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left, right))
        per_category = self.dataset.validation_windows(3, 1, category="qa_chat")
        self.assertTrue(torch.equal(per_category[0],
                                    self.dataset.validation_windows(3, 1, category="qa_chat")[0]))

    # 5) Bölme ve model --------------------------------------------------
    def test_no_train_validation_leakage(self):
        for category in self.dataset.train:
            train_groups = {doc.group for doc in self.dataset.train[category]}
            validation_groups = {doc.group for doc in self.dataset.validation[category]}
            self.assertEqual(train_groups & validation_groups, set(), category)
            self.assertTrue(self.dataset.train[category], category)
            self.assertTrue(self.dataset.validation[category], category)

    def test_corpus_totals_after_integration(self):
        summary = self.dataset.summary()
        train_docs = sum(summary["train_documents"].values())
        validation_docs = sum(summary["validation_documents"].values())
        # K3 sohbet verisi dahil: 872 -> 935; P0-2 karantinası (-1) -> 934.
        self.assertEqual(train_docs + validation_docs, 827 + 45 + 55 + 8 - 1)
        tokens = (sum(summary["train_tokens"].values())
                  + sum(summary["validation_tokens"].values()))
        # Tur-başı EOS onarımı: çok turlu sohbet belgelerinde assistant
        # turlarının gövdesinden sonra EOS eklendi. Bu, belge-sonu EOS'larına
        # ek olarak 337 yeni EOS token'ı ekler (476 assistant turu - 139 belge).
        # Önceki toplam 1.590.157 idi.
        self.assertEqual(tokens, 1_488_926)

    def test_model_parameter_count_unchanged(self):
        model = EquinoxAI(gradient_checkpointing=False)
        self.assertEqual(sum(p.numel() for p in model.parameters()), EXPECTED_PARAMETERS)

    # 6) Tekilleştirme, scheduler ve checkpoint formatı -------------------
    def test_coding_dedupe_preserves_unique_content_and_split(self):
        base = ROOT / "training" / "data" / "coding_programming"
        backup = ROOT / "training" / "k2_prep" / "backup_before_dedupe"
        self.assertTrue(backup.is_dir(), "dedupe yedeği bulunamadı")

        def read(path):
            return [json.loads(line) for line in
                    path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

        def parts(text):
            blocks = [audit_k2.normalize(part) for part in text.split("\n\n")]
            return [b for b in blocks if b and not b.startswith(("#", "> Kaynak:"))
                    and len(b) >= 40]

        canonical = {paragraph for row in read(base / "coding_python_advanced.jsonl")
                     for paragraph in parts(row["text"])}
        removed = 0
        for name in ("coding_python_01.jsonl", "coding_python_02.jsonl",
                     "coding_python_03.jsonl"):
            old = {row.get("title"): row["text"] for row in read(backup / name)}
            new = {row.get("title"): row["text"] for row in read(base / name)}
            self.assertEqual(set(old), set(new))
            for title, text in old.items():
                kept = parts(new[title])
                self.assertTrue(kept, f"belge boşaltıldı: {title}")
                # Başlık blokları korunur (kod içindeki yorum satırları sayılmaz).
                self.assertEqual(sum(1 for part in text.split("\n\n")
                                     if part.strip().startswith("#")),
                                 sum(1 for part in new[title].split("\n\n")
                                     if part.strip().startswith("#")), title)
                from collections import Counter
                for paragraph, count in (Counter(parts(text)) - Counter(kept)).items():
                    removed += count
                    self.assertIn(paragraph, canonical, f"benzersiz içerik silindi: {title}")

        self.assertEqual(removed, 437)
        self.assertEqual(len(self.dataset.train["coding_programming"]), 34)
        self.assertEqual(len(self.dataset.validation["coding_programming"]), 5)
        coding_rows = [row for name in ("coding_python_01.jsonl", "coding_python_02.jsonl",
                                        "coding_python_03.jsonl",
                                        "coding_python_advanced.jsonl")
                       for row in read(base / name)]
        validation_rows = [row for row in coding_rows
                           if row.get("split") == "validation"]
        self.assertEqual(len(validation_rows), 5)
        self.assertTrue(all("gayri resm" in row["title"]
                            or "Sanal ortamlar" in row["title"]
                            for row in validation_rows))

    def test_scheduler_matches_planned_horizon(self):
        """Cosine horizon planlanan adım bütçesine eşit olmalı (aşama bağımsız).

        Önceden 2500 sabitine bağlıydı; K3 aşamasında bütçe 2000'e indi. Sabit
        sayı yerine iki değişmez kontrol edilir: horizon = planlanan adım ve
        warmup horizon'dan küçük. LR eğrisinin şekli aşağıda aynen doğrulanır.
        """
        import train as train_module

        self.assertEqual(config.SCHEDULER_TOTAL_STEPS, config.TRAIN_STEPS)
        self.assertEqual(config.FIRST_STAGE_STEPS, config.TRAIN_STEPS)
        self.assertLess(config.WARMUP_STEPS, config.SCHEDULER_TOTAL_STEPS)
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
        scheduler = train_module.create_scheduler(optimizer,
                                                  config.SCHEDULER_TOTAL_STEPS)
        lrs = []
        for _ in range(config.SCHEDULER_TOTAL_STEPS):
            lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(lrs[config.WARMUP_STEPS - 1], config.LEARNING_RATE)
        self.assertEqual(max(lrs), config.LEARNING_RATE)
        self.assertLess(lrs[-1], 1e-6)
        self.assertTrue(all(lrs[i] >= lrs[i + 1]
                            for i in range(config.WARMUP_STEPS, len(lrs) - 1)))
        self.assertEqual(scheduler.last_epoch, config.SCHEDULER_TOTAL_STEPS)

    def test_checkpoint_format_includes_macro_fields(self):
        import train as train_module

        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
        scheduler = train_module.create_scheduler(optimizer, 2500)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            train_module.save_checkpoint(
                path, model, optimizer, scheduler, scaler, 10, 1.5, 0,
                macro_val_loss=1.2, best_macro_val_loss=1.1)
            state = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("model", "optimizer", "scheduler", "step", "best_val_loss",
                    "macro_val_loss", "best_macro_val_loss", "config"):
            self.assertIn(key, state)
        self.assertAlmostEqual(state["macro_val_loss"], 1.2)
        self.assertAlmostEqual(state["best_macro_val_loss"], 1.1)

if __name__ == "__main__":
    unittest.main(verbosity=2)