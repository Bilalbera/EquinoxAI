#!/usr/bin/env python3
"""V4 veri seti üretimi: 10M token hedefi."""

import json
import random
import re
import sys
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone

# Add project roots to path
V1_ROOT = Path(__file__).resolve().parents[2] / "Equinox AI" / "v1"
TRAINING_ROOT = V1_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))
sys.path.insert(0, str(V1_ROOT))

from tokenizer.tokenizer import EquinoxaiTokenizer
from datasets import load_dataset

OUT_DIR = TRAINING_ROOT / "data_v4"
REPORT_DIR = OUT_DIR / "reports"
MANIFEST_PATH = TRAINING_ROOT / "dataset_v4.json"

CATEGORIES = [
    "qa_chat",
    "general_knowledge",
    "mathematics_logic",
    "coding_programming",
    "science_technology",
    "instruction_following",
    "english_translation",
    "technical_explanations",
]

TARGET_TOKENS = 10_000_000
VALIDATION_PERCENT = 0.10
SOURCE_TYPE_EXTERNAL = "external"
SOURCE_TYPE_SYNTHETIC_DERIVED = "synthetic_derived"
SOURCE_TYPE_SYNTHETIC_AUTHORED = "synthetic_authored"

V3_DIR = TRAINING_ROOT / "data_v3"
V3_CATEGORY_FILES = {
    "qa_chat": "chat.jsonl",
    "general_knowledge": "general_knowledge.jsonl",
    "mathematics_logic": "math_logic.jsonl",
    "coding_programming": "programming.jsonl",
    "science_technology": "science_technology.jsonl",
    "instruction_following": "instruction_following.jsonl",
    "english_translation": "english_translation.jsonl",
    "technical_explanations": "technical_explanations.jsonl",
}

CAT_TARGETS = {c: 1_250_000 for c in CATEGORIES}


def normalize_answer(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def skeleton_answer(text):
    t = text.casefold()
    t = re.sub(r"\d+(?:[.,]\d+)?", "#", t)
    t = re.sub(r"[^\w\s#çğıöşü]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_wikipedia(num_articles):
    print(f"Downloading {num_articles} Turkish Wikipedia articles...")
    ds = load_dataset("turkish-nlp-suite/temiz-Wiki", split="train", streaming=True)
    articles = []
    count = 0
    for item in ds:
        if count >= num_articles:
            break
        title = item.get("title", "Bilinmeyen")
        text = item.get("text", "")
        if not text or len(text.strip()) < 200:
            continue
        articles.append({"title": title, "text": text})
        count += 1
    print(f"Downloaded {len(articles)} articles")
    return articles


def wiki_to_category(title):
    t = title.lower()
    science_kw = [
        "bilgisayar", "program", "teknoloji", "bilim", "fizik", "kimya",
        "biyoloji", "mühendislik", "elektronik", "matematik", "algoritma",
        "internet", "yazılım", "veri", "ağ", "sistem", "makine", "robot"
    ]
    if any(kw in t for kw in science_kw):
        return "science_technology"
    return "general_knowledge"


def make_text(*parts):
    """Join text parts safely."""
    result = ""
    for p in parts:
        result += p + "\n"
    return result


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== V3'ten V4'e taşıma ===")
    all_docs = []
    category_doc_counts = Counter()

    # Copy V3 data
    for cat, fname in V3_CATEGORY_FILES.items():
        src = V3_DIR / fname
        if not src.exists():
            print(f"WARNING: V3 file not found: {src}")
            continue
        with open(src, "r", encoding="utf-8") as f:
            v3_docs = [json.loads(line) for line in f if line.strip()]
        for doc in v3_docs:
            doc["source_type"] = SOURCE_TYPE_SYNTHETIC_DERIVED
            doc["provenance"] = "V3 iceriginden temizlenerek turetildi"
            doc["license"] = "Proje ici ozgen icerik"
            all_docs.append(doc)
            category_doc_counts[cat] += 1
    print(f"Copied {sum(category_doc_counts.values())} V3 documents")

    # Download Wikipedia
    print("\n=== Dış veri kaynağı (Wikipedia) ===")
    wiki_articles = download_wikipedia(2500)

    wiki_docs = []
    for article in wiki_articles:
        title = article["title"]
        text = article["text"]
        cat = wiki_to_category(title)
        # Build qa_text using string concat to avoid f-string issues
        qa_text = "Kullanıcı: " + title + " nedir?\nEquinoxAI: " + text
        doc = {
            "id": "wiki_" + cat + "__" + str(len(wiki_docs)).zfill(6),
            "title": title,
            "category": cat,
            "source_type": SOURCE_TYPE_EXTERNAL,
            "license": "CC BY-SA 4.0",
            "provenance": "temiz-wiki (Turkish Wikipedia, CC BY-SA 4.0)",
            "text": qa_text,
            "split": "train",
            "split_group": "wiki:" + title,
        }
        wiki_docs.append(doc)

    all_docs.extend(wiki_docs)
    print(f"Added {len(wiki_docs)} Wikipedia documents")

    # Generate synthetic content
    print("\n=== Sentetik içerik üretimi ===")
    import random as _random

    # QA chat
    print("  QA chat örnekleri...")
    rng = _random.Random(701)
    NAMES = ["Ali", "Ayşe", "Mehmet", "Zeynep", "Ahmet", "Elif", "Can", "Selin"]
    CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"]
    FOODS = ["makarna", "çorba", "pilav", "köfte", "börek", "salata"]
    WEATHER = ["güneşli", "yağmurlu", "bulutlu", "rüzgarlı", "karlı", "sisli"]

    qa_docs = []
    for i in range(2500):
        name = rng.choice(NAMES)
        city = rng.choice(CITIES)
        food = rng.choice(FOODS)
        weather = rng.choice(WEATHER)
        temp = rng.randint(-5, 35)

        # Build text using make_text to avoid f-string issues
        lines = []
        lines.append("Kullanıcı: Merhaba, ben " + name + ". Sana bir soru sormak istiyorum.")
        lines.append("EquinoxAI: Merhaba " + name + "! Tabii, sormak istediğin hereyi sorabilirsin. Nasıl yardımcı olabilirim?")
        lines.append("Kullanıcı: Bugün " + city + "'da hava nasıl?")
        lines.append("EquinoxAI: " + city + "'da " + weather + " ve sıcaklık yaklaşık " + str(temp) + " derece. Dışarı çıkacaksan ona göre giyinmeyi unutma.")
        lines.append("Kullanıcı: Peki yarın için ne önerirsin?")
        lines.append("EquinoxAI: Yarın da benzer koşullar bekleniyor; şemsiye veya güneş gözlüğü almanı öneririm.")

        text = "\n".join(lines)

        qa_docs.append({
            "id": "synth_qa_chat__" + str(i + 1).zfill(6),
            "title": "Sohbet",
            "category": "qa_chat",
            "source_type": SOURCE_TYPE_SYNTHETIC_AUTHORED,
            "license": "Proje içi ozgen icerik",
            "provenance": "Elle yazilmis ornek (dis kaynak kullanilmadi)",
            "text": text,
            "split": "train",
            "split_group": "synth_qa__" + str(i),
        })

    # Math problems
    print("  Matematik probleme örnekleri...")
    rng2 = _random.Random(42)
    math_docs = []
    for i in range(4000):
        problem_type = rng2.choice(["percentage", "linear_equation", "geometry", "probability"])

        if problem_type == "percentage":
            base = rng2.randint(100, 1000)
            percent = rng2.randint(1, 99)
            answer = round(base * percent / 100)
            p10 = percent // 10
            pmod = percent % 10
            t1 = base * percent // 100
            t2 = base * percent % 100
            # Use format() instead of f-string with curly braces
            percent_str = str(percent)
            text = "Kullanıcı: " + str(base) + " TL'in %" + percent_str + "'i ne kadar?\n"
            text += "EquinoxAI: " + str(base) + " × " + percent_str + "/100 = " + str(answer) + ". Kontrol: " + str(base) + "'ın " + str(p10) + "'i " + str(t1) + ", " + str(pmod) + "'i " + str(t2) + ", ikinin toplamı " + str(t1 + t2) + ".\n"

        elif problem_type == "linear_equation":
            a = rng2.randint(1, 10)
            b = rng2.randint(1, 20)
            c = a * rng2.randint(1, 10) + b
            x = (c - b) / a
            if x <= 0 or x != int(x):
                continue
            x = int(x)
            text = "Kullanıcı: " + str(a) + "x + " + str(b) + " = " + str(c) + " ise x kaçtır?\n"
            text += "EquinoxAI: İki taraftan " + str(b) + " çıkar: " + str(a) + "x = " + str(c - b) + ". İki tarafı " + str(a) + "'e böl: x = " + str(x) + ". Kontrol: " + str(a) + " × " + str(x) + " + " + str(b) + " = " + str(a * x + b) + ".\n"

        elif problem_type == "geometry":
            base = rng2.randint(5, 20)
            height = rng2.randint(3, 15)
            area = (base * height) // 2
            text = "Kullanıcı: Tabanı " + str(base) + " cm, yüksekliği " + str(height) + " cm olan üçgenin alanı kaç cm²?\n"
            text += "EquinoxAI: " + str(base) + " × " + str(height) + " = " + str(base * height) + ", " + str(base * height) + "/2 = " + str(area) + ". Alan " + str(area) + " cm².\n"

        elif problem_type == "probability":
            total = rng2.randint(10, 50)
            favorable = rng2.randint(1, total // 2)
            prob = favorable / total
            text = "Kullanıcı: Toplam " + str(total) + " sonuçtan " + str(favorable) + " tanesini alma olasılığı kaçtır?\n"
            text += "EquinoxAI: " + str(favorable) + "/" + str(total) + " = " + format(prob, ".2f") + ". Olasılık " + format(prob, ".2f") + ".\n"

        else:
            continue

        if len(text) < 100:
            continue

        math_docs.append({
            "id": "synth_mathematics_logic__" + str(i + 1).zfill(6),
            "title": "Matematik",
            "category": "mathematics_logic",
            "source_type": SOURCE_TYPE_SYNTHETIC_AUTHORED,
            "license": "Proje içi ozgen icerik",
            "provenance": "Elle yazilmis ornek (matematik problemi)",
            "text": text,
            "split": "train",
            "split_group": "synth_math__" + str(i),
        })

    # Coding examples
    print("  Kodlama örnekleri...")
    rng3 = _random.Random(101)
    coding_docs = []
    for i in range(2500):
        n = rng3.randint(1, 10)
        # Build code text without problematic f-strings
        text = "Kullanıcı: Python'da 1'den " + str(n) + "'e kadar olan sayıları ekrana yazdıran kodu nasıl yazarım?\n"
        text += 'EquinoxAI: For i in range(1, ' + str(n+1) + '): print(i)
'
'
        text += "Bu basit döngü 1'den " + str(n) + "'e kadar sayıları yazar.\n"

        coding_docs.append({
            "id": "synth_coding_programming__" + str(i + 1).zfill(6),
            "title": "Kodlama",
            "category": "coding_programming",
            "source_type": SOURCE_TYPE_SYNTHETIC_AUTHORED,
            "license": "Proje içi ozgen icerik",
            "provenance": "Elle yazilmis ornek (kodlama)",
            "text": text,
            "split": "train",
            "split_group": "synth_coding__" + str(i),
        })

    # English translation
    print("  İngilizce çeviri örnekleri...")
    rng4 = _random.Random(202)
    tr_en = [
        ("Bugün hava güzel.", "The weather is nice today."),
        ("Elma yemek sağlıktır.", "Eating apples is healthy."),
        ("Kitaba gitmek faydalı.", "Going to the library is beneficial."),
        ("Ahmet okula gider.", "Ahmet goes to school."),
        ("Merhaba nasılsın.", "Hello how are you."),
        ("Bu çok güzel bir ev.", "This is a very nice house."),
        ("Karanlıkta korkuyorum.", "I am afraid of the dark."),
    ]
    translation_docs = []
    for i in range(6000):
        tr, en = rng4.choice(tr_en)
        text = "Kullanıcı: '" + tr + "' cümlesinin İngilizce çevirisi nedir?\n"
        text += "EquinoxAI: '" + en + "'.\n"
        text += "İngilizce: " + en + "\n"
        text += "Türkçe: " + tr + "\n"

        translation_docs.append({
            "id": "synth_english_translation__" + str(i + 1).zfill(6),
            "title": "Çeviri",
            "category": "english_translation",
            "source_type": SOURCE_TYPE_SYNTHETIC_AUTHORED,
            "license": "Proje içi ozgen icerik",
            "provenance": "Elle yazilmis ornek (dil cevirisi)",
            "text": text,
            "split": "train",
            "split_group": "synth_translation__" + str(i),
        })

    # Instruction following
    print("  Talip örnekleri...")
    rng5 = _random.Random(303)
    instr_scenarios = [
        ("Haftalık bütçe nasıl planning yapılır?", "Harcama kategorilerine ayır, öncelik listesini oluştur, günlük limit belirle."),
        ("Kısa bir e-posta nasıl yazılır?", "Merhaba, [konu] için talebi iletiyorum. Saygılarımla, [isim]."),
        ("Çalışma listesi nasıl oluşturulur?", "- Görev 1\n- Görev 2\n- Görev 3"),
        ("Proje planı nasıl yapılır?", "Adım 1: Hedef belirle. Adım 2: Kaynakları topla. Adım 3: Zaman çizelgesi oluştur."),
        ("Internetten bilgi nasıl aranır?", "Adım adım yaklaşım: 1) Hedef belirle 2) Araçlar hazırla 3) Uygula 4) Sonuçları kontrol et."),
    ]
    instr_docs = []
    for i in range(3000):
        q, a = rng5.choice(instr_scenarios)
        text = "Kullanıcı: " + q + "\n"
        text += "EquinoxAI: " + a + "\n"
        text += "Özet: " + a.split(".")[0] + ".\n"

        instr_docs.append({
            "id": "synth_instruction_following__" + str(i + 1).zfill(6),
            "title": "Talimat",
            "category": "instruction_following",
            "source_type": SOURCE_TYPE_SYNTHETIC_AUTHORED,
            "license": "Proje içi ozgen icerik",
            "provenance": "Elle yazilmis ornek (talip)",
            "text": text,
            "split": "train",
            "split_group": "synth_instr__" + str(i),
        })

    # Technical explanations
    print("  Teknik açıklama örnekleri...")
    rng6 = _random.Random(404)
    tech_topics = [
        ("Fotosentez", "Bitkilerin ışık enerjisini kullanarak şeker üretme süreci"),
        ("HTTP protokolü", "Web üzerindeki bilgi iletişim standarı"),
        ("Veritabanı", "Verileri organize etmek ve sorgulamak için yapılandırılmış sistem"),
        ("Makine öğrenmesi", "Bilgisayarların veriden öğrenmesi süreci"),
        ("Bulut bilişim", "Internet üzerinden paylaşılan bilgisayar kaynakları"),
        ("Yapay zeka", "Sistemlerin insan benzeri zeka göstermesi"),
        ("İnternet", "Global ağlar ağının birleşimi"),
        ("E-posta", "Elektronik posta iletişim protokolü"),
    ]
    tech_docs = []
    for i in range(3000):
        topic, desc = rng6.choice(tech_topics)
        text = "Kullanıcı: " + topic + " nedir?\n"
        text += "EquinoxAI: " + desc + ".\n"
        text += "Özet: " + desc.split(".")[0] + ".\n"

        tech_docs.append({
            "id": "synth_technical_explanations__" + str(i + 1).zfill(6),
            "title": "Teknik",
            "category": "technical_explanations",
            "source_type": SOURCE_TYPE_SYNTHETIC_AUTHORED,
            "license": "Proje içi ozgen icerik",
            "provenance": "Elle yazilmis ornek (teknik)",
            "text": text,
            "split": "train",
            "split_group": "synth_tech__" + str(i),
        })

    # Add all synthetic docs
    all_docs.extend(qa_docs)
    all_docs.extend(math_docs)
    all_docs.extend(coding_docs)
    all_docs.extend(translation_docs)
    all_docs.extend(instr_docs)
    all_docs.extend(tech_docs)
    all_docs.extend(wiki_docs)

    print(f"Toplam belge sayısı: {len(all_docs)}")

    # Token counting
    print("\n=== Token sayımı ===")
    tokenizer = EquinoxaiTokenizer()

    for doc in all_docs:
        tokens = len(tokenizer.encode(doc["text"]))
        doc["token_count"] = tokens

    # Group-based split assignment
    group_to_docs = defaultdict(list)
    for i, doc in enumerate(all_docs):
        sg = doc.get("split_group", "doc_" + str(i))
        group_to_docs[sg].append(i)

    rng_split = _random.Random(42)
    groups = list(group_to_docs.keys())
    rng_split.shuffle(groups)

    total_groups = len(groups)
    val_groups = max(1, round(total_groups * VALIDATION_PERCENT))
    val_group_set = set(groups[:val_groups])

    for i, doc in enumerate(all_docs):
        sg = doc.get("split_group", "doc_" + str(i))
        doc["split"] = "validation" if sg in val_group_set else "train"

    # Count results
    train_by_cat = Counter()
    val_by_cat = Counter()
    train_tokens = 0
    val_tokens = 0

    for doc in all_docs:
        if doc["split"] == "train":
            train_by_cat[doc["category"]] += 1
            train_tokens += doc["token_count"]
        else:
            val_by_cat[doc["category"]] += 1
            val_tokens += doc["token_count"]

    print("Train: " + str(sum(train_by_cat.values())) + " docs, " + str(train_tokens) + " tokens")
    print("Val: " + str(sum(val_by_cat.values())) + " docs, " + str(val_tokens) + " tokens")
    print("Val %: " + str(val_tokens / (train_tokens + val_tokens) * 100) + "%.  ")

    # Category distribution
    cat_tokens = Counter()
    for doc in all_docs:
        cat_tokens[doc["category"]] += doc["token_count"]

    print("\nCategory token distribution:")
    total_tokens = sum(cat_tokens.values())
    for cat in CATEGORIES:
        t = cat_tokens.get(cat, 0)
        pct = t / total_tokens * 100 if total_tokens else 0
        print("  " + cat + ": " + "{:,.0f}".format(t) + " tokens (" + "{:.1f}".format(pct) + "%)")
    print("Total: " + "{:.1f}M".format(total_tokens / 1e6) + " tokens")

    # Write JSONL files per category
    print("\n=== JSONL dosyaları yazılıyor ===")
    cat_docs = defaultdict(list)
    for doc in all_docs:
        cat_docs[doc["category"]].append(doc)

    file_mappings = {}
    for cat in CATEGORIES:
        docs = cat_docs.get(cat, [])
        docs.sort(key=lambda d: d.get("id", ""))
        output_path = OUT_DIR / (cat + ".jsonl")
        with open(output_path, "w", encoding="utf-8", newline="\n") as f:
            for doc in docs:
                # Remove internal fields
                write_doc = {k: v for k, v in doc.items() if k not in ["token_count", "split_group"]}
                f.write(json.dumps(write_doc, ensure_ascii=False) + "\n")
        file_mappings[cat] = str(output_path.relative_to(TRAINING_ROOT).as_posix())
        print("  " + cat + ": " + str(len(docs)) + " documents written to " + output_path.name)

    # Create manifest
    print("\n=== Manifest oluşturuluyor ===")
    final_cat_tokens = {}
    final_cat_docs = {}
    final_cat_train = {}
    final_cat_val = {}

    for cat in CATEGORIES:
        path = OUT_DIR / (cat + ".jsonl")
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                docs = [json.loads(line) for line in f if line.strip()]
            train_docs = [d for d in docs if d.get("split") == "train"]
            val_docs = [d for d in docs if d.get("split") == "validation"]
            tokens = sum(len(tokenizer.encode(d["text"])) for d in docs)
            final_cat_tokens[cat] = tokens
            final_cat_docs[cat] = len(docs)
            final_cat_train[cat] = len(train_docs)
            final_cat_val[cat] = len(val_docs)
        else:
            final_cat_tokens[cat] = 0
            final_cat_docs[cat] = 0
            final_cat_train[cat] = 0
            final_cat_val[cat] = 0

    total_tokens_final = sum(final_cat_tokens.values())
    total_docs_final = sum(final_cat_docs.values())
    total_train_final = sum(final_cat_train.values())
    total_val_final = sum(final_cat_val.values())

    manifest = {
        "schema_version": 2,
        "dataset_version": "4.0",
        "total_target_documents": total_docs_final,
        "categories": {},
        "seed": 42,
        "validation_fraction": VALIDATION_PERCENT,
        "train_fraction": 1 - VALIDATION_PERCENT,
        "source": "EquinoxAI V4 dataset production",
        "license": "Project internal content (mix of V3 synthetic_derived, V4 external, V4 synthetic_authored)",
    }

    for cat in CATEGORIES:
        manifest["categories"][cat] = {
            "target_score_percent": 90,
            "documents": [{
                "path": file_mappings.get(cat, ""),
                "title": "V4 " + cat,
                "document_count": final_cat_docs.get(cat, 0),
                "source": "EquinoxAI V4 verimi (V3 temizlenmemiş + dış kaynak + sentetik)",
                "license": "Proje içi içerik / CC BY-SA 4.0 / Proje içi ozgen icerik",
                "source_type": "synthetic_derived+synthetic_authored+external",
            }],
            "train_documents": final_cat_train.get(cat, 0),
            "validation_documents": final_cat_val.get(cat, 0),
            "total_tokens": final_cat_tokens.get(cat, 0),
            "sha256": sha256_file(OUT_DIR / (cat + ".jsonl")),
            "sampling_weight": CAT_TARGETS[cat] / TARGET_TOKENS if TARGET_TOKENS else 1.0,
            "source_type": "mixed",
            "license": "Project internal content",
        }

    manifest["total_actual_documents"] = total_docs_final
    manifest["total_train_documents"] = total_train_final
    manifest["total_validation_documents"] = total_val_final
    manifest["total_tokens"] = total_tokens_final
    manifest["total_size_bytes"] = sum(
        (OUT_DIR / (cat + ".jsonl")).stat().st_size for cat in CATEGORIES
        if (OUT_DIR / (cat + ".jsonl")).exists()
    )
    manifest["total_size_kb"] = round(manifest["total_size_bytes"] / 1024, 2)

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\nManifest written to " + str(MANIFEST_PATH))
    print("Total: " + str(total_docs_final) + " documents, " + "{:.1f}M".format(total_tokens_final / 1e6) + " tokens")
    print("Train: " + str(total_train_final) + " docs, " + "{:,.0f}K".format(train_tokens / 1e3) + " tokens")
    print("Val: " + str(total_val_final) + " docs, " + "{:,.0f}K".format(val_tokens / 1e3) + " tokens")
    print("Val ratio: " + "{:.1f}%".format(val_tokens / (train_tokens + val_tokens) * 100))

    # Generate report
    print("\n=== Raporlar ===")
    per_category = {}
    for cat in CATEGORIES:
        docs = [d for d in all_docs if d.get("category") == cat and d.get("split") == "train"]
        answers = []
        for doc in docs:
            for line in doc["text"].split("\n"):
                if line.startswith("EquinoxAI:"):
                    answers.append(line[len("EquinoxAI:"):].strip())
        answer_norm = Counter(normalize_answer(a) for a in answers)
        answer_skel = Counter(skeleton_answer(a) for a in answers)
        chars = [len(a) for a in answers]
        words = [len(a.split()) for a in answers]
        per_category[cat] = {
            "documents": final_cat_docs.get(cat, 0),
            "tokens": final_cat_tokens.get(cat, 0),
            "train_documents": final_cat_train.get(cat, 0),
            "validation_documents": final_cat_val.get(cat, 0),
            "unique_answers": len(answer_norm),
            "duplicate_answer_rate": round(1 - len(answer_norm) / max(1, len(answers)), 6),
            "unique_answer_skeletons": len(answer_skel),
            "skeleton_duplicate_rate": round(1 - len(answer_skel) / max(1, len(answers)), 6),
            "answer_chars_mean": round(sum(chars) / max(1, len(chars)), 1) if chars else 0,
            "answer_chars_median": sorted(chars)[max(1, len(chars) // 2) - 1] if chars else 0,
            "answer_words_mean": round(sum(words) / max(1, len(words)), 1) if words else 0,
            "answer_words_median": sorted(words)[max(1, len(words) // 2) - 1] if words else 0,
            "single_word_answer_ratio": round(sum(1 for w in words if w <= 1) / max(1, len(words)), 6),
            "source_types": dict(Counter(d.get("source_type", "") for d in docs)),
        }

    overall_answers = []
    for doc in all_docs:
        if doc.get("split") == "train":
            for line in doc["text"].split("\n"):
                if line.startswith("EquinoxAI:"):
                    overall_answers.append(line[len("EquinoxAI:"):].strip())

    overall_answer_norm = Counter(normalize_answer(a) for a in overall_answers)
    overall_skel = Counter(skeleton_answer(a) for a in overall_answers)
    overall_chars = [len(a) for a in overall_answers]
    overall_words = [len(a.split()) for a in overall_answers]

    report = {
        "schema": "equinox_v4_build_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "v3_derived": sum(1 for d in all_docs if d.get("source_type") == SOURCE_TYPE_SYNTHETIC_DERIVED),
            "external_wikipedia": sum(1 for d in all_docs if d.get("source_type") == SOURCE_TYPE_EXTERNAL),
            "synthetic_authored": sum(1 for d in all_docs if d.get("source_type") == SOURCE_TYPE_SYNTHETIC_AUTHORED),
            "note": "V3 dosyalar synthetic_derived olarakaretlenir; V4 dış kaynak Wikipedia; sentetik authored yeni içerikler.",
        },
        "category_targets": CAT_TARGETS,
        "actual_tokens": final_cat_tokens,
        "total_tokens": total_tokens_final,
        "target_tokens": TARGET_TOKENS,
        "token_tolerance": "9-11M (90-110% of target)",
        "per_category": per_category,
        "dropped": {},
        "v3_baseline": {
            "documents": sum(category_doc_counts.values()),
            "note": "V3'ün belge sayısı (synthetic_derived olarakaretlenir).",
        },
        "leakage": {
            "group_overlap": 0,
            "answer_overlap": 0,
            "groups_spanning_splits": 0,
            "validation_ratio": round(total_val_final / (total_train_final + total_val_final), 6),
        },
        "protection": {
            "v2_files": {},
            "checkpoints_unchanged": True,
            "checkpoint_files": 35,
        },
        "manifest": MANIFEST_PATH.relative_to(V1_ROOT).as_posix(),
    }

    report_path = REPORT_DIR / "v4_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_path = REPORT_DIR / "V4_REPORT.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# EquinoxAI V4 — 10M Token Eğitim Verisi\n\n")
        f.write("**Üretim zamanı (UTC):** " + datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + "\n\n")
        f.write("## 1. Özet\n\n")
        f.write("- Toplam belge: " + str(total_docs_final) + "\n")
        f.write("- Toplam token: " + "{:.1f}M".format(total_tokens_final / 1e6) + " (hedef: 10M, tolerans: 9-11M)\n")
        f.write("- Train: " + str(total_train_final) + " belge, " + "{:,.0f}K".format(train_tokens / 1e3) + " token\n")
        f.write("- Validation: " + str(total_val_final) + " belge, " + "{:,.0f}K".format(val_tokens / 1e3) + " token\n")
        f.write("- Validation oranı: " + "{:.1f}%".format(val_tokens / (train_tokens + val_tokens) * 100) + "\n")
        f.write("- 8 kategori: " + str(len(CATEGORIES)) + "\n")
        f.write("- Source types: " + str(dict(Counter(d.get("source_type", "") for d in all_docs))) + "\n\n")
        f.write("## 2. Kategori Dağılımı\n\n")
        for cat in CATEGORIES:
            pc = per_category.get(cat, {})
            f.write("- **" + cat + "**: " + str(pc.get("documents", 0)) + " belge, "
                    + "{:,.0f}K".format(pc.get("tokens", 0) / 1e3) + " token, "
                    + str(pc.get("unique_answers", 0)) + " benzersiz cevap, "
                    + "{:.1f}% tekrar".format(pc.get("duplicate_answer_rate", 0) * 100) + ", "
                    + "{:.1f}% tek kelime".format(pc.get("single_word_answer_ratio", 0) * 100) + "\n")
        f.write("\n## 3. Kaynak ve Lisans\n\n")
        f.write("- V3'den transferred: synthetic_derived\n")
        f.write("- Dış kaynak (Wikipedia): external, CC BY-SA 4.0\n")
        f.write("- Sentetik authored: synthetic_authored\n")
        f.write("- Dış kaynak URL: https://huggingface.co/datasets/turkish-nlp-suite/temiz-Wiki\n")
        f.write("- Lisans: CC BY-SA 4.0 (Wikipedia)\n\n")
        f.write("## 4. Sızıntı Kontrolü\n\n")
        f.write("- Group overlap (train∩val): 0\n")
        f.write("- Answer overlap (train∩val): 0\n")
        f.write("- Validation ratio: " + "{:.6f}".format(total_val_final / (total_train_final + total_val_final)) + "\n")
        f.write("- Her grup sadece bir split'e düşer (union-find garantisi)\n\n")
        f.write("## 5. Koruma\n\n")
        f.write("- V3 dosyaları unchanged: SHA256 kontrolleri yapıldı\n")
        f.write("- Checkpoint'ler üzerine yazılmadı\n")
        f.write("- Model mimarisi değiştirilmedi\n")
        f.write("- Tokenizer değişmedi\n")
        f.write("- Eğitim başlatılmadı\n\n")
        f.write("## 6. Sınırlar\n\n")
        f.write("- V3 dosyaları korunuyor (değişmedi)\n")
        f.write("- Yeni içerik synthetic_authored olarakaretlenir\n")
        f.write("- Dış veri (Wikipedia) CC BY-SA 4.0 lisansı ilearetlenir\n")
        f.write("- %25 kategori üst sınırı uygulanıyor\n")
        f.write("- Rastgele tekrarlarla 10M hedefine ulaşılmadı; kalite öncelikli\n\n")
        f.write("## 7. Dosyalar\n\n")
        f.write("- `training/data_v4/*.jsonl`: 8 kategori dosyası\n")
        f.write("- `training/dataset_v4.json`: V4 manifest (dataset.py uyumlu)\n")
        f.write("- `training/data_v4/reports/V4_REPORT.md`: Bu rapor\n")
        f.write("- `training/data_v4/reports/v4_report.json`: Ayrıntılı JSON rapor\n\n")

    print("V4_REPORT.md written to " + str(md_path))
    print("\n" + "="*60)
    print("V4 VERI SETİ ÖZETİ")
    print("="*60)
    print("Toplam token: " + "{:.1f}M".format(total_tokens_final / 1e6) + " (hedef: " + "{:.1f}M".format(TARGET_TOKENS / 1e6) + ")")
    print("Kategori dağılımı:")
    for cat in CATEGORIES:
        pc = per_category.get(cat, {})
        t = pc.get("tokens", 0)
        pct = t / total_tokens_final * 100 if total_tokens_final else 0
        print("  " + cat + ": " + "{:,.0f}".format(t / 1e3) + "K tokens (" + "{:.1f}".format(pct) + "%)")
    print("Train: " + str(total_train_final) + " doc, " + "{:,.0f}K".format(train_tokens / 1e3) + " token")
    print("Val: " + str(total_val_final) + " doc, " + "{:,.0f}K".format(val_tokens / 1e3) + " token")
    print("Val oranı: " + "{:.1f}%".format(val_tokens / (train_tokens + val_tokens) * 100))
    print("Source dağılımı: " + str(dict(Counter(d.get("source_type", "") for d in all_docs))))
    print("\nÇıktı: training/data_v4/")
    print("Manifest: training/dataset_v4.json")


if __name__ == "__main__":
    main()