"""V2 veri setinden V3 uretir: temizlik, tekrar kontrolu, grup bazli split.

V2 dosyalari yalnizca OKUNUR. Cikti:
  training/data_v3/<kategori>.jsonl      (8 dosya)
  training/dataset_v3.json               (dataset.py uyumlu manifest)
  training/data_v3/reports/v3_report.json
  training/data_v3/reports/V3_REPORT.md

Kurallar (hepsi gercek olcumle kalibre edildi; bkz. measure_v3_rules.py):
  1. Sablon karsilama cifti (20.909 belgede ayni) atilir, belgenin geri
     kalan turlari korunur.
  2. Jenerik dolgu cumleleri atilir. Filtre: cumle >= 1000 FARKLI baslikta
     geciyor ve rakam icermiyor. Olcumde dolgu cumleleri 4.415-4.502 baslikta,
     konuya ozgu gercek cumleler en fazla 169 baslikta gecti; esik bu bosluga
     konuldu.
  3. "Ornek no: N" gibi dogrulama artigi metinden silinir.
  4. Temizlikten sonra anlamli icerigi (<10 alfanumerik) kalmayan belge atilir.
  5. Birebir ayni tur dizisine sahip belgeler tekilleştirilir.
  6. Ayni normalize cevap en fazla 6 belgede tutulur (farkli sorular korunur).
  7. Ayni iskelet ailesi (sayilar notrlenmis) en fazla 12 belge; matematikte 60.
  8. Split, belge grubu bazinda sha1 ile yapilir; ayni grup asla iki split'e
     dusmez. Boylece ayni cevap veya ayni aile validation'a sizmaz.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

V1_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = V1_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))
sys.path.insert(0, str(V1_ROOT))

from chat_format import ChatFormatError, parse_chat_turns  # noqa: E402
from tokenizer.tokenizer import EquinoxaiTokenizer  # noqa: E402

from data_v3_build.analyse_v2 import (  # noqa: E402
    CATEGORY_FILES, DATA_DIR, normalize_answer, skeleton_answer, sentences,
)
from data_v3_build.authored_v3 import AUTHORED  # noqa: E402

OUT_DIR = TRAINING_ROOT / "data_v3"
REPORT_DIR = OUT_DIR / "reports"
MANIFEST_PATH = TRAINING_ROOT / "dataset_v3.json"

CATEGORIES = list(CATEGORY_FILES)
VALIDATION_PERCENT = 10
# Hicbir kategori belge sayisinin bu oranindan fazlasini alamaz.
CATEGORY_SHARE_CAP = 0.25
ANSWER_CAP = 6
FAMILY_CAP = {c: 12 for c in CATEGORIES}
FAMILY_CAP["mathematics_logic"] = 60
# Tek bir sablon ailesinin (V2'deki "title" alani) korpusu ele gecirmesini
# engeller: instruction_following'de 13 sablon 13.353 belge uretiyordu.
TITLE_CAP = {c: 300 for c in CATEGORIES}
TITLE_CAP.update({
    "instruction_following": 250,
    "qa_chat": 250,
    "mathematics_logic": 250,
    "english_translation": 250,
})
FILLER_MIN_TITLES = 1000
MIN_ANSWER_ALNUM = 4

GREETING_USER = re.compile(
    r"^Merhaba, ben [\wçğıöşü]+\. Sana birkaç soru sormak istiyorum\.$", re.UNICODE)
GREETING_ASSISTANT = re.compile(
    r"^Merhaba [\wçğıöşü]+! Tabii, sormak istediğin her şeyi sorabilirsin\. "
    r"Nasıl yardımcı olabilirim\?$", re.UNICODE)
# "Örnek no: 12", "(örnek 545)", "örnek 33." gibi uretim artiklari.
EXAMPLE_NO = re.compile(
    r"\(?\s*(?:örnek|Örnek)\s*(?:no)?\s*:?\s*\d+\s*\)?\.?", re.UNICODE)

LICENSE_V2 = "Proje ici ozgun icerik (EquinoxAI v2 uretimi)"
LICENSE_AUTHORED = "Proje ici ozgun icerik (V3 icin elle yazildi)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def alnum_len(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def strip_filler(body: str, filler: set[str]) -> tuple[str, int]:
    """Kod bloklarina dokunmadan jenerik dolgu cumlelerini siler."""
    lines = body.split("\n")
    out: list[str] = []
    removed = 0
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence or not stripped:
            out.append(line)
            continue
        pieces = re.split(r"(?<=[.!?])\s+", line)
        kept = []
        for piece in pieces:
            if normalize_answer(piece) in filler and alnum_len(piece) >= 8:
                removed += 1
            else:
                kept.append(piece)
        if kept:
            out.append(" ".join(kept).strip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return text, removed


def load_v2_rows() -> tuple[dict[str, list[dict]], set[str]]:
    rows_by_category: dict[str, list[dict]] = {}
    titles_by_sentence: dict[str, set] = defaultdict(set)
    for category, filename in CATEGORY_FILES.items():
        rows = []
        with (DATA_DIR / filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        rows_by_category[category] = rows
        for row in rows:
            try:
                turns = parse_chat_turns(row["text"])
            except ChatFormatError:
                continue
            for turn in turns:
                if turn.role != "assistant":
                    continue
                for sentence in set(sentences(normalize_answer(turn.body))):
                    titles_by_sentence[sentence].add(row.get("title"))
    filler = {
        s for s, titles in titles_by_sentence.items()
        if len(titles) >= FILLER_MIN_TITLES and not re.search(r"\d", s)
    }
    return rows_by_category, filler


def clean_document(row: dict, filler: set[str]) -> tuple[dict | None, str | None]:
    category = row["category"]
    try:
        turns = parse_chat_turns(row["text"])
    except ChatFormatError:
        return None, "parse_error"
    messages = [(t.role, t.body) for t in turns]

    greeting_removed = False
    if (len(messages) >= 2 and GREETING_USER.match(messages[0][1])
            and GREETING_ASSISTANT.match(messages[1][1])):
        messages = messages[2:]
        greeting_removed = True
    if not messages or messages[0][0] != "user":
        return None, "bad_structure"

    filler_removed = 0
    cleaned: list[tuple[str, str]] = []
    for role, body in messages:
        body = EXAMPLE_NO.sub("", body).strip()
        if role == "assistant":
            body, removed = strip_filler(body, filler)
            filler_removed += removed
        if not body:
            # Icerigi tamamen sablon/dolgu olan tur, karsilik gelen kullanici
            # turuyla birlikte dusurulur; belgenin gercek kismi korunur.
            if role == "assistant" and cleaned and cleaned[-1][0] == "user":
                cleaned.pop()
            continue
        cleaned.append((role, body))

    expected = "user"
    for role, _body in cleaned:
        if role != expected:
            return None, "bad_structure"
        expected = "assistant" if expected == "user" else "user"
    if not cleaned or cleaned[0][0] != "user":
        return None, "bad_structure"
    if any(alnum_len(body) < MIN_ANSWER_ALNUM
           for role, body in cleaned if role == "assistant"):
        return None, "too_short_answer"

    return {
        "category": category,
        "v2_id": row.get("id"),
        "title": row.get("title") or "",
        "messages": cleaned,
        "greeting_removed": greeting_removed,
        "filler_removed": filler_removed,
        "source_type": "synthetic_derived",
        "license": LICENSE_V2,
        "provenance": "V2 belgesinden temizlenerek turetildi",
        "note": "",
    }, None


def doc_group(doc: dict) -> str:
    """Grup anahtari kategori-disidir: ayni cevap asla iki split'e dusmez."""
    skeletons = {skeleton_answer(body) for role, body in doc["messages"]
                 if role == "assistant"}
    return " | ".join(sorted(skeletons))


def assign_splits(docs: list[dict]) -> None:
    """Baglantili belgeleri ayirmadan ~%10 validation uretir.

    Iki belge (a) ayni normalize cevabi paylasiyorsa veya (b) ayni iskelet
    ailesindeyse birlestirilir (union-find). Boylece ayni cevap, ayni konunun
    farkli sorulari ve yakin varyantlar ayni split'te kalir; validation
    tekrar sayesinde yapay olarak sisemez.
    """
    parent = list(range(len(docs)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    first_by_answer: dict[str, int] = {}
    first_by_family: dict[str, int] = {}
    for index, doc in enumerate(docs):
        for role, body in doc["messages"]:
            if role != "assistant":
                continue
            key = normalize_answer(body)
            union(index, first_by_answer.setdefault(key, index))
        union(index, first_by_family.setdefault(doc_group(doc), index))

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(docs)):
        components[find(index)].append(index)

    def component_key(members: list[int]) -> str:
        return hashlib.sha1(min(docs[i]["v2_id"] or f"authored:{docs[i].get('authored_index')}"
                                for i in members).encode("utf-8")).hexdigest()

    ordered = sorted(components.values(), key=component_key)
    target = max(1, round(len(docs) * VALIDATION_PERCENT / 100))
    split_of: dict[int, str] = {}
    assigned = 0
    for members in ordered:
        root = find(members[0])
        if assigned < target:
            split_of[root] = "validation"
            assigned += len(members)
        else:
            split_of[root] = "train"

    for category in CATEGORIES:
        category_roots = {find(i) for i, d in enumerate(docs) if d["category"] == category}
        category_docs = sum(1 for d in docs if d["category"] == category)
        if category_docs < 10:
            continue
        if not any(split_of.get(r) == "validation" for r in category_roots):
            smallest = min(category_roots, key=lambda r: (len(components[r]), r))
            split_of[smallest] = "validation"

    for index, doc in enumerate(docs):
        root = find(index)
        doc["split"] = split_of[root]
        doc["split_group"] = hashlib.sha1(
            ",".join(sorted(docs[i]["v2_id"] or f"a{docs[i].get('authored_index')}"
                            for i in components[root])).encode("utf-8")).hexdigest()[:16]


def select(candidates: list[dict]) -> tuple[list[dict], Counter]:
    """Tekrar kontrolu: imza tekillestirme + cevap ve aile ust sinirlari."""
    dropped: Counter = Counter()
    kept: list[dict] = []
    by_category: dict[str, list[dict]] = defaultdict(list)
    for doc in candidates:
        by_category[doc["category"]].append(doc)

    for category in CATEGORIES:
        docs = sorted(by_category[category], key=lambda d: d["v2_id"] or "")
        seen_signature: set[tuple] = set()
        answer_counts: Counter = Counter()
        family_counts: Counter = Counter()
        title_counts: Counter = Counter()
        for doc in docs:
            signature = tuple(normalize_answer(body) for _role, body in doc["messages"])
            if signature in seen_signature:
                dropped[f"{category}:duplicate_document"] += 1
                continue
            group = doc_group(doc)
            if family_counts[group] >= FAMILY_CAP[category]:
                dropped[f"{category}:family_cap"] += 1
                continue
            if title_counts[doc["title"] or ""] >= TITLE_CAP[category]:
                dropped[f"{category}:title_cap"] += 1
                continue
            answers = [normalize_answer(body) for role, body in doc["messages"]
                       if role == "assistant"]
            if any(answer_counts[a] >= ANSWER_CAP for a in answers):
                dropped[f"{category}:answer_cap"] += 1
                continue
            seen_signature.add(signature)
            family_counts[group] += 1
            title_counts[doc["title"] or ""] += 1
            for a in answers:
                answer_counts[a] += 1
            kept.append(doc)
    return kept, dropped


def apply_category_cap(docs: list[dict]) -> tuple[list[dict], Counter]:
    """Hicbir kategori belgelerin %25'inden fazlasini alamaz.

    Ust sinir asilirsa once en doymus sablon ailelerinden, en az turlu
    belgeler dusurulur; elle yazilmis ornekler her zaman korunur.
    """
    dropped: Counter = Counter()
    by_category: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        by_category[doc["category"]].append(doc)

    # Ust sinir, kesme SONRASI toplama gore cozulur:
    # L = oran * (kesilmeyen + k * L)  ->  L = oran * kesilmeyen / (1 - oran*k)
    counts = {c: len(v) for c, v in by_category.items()}
    limit = max(1, int(len(docs) * CATEGORY_SHARE_CAP))
    for _ in range(5):
        capped = {c for c, n in counts.items() if n > limit}
        if not capped:
            break
        uncapped = sum(n for c, n in counts.items() if c not in capped)
        denominator = 1 - CATEGORY_SHARE_CAP * len(capped)
        if denominator <= 0:
            break
        new_limit = max(1, int(CATEGORY_SHARE_CAP * uncapped / denominator))
        if new_limit == limit:
            break
        limit = new_limit

    kept: list[dict] = []
    for category, members in by_category.items():
        if len(members) <= limit:
            kept.extend(members)
            continue
        title_counts = Counter(doc["title"] for doc in members)
        ordered = sorted(
            members,
            key=lambda d: (-title_counts[d["title"]], len(d["messages"]), d["v2_id"] or ""),
        )
        excess = len(members) - limit
        for doc in ordered:
            if excess > 0 and doc["source_type"] != "synthetic_authored":
                dropped[f"{category}:category_cap"] += 1
                excess -= 1
                continue
            kept.append(doc)
    return kept, dropped


def authored_documents() -> list[dict]:
    docs = []
    for index, item in enumerate(AUTHORED, start=1):
        docs.append({
            "category": item["category"],
            "v2_id": None,
            "title": item["title"],
            "messages": [(role, body) for role, body in item["messages"]],
            "greeting_removed": False,
            "filler_removed": 0,
            "source_type": "synthetic_authored",
            "license": LICENSE_AUTHORED,
            "provenance": "V3 icin elle yazilmis ornek (dis kaynak kullanilmadi)",
            "note": item.get("note", ""),
            "authored_index": index,
        })
    return docs


def render_text(messages) -> str:
    return "\n".join(
        ("Kullanıcı: " if role == "user" else "EquinoxAI: ") + body
        for role, body in messages
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    protected = {}
    for path in [DATA_DIR / name for name in CATEGORY_FILES.values()] + [TRAINING_ROOT / "dataset_v2.json"]:
        protected[str(path.relative_to(V1_ROOT)).replace("\\", "/")] = {
            "sha256": sha256_file(path), "size": path.stat().st_size}
    checkpoint_dir = TRAINING_ROOT / "checkpoints"
    checkpoints_before = {
        p.name: {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted(checkpoint_dir.glob("*.pt"))
    }

    rows_by_category, filler = load_v2_rows()

    candidates: list[dict] = []
    drop_reasons: Counter = Counter()
    for category in CATEGORIES:
        for row in rows_by_category[category]:
            doc, reason = clean_document(row, filler)
            if doc is None:
                drop_reasons[f"{category}:{reason}"] += 1
                continue
            candidates.append(doc)

    selected, cap_drops = select(candidates)
    drop_reasons.update(cap_drops)

    authored = authored_documents()
    selected.extend(authored)
    selected, category_drops = apply_category_cap(selected)
    drop_reasons.update(category_drops)

    # Split: grup bazli, deterministik.
    assign_splits(selected)

    # Siralama: kategori manifest sirasi, sonra baslik/id.
    order = {c: i for i, c in enumerate(CATEGORIES)}
    selected.sort(key=lambda d: (order[d["category"]], d["v2_id"] or d.get("note", ""), d["title"]))

    counters: Counter = Counter()
    files = {}
    tokenizer = EquinoxaiTokenizer()
    rows_out: list[dict] = []

    for doc in selected:
        counters[doc["category"]] += 1
        number = counters[doc["category"]]
        text = render_text(doc["messages"])
        row = {
            "id": f"v3_{doc['category']}__{number:06d}",
            "title": doc["title"],
            "category": doc["category"],
            "source_type": doc["source_type"],
            "license": doc["license"],
            "provenance": doc["provenance"],
            "text": text,
            "split": doc["split"],
            "split_group": doc["split_group"],
            "cleaning": {
                "template_greeting_removed": doc["greeting_removed"],
                "filler_sentences_removed": doc["filler_removed"],
            },
        }
        if doc["v2_id"]:
            row["derived_from"] = doc["v2_id"]
        if doc["note"]:
            row["source_note"] = doc["note"]
        ids = tokenizer.encode(text)
        row["tokens"] = len(ids)
        row["assistant_turns"] = sum(1 for role, _ in doc["messages"] if role == "assistant")
        rows_out.append(row)

    # Yazim: kategori basina tek dosya.
    for category in CATEGORIES:
        path = OUT_DIR / CATEGORY_FILES[category]
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows_out:
                if row["category"] == category:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        files[category] = path

    # ---------------------------------------------------------------- rapor
    def stats(rows: list[dict]) -> dict:
        answers = []
        for row in rows:
            for line in row["text"].split("\n"):
                if line.startswith("EquinoxAI:"):
                    answers.append(line[len("EquinoxAI:"):].strip())
        answer_norm = Counter(normalize_answer(a) for a in answers)
        answer_skel = Counter(skeleton_answer(a) for a in answers)
        chars = [len(a) for a in answers]
        words = [len(a.split()) for a in answers]
        openings = Counter(" ".join(a.split()[:3]).casefold() for a in answers)
        total_tokens = sum(r["tokens"] for r in rows)
        return {
            "documents": len(rows),
            "tokens": total_tokens,
            "tokens_with_turn_eos": total_tokens + sum(r["assistant_turns"] for r in rows),
            "assistant_answers": len(answers),
            "unique_answers": len(answer_norm),
            "duplicate_answer_rate": round(1 - len(answer_norm) / max(1, len(answers)), 6),
            "unique_answer_skeletons": len(answer_skel),
            "skeleton_duplicate_rate": round(1 - len(answer_skel) / max(1, len(answers)), 6),
            "answer_chars_mean": round(statistics.fmean(chars), 1) if chars else 0,
            "answer_chars_median": statistics.median(chars) if chars else 0,
            "answer_words_mean": round(statistics.fmean(words), 1) if words else 0,
            "answer_words_median": statistics.median(words) if words else 0,
            "single_word_answer_ratio": round(sum(1 for w in words if w <= 1) / max(1, len(words)), 6),
            "top_opening_share": round(openings.most_common(1)[0][1] / max(1, len(answers)), 6) if openings else 0,
            "top3_opening_share": round(sum(c for _o, c in openings.most_common(3)) / max(1, len(answers)), 6) if openings else 0,
            "multi_turn_documents": sum(1 for r in rows if r["assistant_turns"] >= 2),
            "max_turns": max((r["assistant_turns"] for r in rows), default=0),
        }

    per_category = {}
    for category in CATEGORIES:
        rows = [r for r in rows_out if r["category"] == category]
        entry = stats(rows)
        entry["train_documents"] = sum(1 for r in rows if r["split"] == "train")
        entry["validation_documents"] = sum(1 for r in rows if r["split"] == "validation")
        entry["train_tokens"] = sum(r["tokens"] for r in rows if r["split"] == "train")
        entry["validation_tokens"] = sum(r["tokens"] for r in rows if r["split"] == "validation")
        entry["source_types"] = dict(Counter(r["source_type"] for r in rows))
        per_category[category] = entry

    overall = stats(rows_out)
    overall["train_documents"] = sum(1 for r in rows_out if r["split"] == "train")
    overall["validation_documents"] = sum(1 for r in rows_out if r["split"] == "validation")
    overall["train_tokens"] = sum(r["tokens"] for r in rows_out if r["split"] == "train")
    overall["validation_tokens"] = sum(r["tokens"] for r in rows_out if r["split"] == "validation")

    # Sizinti kontrolleri.
    groups_by_split: dict[str, set] = defaultdict(set)
    answers_by_split: dict[str, set] = defaultdict(set)
    rows_by_group: dict[str, set] = defaultdict(set)
    for row in rows_out:
        groups_by_split[row["split"]].add(row["split_group"])
        rows_by_group[row["split_group"]].add(row["split"])
        for line in row["text"].split("\n"):
            if line.startswith("EquinoxAI:"):
                answers_by_split[row["split"]].add(normalize_answer(line[11:].strip()))
    group_overlap = len(groups_by_split["train"] & groups_by_split["validation"])
    answer_overlap = len(answers_by_split["train"] & answers_by_split["validation"])
    group_multi_split = sum(1 for splits in rows_by_group.values() if len(splits) > 1)

    # V2 karsilastirmasi (daha once olculen tur bazli oranlar).
    v2_report_path = REPORT_DIR / "v2_analysis.json"
    v2_snapshot = json.loads(v2_report_path.read_text(encoding="utf-8")) if v2_report_path.exists() else {}

    # Manifest.
    manifest = {"schema_version": 2, "categories": {}}
    for category in CATEGORIES:
        # Yol, manifestin bulundugu dizine (training/) gore yazilir; dataset.py
        # yollari manifest_dir'e gore cozer.
        rel = (OUT_DIR / CATEGORY_FILES[category]).relative_to(TRAINING_ROOT).as_posix()
        manifest["categories"][category] = {
            "target_score_percent": 90,
            "documents": [{
                "path": rel,
                "title": f"V3 {category}",
                "document_count": per_category[category]["documents"],
                "source": "EquinoxAI V2 iceriginden temizlenerek + elle yazilmis ornekler",
                "license": "Proje ici ozgun icerik",
                "source_type": "synthetic_derived+synthetic_authored",
            }],
        }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Koruma son kontrolu.
    protected_after = {}
    for rel, record in protected.items():
        path = V1_ROOT / rel
        protected_after[rel] = {
            "unchanged": path.exists() and sha256_file(path) == record["sha256"],
            "size": path.stat().st_size if path.exists() else None,
        }
    checkpoints_after = {
        p.name: {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in sorted(checkpoint_dir.glob("*.pt"))
    }

    report = {
        "schema": "equinox_v3_build_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "v2_dir": DATA_DIR.relative_to(V1_ROOT).as_posix(),
            "v2_documents": sum(len(v) for v in rows_by_category.values()),
            "authored_documents": len(authored),
            "external_sources": [],
            "note": "Dis veri toplanmadi; tum icerik proje ici V2 turetimi veya "
                    "bu calisma icin elle yazilmis orneklerdir.",
        },
        "rules": {
            "filler_min_titles": FILLER_MIN_TITLES,
            "answer_cap": ANSWER_CAP,
            "family_cap": FAMILY_CAP,
            "title_cap": TITLE_CAP,
            "min_answer_alnum": MIN_ANSWER_ALNUM,
            "validation_percent": VALIDATION_PERCENT,
            "category_share_cap": CATEGORY_SHARE_CAP,
            "greeting_template_dropped": True,
            "filler_sentences": len(filler),
        },
        "filler_sentences_removed": {s: True for s in sorted(filler)},
        "overall": overall,
        "per_category": per_category,
        "dropped": dict(drop_reasons),
        "v2_baseline": {
            "documents": v2_snapshot.get("totals", {}).get("documents"),
            "assistant_answers": v2_snapshot.get("totals", {}).get("assistant_answers"),
            "normalized_duplicate_rate": v2_snapshot.get("totals", {}).get("normalized_duplicate_rate"),
            "near_duplicate_rate": v2_snapshot.get("totals", {}).get("near_duplicate_rate"),
            "length": v2_snapshot.get("length_analysis", {}),
        },
        "leakage": {
            "group_overlap": group_overlap,
            "answer_overlap": answer_overlap,
            "groups_spanning_splits": group_multi_split,
            "validation_ratio": round(overall["validation_documents"] / max(1, overall["documents"]), 6),
        },
        "protection": {
            "v2_files": protected_after,
            "checkpoints_unchanged": checkpoints_before == checkpoints_after,
            "checkpoint_files": len(checkpoints_after),
        },
        "manifest": MANIFEST_PATH.relative_to(V1_ROOT).as_posix(),
    }
    (REPORT_DIR / "v3_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "overall": overall,
        "per_category": {k: {"documents": v["documents"], "tokens": v["tokens"],
                             "unique_answers": v["unique_answers"],
                             "dup_rate": v["duplicate_answer_rate"]}
                         for k, v in per_category.items()},
        "leakage": report["leakage"],
        "dropped_total": sum(drop_reasons.values()),
        "dropped": dict(drop_reasons.most_common(12)),
        "filler_sentences": len(filler),
        "protection": report["protection"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
