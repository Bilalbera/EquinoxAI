# -*- coding: utf-8 -*-
"""K3 staging belgeleri için deterministik, kategori katmanlı split.

Kurallar:
  * 160 belge -> 144 train / 16 validation
  * Belge düzeyinde; çok turlu belge tek bir birimdir (metni bölünmez).
  * Tam ve yakın tekrarlar aynı split'e atanır (union-find grupları).
  * Kategori kotaları en büyük kalan yöntemiyle hesaplanır.
  * Sıralama sabit seed + belge id'sinin SHA-256'sı ile yapılır; çalıştırmalar
    ve girdi dosyası sırası sonucu değiştirmez.
  * Mevcut `k3_generated/*.jsonl` dosyaları yalnızca okunur. Çıktılar
    `k3_generated/k3_split/` altına yazılır.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # .../Equinox AI/v1
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from tokenizer import EquinoxaiTokenizer          # noqa: E402
from chat_format import parse_chat_turns, document_token_labels  # noqa: E402

STAGING = HERE / "k3_generated"
OUT_DIR = STAGING / "k3_split"
MANIFEST_PATH = OUT_DIR / "K3_SPLIT_MANIFEST.json"
TRAIN_PATH = OUT_DIR / "train.jsonl"
VALIDATION_PATH = OUT_DIR / "validation.jsonl"

SEED = 42
TOTAL_VALIDATION = 16
NEAR_DUPLICATE_RATIO = 0.90

CATEGORY_ORDER = [
    "genel_turkce_sohbet",
    "bilgi_sorulari",
    "matematik",
    "python_programlama",
    "javascript_programlama",
    "ingilizce_ceviri",
    "mantik_akil_yurutme",
    "cok_turlu_konusma",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def source_paths() -> list[Path]:
    return sorted(p for p in STAGING.glob("*.jsonl") if not p.name.startswith("_"))


def load_rows(paths=None) -> list[dict]:
    """Kaynak JSONL'leri okur; dosya sırasından bağımsız id sırasına sokar."""
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for path in paths or source_paths():
        category = path.stem
        for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = row.get("id")
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError(f"{path.name}:{line_number}: id eksik")
            if doc_id in seen_ids:
                raise ValueError(f"Tekrarlanan belge id: {doc_id}")
            seen_ids.add(doc_id)
            if row.get("category") != category:
                raise ValueError(
                    f"{doc_id}: category {row.get('category')!r} != dosya {category!r}")
            rows.append(row)
    rows.sort(key=lambda row: row["id"])
    return rows


def sqrt_token_weights(train_tokens: dict[str, int]) -> dict[str, float]:
    """Karekök-token örnekleme ağırlıkları (toplam = 1.0).

    Ham token hacmi tek başına kod/matematik gibi küçük kategorileri bastırır;
    karekök, hacimle orantılı ama daha yumuşak bir örnekleme dağılımı verir.
    """
    if not train_tokens or any(value <= 0 for value in train_tokens.values()):
        raise ValueError("Ağırlıklar için tüm kategorilerde pozitif train token gerekir")
    roots = {name: math.sqrt(value) for name, value in train_tokens.items()}
    total = sum(roots.values())
    return {name: value / total for name, value in roots.items()}


def normalize_weights(weights: dict[str, float], precision: int = 6) -> dict[str, float]:
    """6 ondalığa yuvarlar; toplamı tam 1,0 yapmak için farkı en büyük ağırlığa ekler."""
    rounded = {name: round(value, precision) for name, value in weights.items()}
    difference = round(1.0 - sum(rounded.values()), precision)
    largest = max(rounded, key=rounded.get)
    rounded[largest] = round(rounded[largest] + difference, precision)
    return rounded


def allocate_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    """En büyük kalan yöntemi; eşitlikte kategori adına göre deterministik."""
    documents = sum(counts.values())
    if documents <= 0:
        raise ValueError("Boş veri kümesi")
    exact = {name: count * total / documents for name, count in counts.items()}
    quotas = {name: math.floor(value) for name, value in exact.items()}
    remaining = total - sum(quotas.values())
    ranked = sorted(counts, key=lambda name: (-(exact[name] - quotas[name]), name))
    for name in ranked[:remaining]:
        quotas[name] += 1
    return quotas


def duplicate_groups(rows: list[dict]) -> list[list[str]]:
    """Tam + yakın tekrar grupları (union-find); her grup bütün kalır."""
    ids = [row["id"] for row in rows]
    parent = {doc_id: doc_id for doc_id in ids}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    normalized = {row["id"]: normalize_text(row["text"]) for row in rows}
    by_normalized: dict[str, str] = {}
    for row in rows:
        key = sha256_bytes(normalized[row["id"]].encode("utf-8"))
        if key in by_normalized:
            union(by_normalized[key], row["id"])
        else:
            by_normalized[key] = row["id"]

    ordered = sorted(rows, key=lambda row: row["id"])
    for index, left in enumerate(ordered):
        left_text = normalized[left["id"]]
        for right in ordered[index + 1:]:
            right_text = normalized[right["id"]]
            longer = max(len(left_text), len(right_text))
            if longer and abs(len(left_text) - len(right_text)) > longer * 0.5:
                continue
            if SequenceMatcher(None, left_text, right_text).ratio() >= NEAR_DUPLICATE_RATIO:
                union(left["id"], right["id"])

    groups: dict[str, list[str]] = defaultdict(list)
    for doc_id in ids:
        groups[find(doc_id)].append(doc_id)
    return sorted((sorted(group) for group in groups.values()),
                  key=lambda group: group[0])


def rank_key(seed: int, category: str, doc_id: str) -> str:
    return hashlib.sha256(f"{seed}:{category}:{doc_id}".encode("utf-8")).hexdigest()


def compute_split(rows: list[dict], seed: int = SEED,
                  total_validation: int = TOTAL_VALIDATION) -> dict:
    """Belge id'lerinden deterministik split ataması üretir."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["category"]] += 1
    quotas = allocate_quotas(dict(counts), total_validation)

    groups = duplicate_groups(rows)
    doc_group: dict[str, int] = {}
    for index, group in enumerate(groups):
        for doc_id in group:
            doc_group[doc_id] = index
    category_of = {row["id"]: row["category"] for row in rows}
    group_categories: dict[int, set[str]] = defaultdict(set)
    for doc_id, group_index in doc_group.items():
        group_categories[group_index].add(category_of[doc_id])

    assignments = {row["id"]: "train" for row in rows}
    selected: set[int] = set()
    per_category: dict[str, dict] = {}
    for category in sorted(counts):
        quota = quotas[category]
        units = sorted(
            {doc_group[row["id"]] for row in rows if row["category"] == category},
            key=lambda index: min(rank_key(seed, category, doc_id)
                                  for doc_id in groups[index]))
        chosen = 0
        for group_index in units:
            if chosen >= quota:
                break
            if group_index in selected:
                continue
            selected.add(group_index)
            for doc_id in groups[group_index]:
                assignments[doc_id] = "validation"
            chosen += sum(1 for doc_id in groups[group_index]
                          if category_of[doc_id] == category)
        per_category[category] = {
            "documents": counts[category],
            "validation_quota": quota,
            "validation": sum(1 for doc_id, split in assignments.items()
                              if split == "validation" and category_of[doc_id] == category),
            "train": sum(1 for doc_id, split in assignments.items()
                         if split == "train" and category_of[doc_id] == category),
        }

    # Sızıntı denetimleri.
    for group_index, group in enumerate(groups):
        sides = {assignments[doc_id] for doc_id in group}
        if len(sides) != 1:
            raise AssertionError(f"Tekrar grubu iki split'e dağıldı: {group}")
    validation_total = sum(1 for value in assignments.values() if value == "validation")
    if validation_total != total_validation:
        raise AssertionError(
            f"Validation {validation_total}, beklenen {total_validation}")
    for category, stats in per_category.items():
        if stats["train"] < 1:
            raise AssertionError(f"{category}: train belgesi yok")

    return {
        "seed": seed,
        "total_validation": total_validation,
        "assignments": {doc_id: assignments[doc_id] for doc_id in sorted(assignments)},
        "per_category": per_category,
        "duplicate_groups": [group for group in groups if len(group) > 1],
        "groups_spanning_categories": [
            sorted(group_categories[index]) for index in selected
            if len(group_categories[index]) > 1],
        "validation_total": validation_total,
        "train_total": len(rows) - validation_total,
    }


def build_manifest(rows: list[dict], split: dict) -> dict:
    tokenizer = EquinoxaiTokenizer()
    eos_id = tokenizer.special_token_id("<|im_end|>")
    categories: dict[str, dict] = {}
    documents = []
    for row in rows:
        ids, keep = document_token_labels(row["text"], tokenizer, eos_id)
        turns = parse_chat_turns(row["text"])
        assistant_turns = sum(1 for turn in turns if turn.role == "assistant")
        entry = {
            "id": row["id"],
            "title": row["title"],
            "category": row["category"],
            "dataset_category": row["dataset_category"],
            "split": split["assignments"][row["id"]],
            "assistant_turns": assistant_turns,
            "tokens": len(ids),
            "supervised_tokens": sum(1 for flag in keep if flag),
            "text_sha256": sha256_bytes(row["text"].encode("utf-8")),
            "source_file": f"{row['category']}.jsonl",
        }
        documents.append(entry)
        bucket = categories.setdefault(row["category"], {
            "documents": 0, "train": 0, "validation": 0,
            "tokens": 0, "supervised_tokens": 0,
            "train_tokens": 0, "validation_tokens": 0,
            "train_supervised_tokens": 0, "validation_supervised_tokens": 0,
            "multi_turn_documents": 0,
        })
        bucket["documents"] += 1
        bucket[entry["split"]] += 1
        bucket["tokens"] += len(ids)
        bucket["supervised_tokens"] += entry["supervised_tokens"]
        bucket[f"{entry['split']}_tokens"] += len(ids)
        bucket[f"{entry['split']}_supervised_tokens"] += entry["supervised_tokens"]
        if assistant_turns > 1:
            bucket["multi_turn_documents"] += 1

    return {
        "version": 1,
        "seed": split["seed"],
        "algorithm": "document-level category-stratified; deterministic sha256(seed:category:id) rank; largest-remainder quotas; duplicate groups kept intact",
        "staging_directory": str(STAGING.relative_to(ROOT)),
        "documents_total": len(rows),
        "train_total": split["train_total"],
        "validation_total": split["validation_total"],
        "per_category": split["per_category"],
        "category_stats": categories,
        "duplicate_groups": split["duplicate_groups"],
        "groups_spanning_categories": split["groups_spanning_categories"],
        "assignments": split["assignments"],
        "documents": documents,
        "split_files": {
            "train": str(TRAIN_PATH.relative_to(ROOT)),
            "validation": str(VALIDATION_PATH.relative_to(ROOT)),
        },
        "source_sha256": {path.name: sha256_file(path) for path in source_paths()},
    }


def write_split_files(rows: list[dict], assignments: dict[str, str]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Dosya düzeyinde grup oluştuğu için tüm satırlar aynı split ipucunu taşır.
    for split_name, target in (("train", TRAIN_PATH), ("validation", VALIDATION_PATH)):
        selected = [row for row in rows if assignments[row["id"]] == split_name]
        temporary = target.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in selected:
                payload = dict(row)
                payload["split"] = split_name
                # Her belge kendi split grubudur: başlığı aynı olsa bile
                # belgeler birleşmez ve çok turlu belge bütün kalır.
                payload["split_group"] = row["id"]
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        temporary.replace(target)


def main() -> int:
    before = {path.name: sha256_file(path) for path in source_paths()}
    rows = load_rows()
    split = compute_split(rows)
    manifest = build_manifest(rows, split)
    write_split_files(rows, split["assignments"])
    after = {path.name: sha256_file(path) for path in source_paths()}
    manifest["source_integrity"] = {
        "unchanged": before == after,
        "before": before,
        "after": after,
    }
    manifest["split_file_sha256"] = {
        "train": sha256_file(TRAIN_PATH),
        "validation": sha256_file(VALIDATION_PATH),
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"belge: {manifest['documents_total']} | train: {manifest['train_total']} "
          f"| validation: {manifest['validation_total']}")
    for category, stats in sorted(manifest["category_stats"].items()):
        print(f"  {category:24s} train={stats['train']:2d} "
              f"val={stats['validation']:2d} tokens={stats['tokens']:5d} "
              f"multi_turn={stats['multi_turn_documents']}")
    print(f"tekrar grubu: {len(manifest['duplicate_groups'])} | "
          f"kaynak değişmedi: {manifest['source_integrity']['unchanged']}")
    print("manifest:", MANIFEST_PATH.relative_to(ROOT))
    print("split train:", TRAIN_PATH.relative_to(ROOT))
    print("split validation:", VALIDATION_PATH.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
