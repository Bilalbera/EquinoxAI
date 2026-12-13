"""V3 manifestini gercek veri yukleyicisiyle dogrular (egitim baslatmaz).

Kontroller:
  * manifest belge sayilari ile dosya satir sayilari esit mi
  * CategoryDataset V3'u hatasiz kuruyor mu (token/maske uretimi dahil)
  * train/validation gruplari ve cevaplari kesismiyor mu
  * V2 dosyalarinin sha256'si degismedi mi
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

V1_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = V1_ROOT / "training"
sys.path.insert(0, str(TRAINING_ROOT))
sys.path.insert(0, str(V1_ROOT))

from dataset import CategoryDataset  # noqa: E402
from tokenizer.tokenizer import EquinoxaiTokenizer  # noqa: E402

MANIFEST = TRAINING_ROOT / "dataset_v3.json"
V2_MANIFEST = TRAINING_ROOT / "dataset_v2.json"
SEQ_LEN = 1000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    v2_manifest = json.loads(V2_MANIFEST.read_text(encoding="utf-8-sig"))
    # Her iki manifest de yollari kendi dizinine (training/) gore tutar.
    before = {d["path"]: sha256_file(TRAINING_ROOT / d["path"])
              for cat in v2_manifest["categories"].values() for d in cat["documents"]}

    counts_ok = True
    per_file = {}
    groups = {}
    answers = {}
    for category, entry in manifest["categories"].items():
        for document in entry["documents"]:
            path = TRAINING_ROOT / document["path"]
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            per_file[category] = {"declared": document["document_count"], "actual": len(rows)}
            counts_ok &= document["document_count"] == len(rows)
            for row in rows:
                groups.setdefault(row["split"], set()).add(row["split_group"])
                for line in row["text"].split("\n"):
                    if line.startswith("EquinoxAI:"):
                        answers.setdefault(row["split"], set()).add(line[11:].strip().casefold())

    tokenizer = EquinoxaiTokenizer()
    cache_dir = Path(tempfile.mkdtemp(prefix="eqx_v3_verify_"))
    dataset = CategoryDataset.from_json(
        MANIFEST, tokenizer, SEQ_LEN, cache_dir=cache_dir, eos_token_id=248046)

    loaded = {}
    for split, pools in (("train", dataset.train), ("validation", dataset.validation)):
        loaded[split] = {cat: {"documents": len(docs), "tokens": sum(d.token_count for d in docs)}
                         for cat, docs in pools.items()}

    group_overlap = len(groups.get("train", set()) & groups.get("validation", set()))
    answer_overlap = len(answers.get("train", set()) & answers.get("validation", set()))

    after = {p: sha256_file(TRAINING_ROOT / p) for p in before}
    result = {
        "manifest": str(MANIFEST.relative_to(V1_ROOT)).replace("\\", "/"),
        "declared_counts_match_files": counts_ok,
        "per_file": per_file,
        "dataset_built": True,
        "cache_id": dataset.cache_id,
        "invalid_documents": dataset.invalid_documents,
        "short_documents": dataset.short_documents,
        "duplicate_sources": dataset.duplicate_sources,
        "loaded": loaded,
        "split_group_overlap": group_overlap,
        "split_answer_overlap": answer_overlap,
        "v2_files_unchanged": before == after,
    }
    out = TRAINING_ROOT / "data_v3" / "reports" / "v3_verification.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
