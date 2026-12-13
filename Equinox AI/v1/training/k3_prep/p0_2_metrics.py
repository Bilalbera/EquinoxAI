"""P0-2 metrikleri: qa_chat kayıtlarını chat formatına göre ölçer.

Salt okunur. ``--out`` verilen JSON'a hem kayıt bazlı hem toplu metrikleri yazar.
"""
import argparse
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import config  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

QA = ROOT / "training" / "data" / "qa_chat"
LINE = re.compile(r"^(?P<role>[^:\n]{1,40}):[ ]?(?P<text>.*)$")
TERMINAL = tuple(".!?…;\"'”’)]}»:")
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
TR_WORDS = {"ve", "bir", "bu", "için", "de", "da", "ile", "çok", "gibi", "ama",
            "ne", "mi", "mı", "var", "yok", "daha", "sonra", "ben", "sen"}


def parse(text):
    turns, other = [], []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        match = LINE.match(line)
        if match:
            turns.append((match["role"].strip(), match["text"].strip()))
        else:
            other.append(line)
    return turns, other


def drop_header(turns):
    """'Kaynak: ... Lisans: ...' kaynak/lisans satırını ayırır."""
    if turns and turns[0][0] == "Kaynak":
        return turns[1:], turns[0][1]
    return turns, None


def is_turkish(text):
    """Türkçe'ye özgü harf veya en az üç Türkçe işlev sözcüğü."""
    words = re.findall(r"\w+", text.casefold())
    return bool(TR_CHARS & set(text)) or sum(w in TR_WORDS for w in words) >= 3


def analyse(text):
    turns, other = parse(text)
    turns, header = drop_header(turns)
    roles = [role for role, _ in turns]
    found = []
    if not text.strip():
        found.append("empty")
    if header is not None:
        found.append("provenance_header")
    if other:
        found.append("non_dialogue_lines")
    if not turns:
        found.append("no_turns")
    if any(role not in {"Kullanıcı", "EquinoxAI"} for role in roles):
        found.append("wrong_role_names")
    if roles and roles[0] != "Kullanıcı":
        found.append("missing_or_reversed_user")
    if roles and roles[-1] != "EquinoxAI":
        found.append("missing_assistant")
    if any(a == b for a, b in zip(roles, roles[1:])):
        found.append("alternation_broken")
    if any(not body for _, body in turns):
        found.append("empty_turn")
    if turns and not turns[-1][1].endswith(TERMINAL):
        found.append("truncated_tail")
    return {
        "issues": found,
        "valid": not found,
        "turns": len(turns),
        "exchanges": len(turns) // 2,
        "multi_turn": len(turns) >= 4,
        "user_chars": [len(b) for r, b in turns if r == "Kullanıcı"],
        "assistant_chars": [len(b) for r, b in turns if r == "EquinoxAI"],
        "turkish": is_turkish(text) if text.strip() else False,
        "roles": roles,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "training" / "k3_prep" / "p0_2_metrics.json"))
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--dir", default=None,
                    help="qa_chat dosyalarını başka bir dizinden oku (ör. yedek)")
    args = ap.parse_args()
    tok = EquinoxaiTokenizer()
    eos = tok.tokenizer.token_to_id("<|im_end|>")

    source_dir = Path(args.dir).resolve() if args.dir else QA
    files = sorted(QA.glob("*.jsonl"))
    rows, seen, duplicates = [], {}, []
    for path in files:
        chosen = source_dir / path.name if (source_dir / path.name).is_file() else path
        for index, line in enumerate(chosen.open(encoding="utf-8-sig")):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text", "")
            info = analyse(text)
            key = " ".join(unicodedata.normalize("NFKC", text).split()).casefold()
            if key in seen:
                duplicates.append({"file": path.name, "index": index, "of": seen[key]})
                info["issues"].append("duplicate")
                info["valid"] = False
            else:
                seen[key] = f"{path.name}:{index}"
            info.update({
                "file": path.name, "index": index, "id": row.get("id"),
                "title": row.get("title"), "split_hint": row.get("split"),
                "tokens": len(tok.encode(text)) if text.strip() else 0,
            })
            rows.append(info)

    total_tokens = sum(r["tokens"] for r in rows)
    user_chars = [c for r in rows for c in r["user_chars"]]
    assistant_chars = [c for r in rows for c in r["assistant_chars"]]
    summary = {
        "records": len(rows),
        "valid_records": sum(r["valid"] for r in rows),
        "valid_rate": round(sum(r["valid"] for r in rows) / len(rows), 4),
        "tokens": total_tokens,
        "turkish_records": sum(r["turkish"] for r in rows),
        "turkish_rate": round(sum(r["turkish"] for r in rows) / len(rows), 4),
        "single_turn": sum(1 for r in rows if r["turns"] == 2),
        "multi_turn": sum(1 for r in rows if r["multi_turn"]),
        "multi_turn_rate": round(sum(1 for r in rows if r["multi_turn"]) / len(rows), 4),
        "avg_user_chars": round(sum(user_chars) / len(user_chars), 1) if user_chars else 0,
        "avg_assistant_chars": (round(sum(assistant_chars) / len(assistant_chars), 1)
                                if assistant_chars else 0),
        "eos_targets": len(rows),
        "eos_ratio": round(len(rows) / total_tokens, 6) if total_tokens else 0,
        "issue_counts": dict(sum((Counter(r["issues"]) for r in rows), Counter())),
    }

    payload = {"summary": summary, "files": {}, "rows": rows, "duplicates": duplicates}
    for path in files:
        file_rows = [r for r in rows if r["file"] == path.name]
        payload["files"][path.name] = {
            "records": len(file_rows),
            "tokens": sum(r["tokens"] for r in file_rows),
            "valid": sum(r["valid"] for r in file_rows),
            "            keys": sorted({k for line in chosen.open(encoding="utf-8-sig") if line.strip()
                            for k in json.loads(line)}),
        }

    if not args.no_split:
        manifest = ROOT / "training" / "dataset.json"
        if args.dir:  # geçici manifest: tüm yollar mutlak, qa_chat yedekten
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
            base = manifest.parent
            for category in data["categories"].values():
                for entry in category.get("documents", []):
                    if isinstance(entry.get("path"), str):
                        entry["path"] = str((base / entry["path"]).resolve())
            for entry in data["categories"]["qa_chat"]["documents"]:
                name = Path(entry["path"]).name
                if (source_dir / name).is_file():
                    entry["path"] = str((source_dir / name).resolve())
            manifest = Path(tempfile.mkdtemp(prefix="p0_2_manifest_")) / "dataset.json"
            manifest.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        ds = CategoryDataset.from_json(manifest, tok, config.MAX_SEQ_LEN,
                                       seed=42, validation_fraction=0.1,
                                       cache_dir=Path(tempfile.mkdtemp(prefix="p0_2_split_")),
                                       eos_token_id=eos)
        all_train = sum(ds.summary()["train_tokens"].values())
        all_val = sum(ds.summary()["validation_tokens"].values())
        payload["split"] = {
            "train_docs": len(ds.train["qa_chat"]),
            "validation_docs": len(ds.validation["qa_chat"]),
            "train_tokens": sum(d.token_count for d in ds.train["qa_chat"]),
            "validation_tokens": sum(d.token_count for d in ds.validation["qa_chat"]),
            "train_groups": sorted({d.group for d in ds.train["qa_chat"]}),
            "validation_groups": sorted({d.group for d in ds.validation["qa_chat"]}),
            "all_train_tokens": all_train,
            "all_validation_tokens": all_val,
            "chat_share_train": round(sum(d.token_count for d in ds.train["qa_chat"])
                                      / all_train * 100, 4),
            "chat_share_all": round(sum(d.token_count for d in ds.train["qa_chat"])
                                    / (all_train + sum(d.token_count for d in ds.train["qa_chat"]))
                                    * 100, 4),
        }

    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if "split" in payload:
        s = payload["split"]
        print("split:", s["train_docs"], "train /", s["validation_docs"], "validation",
              "| tokens", s["train_tokens"], "/", s["validation_tokens"],
              "| sohbet payı", s["chat_share_train"], "%")
        print("validation grupları:", s["validation_groups"])
    print("JSON:", args.out)


if __name__ == "__main__":
    main()
