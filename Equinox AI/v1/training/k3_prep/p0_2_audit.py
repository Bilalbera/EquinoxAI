"""P0-2 salt okunur denetim: qa_chat kayıtlarının gerçek yapısı.

Hiçbir veri dosyası yazılmaz; yalnızca k3_prep altına JSON rapor bırakır.
"""
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import chat_format  # noqa: E402
import config  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

QA = ROOT / "training" / "data" / "qa_chat"
FILES = sorted(p.name for p in QA.glob("*.jsonl"))
CHAT_ROLES = {"Kullanıcı", "EquinoxAI"}
LINE = re.compile(r"^(?P<role>[^:\n]{1,40}):\s?(?P<text>.*)$")
TERMINAL = tuple(".!?…\"”')]:")


def parse(text):
    """Satırları (rol, metin) olarak ayrıştırır; konuşmacı olmayan satırları ayrı döndürür."""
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


def issues_for(text):
    turns, other = parse(text)
    found = []
    if not text.strip():
        found.append("empty_text")
        return found, turns, other
    if other:
        found.append("non_dialogue_lines")
    if not turns:
        found.append("no_turns")
        return found, turns, other
    roles = [role for role, _ in turns]
    if any(role not in CHAT_ROLES for role in roles):
        found.append("wrong_role_names")
    if any(role not in CHAT_ROLES for role in roles) and len(set(roles)) >= 3:
        found.append("multi_character")
    if roles[0] == "EquinoxAI":
        found.append("reversed_or_missing_user")
    if roles[-1] == "Kullanıcı":
        found.append("missing_assistant")
    if any(a == b for a, b in zip(roles, roles[1:])):
        found.append("alternation_broken")
    if any(not body for _, body in turns):
        found.append("empty_turn")
    if not turns[-1][1].endswith(TERMINAL):
        found.append("truncated_tail")
    return found, turns, other


def norm(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split()).casefold()


def main():
    tok = EquinoxaiTokenizer()
    eos = chat_format.eos_token_id(tok)
    report = {"files": {}, "rows": [], "duplicates": []}
    seen = {}
    all_tokens = 0

    for name in FILES:
        rows = [json.loads(line) for line in (QA / name).open(encoding="utf-8-sig") if line.strip()]
        file_info = {"rows": len(rows), "keys": sorted({k for r in rows for k in r}),
                     "chars": [], "tokens": [], "issue_counts": Counter(), "splits": Counter()}
        for index, row in enumerate(rows):
            text = row.get("text", "")
            issue_list, turns, other = issues_for(text)
            key = norm(text)
            if key in seen and key:
                report["duplicates"].append({"file": name, "index": index,
                                             "duplicate_of": seen[key]})
                issue_list.append("duplicate")
            else:
                seen.setdefault(key, f"{name}:{index}")
            tokens = len(tok.encode(text)) if text.strip() else 0
            all_tokens += tokens
            for issue in issue_list:
                file_info["issue_counts"][issue] += 1
            file_info["chars"].append(len(text))
            file_info["tokens"].append(tokens)
            report["rows"].append({
                "file": name, "index": index, "id": row.get("id"),
                "title": row.get("title"), "split_hint": row.get("split"),
                "keys": sorted(row), "chars": len(text), "tokens": tokens,
                "roles": [role for role, _ in turns], "turn_count": len(turns),
                "issues": issue_list, "last_turn": turns[-1][1][-60:] if turns else "",
                "other_lines": other[:2],
                "text": text if len(text) < 400 else text[:200] + " … " + text[-100:],
            })
        report["files"][name] = {
            "rows": file_info["rows"], "keys": file_info["keys"],
            "chars_min": min(file_info["chars"]) if file_info["chars"] else 0,
            "chars_max": max(file_info["chars"]) if file_info["chars"] else 0,
            "tokens": sum(file_info["tokens"]),
            "issue_counts": dict(file_info["issue_counts"]),
        }

    # Mevcut train/validation atamasını gerçek dataset kodu ile ölç (salt okunur).
    temp = Path(tempfile.mkdtemp(prefix="p0_2_audit_"))
    ds = CategoryDataset.from_json(ROOT / "training" / "dataset.json", tok, config.MAX_SEQ_LEN,
                                   seed=42, validation_fraction=0.1, cache_dir=temp,
                                   eos_token_id=eos)
    report["split"] = {
        "train_docs": len(ds.train["qa_chat"]),
        "validation_docs": len(ds.validation["qa_chat"]),
        "train_groups": sorted({doc.group for doc in ds.train["qa_chat"]}),
        "validation_groups": sorted({doc.group for doc in ds.validation["qa_chat"]}),
        "train_tokens": sum(d.token_count for d in ds.train["qa_chat"]),
        "validation_tokens": sum(d.token_count for d in ds.validation["qa_chat"]),
    }
    summary = ds.summary()
    report["totals"] = {
        "all_train_tokens": sum(summary["train_tokens"].values()),
        "all_validation_tokens": sum(summary["validation_tokens"].values()),
        "qa_train_tokens": summary["train_tokens"].get("qa_chat", 0),
        "qa_validation_tokens": summary["validation_tokens"].get("qa_chat", 0),
    }
    report["chat_tokens_raw_all_files"] = all_tokens
    out = ROOT / "training" / "k3_prep" / "p0_2_audit.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'dosya':<28} {'kayıt':>5} {'token':>7}  sorunlar")
    for name, info in report["files"].items():
        print(f"{name:<28} {info['rows']:>5} {info['tokens']:>7}  {info['issue_counts']}")
    total_issues = Counter()
    for row in report["rows"]:
        total_issues.update(row["issues"])
    print("\nTOPLAM sorun:", dict(total_issues))
    print("qa_chat split:", report["split"]["train_docs"], "train /",
          report["split"]["validation_docs"], "validation")
    print("validation grupları:", report["split"]["validation_groups"])
    print("train grupları:", report["split"]["train_groups"])
    print("qa payı (token):", round(report["totals"]["qa_train_tokens"]
                                    / report["totals"]["all_train_tokens"] * 100, 3), "%")
    print("JSON:", out)


if __name__ == "__main__":
    main()
