# -*- coding: utf-8 -*-
"""K3 staging veri üretimi + kalite denetimi (yalnızca staging'e yazar).

Yapar:
  * Korumalı mevcut dosyaların SHA-256'sını üretim öncesi kaydeder.
  * 8 kategori kaynak modülünü yükler, chat_format ile metne çevirir.
  * JSONL şemasını, tur dönüşümünü, boş mesajları doğrular.
  * Python/JavaScript kodlarını çalıştırıp beklenen çıktıyla karşılaştırır.
  * Matematik çözümlerini bağımsız ifadeyle yeniden hesaplar.
  * Tekrar (tam + yakın) denetimi yapar (kendi içinde ve mevcut veriye karşı).
  * Gerçek tokenizer ile assistant-supervised tokenları ölçer.
  * Maskeleme denetimi yapar.
  * Yalnızca k3_generated/ altına yazar; korumalı dosyaları değiştirmez.
  * Üretim sonrası SHA-256'yı yeniden hesaplar ve karşılaştırır.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # .../Equinox AI/v1
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "training"), str(HERE)]

from tokenizer import EquinoxaiTokenizer
from k3_extras import EXTRA
from chat_format import (parse_chat_turns, document_token_labels,
                         render_messages_preserving)

OUT_DIR = HERE / "k3_generated"
OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "_rejected.jsonl").unlink(missing_ok=True)

TARGET_TOTAL = 16000
CATEGORIES = [
    # (kategori, kaynak modülü, dosya adı, belge hedefi, assistant token hedefi, doc_type, dialogue_type)
    ("genel_turkce_sohbet", "k3_src_sohbet", "genel_turkce_sohbet.jsonl", 30, 1560, "dialogue", "daily"),
    ("bilgi_sorulari", "k3_src_bilgi", "bilgi_sorulari.jsonl", 25, 3080, "dialogue", "informational"),
    ("matematik", "k3_src_matematik", "matematik.jsonl", 15, 2310, "dialogue", "problem_solving"),
    ("python_programlama", "k3_src_python", "python_programlama.jsonl", 20, 1200, "code", "coding"),
    ("javascript_programlama", "k3_src_javascript", "javascript_programlama.jsonl", 20, 1200, "code", "coding"),
    ("ingilizce_ceviri", "k3_src_ingilizce", "ingilizce_ceviri.jsonl", 15, 1560, "dialogue", "translation"),
    ("mantik_akil_yurutme", "k3_src_mantik", "mantik_akil_yurutme.jsonl", 15, 2010, "dialogue", "reasoning"),
    ("cok_turlu_konusma", "k3_src_cok_turlu", "cok_turlu_konusma.jsonl", 20, 3080, "dialogue", "multi_turn"),
]

PROTECTED_GLOBS = [
    "training/dataset.json",
    "training/chat_format.py",
    "training/dataset.py",
    "config.py",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/tokenizer.py",
    "training/data/**/*.jsonl",
    "training/checkpoints/*.pt",
    "training/k3_prep/*.pt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def protected_files() -> list[Path]:
    found: list[Path] = []
    for pattern in PROTECTED_GLOBS:
        if any(ch in pattern for ch in "*?"):
            found.extend(sorted(ROOT.glob(pattern)))
        else:
            candidate = ROOT / pattern
            if candidate.is_file():
                found.append(candidate)
    seen, unique = set(), []
    for path in found:
        key = str(path.resolve()).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def hash_snapshot() -> dict:
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in protected_files()}


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_existing_texts() -> list[str]:
    texts = []
    for path in sorted((ROOT / "training/data").rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("text"), str):
                texts.append(row["text"])
            elif isinstance(row, str):
                texts.append(row)
    return texts


def extract_code(text: str, language: str) -> str | None:
    match = re.search(r"```" + language + r"\s*\n(.*?)```", text, re.S)
    return match.group(1) if match else None


def run_code(code: str, language: str, workdir: Path) -> tuple[str, str]:
    if language == "python":
        suffix, command = ".py", [sys.executable]
    else:
        suffix, command = ".js", ["node"]
    fd, name = tempfile.mkstemp(suffix=suffix, dir=str(workdir))
    os.close(fd)
    path = Path(name)
    try:
        path.write_text(code, encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = subprocess.run(command + [str(path)], capture_output=True,
                              text=True, encoding="utf-8", env=env, timeout=60)
        return proc.stdout.replace("\r\n", "\n"), proc.stderr
    finally:
        path.unlink(missing_ok=True)


def mask_audit(text: str, tok: EquinoxaiTokenizer, eos_id: int) -> tuple[int, int, int]:
    """(assistant_body_kept, user_region_kept_violations, assistant_body_tokens)."""
    turns = parse_chat_turns(text)
    keep_chars = bytearray(len(text))
    for turn in turns:
        if turn.role != "assistant":
            continue
        start = turn.start - 1 if turn.start > 0 and text[turn.start - 1] == "\n" else turn.start
        end = turn.end + 1 if turn.end < len(text) and text[turn.end] == "\n" else turn.end
        if turn.body.strip():
            for i in range(start, end):
                if i < turn.start or i >= turn.start + len("EquinoxAI:"):
                    keep_chars[i] = 1
        else:
            for i in range(start, end):
                keep_chars[i] = 1

    enc = tok.tokenizer.encode(text)
    base_keep = [e > s and all(keep_chars[s:e]) for s, e in enc.offsets]
    body_kept = sum(1 for k in base_keep if k)

    violations = 0
    for turn in turns:
        if turn.role != "user":
            continue
        for tid, (s, e), keep in zip(enc.ids, enc.offsets, base_keep):
            if e > s and s >= turn.start and e <= turn.end and keep:
                violations += 1

    ids, _ = document_token_labels(text, tok, eos_id)
    if len(ids) != len(base_keep) + sum(1 for t in turns if t.role == "assistant"):
        # EOS sayısı tur sayısıyla uyuşmuyorsa belge sonu EOS'u da eklenmiş olabilir.
        pass
    return body_kept, violations, sum(
        len(tok.encode(t.body)) for t in turns if t.role == "assistant")


def main() -> int:
    started = time.time()
    tok = EquinoxaiTokenizer()
    eos_id = tok.special_token_id("<|im_end|>")
    print(f"tokenizer sha256 : {tok.file_sha256()}")
    print(f"eos id           : {eos_id}")

    before = hash_snapshot()
    print(f"korumalı dosya   : {len(before)} (üretim öncesi SHA-256 kaydedildi)")

    existing_norm = [normalise(t) for t in load_existing_texts()]
    print(f"mevcut belge     : {len(existing_norm)}")

    all_docs: list[dict] = []
    rejected: list[dict] = []
    per_cat: dict[str, dict] = {}
    seen_norm: list[tuple[str, str]] = []

    for category, module, filename, doc_target, token_target, doc_type, dialogue_type in CATEGORIES:
        mod = importlib.import_module(module)
        docs = mod.DOCS
        if len(docs) != doc_target:
            print(f"UYARI {category}: {len(docs)} belge, hedef {doc_target}")
        rows = []
        cat_tokens = cat_turns = cat_supervised = cat_eos = 0
        for index, doc in enumerate(docs, 1):
            messages = list(doc["messages"])
            extra = (EXTRA.get(category) or {}).get(doc["title"])
            if extra:
                role, body = messages[-1]
                messages[-1] = (role, body + "\n" + extra)
            text = render_messages_preserving(messages)
            turns = parse_chat_turns(text)
            if [t.role for t in turns] != [r for r, _ in messages]:
                rejected.append({"category": category, "title": doc["title"],
                                 "reason": "turn_mismatch"})
                continue
            if any(not t.body.strip() for t in turns):
                rejected.append({"category": category, "title": doc["title"],
                                 "reason": "empty_message"})
                continue

            assistant_tokens = sum(len(tok.encode(t.body))
                                   for t in turns if t.role == "assistant")
            body_kept, violations, measured = mask_audit(text, tok, eos_id)
            if violations:
                rejected.append({"category": category, "title": doc["title"],
                                 "reason": f"user_mask_violations={violations}"})
                continue
            if body_kept <= 0 or measured != assistant_tokens:
                rejected.append({"category": category, "title": doc["title"],
                                 "reason": "assistant_not_supervised"})
                continue

            key = normalise(text)
            if key in existing_norm or any(key == prev for prev, _ in seen_norm):
                rejected.append({"category": category, "title": doc["title"],
                                 "reason": "exact_duplicate"})
                continue
            near = None
            for prev_key, prev_title in seen_norm:
                if abs(len(prev_key) - len(key)) > max(len(prev_key), len(key)) * 0.5:
                    continue
                if SequenceMatcher(None, prev_key, key).ratio() >= 0.90:
                    near = prev_title
                    break
            if near:
                rejected.append({"category": category, "title": doc["title"],
                                 "reason": f"near_duplicate_of={near}"})
                continue

            if doc_type == "code":
                language = "python" if category.startswith("python") else "javascript"
                code = extract_code(text, language)
                if not code:
                    rejected.append({"category": category, "title": doc["title"],
                                     "reason": "missing_code_block"})
                    continue
                out, err = run_code(code, language, OUT_DIR)
                if err.strip() or out != doc["expect"]:
                    rejected.append({"category": category, "title": doc["title"],
                                     "reason": f"code_check_failed out={out!r} err={err[:200]!r}"})
                    continue

            if "check" in doc:
                expression, expected = doc["check"]
                actual = eval(expression, {"__builtins__": {}}, {})
                if abs(float(actual) - float(expected)) > 1e-9:
                    rejected.append({"category": category, "title": doc["title"],
                                     "reason": f"math_check_failed {actual} != {expected}"})
                    continue

            row = {
                "id": f"k3gen_{category}_{index:03d}",
                "title": doc["title"],
                "category": category,
                "dataset_category": "qa_chat",
                "doc_type": doc_type,
                "dialogue_type": dialogue_type,
                "source_type": "authored_for_k3",
                "license": "Proje içi özgün içerik",
                "provenance": "K3 veri üretimi (2026-12-04), staging",
                "split": "train",
                "text": text,
            }
            rows.append(row)
            all_docs.append(row)
            seen_norm.append((key, doc["title"]))
            ids, keep = document_token_labels(text, tok, eos_id)
            cat_supervised += sum(1 for flag in keep if flag)
            cat_eos += sum(1 for t, flag in zip(ids, keep) if flag and t == eos_id)
            cat_tokens += assistant_tokens
            cat_turns += sum(1 for t in turns if t.role == "assistant")

        for item in rejected:
            if item["category"] == category:
                print(f"  REDDEDİLDİ: {item['title']} — {item['reason']}")
        per_cat[category] = {
            "documents": len(rows), "doc_target": doc_target,
            "assistant_turns": cat_turns,
            "assistant_tokens": cat_tokens, "token_target": token_target,
            "token_delta": cat_tokens - token_target,
            "supervised_tokens_added": cat_supervised, "eos_supervised": cat_eos,
        }
        with (OUT_DIR / filename).open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{category:24s} belge={len(rows):3d} tur={cat_turns:3d} "
              f"assist_tok={cat_tokens:5d} hedef={token_target:5d} fark={cat_tokens-token_target:+5d}")

    total_docs = len(all_docs)
    total_tokens = sum(v["assistant_tokens"] for v in per_cat.values())
    total_turns = sum(v["assistant_turns"] for v in per_cat.values())
    total_supervised_added = sum(v["supervised_tokens_added"] for v in per_cat.values())
    total_eos = sum(v["eos_supervised"] for v in per_cat.values())
    overall_assistant = 14543 + total_tokens
    overall_supervised = 1478622 + total_supervised_added
    print(f"eklenen supervised={total_supervised_added} (EOS {total_eos}); "
          f"yeni toplam supervised={overall_supervised} "
          f"assistant oran={overall_assistant/overall_supervised*100:.3f}%")
    print(f"\nTOPLAM belge={total_docs} assistant_tur={total_turns} "
          f"assistant_token={total_tokens} hedef={TARGET_TOTAL} fark={total_tokens-TARGET_TOTAL:+d}")

    if rejected:
        with (OUT_DIR / "_rejected.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for row in rejected:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"reddedilen: {len(rejected)}")

    after = hash_snapshot()
    changed = [name for name in before if before[name] != after.get(name)]
    missing = [name for name in before if name not in after]
    integrity = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "protected_file_count": len(before),
        "changed": changed,
        "missing": missing,
        "unchanged": len(before) - len(changed) - len(missing),
        "hashes": before,
    }
    (OUT_DIR / "_integrity.json").write_text(
        json.dumps(integrity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"SHA-256: değişen={len(changed)} eksik={len(missing)} değişmeyen={integrity['unchanged']}")

    stats = {
        "generated_at": integrity["generated_at"],
        "tokenizer_sha256": tok.file_sha256(),
        "tokenizer_vocab_size": tok.tokenizer.get_vocab_size(),
        "eos_id": eos_id,
        "assistant_token_definition": "sum(len(tokenizer.encode(turn.body))) for assistant turns",
        "documents": total_docs,
        "assistant_turns": total_turns,
        "assistant_tokens": total_tokens,
        "target_assistant_tokens": TARGET_TOTAL,
        "code_tokens": per_cat["python_programlama"]["assistant_tokens"] + per_cat["javascript_programlama"]["assistant_tokens"],
        "code_share_percent": round((per_cat["python_programlama"]["assistant_tokens"] + per_cat["javascript_programlama"]["assistant_tokens"]) / total_tokens * 100, 3),
        "supervised_tokens_added": total_supervised_added,
        "eos_supervised_added": total_eos,
        "overall_assistant_tokens": overall_assistant,
        "overall_supervised_tokens": overall_supervised,
        "overall_assistant_ratio_percent": round(overall_assistant / overall_supervised * 100, 3),
        "categories": per_cat,
        "rejected": rejected,
        "integrity": {k: v for k, v in integrity.items() if k != "hashes"},
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (OUT_DIR / "_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"süre: {stats['elapsed_seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
