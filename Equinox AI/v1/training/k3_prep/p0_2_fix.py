"""P0-2 veri düzeltmesi: qa_chat_0N diyaloglarını K3 chat formatına çevirir.

Kurallar:
- Yalnızca yapısı kesin olan kayıtlar dönüştürülür (2 konuşmacı, kesintisiz
  sıra, Kullanıcı ile başlar, EquinoxAI ile biter, son cevap tam cümle).
- Eksik/bozuk kayıtlar tamamlanmaz; karantina dosyasına gerekçesiyle yazılır.
- Orijinaller önce yedeklenir; yedek varsa yeniden yazılmaz.
- Her kaydın mevcut train/validation tarafı ölçülür ve ``split`` ipucuyla
  sabitlenir; düzeltme sonrası hiçbir kayıt taraf değiştirmez.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import chat_format  # noqa: E402
import config  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

QA = ROOT / "training" / "data" / "qa_chat"
K3PREP = ROOT / "training" / "k3_prep"
BACKUP = K3PREP / "backup_before_p0_2"
QUARANTINE = K3PREP / "p0_2_quarantine.jsonl"
MANIFEST = K3PREP / "p0_2_fix_manifest.json"
FILES = [f"qa_chat_{i:02d}.jsonl" for i in range(1, 9)]
TERMINAL = tuple(".!?…;\"'”’)]}»:")
HEADER_PREFIX = "Kaynak:"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(text):
    turns, other = [], []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if ":" not in line:
            other.append(line)
            continue
        role, body = line.split(":", 1)
        turns.append((role.strip(), body.strip()))
    return turns, other


def convert(text):
    """(yeni_metin, rol_eşlemesi, sorunlar) döndürür; sorun varsa metin yok."""
    turns, other = parse(text)
    if other:
        return None, None, ["non_dialogue_lines"]
    if not turns:
        return None, None, ["no_turns"]
    if turns[0][0] != "Kaynak":
        return None, None, ["missing_provenance_header"]
    if "Lisans:" not in turns[0][1]:
        return None, None, ["header_without_license"]
    dialogue = turns[1:]
    names = list(dict.fromkeys(role for role, _ in dialogue))
    if len(names) != 2:
        return None, None, ["not_two_speakers"]
    if dialogue[0][0] != names[0]:
        return None, None, ["unexpected_first_speaker"]
    expected = [names[i % 2] for i in range(len(dialogue))]
    if [role for role, _ in dialogue] != expected:
        return None, None, ["alternation_broken"]
    if any(not body for _, body in dialogue):
        return None, None, ["empty_turn"]
    if dialogue[-1][0] != names[1]:
        return None, None, ["missing_assistant"]
    if not dialogue[-1][1].endswith(TERMINAL):
        return None, None, ["truncated_tail"]

    mapping = {names[0]: "Kullanıcı", names[1]: "EquinoxAI"}
    role_names = {names[0]: "user", names[1]: "assistant"}
    messages = [(role_names[role], body) for role, body in dialogue]
    rendered = chat_format.render_messages(messages)
    lines = rendered.split("\n")
    if not lines[0].startswith(chat_format.USER_PREFIX):
        return None, None, ["render_not_user_first"]
    if any(not line.startswith(chat_format.USER_PREFIX) and
           not line.startswith(chat_format.ASSISTANT_TURN_PREFIX) for line in lines):
        return None, None, ["render_bad_prefix"]
    return rendered, mapping, []


def main():
    apply = "--apply" in sys.argv
    if not BACKUP.exists():
        BACKUP.mkdir(parents=True)
        for name in FILES:
            shutil.copy2(QA / name, BACKUP / name)
        print(f"Yedek oluşturuldu: {BACKUP}")
    else:
        print(f"Yedek mevcut, yeniden yazılmadı: {BACKUP}")

    backup_hashes = {name: sha256(BACKUP / name) for name in FILES}

    tok = EquinoxaiTokenizer()
    ds = CategoryDataset.from_json(ROOT / "training" / "dataset.json", tok, config.MAX_SEQ_LEN,
                                   seed=42, validation_fraction=0.1,
                                   cache_dir=Path(tempfile.mkdtemp(prefix="p0_2_fix_")),
                                   eos_token_id=chat_format.eos_token_id(tok))
    side = {}
    for split, docs in (("train", ds.train["qa_chat"]), ("validation", ds.validation["qa_chat"])):
        for doc in docs:
            if doc.group in side and side[doc.group] != split:
                raise SystemExit(f"grup iki tarafta: {doc.group}")
            side[doc.group] = split

    log = []
    quarantined = []
    for name in FILES:
        rows = [json.loads(line) for line in (BACKUP / name).open(encoding="utf-8-sig")
                if line.strip()]
        new_rows = []
        for index, row in enumerate(rows):
            group = (f"topic:qa_chat:{row['topic'].strip().casefold()}" if row.get("topic")
                     else f"title:qa_chat:{str(row['title']).strip().casefold()}")
            if group not in side:
                raise SystemExit(f"grup bulunamadı: {name}:{index} {group}")
            text, mapping, problems = convert(row.get("text", ""))
            if problems:
                quarantined.append({"source_file": name, "index": index,
                                    "title": row.get("title"), "reason": problems,
                                    "original_row": row})
                log.append({"file": name, "index": index, "title": row.get("title"),
                            "status": "quarantined", "problems": problems})
                continue
            fixed = dict(row)
            fixed["text"] = text
            fixed["split"] = side[group]
            new_rows.append(fixed)
            log.append({"file": name, "index": index, "title": row.get("title"),
                        "status": "converted", "roles": mapping,
                        "split": side[group], "turns": len(text.split("\n"))})

        print(f"{name}: {len(rows)} -> {len(new_rows)} kayıt "
              f"({len(rows) - len(new_rows)} karantina)")
        if apply:
            target = QA / name
            with target.open("w", encoding="utf-8", newline="\n") as handle:
                for row in new_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    if apply:
        with QUARANTINE.open("w", encoding="utf-8", newline="\n") as handle:
            for item in quarantined:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest = {
        "applied": apply,
        "backup_dir": str(BACKUP),
        "sha256_before": backup_hashes,
        "sha256_after": {name: sha256(QA / name) for name in FILES} if apply else {},
        "converted": sum(1 for item in log if item["status"] == "converted"),
        "quarantined": len(quarantined),
        "split_counts": dict(Counter(item.get("split") for item in log
                                     if item["status"] == "converted")),
        "records": log,
        "quarantine_file": str(QUARANTINE),
    }
    if apply:
        MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("applied", "converted", "quarantined",
                                               "split_counts")}, ensure_ascii=False))
    for item in quarantined:
        print("KARANTİNA:", item["source_file"], item["index"], item["title"], item["reason"])
    print("Uygulanmadı (--apply yok)." if not apply else f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
