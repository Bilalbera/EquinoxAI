"""EquinoxAI V2 kurtarma denetimi: gerçek örneklerde EOS / maske / hedef doğrulaması."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from tokenizer import EquinoxaiTokenizer
from chat_format import (chat_token_labels, document_token_labels,
                         parse_chat_turns, is_chat_text, eos_token_id)

E_WRONG = 88807
OUT = []


def p(line=""):
    OUT.append(line)
    print(line.encode("ascii", "replace").decode("ascii"), flush=True)


def load_samples(path, n=3):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text") if isinstance(row, dict) else row
            if isinstance(text, str) and text.strip():
                rows.append(text)
            if len(rows) >= n:
                break
    return rows


def audit_sample(tok, text, idx):
    eid = eos_token_id(tok)
    turns = parse_chat_turns(text)
    n_asst = sum(1 for t in turns if t.role == "assistant")
    ids, keep = chat_token_labels(text, tok, eid)

    p(f"\n=== REAL SAMPLE {idx} ===")
    p(f"turns={len(turns)} assistant_turns={n_asst} tokens={len(ids)} kept={sum(keep)}")
    p(f"eos occurrences in ids: {ids.count(eid)}  (expected >= {n_asst})")
    p(f"wrong EOS 88807 occurrences as inserted EOS: {ids.count(E_WRONG)}")
    p(f"last token is EOS: {ids[-1] == eid}")
    eos_positions = [i for i, t in enumerate(ids) if t == eid]
    p(f"EOS positions: {eos_positions[:12]}")
    p(f"EOS kept by mask: {[keep[i] for i in eos_positions[:12]]}")

    # Karakter offset'i ile token indeksini karıştırma: EOS eklenmemiş
    # temel diziyi kullan (offset'ler bu diziyle hizalı).
    enc = tok.tokenizer.encode(text)
    base_ids = list(enc.ids)
    offsets = list(enc.offsets)
    base_ids2, base_keep = chat_token_labels(text, tok, None)
    assert base_ids2 == base_ids

    # Bir assistant turu çevresini göster (gerçek token indeksi).
    first_asst = next(t for t in turns if t.role == "assistant")
    lo = next((i for i, (s, _e) in enumerate(offsets) if s >= first_asst.start), len(base_ids))
    hi = min(len(base_ids), lo + 18)
    p("token window around first assistant turn (idx | keep | id | piece):")
    for i in range(lo, hi):
        piece = tok.decode([base_ids[i]])
        p(f"  {i:4d} | {int(base_keep[i])} | {base_ids[i]:6d} | {piece!r}")

    # Hedef kaydırması: x = ids[:-1], y = ids[1:], mask = keep[1:]
    y = ids[1:]
    m = keep[1:]
    p(f"shift check: len(y)={len(y)} len(mask)={len(m)} equal={len(y) == len(m)}")
    p(f"first kept target index: {m.index(True) if any(m) else None}")
    p(f"EOS kept in target stream: {all(m[i - 1] for i in eos_positions if i > 0)}")

    # Kullanıcı turları maskeli mi? Temel dizi (EOS'suz) üzerinde kontrol et.
    user_positions = []
    for t in turns:
        if t.role != "user":
            continue
        for i, (s, e) in enumerate(offsets):
            if i < len(base_keep) and s >= t.start and e <= t.end and e > s:
                user_positions.append(base_keep[i])
    p(f"user-region tokens kept (should all be 0): {set(user_positions)}")
    return {
        "idx": idx,
        "assistant_turns": n_asst,
        "eos_count": ids.count(eid),
        "wrong_eos": ids.count(E_WRONG),
        "last_is_eos": ids[-1] == eid,
        "eos_kept": all(keep[i] for i in eos_positions),
        "user_masked": set(user_positions) <= {False},
    }


def main():
    tok = EquinoxaiTokenizer()
    eid = eos_token_id(tok)
    p("=" * 66)
    p("EQUINOXAI V2 - CHECKPOINT RESCUE AUDIT")
    p("=" * 66)
    p(f"eos_token_id(tokenizer)         = {eid}")
    p(f"token_to_id('<|im_end|>')       = {tok.tokenizer.token_to_id('<|im_end|>')}")
    p(f"token_to_id('<|endoftext|>')    = {tok.tokenizer.token_to_id('<|endoftext|>')}")
    p(f"token_to_id('<|im_start|>')     = {tok.tokenizer.token_to_id('<|im_start|>')}")
    p(f"token_to_id(' ')                = {tok.tokenizer.token_to_id(' ')}")
    p(f"vocab size                      = {tok.tokenizer.get_vocab_size()}")

    samples = load_samples(ROOT / "training" / "data_v2" / "chat.jsonl", 3)
    results = [audit_sample(tok, s, i) for i, s in enumerate(samples)]

    p("\n" + "=" * 66)
    p("AUDIT SUMMARY")
    p("=" * 66)
    ok = True
    for r in results:
        good = (r["eos_count"] >= r["assistant_turns"] and r["wrong_eos"] == 0
                and r["last_is_eos"] and r["eos_kept"] and r["user_masked"])
        ok = ok and good
        p(f"sample {r['idx']}: asst_turns={r['assistant_turns']} eos={r['eos_count']} "
          f"wrong_eos={r['wrong_eos']} last_eos={r['last_is_eos']} "
          f"eos_kept={r['eos_kept']} user_masked={r['user_masked']} -> {'OK' if good else 'FAIL'}")

    p("\nNon-chat document fallback check:")
    ids, keep = document_token_labels("Bu duz bir belgedir. EOS sona eklenir.", tok, eid)
    p(f"  plain text: last_is_eos={ids[-1] == eid} all_kept={all(keep)}")

    p(f"\nOVERALL: {'PASS' if ok else 'FAIL'}")
    (ROOT / "training" / "rescue_audit_output.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
