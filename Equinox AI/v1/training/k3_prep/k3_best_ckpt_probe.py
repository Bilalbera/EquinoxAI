"""P0-1 doğrulaması: eski (sonda boşluk) ve yeni (boşluksuz) istem karşılaştırması.

Checkpoint'ler yalnızca okunur (torch.load); hiçbir dosya yazılmaz. Her
checkpoint için SHA-256 önce ve sonra hesaplanır.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CHECKPOINTS = [
    ("K3 best", "equinoxai_k3_best.pt"),
    ("K3 Refined final", "equinoxai_k3_refined.pt"),
    ("K3 Refined best", "equinoxai_k3_refined_best.pt"),
]
MESSAGE = "Merhaba, nasılsın?"
OUT = ROOT / "training" / "k3_prep" / "p0_1_checkpoint_probe.json"

tok = EquinoxaiTokenizer()
id2 = tok.tokenizer.id_to_token
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
digit_ids = [tok.encode(str(d))[0] for d in "0123456789"]

new_prompt = chat_format.build_prompt([], MESSAGE)
old_prompt = new_prompt + " "  # P0-1 öncesi davranış
assert old_prompt.endswith("EquinoxAI: ") and new_prompt.endswith("EquinoxAI:")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(prompt):
    ids = tok.encode(prompt)
    return {"text": prompt, "ids": ids, "last_id": ids[-1], "last_piece": id2(ids[-1])}


before = {name: sha256(ROOT / "training" / "checkpoints" / name) for _, name in CHECKPOINTS}
results = []

for label, name in CHECKPOINTS:
    path = ROOT / "training" / "checkpoints" / name
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI().to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    entry = {"label": label, "file": name, "step": state.get("step"),
             "old_prompt": describe(old_prompt), "new_prompt": describe(new_prompt)}

    for key in ("old_prompt", "new_prompt"):
        ids = entry[key]["ids"]
        with torch.inference_mode():
            logits = model(torch.tensor([ids], dtype=torch.long, device=device))[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, 10)
        entry[key]["top10"] = [
            {"id": int(i), "piece": id2(int(i)), "prob": round(float(p), 6)}
            for p, i in zip(top.values, top.indices)
        ]
        entry[key]["digit_mass"] = round(float(probs[digit_ids].sum()), 6)
        entry[key]["space_prob"] = round(float(probs[tok.encode(" ")[0]]), 6)
        with torch.inference_mode():
            out = model.generate(torch.tensor([ids], dtype=torch.long, device=device),
                                 max_new_tokens=10, temperature=1.0, top_k=1,
                                 eos_token_id=None)
        new_ids = out[0, len(ids):].tolist()
        entry[key]["greedy_10_ids"] = new_ids
        entry[key]["greedy_10_text"] = tok.decode(new_ids)
        entry[key]["greedy_first_is_digit"] = bool(0 <= new_ids[0] < 10) if new_ids else False

    results.append(entry)
    print(f"{label:<18} step={entry['step']:<5} "
          f"eski: son={entry['old_prompt']['last_id']}({entry['old_prompt']['last_piece']!r}) "
          f"rakam={entry['old_prompt']['digit_mass']:.4f} | "
          f"yeni: son={entry['new_prompt']['last_id']}({entry['new_prompt']['last_piece']!r}) "
          f"rakam={entry['new_prompt']['digit_mass']:.4f} | "
          f"greedy: {entry['old_prompt']['greedy_10_text']!r} -> {entry['new_prompt']['greedy_10_text']!r}")
    del model

after = {name: sha256(ROOT / "training" / "checkpoints" / name) for _, name in CHECKPOINTS}
unchanged = {name: before[name] == after[name] for name in before}

payload = {
    "message": MESSAGE,
    "checkpoints": results,
    "sha256_before": before,
    "sha256_after": after,
    "sha256_unchanged": unchanged,
    "all_unchanged": all(unchanged.values()),
}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

print()
for name in before:
    print(("OK  " if unchanged[name] else "FAIL"), name, before[name][:16])
print("JSON:", OUT)
