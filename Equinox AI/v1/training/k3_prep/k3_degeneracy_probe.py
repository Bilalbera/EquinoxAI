"""K3 failure: rakam cokusu global mi, kisa-istem OOD mi? Kanit olcumu."""
import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CKPT = ROOT / "training" / "checkpoints" / "equinoxai_k3_refined.pt"
DATA = ROOT / "training" / "dataset.json"
tok = EquinoxaiTokenizer()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state = torch.load(CKPT, map_location="cpu", weights_only=False)
model = EquinoxAI().to(device)
model.load_state_dict(state["model"], strict=True)
model.eval()
eos = chat_format.eos_token_id(tok)
digit_ids = [tok.encode(str(d))[0] for d in "0123456789"]
digit_set = set(digit_ids)


def top_of(ids):
    with torch.inference_mode():
        pr = torch.softmax(model(torch.tensor([ids], dtype=torch.long, device=device))[0, -1, :].float(), -1)
    t = torch.topk(pr, 3)
    return {"top": [(tok.tokenizer.id_to_token(int(i)), round(float(p), 4))
                    for p, i in zip(t.values, t.indices)],
            "digit_mass": round(float(pr[digit_ids].sum()), 4),
            "entropy": round(float(-(pr * torch.log(pr + 1e-12)).sum()), 3)}


# 1) Embedding normlari ve h·e katkilari
emb = model.embedding.weight.detach().float()
norm = emb.norm(dim=1)
key = {",": ",", ".": ".", "the": "Ġthe", "space": "Ġ", "1": "1", "0": "0",
       "2": "2", "ve": "Ġve", "Kaynak": "Kay", "Kullanıcı": "K"}
emb_norms = {}
for name, piece in key.items():
    tid = tok.tokenizer.token_to_id(piece)
    if tid is not None:
        emb_norms[name] = {"id": tid, "norm": round(float(norm[tid]), 3)}

# 2) Gercek 1000-token validation penceresinde konum bazli top-1
cache = Path(tempfile.mkdtemp(prefix="k3deg_"))
ds = CategoryDataset.from_json(DATA, tok, config.MAX_SEQ_LEN, seed=42,
                               validation_fraction=0.1, cache_dir=cache,
                               eos_token_id=eos, manifest_dir=DATA.parent)
window = ds.validation_windows(1, 1)[0][0]
x = window[:-1].long().to(device)
y = window[1:].long().to(device)
with torch.inference_mode():
    logits = model(x.unsqueeze(0))[0]
pred = logits.argmax(-1)
correct = int((pred == y).sum())
print(f"VALIDATION WINDOW: top1 accuracy {correct}/{y.numel()} = {100*correct/y.numel():.2f}%")
digit_pred_share = float(torch.isin(pred, torch.tensor(digit_ids, device=device)).float().mean())
print(f"  digit predictions share: {100*digit_pred_share:.2f}%")
per_pos = []
for pos in [0, 10, 50, 200, 500, 900]:
    if pos >= y.numel():
        continue
    row = logits[pos].float()
    pr = torch.softmax(row, -1)
    t = torch.topk(pr, 3)
    per_pos.append({"pos": pos,
                    "target": tok.tokenizer.id_to_token(int(y[pos])),
                    "top1": tok.tokenizer.id_to_token(int(t.indices[0])),
                    "top1_prob": round(float(t.values[0]), 4),
                    "digit_mass": round(float(pr[digit_ids].sum()), 4),
                    "correct": bool(pred[pos] == y[pos])})

# 3) Uzun baglam: ayni istemi 800 tokenlik gercek metinle besle
filler = tok.decode(window[:800].tolist())
long_ids = tok.encode(filler) + tok.encode("\nKullanıcı: Merhaba, nasılsın?\nEquinoxAI: ")
long_ids = long_ids[-config.MAX_SEQ_LEN:]
probe = {
    "short_prompt": top_of(tok.encode(chat_format.build_prompt([], "Merhaba, nasılsın?"))),
    "no_trailing_space": top_of(tok.encode("Kullanıcı: Merhaba, nasılsın?\nEquinoxAI:")),
    "long_context_800": top_of(long_ids),
    "long_context_len": len(long_ids),
}

print(json.dumps({"emb_norms": emb_norms,
                  "window_accuracy": round(100*correct/y.numel(), 2),
                  "digit_pred_share": round(100*digit_pred_share, 2),
                  "per_position": per_pos,
                  "context_probe": probe}, ensure_ascii=False, indent=2))
(ROOT / "training" / "k3_prep" / "k3_degeneracy_probe.json").write_text(
    json.dumps({"emb_norms": emb_norms,
                "window_accuracy": round(100*correct/y.numel(), 2),
                "digit_pred_share": round(100*digit_pred_share, 2),
                "per_position": per_pos,
                "context_probe": probe}, ensure_ascii=False, indent=2), encoding="utf-8")
