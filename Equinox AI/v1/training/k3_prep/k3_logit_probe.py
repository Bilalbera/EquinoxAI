"""K3 failure ek olcum: logit dejenerasyonu farkli istemlerde ve EOS sonrasi."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

CKPT = ROOT / "training" / "checkpoints" / "equinoxai_k3_refined.pt"
tok = EquinoxaiTokenizer()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state = torch.load(CKPT, map_location="cpu", weights_only=False)
model = EquinoxAI().to(device)
model.load_state_dict(state["model"], strict=True)
model.eval()
eos = chat_format.eos_token_id(tok)


def dist(ids):
    with torch.inference_mode():
        lg = model(torch.tensor([ids], dtype=torch.long, device=device))[0, -1, :].float()
    pr = torch.softmax(lg, dim=-1)
    top = torch.topk(pr, 10)
    return {
        "ids": ids,
        "top10": [(tok.tokenizer.id_to_token(int(i)), round(float(p), 4))
                  for p, i in zip(top.values, top.indices)],
        "entropy": round(float(-(pr * torch.log(pr + 1e-12)).sum()), 3),
        "eos_prob": round(float(pr[eos]), 7),
        "digit_mass": round(float(pr[[tok.encode(str(d))[0] for d in "0123456789"]].sum()), 4),
    }


prompts = {
    "chat": chat_format.build_prompt([], "Merhaba, nasılsın?"),
    "knowledge": chat_format.build_prompt([], "Türkiye'nin başkenti neresidir?"),
    "math": chat_format.build_prompt([], "25 × 16 kaçtır?"),
    "python": chat_format.build_prompt([], "Python'da liste nedir?"),
    "empty_user": "Kullanıcı: \nEquinoxAI: ",
    "after_eos": "Kullanıcı: Merhaba.\nEquinoxAI: Merhaba!" + tok.decode([eos]),
}

out = {}
for name, text in prompts.items():
    out[name] = {"text": text, **dist(tok.encode(text))}

print(json.dumps(out, ensure_ascii=False, indent=2))
(ROOT / "training" / "k3_prep" / "k3_logit_probe.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
