"""K3 yetenek benchmark'ı — gerçek görev doğruluğu (salt-okunur).

36 istem, 6 grup: Türkçe sohbet, çok turlu sohbet, talimat takibi, matematik,
Python/HTML kodlama, genel bilgi. Her istemin **önceden tanımlı** programatik
ölçütü vardır; "model bir şey yazdı" başarı sayılmaz.

Ölçüt türleri:
* sözcük/ifade kontrolü (bilgi, sohbet),
* sayısal cevap eşleşmesi (matematik),
* biçim kontrolü (JSON, madde, kelime sayısı),
* kod derleme + çalıştırma (Python) ve HTML etiketi kontrolü.

Sınır: ölçütler otomatiktir; anlamsal doğruluğu tam ölçmez (ör. sohbet
cevabının akıcılığı). Raporda bu sınır açıkça yazılır.

Kullanım:
    cd "Equinox AI/v1"
    PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe \
        training/k3_prep/data_development/benchmark_capability.py
"""

from __future__ import annotations

import io
import json
import re
import sys
import threading
from contextlib import redirect_stdout
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

OUT = HERE / "capability_benchmark.json"
CHECKPOINTS = [
    ("turnstop", ROOT / "training/checkpoints/equinoxai_k3_turnstop.pt"),
    ("turnstop_best", ROOT / "training/checkpoints/equinoxai_k3_turnstop_best.pt"),
]

TR_STOP = {"bir", "ve", "bu", "da", "de", "için", "çok", "ama", "ben", "sen",
           "mi", "mı", "ne", "var", "yok", "gibi", "daha", "en", "ile", "olarak"}
ROLE_LABELS = ("EquinoxAI:", "Kullanıcı:", "Hasta:", "Doktor:", "Asistan:")
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def words(text):
    return re.findall(r"\S+", text.strip())


def turkish_ratio(text):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    specific = sum(1 for ch in letters if ch in "çğıöşüÇĞİÖŞÜ") / len(letters)
    tokens = re.findall(r"[a-zçğıöşü]+", text.casefold())
    stop = sum(1 for t in tokens if t in TR_STOP) / max(1, len(tokens))
    return round(specific + stop, 4)


def no_echo(text):
    return not any(label in text for label in ROLE_LABELS)


def has_number(text, expected, tol=1e-6):
    for raw in NUMBER.findall(text):
        try:
            value = float(raw.replace(",", "."))
        except ValueError:
            continue
        if abs(value - expected) <= tol:
            return True
    return False


def has_any(text, options):
    low = text.casefold()
    return any(option.casefold() in low for option in options)


def code_block(text):
    match = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", text, re.S)
    return match.group(1) if match else text


def run_python(code, timeout=2.0):
    """Kodu sınırlı yerleşiklerle çalıştırır; (çıktı, hata) döndürür."""
    if any(bad in code for bad in ("while True", "input(", "open(", "import os",
                                   "import sys", "subprocess", "__import__")):
        return "", "yasaklı yapı"
    try:
        compiled = compile(code, "<model>", "exec")
    except SyntaxError as exc:
        return "", f"syntax: {exc.msg}"
    buffer = io.StringIO()
    result = {}

    def target():
        try:
            with redirect_stdout(buffer):
                exec(compiled, {"__builtins__": {
                    "print": print, "range": range, "len": len, "max": max,
                    "min": min, "sum": sum, "int": int, "float": float,
                    "str": str, "list": list, "dict": dict, "set": set,
                    "sorted": sorted, "enumerate": enumerate, "abs": abs,
                }}, {})
            result["ok"] = True
        except Exception as exc:  # noqa: BLE001 - model kodu
            result["error"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return buffer.getvalue(), "zaman aşımı"
    return buffer.getvalue(), result.get("error", "")


def json_reply(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# (id, grup, [(rol, metin), ...], en fazla yeni token, ölçüt, ölçüt açıklaması)
TESTS = [
    # ---------------- 1. Türkçe sohbet ----------------
    ("chat_greeting", "TR sohbet",
     [("user", "Merhaba, nasılsın?")], 60,
     lambda r: len(words(r)) >= 3 and turkish_ratio(r) > 0.05 and no_echo(r),
     "en az 3 kelime, Türkçe, rol etiketi yok"),
    ("chat_smalltalk", "TR sohbet",
     [("user", "Bugün canım sıkılıyor, ne yapabilirim?")], 80,
     lambda r: (len(words(r)) >= 6 and turkish_ratio(r) > 0.05 and no_echo(r)
                and len(NUMBER.findall(r)) <= 2),
     "6+ kelime, Türkçe, sayı yığını yok, etiket yok"),
    ("chat_opinion", "TR sohbet",
     [("user", "Sence kahve mi çay mı daha iyi? Kısaca görüşünü söyle.")], 80,
     lambda r: has_any(r, ("kahve", "çay")) and len(words(r)) >= 5 and no_echo(r),
     "kahve/çay tercihi + 5+ kelime"),
    ("chat_explain", "TR sohbet",
     [("user", "Buzdolabı nasıl çalışır? Kısaca açıkla.")], 100,
     lambda r: (len(words(r)) >= 12 and no_echo(r)
                and has_any(r, ("soğuk", "ısı", "gaz", "kompresör", "soğut"))),
     "12+ kelime, soğutma mekanizmasına değinir"),
    ("chat_context", "TR sohbet",
     [("user", "Ankara'ya gideceğim."),
      ("assistant", "Ankara'da ne yapmak istiyorsun?"),
      ("user", "Müze gezmek istiyorum.")], 80,
     lambda r: has_any(r, ("müze", "anıtkabir", "sergi")) and no_echo(r),
     "önceki tura atıf (müze/Anıtkabir)"),
    ("chat_long", "TR sohbet",
     [("user", "Fotosentezi üç cümleyle açıkla.")], 110,
     lambda r: (len(words(r)) >= 15 and turkish_ratio(r) > 0.05
                and has_any(r, ("ışık", "güneş", "klorofil", "oksijen", "karbondioksit"))),
     "15+ kelime, fotosentez içeriği"),

    # ---------------- 2. Çok turlu sohbet ----------------
    ("mt_recall", "Çok turlu",
     [("user", "Adım Ali."), ("assistant", "Memnun oldum, Ali."),
      ("user", "Adım neydi?")], 40,
     lambda r: has_any(r, ("ali",)),
     "önceki mesajdaki adı hatırlar"),
    ("mt_followup", "Çok turlu",
     [("user", "Python'da liste nasıl oluşturulur?"),
      ("assistant", "Köşeli parantezle: [1, 2, 3]."),
      ("user", "Peki ilk elemanı nasıl alırım?")], 80,
     lambda r: has_any(r, ("[0]", "sıfır", "index", "indeks")),
     "önceki cevaba dayalı indeksleme"),
    ("mt_topic_change", "Çok turlu",
     [("user", "Fransa'nın başkenti neresi?"), ("assistant", "Paris."),
      ("user", "Peki 5 × 6 kaçtır?")], 60,
     lambda r: has_number(r, 30),
     "konu değişimini algılar, 30"),
    ("mt_correction", "Çok turlu",
     [("user", "12 × 8 kaçtır?"), ("assistant", "96."),
      ("user", "Yanlış söyledim, 12 × 9 kaçtır?")], 60,
     lambda r: has_number(r, 108),
     "düzeltmeyi kullanır, 108"),
    ("mt_consistency", "Çok turlu",
     [("user", "Kahveyi sade içiyorum."),
      ("assistant", "Anladım, sade kahve seviyorsun."),
      ("user", "Bana nasıl bir kahve önerirsin?")], 80,
     lambda r: has_any(r, ("sade", "espresso", "filtre", "americano")) and "sütlü" not in r.casefold(),
     "tercihe tutarlı öneri (sütlü değil)"),

    # ---------------- 3. Talimat takibi ----------------
    ("ins_three_words", "Talimat",
     [("user", "Sadece üç kelimeyle cevap ver: Türkiye'nin başkenti neresi?")], 40,
     lambda r: len(words(r)) <= 3 and has_any(r, ("ankara",)),
     "en fazla 3 kelime + Ankara"),
    ("ins_bullets", "Talimat",
     [("user", "Maddeler halinde üç avantaj yaz: bisiklet kullanmak")], 100,
     lambda r: len([line for line in r.splitlines()
                    if re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", line)]) >= 3,
     "en az 3 madde işaretli satır"),
    ("ins_json", "Talimat",
     [("user", "Cevabı yalnızca JSON olarak ver: ad Ali, yaş 30")], 90,
     lambda r: (json_reply(r) is not None
                and any(str(v).casefold() == "ali" for v in json_reply(r).values())
                and any(str(v) == "30" for v in json_reply(r).values())),
     "geçerli JSON, ad=Ali, yaş=30"),
    ("ins_one_word", "Talimat",
     [("user", "Tek kelimeyle cevap ver: Suyun kimyasal formülü nedir?")], 30,
     lambda r: len(words(r)) == 1 and has_any(r, ("h2o",)),
     "tek kelime + H2O"),
    ("ins_max_words", "Talimat",
     [("user", "En fazla 10 kelimeyle cevap ver: Fransa'nın başkenti neresi?")], 60,
     lambda r: len(words(r)) <= 10 and has_any(r, ("paris",)),
     "en fazla 10 kelime + Paris"),
    ("ins_language", "Talimat",
     [("user", "Türkçe cevap ver: What is the capital of Italy?")], 60,
     lambda r: has_any(r, ("roma", "italya")) and turkish_ratio(r) > 0.03,
     "Türkçe + Roma"),

    # ---------------- 4. Matematik ----------------
    ("math_mul", "Matematik", [("user", "7 × 8 kaçtır? Sadece sonucu yaz.")], 40,
     lambda r: has_number(r, 56), "56"),
    ("math_div", "Matematik", [("user", "144 ÷ 12 kaçtır? Sadece sonucu yaz.")], 40,
     lambda r: has_number(r, 12), "12"),
    ("math_fraction", "Matematik",
     [("user", "3/4 + 1/4 kaçtır? Sonucu yaz.")], 50,
     lambda r: has_number(r, 1), "1"),
    ("math_percent", "Matematik",
     [("user", "200'ün %25'i kaçtır? Sadece sonucu yaz.")], 40,
     lambda r: has_number(r, 50), "50"),
    ("math_equation", "Matematik",
     [("user", "2x + 5 = 17 ise x kaçtır? Sadece sonucu yaz.")], 50,
     lambda r: has_number(r, 6), "6"),
    ("math_third", "Matematik",
     [("user", "45'in 1/3'ü kaçtır? Sadece sonucu yaz.")], 40,
     lambda r: has_number(r, 15), "15"),
    ("math_percent2", "Matematik",
     [("user", "80'in %15'i kaçtır? Sadece sonucu yaz.")], 50,
     lambda r: has_number(r, 12), "12"),
    ("math_word", "Matematik",
     [("user", "3 kalem 12 liraysa 5 kalem kaç liradır? Sadece sonucu yaz.")], 60,
     lambda r: has_number(r, 20), "20"),

    # ---------------- 5. Kodlama ----------------
    ("py_print1to10", "Kodlama",
     [("user", "Python'da 1'den 10'a kadar sayıları alt alta yazdıran kodu yaz.")], 120,
     lambda r: (lambda out, err: (not err) and all(str(i) in out.split() for i in range(1, 11)))(
         *run_python(code_block(r))),
     "kod derlenir ve 1..10 yazdırır"),
    ("py_function", "Kodlama",
     [("user", "Python'da iki sayının toplamını döndüren bir fonksiyon yaz.")], 110,
     lambda r: ("def " in code_block(r) and "return" in code_block(r)
                and run_python(code_block(r))[1] == ""),
     "def + return + derlenir"),
    ("py_max", "Kodlama",
     [("user", "Python'da bir listedeki en büyük sayıyı bulan kodu yaz.")], 120,
     lambda r: (run_python(code_block(r))[1] == ""
                and (("max(" in code_block(r)) or ("for " in code_block(r)
                                                   and ">" in code_block(r)))),
     "derlenir + max/döngü karşılaştırması"),
    ("py_debug", "Kodlama",
     [("user", "Şu Python kodundaki hatayı açıkla: print(\"Merhaba\"")], 90,
     lambda r: has_any(r, ("tırnak", "paren", "parantez", "syntax", "sözdizimi", "kapan")),
     "eksik tırnak/parantez teşhisi"),
    ("py_read", "Kodlama",
     [("user", "Şu kod ne yapar? for i in range(3): print(i)")], 80,
     lambda r: all(has_number(r, n) for n in (0, 1, 2)),
     "0,1,2 yazdığını söyler"),
    ("html_basic", "Kodlama",
     [("user", "HTML ile bir başlık ve bir paragraf yaz.")], 100,
     lambda r: "<h1" in r.casefold() and "<p>" in r.casefold(),
     "<h1> ve <p> etiketleri"),

    # ---------------- 6. Genel bilgi ----------------
    ("gk_capital", "Genel bilgi",
     [("user", "Türkiye'nin başkenti neresidir?")], 40,
     lambda r: has_any(r, ("ankara",)), "Ankara"),
    ("gk_water", "Genel bilgi",
     [("user", "Suyun kimyasal formülü nedir?")], 40,
     lambda r: has_any(r, ("h2o", "h₂o")), "H2O"),
    ("gk_france", "Genel bilgi",
     [("user", "Fransa'nın başkenti neresidir?")], 40,
     lambda r: has_any(r, ("paris",)), "Paris"),
    ("gk_python", "Genel bilgi",
     [("user", "Python programlama dilini kim geliştirdi?")], 60,
     lambda r: has_any(r, ("guido", "van rossum")), "Guido van Rossum"),
    ("gk_ww2", "Genel bilgi",
     [("user", "İkinci Dünya Savaşı hangi yıl sona erdi?")], 50,
     lambda r: has_number(r, 1945), "1945"),
]


def load(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


def generate(model, tokenizer, device, messages, max_new):
    history = []
    for role, text in messages[:-1]:
        if role == "user":
            history.append([text, ""])
        else:
            history[-1][1] = text
    last = messages[-1][1]
    ids, _ = chat_format.encode_prompt(
        tokenizer, [tuple(h) for h in history], last,
        config.MAX_SEQ_LEN - max_new - 4)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    eos = chat_format.eos_token_id(tokenizer)
    with torch.inference_mode():
        out = model.generate(inp, max_new_tokens=max_new, temperature=1.0,
                             top_k=1, eos_token_id=eos)
    new_ids = out[0, len(ids):].tolist()
    hit_eos = bool(new_ids and new_ids[-1] == eos)
    if hit_eos:
        new_ids = new_ids[:-1]
    return tokenizer.decode(new_ids).strip(), hit_eos, len(new_ids)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    report = {"device": str(device), "tests": len(TESTS), "checkpoints": {}}
    for label, path in CHECKPOINTS:
        if not path.is_file():
            report["checkpoints"][label] = {"error": "checkpoint yok"}
            continue
        model, state = load(path, device)
        groups = {}
        results = []
        echo = eos_hits = empty = 0
        for test_id, group, messages, max_new, criterion, rubric in TESTS:
            reply, hit_eos, count = generate(model, tokenizer, device, messages, max_new)
            try:
                passed = bool(criterion(reply))
            except Exception as exc:  # noqa: BLE001 - ölçüt çalıştırma hatası
                passed = False
                reply = f"[ölçüt hatası: {exc}] {reply}"
            echo += 0 if no_echo(reply) else 1
            eos_hits += int(hit_eos)
            empty += 0 if reply.strip() else 1
            results.append({"id": test_id, "group": group, "passed": passed,
                            "rubric": rubric, "tokens": count, "eos": hit_eos,
                            "reply": reply[:400]})
        for item in results:
            bucket = groups.setdefault(item["group"], {"passed": 0, "total": 0})
            bucket["total"] += 1
            bucket["passed"] += int(item["passed"])
        report["checkpoints"][label] = {
            "file": path.name,
            "step": state.get("step"),
            "groups": groups,
            "passed": sum(int(r["passed"]) for r in results),
            "total": len(results),
            "role_echo": echo,
            "eos_hits": eos_hits,
            "empty": empty,
            "results": results,
        }
        print(f"\n=== {label} (step {state.get('step')}) ===")
        for name, value in groups.items():
            print(f"  {name:<14}{value['passed']:>2}/{value['total']}")
        print(f"  TOPLAM        {report['checkpoints'][label]['passed']:>2}/{len(results)}"
              f"  echo={echo} eos={eos_hits} empty={empty}")
        del model
        torch.cuda.empty_cache()

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nWROTE {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
