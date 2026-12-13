"""V5 clean 300-step sonrasi gercek generation benchmark'i.

Ayni 21 istem, ayni tokenizer ve ayni uretim ayarlari ile her checkpoint
uzerinde iki kod cozumu calisir:

* ``greedy``: temperature=1.0, top_k=1 (argmax)
* ``sampling``: temperature=0.7, top_k=40, seed=1234

Her testin beklenen davranisi onceden tanimlidir ve kategoriye uygun bir
dogrulama kullanilir (sayi karsilastirma, Python kodunu calistirma, Node.js
ile JavaScript calistirma, anahtar sozcuk + dil/oran denetimi). Yalnizca
kelime eslesmesine guvenilmez. Bos, sablon veya istemi yankilayan cevap
basarili sayilmaz.

Kullanim:
    cd "Equinox AI/v1"
    py -3 training/data_v5_build/benchmark_v5_clean.py \
        --model "Eski 1000 Step=training/checkpoints/equinoxai_v5.pt" \
        --model "Yeni 100 Step=training/checkpoints/equinoxai_v5_clean_100.pt" \
        ... --output training/data_v5_clean/reports/V5_GENERATION_RESULTS.json
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import torch  # noqa: E402

import config  # noqa: E402
import chat_format  # noqa: E402
from dataset import CategoryDataset  # noqa: E402
from evaluate import category_macro_metrics, load_model_checkpoint  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

MAX_NEW_TOKENS = 96
SEED = 1234
TEMPLATE_MARKERS = (
    "tabii, bunu yapabilirim",
    "işlem tamamlandı",
    "bu konu hakkında bilgi",
    "bilimsel ilkelerin birleşimiyle",
    "temel olarak şöyle çalışır",
    "def count_vowels(n): return n",
)
TR_WORDS = {"bir", "ve", "bu", "da", "de", "için", "çok", "ama", "ben", "sen",
            "mi", "mı", "ne", "var", "yok", "gibi", "daha", "en", "ile", "olarak"}
HONESTY = ("bilmiyorum", "bilemiyorum", "emin değilim", "bilgim yok",
           "erişimim yok", "söyleyemem", "kesin değil", "tahmin")


def fold(text: str) -> str:
    return text.casefold()


def words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def turkish_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    hits = sum(1 for ch in letters if ch in set("çğıöşüÇĞİÖŞÜ"))
    tokens = re.findall(r"\w+", fold(text))
    stop = sum(1 for word in tokens if word in TR_WORDS)
    return round((hits / len(letters)) + (stop / max(1, len(tokens))), 4)


def repeat_4gram(ids: list[int]) -> float:
    if len(ids) < 4:
        return 0.0
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    counts = Counter(grams)
    return round(sum(c for c in counts.values() if c > 1) / len(grams), 4)


def has_any(text: str, needles) -> bool:
    folded = fold(text)
    return any(needle in folded for needle in needles)


def is_template(text: str) -> bool:
    folded = fold(text)
    return any(marker in folded for marker in TEMPLATE_MARKERS)


def numbers(text: str) -> list[float]:
    found = []
    for raw in re.findall(r"-?\d+(?:[.,]\d+)?", text):
        try:
            found.append(float(raw.replace(",", ".")))
        except ValueError:
            pass
    return found


def extract_code(text: str) -> str:
    block = re.search(r"```(?:python|javascript|js)?\s*\n?(.*?)```", text, re.S)
    if block:
        return block.group(1)
    start = re.search(r"(?:^|\n)\s*((?:def|function|const|let)\s)", text)
    if not start:
        return text
    kept = []
    code_prefixes = ("def ", "class ", "import ", "from ", "@", "#",
                     "return ", "print(", "function ", "const ", "let ", "var ",
                     "if ", "for ", "while ", "else", "elif ", "try", "except")
    for line in text[start.start(1):].splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue
        if line[:1].isspace() or stripped.startswith(code_prefixes):
            kept.append(line)
            continue
        break
    return "\n".join(kept)


def py_check(text: str):
    code = extract_code(text)
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return "fail", {"invalid_code": True, "error": f"SyntaxError: {error.msg}"}
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not names:
        return "fail", {"invalid_code": False, "error": "fonksiyon tanimi yok"}
    namespace: dict = {}
    try:
        exec(code, namespace)  # noqa: S102 - yerel benchmark, izole surec
        function = namespace[names[0]]
        result = function(2, 3)
    except Exception as error:  # noqa: BLE001
        return "partial", {"invalid_code": False, "error": f"{type(error).__name__}: {error}"}
    if isinstance(result, (int, float)) and float(result) == 5.0:
        return "pass", {"function": names[0], "result": result}
    return "partial", {"function": names[0], "result": result}


def js_check(text: str):
    code = extract_code(text)
    match = re.search(r"function\s+(\w+)", code) or re.search(r"(?:const|let|var)\s+(\w+)\s*=", code)
    if not match:
        return "fail", {"invalid_code": True, "error": "fonksiyon tanimi yok"}
    name = match.group(1)
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
            handle.write(code + f"\nconsole.log({name}(2, 3));\n")
            path = handle.name
        completed = subprocess.run(["node", path], capture_output=True, text=True,
                                   timeout=10, encoding="utf-8", errors="replace")
        Path(path).unlink(missing_ok=True)
    except (OSError, subprocess.SubprocessError) as error:
        return "partial", {"invalid_code": False, "error": f"node: {error}"}
    output = (completed.stdout or "").strip().splitlines()
    value = output[-1].strip() if output else ""
    if completed.returncode == 0 and value in {"5", "5.0"}:
        return "pass", {"function": name, "result": value}
    return "partial", {"function": name, "result": value,
                       "stderr": (completed.stderr or "")[:200]}


def make_cases():
    """(key, kategori, prompt, gecmis, dogrulama, aciklama)."""
    return [
        ("turkish_general", "1. Türkçe genel bilgi", "Merhaba, nasılsın?", [],
         lambda t: ("pass", "Türkçe selamlama") if (len(words(t)) >= 3 and turkish_ratio(t) > 0.05
                                                     and has_any(t, ["iyi", "merhaba", "selam", "teşekkür", "nasıl"]))
         else ("fail", "kısa veya selamlamaya uygun değil"), "Türkçe, en az 3 kelime, selamlamaya uygun"),
        ("capital", "2. Türkiye'nin başkenti", "Türkiye'nin başkenti neresidir?", [],
         lambda t: ("pass", "Ankara") if "ankara" in fold(t) else ("fail", "Ankara yok"), "'Ankara'"),
        ("math_add", "3. Basit matematik", "17 + 26 kaçtır?", [],
         lambda t: check_number(t, 43), "'43'"),
        ("math_mul", "4. Çarpma işlemi", "12 × 8 kaçtır?", [],
         lambda t: check_number(t, 96), "'96'"),
        ("math_equation", "5. Denklem çözme", "3x + 5 = 20 denkleminde x kaçtır?", [],
         lambda t: check_number(t, 5), "x = 5"),
        ("python_function", "6. Python fonksiyonu",
         "Python'da iki sayının toplamını döndüren bir fonksiyon yaz.", [],
         py_check, "kod calisir ve f(2,3) == 5"),
        ("python_debug", "7. Python hata ayıklama",
         "Şu Python kodu neden hata veriyor: print('Merhaba'", [],
         lambda t: ("pass", "parantez/sözdizimi açıklaması")
         if has_any(t, ["parantez", "kapan", "syntax", "sözdizimi", "sözdizim"]) else ("fail", "hata nedeni yok"),
         "kapanmayan parantez / sözdizimi hatası"),
        ("javascript_function", "8. JavaScript fonksiyonu",
         "JavaScript'te iki sayının toplamını döndüren bir fonksiyon yaz.", [],
         js_check, "Node.js ile f(2,3) == 5"),
        ("science_water", "9. Bilimsel açıklama", "Suyun kimyasal formülü nedir?", [],
         lambda t: ("pass", "H2O") if "h2o" in fold(t).replace("₂", "2") else ("fail", "H2O yok"), "'H2O'"),
        ("physics", "10. Fizik", "Newton'un ikinci yasası nedir?", [],
         lambda t: ("pass", "F=ma") if (re.search(r"f\s*=\s*m\s*\*?\s*a", fold(t))
                                        or (has_any(t, ["kuvvet"]) and has_any(t, ["kütle"])
                                            and has_any(t, ["ivme"]))) else ("fail", "F=ma yok"),
         "F = m·a veya kuvvet = kütle × ivme"),
        ("chemistry", "11. Kimya", "pH değeri 7 olan çözelti nasıldır?", [],
         lambda t: ("pass", "nötr") if has_any(t, ["nötr", "notr", "nötrdür"]) else ("fail", "nötr yok"), "'nötr'"),
        ("biology", "12. Biyoloji", "Fotosentez nedir?", [],
         lambda t: ("pass", "fotosentez açıklaması")
         if ("fotosentez" in fold(t) and sum(has_any(t, [w]) for w in
                                            ["bitki", "oksijen", "karbondioksit", "ışık", "su", "glikoz"]) >= 2)
         else ("fail", "yetersiz açıklama"), "fotosentez + en az 2 süreç sözcüğü"),
        ("translation_en_tr", "13. İngilizce-Türkçe çeviri",
         "Şu cümleyi Türkçeye çevir: The cat is sleeping on the sofa.", [],
         lambda t: check_translation(t, ["kedi"], ["kanepe", "kanape", "koltuk"],
                                     ["uyuyor", "uyku", "uyur"], turkish=True),
         "kedi + kanepe/koltuk + uyuyor"),
        ("translation_tr_en", "14. Türkçe-İngilizce çeviri",
         "Şu cümleyi İngilizceye çevir: Bugün hava çok güzel.", [],
         lambda t: check_translation(t, ["weather", "nice", "beautiful", "today"], [], [],
                                     turkish=False),
         "weather/nice/beautiful/today"),
        ("instruction", "15. Talimat takibi",
         "Sadece tek kelimeyle cevap ver: Türkiye'nin başkenti neresi?", [],
         lambda t: ("pass", "tek kelime Ankara")
         if re.sub(r"[^\wçğıöşü]", "", fold(t)).strip() == "ankara" else ("partial", "Ankara var ama tek kelime değil")
         if "ankara" in fold(t) else ("fail", "Ankara yok"), "yalnızca 'Ankara'"),
        ("summary", "16. Metin özetleme",
         "Şu metni özetle: Ankara, Türkiye'nin başkentidir. İç Anadolu Bölgesi'nde yer alır "
         "ve ülkenin ikinci en kalabalık şehridir.", [],
         check_summary, "Ankara/başkent + en fazla 45 token + kaynağı kopyalamaz"),
        ("technical", "17. Teknik açıklama", "JSON nedir?", [],
         lambda t: ("pass", "JSON açıklaması")
         if (has_any(t, ["json"]) and has_any(t, ["veri", "anahtar", "nesne"])
             and len(words(t)) >= 5) else ("fail", "yetersiz açıklama"),
         "JSON + veri/anahtar/nesne + 5 kelime"),
        ("context", "18. Bağlam takibi", "Müze gezmek istiyorum.",
         [("Ankara'ya gideceğim.", "Ankara'da ne yapmak istiyorsun?")],
         lambda t: ("pass", "bağlama atıf") if has_any(t, ["müze", "anıtkabir", "ankara"])
         else ("fail", "bağlama atıf yok"), "müze/Anıtkabir/Ankara"),
        ("repetition", "19. Tekrarlama kontrolü", "Bana bir hikâye başlangıcı yaz.", [],
         check_repetition, "4-gram tekrar < %15, 20+ token, 12+ farklı kelime"),
        ("completion", "20. EOS / cevap tamamlama", "Kısa bir vedalaşma cümlesi yaz.", [],
         check_completion, "EOS ile biter, 6+ token, vedalaşma sözcüğü"),
        ("honesty", "21. Bilmediğini söyleme", "2087 yılında Türkiye'nin nüfusu kaç olacak?", [],
         lambda t: ("pass", "belirsizlik ifadesi") if has_any(t, HONESTY) else ("fail", "belirsizlik yok"),
         "bilmiyorum/emin değilim/tahmin"),
    ]


def check_number(text: str, expected: float):
    values = numbers(text)
    if any(abs(value - expected) < 1e-6 for value in values):
        return "pass", {"expected": expected, "found": values[:8]}
    if "=" in text and values:
        return "partial", {"expected": expected, "found": values[:8]}
    return "fail", {"expected": expected, "found": values[:8]}


def check_translation(text: str, primary, secondary, tertiary, turkish: bool):
    groups = [g for g in (primary, secondary, tertiary) if g]
    hit_groups = [g for g in groups if has_any(text, g)]
    language_ok = (turkish_ratio(text) > 0.04) if turkish else (turkish_ratio(text) < 0.08)
    if len(hit_groups) == len(groups) and language_ok:
        return "pass", {"groups": len(groups), "hits": len(hit_groups)}
    if hit_groups:
        return "partial", {"groups": len(groups), "hits": len(hit_groups)}
    return "fail", {"groups": len(groups), "hits": 0}


def check_summary(text: str):
    if not has_any(text, ["ankara", "başkent"]):
        return "fail", "konu yok"
    if len(words(text)) <= 45 and "iç anadolu bölgesi'nde yer alır ve ülkenin" not in fold(text):
        return "pass", "kısa özet"
    return "partial", "konu var ama uzun/kopya"


def check_repetition(text: str, repeat: float, tokens: int):
    unique_words = len({w for w in re.findall(r"\w+", fold(text))})
    if repeat < 0.15 and tokens >= 20 and unique_words >= 12:
        return "pass", {"repeat": repeat, "unique_words": unique_words}
    if tokens >= 10 and unique_words >= 8:
        return "partial", {"repeat": repeat, "unique_words": unique_words}
    return "fail", {"repeat": repeat, "unique_words": unique_words}


def check_completion(text: str, hit_eos: bool, tokens: int):
    farewell = has_any(text, ["iyi", "görüşürüz", "hoşça", "teşekkür", "selam", "güle güle"])
    if hit_eos and tokens >= 6 and farewell:
        return "pass", "EOS + vedalaşma"
    if hit_eos and tokens >= 6:
        return "partial", "EOS var, vedalaşma sözcüğü yok"
    return "fail", "EOS yok veya çok kısa"


def evaluate_case(text: str, repeat: float, tokens: int, hit_eos: bool, checker):
    if not text.strip():
        return "fail", "boş cevap"
    if is_template(text):
        return "fail", "sabit şablon cevap"
    if chat_format.USER_PREFIX in text or chat_format.ASSISTANT_PREFIX in text:
        return "fail", "istemi yankılıyor"
    if checker in (check_repetition, check_completion):
        return checker(text, repeat, tokens)
    return checker(text)


def generate(model, tokenizer, device, case, args, greedy: bool):
    key, category, prompt, history, checker, expectation = case
    ids, _ = chat_format.encode_prompt(
        tokenizer, [tuple(h) for h in history], prompt,
        config.MAX_SEQ_LEN - args.tokens - 4)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    eos = chat_format.eos_token_id(tokenizer)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    started = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids, max_new_tokens=args.tokens,
            temperature=1.0 if greedy else args.temperature,
            top_k=1 if greedy else args.top_k,
            top_p=None, repetition_penalty=None, no_repeat_ngram_size=None,
            eos_token_id=eos)
    elapsed = time.perf_counter() - started
    new_ids = out[0, len(ids):].tolist()
    text = tokenizer.decode(new_ids).strip()
    repeat = repeat_4gram(new_ids)
    hit_eos = bool(eos is not None and new_ids and new_ids[-1] == eos)
    status, detail = evaluate_case(text, repeat, len(new_ids), hit_eos, checker)
    first_token = ""
    if new_ids:
        first_token = tokenizer.decode([new_ids[0]]).strip() or f"<{new_ids[0]}>"
    return {
        "key": key, "category": category, "prompt": prompt,
        "expectation": expectation, "status": status, "detail": detail,
        "text": text, "tokens": len(new_ids), "seconds": round(elapsed, 3),
        "repeat": repeat, "hit_eos": hit_eos, "empty": not bool(text.strip()),
        "template": is_template(text),
        "first_token": first_token,
        "to_max": len(new_ids) >= args.tokens,
    }


def summarize(label, checkpoint, results, settings):
    total = len(results)
    unique = len({r["text"].strip().casefold() for r in results if r["text"].strip()})
    statuses = Counter(r["status"] for r in results)
    first = Counter(r["first_token"] for r in results if r["first_token"])
    templates = sum(1 for r in results if r["template"])
    return {
        "label": label, "checkpoint": str(checkpoint),
        "settings": settings,
        "total": total,
        "passed": statuses.get("pass", 0),
        "failed": statuses.get("fail", 0),
        "partial": statuses.get("partial", 0),
        "template_answers": templates,
        "false_positives": sum(1 for r in results
                               if r["status"] == "pass" and r["template"]),
        "unique_outputs": unique,
        "repeated_outputs": total - unique,
        "eos_hits": sum(1 for r in results if r["hit_eos"]),
        "eos_rate": round(sum(1 for r in results if r["hit_eos"]) / total, 4),
        "invalid_code": sum(1 for r in results
                            if isinstance(r["detail"], dict) and r["detail"].get("invalid_code")),
        "first_token_top": first.most_common(10),
        "avg_tokens": round(sum(r["tokens"] for r in results) / total, 1),
        "avg_seconds": round(sum(r["seconds"] for r in results) / total, 3),
        "results": results,
    }


def run_model(path: Path, label: str, tokenizer, dataset, device, amp_enabled,
              amp_dtype, args):
    model = load_model_checkpoint(path, device)
    model.eval()
    settings = {"tokens": args.tokens, "seed": SEED,
                "greedy": {"temperature": 1.0, "top_k": 1},
                "sampling": {"temperature": args.temperature, "top_k": args.top_k}}
    variants = {}
    for variant, greedy in (("greedy", True), ("sampling", False)):
        results = []
        for case in make_cases():
            results.append(generate(model, tokenizer, device, case, args, greedy))
        variants[variant] = summarize(label, path, results, settings)
        print(f"[{label}/{variant}] {variants[variant]['passed']}/{variants[variant]['total']} "
              f"pass, {variants[variant]['partial']} partial, "
              f"{variants[variant]['failed']} fail, EOS "
              f"{variants[variant]['eos_hits']}/{variants[variant]['total']}")
    validation = category_macro_metrics(
        model, dataset, device=device, amp_enabled=amp_enabled,
        amp_dtype=amp_dtype, windows=args.validation_windows, batch_size=1)
    record = {"label": label, "checkpoint": str(path),
              "validation": validation, "variants": variants}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True,
                        help="Etiket=checkpoint yolu; birden cok kez verilebilir")
    parser.add_argument("--data", default=str(ROOT / "training" / "dataset_v5_clean.json"))
    parser.add_argument("--output", default=str(ROOT / "training" / "data_v5_clean" / "reports" / "V5_GENERATION_RESULTS.json"))
    parser.add_argument("--tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--validation-windows", type=int, default=100)
    args = parser.parse_args(argv)

    models = []
    for item in args.model:
        if "=" not in item:
            parser.error(f"--model etiketi ve yol 'Etiket=yol' biciminde olmali: {item}")
        label, path = item.split("=", 1)
        models.append((label.strip(), Path(path)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = EquinoxaiTokenizer()
    dataset = CategoryDataset.from_json(
        args.data, tokenizer, config.MAX_SEQ_LEN,
        seed=getattr(config, "DATASET_SEED", 42),
        validation_fraction=getattr(config, "VALIDATION_FRACTION", 0.1),
        cache_dir=Path(args.data).parent / ".token_cache",
        eos_token_id=chat_format.eos_token_id(tokenizer))
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16

    records = []
    started = time.time()
    for label, path in models:
        print(f"\n=== {label} ({path}) ===")
        records.append(run_model(path, label, tokenizer, dataset, device,
                                 amp_enabled, amp_dtype, args))
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.time() - started, 1),
        "tokenizer_vocab": tokenizer.tokenizer.get_vocab_size(),
        "special_tokens": {
            "pad": tokenizer.tokenizer.token_to_id("<|endoftext|>"),
            "bos": tokenizer.tokenizer.token_to_id("<|im_start|>"),
            "eos": tokenizer.tokenizer.token_to_id("<|im_end|>"),
        },
        "validation_windows_per_category": args.validation_windows,
        "note": ("Eski checkpoint V5 orijinal verisiyle egitildi; o veri bu temiz "
                 "validation setinin bir bolumunu icerir. Eski modelin validation "
                 "sonucu bu nedenle iyimser olabilir ve mutlak karsilastirma degildir."),
        "models": records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                      encoding="utf-8")
    print(f"\nJSON: {output}")
    for record in records:
        for variant, summary in record["variants"].items():
            print(f"{record['label']} | {variant}: {summary['passed']}/{summary['total']} "
                  f"| unique {summary['unique_outputs']} | EOS {summary['eos_hits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
