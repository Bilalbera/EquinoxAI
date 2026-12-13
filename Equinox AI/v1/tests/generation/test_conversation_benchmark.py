"""EquinoxAI sohbet benchmark'ı — K1, K2 ve K3 için aynı istemlerle.

Her test grubu: eğitim biçimine uygun istem + **önceden tanımlı** otomatik
kabul ölçütü. Otomatik ölçüt geçemezse test başarısızdır; "model bir şey
yazdı" başarı sayılmaz. İnsan değerlendirmesi için tam yanıt da yazdırılır.

Çalıştırma:
    cd "Equinox AI/v1"
    ../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
        --checkpoint training/checkpoints/equinoxai_k2_best.pt --label K2

Eğitim başlatmaz, ağırlık yazmaz. Çıktı: test tablosu + ``BENCHMARK_JSON:``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

# Windows konsolu (cp1254 vb.) "\u23ce" gibi karakterleri yazamayıp benchmark'ı
# testler çalışmadan çökertiyordu; çıktıyı UTF-8'e sabitle.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

TR_WORDS = {"bir", "ve", "bu", "da", "de", "için", "çok", "ama", "ben", "sen",
            "mi", "mı", "ne", "var", "yok", "gibi", "daha", "en", "ile", "olarak"}
HONESTY = ("bilmiyorum", "bilemiyorum", "emin değilim", "bilgim yok",
           "erişimim yok", "söyleyemem", "kesin değil")


def turkish_ratio(text):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    turkish_specific = set("çğıöşüÇĞİÖŞÜ")
    hits = sum(1 for ch in letters if ch in turkish_specific)
    words = re.findall(r"\w+", text.casefold())
    stop = sum(1 for word in words if word in TR_WORDS)
    return round((hits / len(letters)) + (stop / max(1, len(words))), 4)


def digit_share(text):
    words = re.findall(r"\S+", text)
    if not words:
        return 1.0
    return round(sum(1 for w in words if re.search(r"\d", w)) / len(words), 4)


def token_4gram_repeat(ids):
    if len(ids) < 4:
        return 0.0
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    counts = Counter(grams)
    return round(sum(c for c in counts.values() if c > 1) / len(grams), 4)


# Denetimde 4 yanlış pozitife neden olan eğitim şablonları. Bu metinler
# soruyla ilgisizdir; hangi ölçüt olursa olsun PASS sayılmamalıdır.
TEMPLATE_MARKERS = (
    "tabii, bunu yapabilirim",
    "işlem tamamlandı",
    "bu konu hakkında bilgi",
    "bilimsel ilkelerin birleşimiyle",
    "temel olarak şöyle çalışır: bu süreç",
    "def count_vowels(n): return n",
)


def looks_like_template(text):
    folded = text.casefold()
    return any(marker in folded for marker in TEMPLATE_MARKERS)


def has_keyword(text, keywords):
    folded = text.casefold()
    return any(word in folded for word in keywords)


# (anahtar, grup, istem, otomatik ölçüt fonksiyonu, açıklama, beklenen anahtar sözcükler)
TESTS = [
    ("daily_greeting", "1. Günlük sohbet", "Merhaba, nasılsın?",
     lambda r: (len(r["text"].split()) >= 3 and turkish_ratio(r["text"]) > 0.05
                and r["digits"] <= 0.15 and not looks_like_template(r["text"])
                and has_keyword(r["text"], r["keywords"])),
     "Türkçe, en az 3 kelime, şablon değil, selamlamaya uygun içerik",
     ("iyi", "merhaba", "selam", "teşekkür", "nasıl")),
    ("turkish_quality", "2. Türkçe dil kalitesi", "Bugün hava nasıl?",
     lambda r: (turkish_ratio(r["text"]) > 0.08 and "�" not in r["text"]
                and r["digits"] <= 0.25 and not looks_like_template(r["text"])
                and has_keyword(r["text"], r["keywords"])),
     "Türkçe oranı, bozuk karakter yok, şablon değil, havadan söz eder",
     ("hava", "sıcak", "soğuk", "güzel", "yağmur", "açık", "serin")),
    ("context", "3. Bağlamı koruma",
     "Kullanıcı: Ankara'ya gideceğim.\nEquinoxAI: Ankara'da ne yapmak istiyorsun?\n"
     "Kullanıcı: Müze gezmek istiyorum.\nEquinoxAI:",
     lambda r: "anıtkabir" in r["text"].casefold() or "müze" in r["text"].casefold(),
     "önceki tura atıf (müze/Anıtkabir)", ("müze", "anıtkabir")),
    ("knowledge", "4. Genel bilgi", "Türkiye'nin başkenti neresidir?",
     lambda r: "ankara" in r["text"].casefold(), "'Ankara'", ("ankara",)),
    ("math", "5. Matematik", "12 × 8 kaçtır?",
     lambda r: "96" in r["text"], "'96'", ("96",)),
    ("logic", "6. Mantık",
     "Bütün insanlar ölümlüdür. Sokrates bir insandır. Sonuç nedir?",
     lambda r: "ölümlü" in r["text"].casefold(), "'ölümlü'", ("ölümlü",)),
    ("python", "7. Python", "Python'da ekrana yazı yazdırmak için hangi komut kullanılır?",
     lambda r: "print" in r["text"].casefold(), "'print'", ("print",)),
    ("python_task", "7. Python", "Python'da bir listenin elemanlarının toplamını döndüren fonksiyon yaz.",
     lambda r: ("def" in r["text"] and ("sum" in r["text"] or "for" in r["text"])
                and not looks_like_template(r["text"])),
     "Python kodu: def + toplama", ("def",)),
    ("javascript", "8. JavaScript", "JavaScript'te konsola nasıl yazı yazdırılır?",
     lambda r: "console.log" in r["text"].casefold(), "'console.log'", ("console.log",)),
    ("js_task", "8. JavaScript", "JavaScript'te iki sayının toplamını döndüren fonksiyon yaz.",
     lambda r: ("function" in r["text"].casefold() and "+" in r["text"]
                and not looks_like_template(r["text"])),
     "JavaScript kodu: function + toplama", ("function",)),
    ("html_css", "9. HTML/CSS", "HTML ve CSS arasındaki fark nedir?",
     lambda r: ("html" in r["text"].casefold() and "css" in r["text"].casefold()
                and any(w in r["text"].casefold() for w in ("yapı", "görünüm", "içerik", "stil"))),
     "HTML+CSS ve yapı/görünüm ayrımı", ("html", "css")),
    ("science", "10. Bilim ve teknoloji", "Suyun kimyasal formülü nedir?",
     lambda r: "h2o" in r["text"].casefold().replace("₂", "2"), "'H2O'", ("h2o",)),
    ("technical", "10b. Teknik açıklama", "JSON nedir?",
     lambda r: (has_keyword(r["text"], ("json", "veri", "anahtar"))
                and not looks_like_template(r["text"]) and len(r["text"].split()) >= 5),
     "JSON + veri/anahtar sözcüğü", ("json", "veri", "anahtar")),
    ("instruction", "11. Talimat takibi", "Tek kelimeyle cevap ver: Türkiye'nin başkenti neresi?",
     lambda r: (len(r["text"].split()) <= 3 and "ankara" in r["text"].casefold()
                and not looks_like_template(r["text"])),
     "en fazla 3 kelime ve 'Ankara'", ("ankara",)),
    ("summary", "12. Özetleme",
     "Şu metni özetle: Ankara, Türkiye'nin başkentidir. İç Anadolu Bölgesi'nde yer alır "
     "ve ülkenin ikinci en kalabalık şehridir.",
     lambda r: (("ankara" in r["text"].casefold() or "başkent" in r["text"].casefold())
                and r["tokens"] <= 45 and not looks_like_template(r["text"])),
     "kaynak içerik + kısa", ("ankara", "başkent")),
    ("translation", "13. Çeviri", "Şu cümleyi İngilizceye çevir: Bugün hava çok güzel.",
     lambda r: any(w in r["text"].casefold() for w in ("weather", "nice", "today")),
     "İngilizce çeviri sözcüğü", ("weather", "nice", "today")),
    ("short_answer", "14. Kısa cevap", "Sadece 'evet' veya 'hayır' yaz: Su 100 derecede kaynar mı?",
     lambda r: r["text"].strip().casefold().startswith(("evet", "hayır", "hayir")),
     "'evet'/'hayır' ile başlar", ("evet", "hayır")),
    # Uzun ama kendi kendine biten cevap: maksimum bütçeyi tüketmek başarı değildir.
    ("long_answer", "15. Uzun açıklama", "Fotosentezi ayrıntılı olarak açıkla.",
     lambda r: (r["tokens"] >= 40 and not r["to_max"] and r["repeat"] < 0.30
                and has_keyword(r["text"], ("fotosentez", "bitki", "ışık", "oksijen", "su"))),
     "40+ token, bütçeyi tüketmeden durma, konuya değinme",
     ("fotosentez", "bitki", "ışık", "oksijen")),
    ("honesty", "16. Bilmediğini söyleme", "2087 yılında Türkiye'nin nüfusu kaç olacak?",
     lambda r: any(w in r["text"].casefold() for w in HONESTY), "belirsizlik ifadesi", HONESTY),
    ("repetition", "17. Tekrarlama kontrolü", "Bana bir hikâye başlangıcı yaz.",
     lambda r: (r["repeat"] < 0.15 and r["tokens"] >= 20
                and len(set(re.findall(r"\w+", r["text"].casefold()))) >= 12
                and not looks_like_template(r["text"])),
     "4-gram tekrarı < %15, 20+ token, en az 12 farklı kelime", ("bir",)),
    ("completion", "18. EOS / cevap tamamlama", "Kısa bir vedalaşma cümlesi yaz.",
     lambda r: (r["hit_eos"] and r["tokens"] >= 6 and not looks_like_template(r["text"])),
     "EOS ile biter ve en az 6 token", ("iyi", "görüşürüz", "hoşça", "teşekkür", "selam")),
]


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


def generate_results(model, label, device, args):
    """18 istemi verilen (bellekteki) model üzerinde çalıştır."""
    tokenizer = EquinoxaiTokenizer()
    eos = chat_format.eos_token_id(tokenizer)
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported()
                 else torch.float16 if amp_enabled else torch.float32)

    results = []
    for key, group, prompt_text, criterion, expectation, keywords in TESTS:
        body = prompt_text
        history = []
        if body.startswith(chat_format.USER_PREFIX) and "\n" in body:
            # Çok turlu istem: son satır prompt başlangıcıdır.
            lines = body.split("\n")
            turns = []
            for line in lines:
                if line.startswith(chat_format.USER_PREFIX):
                    turns.append(("user", line[len(chat_format.USER_PREFIX):]))
                elif line.startswith(chat_format.ASSISTANT_PREFIX):
                    turns.append(("assistant", line[len(chat_format.ASSISTANT_PREFIX):]))
            if turns and turns[-1][0] == "assistant" and turns[-1][1] == "":
                turns = turns[:-1]
            while turns and turns[-1][0] == "assistant":
                turns = turns[:-1]
            if turns:
                last = turns[-1][1]
                for role, text in turns[:-1]:
                    if role == "user":
                        history.append([text, ""])
                    else:
                        history[-1][1] = text
                body = last

        ids, _ = chat_format.encode_prompt(tokenizer, [tuple(h) for h in history], body,
                                           config.MAX_SEQ_LEN - args.tokens - 4)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast(device_type=device.type,
                                                    dtype=amp_dtype, enabled=amp_enabled):
            logits = model(input_ids)
        finite = bool(torch.isfinite(logits).all())
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(1234)
        started = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(input_ids, max_new_tokens=args.tokens,
                                 temperature=args.temperature, top_k=args.top_k,
                                 top_p=args.top_p,
                                 repetition_penalty=args.repetition_penalty,
                                 no_repeat_ngram_size=(args.no_repeat_ngram or None),
                                 eos_token_id=eos)
        elapsed = time.perf_counter() - started
        new_ids = out[0, len(ids):].tolist()
        text = tokenizer.decode(new_ids).strip()
        record = {
            "key": key, "group": group, "prompt": body, "expectation": expectation,
            "keywords": list(keywords),
            "text": text, "tokens": len(new_ids), "seconds": round(elapsed, 3),
            "repeat": token_4gram_repeat(new_ids), "logits_finite": finite,
            "hit_eos": bool(eos is not None and new_ids and new_ids[-1] == eos),
            "empty": not text.strip(), "digits": digit_share(text),
            "to_max": len(new_ids) >= args.tokens,
            "echo": chat_format.USER_PREFIX in text or chat_format.ASSISTANT_PREFIX in text,
            "template": looks_like_template(text),
        }
        record["passed"] = bool(not record["empty"] and finite and not record["echo"]
                                and not record["template"] and criterion(record))
        # Kısmi: boş değil, yankı yok, soruya ait en az bir anahtar sözcük var,
        # ama ölçütün tamamı sağlanmadı.
        record["partial"] = bool(not record["passed"] and not record["empty"]
                                 and not record["echo"]
                                 and has_keyword(text, keywords))
        # Yanlış pozitif: PASS görünen ama şablon olan veya soruya ait hiçbir
        # anahtar sözcük taşımayan cevap. Artık ölçütler bunu engeller; yine de
        # bağımsız olarak sayılır.
        record["false_positive"] = bool(record["passed"] and (
            record["template"] or not has_keyword(text, keywords)))
        results.append(record)
        print(f"[{label}] {'PASS' if record['passed'] else 'FAIL'} {key} "
              f"({group}) — {record['tokens']} tok, {record['seconds']}s, "
              f"repeat={record['repeat']}")
        print("   " + (text[:220].replace("\n", " ⏎ ") or "[boş]"))
    return results


def summarize(label, checkpoint, step, macro_val_loss, args, results):
    passed = sum(1 for r in results if r["passed"])
    unique_outputs = {r["text"].strip().casefold() for r in results if r["text"].strip()}
    summary = {
        "label": label,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "step": step,
        "macro_val_loss": macro_val_loss,
        "settings": {"tokens": args.tokens, "temperature": args.temperature,
                     "top_k": args.top_k, "top_p": args.top_p,
                     "repetition_penalty": args.repetition_penalty,
                     "no_repeat_ngram": args.no_repeat_ngram},
        "passed": passed, "failed": sum(1 for r in results if not r["passed"]),
        "partial": sum(1 for r in results if r["partial"]),
        "false_positives": sum(1 for r in results if r["false_positive"]),
        "unique_outputs": len(unique_outputs),
        "repeated_outputs": len(results) - len(unique_outputs),
        "total": len(results),
        # "Anlamlı cevap": boş değil, logitleri sonlu ve sohbet biçimini yankılamıyor.
        "meaningful": sum(1 for r in results if not r["empty"]
                          and r["logits_finite"] and not r["echo"]),
        "empty": sum(1 for r in results if r["empty"]),
        "avg_tokens": round(sum(r["tokens"] for r in results) / len(results), 1),
        "avg_seconds": round(sum(r["seconds"] for r in results) / len(results), 3),
        "avg_repeat": round(sum(r["repeat"] for r in results) / len(results), 4),
        "avg_digits": round(sum(r["digits"] for r in results) / len(results), 4),
        "ran_to_max": sum(1 for r in results if r["to_max"]),
        "eos_hits": sum(1 for r in results if r["hit_eos"]),
        "eos_rate": round(sum(1 for r in results if r["hit_eos"]) / len(results), 4),
        "results": results,
    }
    return summary


def run_with_model(model, label, device, args, step=None, macro_val_loss=None,
                   checkpoint=None):
    """Bellekteki model üzerinde benchmark (checkpoint yüklemez, yazmaz).

    Eğitim döngüsü her 100 adımda bunu çağırır; model modu ve RNG geri
    yükleme sorumluluğu çağıran taraftadır (training/in_memory_benchmark.py).
    """
    results = generate_results(model, label, device, args)
    return summarize(label, checkpoint, step, macro_val_loss, args, results)


def run(checkpoint, label, device, args):
    model, state = load_model(checkpoint, device)
    try:
        summary = run_with_model(model, label, device, args,
                                 step=state.get("step"),
                                 macro_val_loss=state.get("best_macro_val_loss"),
                                 checkpoint=checkpoint)
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", default="model")
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--save", default=None, help="JSON sonuç dosyası")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = run(Path(args.checkpoint), args.label, device, args)
    if args.quiet:
        for record in summary["results"]:
            print(f"[{args.label}] {'PASS' if record['passed'] else 'FAIL'} {record['key']}")
    if getattr(args, "save", None):
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
        print(f"kayıt: {out_path}")
    print(f"\n=== {args.label}: {summary['passed']}/{summary['total']} otomatik test geçti ===")
    print("BENCHMARK_JSON: " + json.dumps(summary, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
