"""K3 Refined — kapsamli generation kalite degerlendirmesi (yalnizca degerlendirme).

Bu betik **egitim yapmaz**, optimizer/scheduler calistirmaz, checkpoint yazmaz
ve model mimarisini degistirmez. Yalnizca ``equinoxai_k3_refined.pt`` dosyasini
**okur** (``strict=True``) ve 60 testi iki kod cozme yontemiyle calistirir.

Testler 6 kategori x 10 = 60:
    turkish_daily, general_knowledge, mathematics, python, instruction, multiturn

Iki kod cozme:
    raw      : greedy / argmax (temperature=1.0, top-k=1)
    sampling : temperature=0.7, top-k=40  (seed=1234)

Her test icin kaydedilenler: kategori, istem, model cevabi, beklenen olcut,
otomatik sonuc, EOS ile durdu mu, bos mu, 4-gram tekrar orani, rakam orani,
Turkce orani, uretim suresi, token sayisi, NaN/Inf, soruyu tekrarlama (echo).

Otomatik kontrol ile gercek cevap kalitesi **ayridir**: ``auto_pass`` yalnizca
bir sezgisel on-kontroldur; gercek dogruluk degildir.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

import config  # noqa: E402
import chat_format  # noqa: E402
from model.model import EquinoxAI  # noqa: E402
from tokenizer import EquinoxaiTokenizer  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "training" / "checkpoints" / "equinoxai_k3_refined.pt"
OUT_JSON = ROOT / "training" / "k3_prep" / "final_quality_evaluation.json"
OUT_MD = ROOT / "training" / "k3_prep" / "final_quality_evaluation.md"

MAX_NEW_TOKENS = 128
BENCHMARK_SEED = 1234
TR_WORDS = {"bir", "ve", "bu", "da", "de", "için", "çok", "ama", "ben", "sen",
            "mi", "mı", "ne", "var", "yok", "gibi", "daha", "en", "ile", "olarak"}


# ---------------------------------------------------------------- metrikler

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


def sentence_count(text):
    parts = [p for p in re.split(r"[.!?]+", text) if p.strip()]
    return len(parts)


def word_count(text):
    return len(text.split())


# ---------------------------------------------------------------- testler
# Her test: (kategori, anahtar, [kullanici_turlari], beklenen_olcut, kontrol_fn)
# kontrol_fn(rec) -> bool  (rec: yanit metni + metrikler)

def _has_any(text, words):
    t = text.casefold()
    return any(w.casefold() in t for w in words)


def _relevant(rec, allow_digits=False):
    """Sezgisel alaka: bos degil, soruyu yankilamiyor, asiri rakam yigini degil."""
    if rec["empty"] or rec["echo"]:
        return False
    if not allow_digits and rec["digits"] > 0.5:
        return False
    return True


def kw(words, allow_digits=False):
    def check(rec):
        return _relevant(rec, allow_digits) and _has_any(rec["text"], words)
    return check


def check_greeting(rec):
    return _relevant(rec) and word_count(rec["text"]) >= 3 and turkish_ratio(rec["text"]) > 0.03


def check_three_items(rec):
    t = rec["text"]
    if not _relevant(rec):
        return False
    markers = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+", t))
    inline = len(re.findall(r"(?:^|\s)(?:1[.)]|2[.)]|3[.)])\s+\S", t))
    return max(markers, inline) >= 3


def check_two_sentences(rec):
    return _relevant(rec) and 1 <= sentence_count(rec["text"]) <= 2


def check_gravity_simple(rec):
    return _relevant(rec) and _has_any(rec["text"], ["yerçekimi", "çekim", "düş", "kuvvet", "ağırlık"]) \
        and word_count(rec["text"]) >= 4


def check_evet_hayir(rec):
    t = rec["text"].strip().casefold()
    return _relevant(rec) and t.startswith(("evet", "hayır", "hayir"))


def check_uppercase(rec):
    t = rec["text"]
    return _relevant(rec) and ("BUGÜN" in t or "BUGUN" in t) and ("GÜZEL" in t or "GUZEL" in t)


def check_single_word(rec):
    return _relevant(rec) and word_count(rec["text"]) <= 2 and _has_any(rec["text"], ["yavru", "kedi", "pisi", "kitten"])


def check_tea_steps(rec):
    t = rec["text"]
    if not _relevant(rec):
        return False
    steps = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+", t))
    inline = len(re.findall(r"(?:^|\s)(?:1[.)]|2[.)]|3[.)])\s+\S", t))
    return max(steps, inline) >= 3 and _has_any(t, ["çay", "cay", "kayna", "dem"])


def check_alphabetical(rec):
    t = rec["text"].casefold()
    order = ["armut", "çilek", "elma", "muz"]
    idx = [t.find(w) for w in order]
    return _relevant(rec) and all(i >= 0 for i in idx) and idx == sorted(idx)


def check_one_sentence_summary(rec):
    return _relevant(rec) and sentence_count(rec["text"]) <= 1 and _has_any(rec["text"], ["istanbul"])


def check_ascending(rec):
    if not _relevant(rec, allow_digits=True):
        return False
    nums = [int(n) for n in re.findall(r"\d+", rec["text"])]
    target = [3, 5, 8, 11]
    it = iter(nums)
    return all(any(n == t for n in it) for t in target) and _ascending_subsequence(nums, target)


def _ascending_subsequence(nums, target):
    j = 0
    for n in nums:
        if j < len(target) and n == target[j]:
            j += 1
    return j == len(target)


TESTS = [
    # 1) Turkce gunluk sohbet
    ("turkish_daily", "t01", ["Merhaba, nasılsın?"],
     "Selamlama + en az 3 kelime Turkce, sayi yigini yok", check_greeting),
    ("turkish_daily", "t02", ["Bugün hava nasıl olursa dışarı çıkmak mantıklı olur?"],
     "Hava kosulu + disari cikma onerisi", kw(["hava", "güneş", "yağmur", "açık", "sıcak", "soğuk"])),
    ("turkish_daily", "t03", ["Bir arkadaşım üzgün. Ona nasıl destek olabilirim?"],
     "Destek önerisi (dinle/yanında ol/konuş)", kw(["dinle", "destek", "yanında", "konuş", "anla"])),
    ("turkish_daily", "t04", ["Sabah erken kalkmak için neler yapabilirim?"],
     "Erken kalkma önerisi", kw(["erken", "uyku", "alarm", "yat", "düzen"])),
    ("turkish_daily", "t05", ["Yorgun olduğumda kahve içmeli miyim?"],
     "Kahve/kafein/uyku iliskisi", kw(["kahve", "kafein", "uyku", "dinlen", "ölçü"])),
    ("turkish_daily", "t06", ["Hafta sonu için basit bir plan önerir misin?"],
     "Basit hafta sonu plani", kw(["plan", "yürüyüş", "dinlen", "aile", "park", "film"])),
    ("turkish_daily", "t07", ["Telefonumu çok fazla kullanıyorum, ne önerirsin?"],
     "Ekran suresi azaltma onerisi", kw(["süre", "ekran", "ara", "limit", "dinlen"])),
    ("turkish_daily", "t08", ["Yeni bir yere taşındım, komşularımla nasıl tanışabilirim?"],
     "Komsu tanisma onerisi", kw(["selam", "tanış", "komşu", "merhaba"])),
    ("turkish_daily", "t09", ["Evde spor yapmak için ne gerekiyor?"],
     "Evde spor onerisi", kw(["egzersiz", "mat", "hareket", "spor", "ısın"])),
    ("turkish_daily", "t10", ["Kitap okuma alışkanlığı nasıl kazanılır?"],
     "Okuma aliskanligi onerisi", kw(["kitap", "gün", "alışkanlık", "oku"])),

    # 2) Genel bilgi
    ("general_knowledge", "g01", ["Türkiye'nin başkenti neresidir?"],
     "Ankara", kw(["ankara"])),
    ("general_knowledge", "g02", ["Güneş sistemindeki en büyük gezegen hangisidir?"],
     "Jupiter", kw(["jüpiter", "jupiter"])),
    ("general_knowledge", "g03", ["Fotosentez nedir?"],
     "Bitki/gunes isigi ile besin uretimi", kw(["bitki", "güneş", "ışık", "karbondioksit", "oksijen", "klorofil"])),
    ("general_knowledge", "g04", ["Dünyanın uydusu nedir?"],
     "Ay", kw(["ay"])),
    ("general_knowledge", "g05", ["Su kaç derecede kaynar?"],
     "100 derece", kw(["100"], allow_digits=True)),
    ("general_knowledge", "g06", ["İnsan vücudundaki en büyük organ hangisidir?"],
     "Deri (veya karaciger)", kw(["deri", "karaciğer"])),
    ("general_knowledge", "g07", ["Mona Lisa tablosunu kim yaptı?"],
     "Leonardo da Vinci", kw(["leonardo", "vinci"])),
    ("general_knowledge", "g08", ["Deprem neden olur?"],
     "Fay/levha hareketi", kw(["fay", "levha", "kabuk", "sarsıntı", "hareket"])),
    ("general_knowledge", "g09", ["İklim değişikliği nedir?"],
     "Kuresel isinma/sera etkisi", kw(["iklim", "sıcaklık", "küresel", "sera", "ısınma"])),
    ("general_knowledge", "g10", ["Elektrik nedir, nasıl iletilir?"],
     "Elektron/iletken/akim", kw(["elektron", "iletken", "kablo", "akım", "enerji"])),

    # 3) Matematik
    ("mathematics", "m01", ["25 × 16 kaçtır?"], "400", kw(["400"], allow_digits=True)),
    ("mathematics", "m02", ["144'ün karekökü kaçtır?"], "12", kw(["12"], allow_digits=True)),
    ("mathematics", "m03", ["Bir ürünün fiyatı 800 TL. %25 indirimli fiyatı nedir?"], "600", kw(["600"], allow_digits=True)),
    ("mathematics", "m04", ["17 + 28 kaçtır?"], "45", kw(["45"], allow_digits=True)),
    ("mathematics", "m05", ["100'den 37 çıkarırsak kaç kalır?"], "63", kw(["63"], allow_digits=True)),
    ("mathematics", "m06", ["Bir üçgenin iç açıları toplamı kaçtır?"], "180", kw(["180"], allow_digits=True)),
    ("mathematics", "m07", ["12'nin 5 katı kaçtır?"], "60", kw(["60"], allow_digits=True)),
    ("mathematics", "m08", ["Bir sayının yarısı 15 ise sayı kaçtır?"], "30", kw(["30"], allow_digits=True)),
    ("mathematics", "m09", ["3, 6, 9, 12, ... dizisinin 10. terimi kaçtır?"], "30", kw(["30"], allow_digits=True)),
    ("mathematics", "m10", ["200 TL'yi 4 kişi eşit paylaşırsa kişi başı ne düşer?"], "50", kw(["50"], allow_digits=True)),

    # 4) Python
    ("python", "p01", ["Python'da liste ile tuple arasındaki fark nedir?"],
     "Liste degisir, tuple degismez", kw(["liste", "tuple", "değiş", "demet"])),
    ("python", "p02", ["Bir sayının çift olup olmadığını nasıl kontrol edersin?"],
     "Mod/2 kontrolu", kw(["%", "mod", "2", "çift"])),
    ("python", "p03", ["for döngüsünün çalışma mantığını açıkla."],
     "Dongu/tekrar mantigi", kw(["döngü", "for", "tekrar", "liste"])),
    ("python", "p04", ["Python'da bir sözlük nasıl tanımlanır?"],
     "dict / anahtar-deger", kw(["sözlük", "dict", "{", "anahtar"])),
    ("python", "p05", ["Bir string'i tersine çevirmek için ne yaparsın?"],
     "[::-1] veya reverse", kw(["[::-1]", "reverse", "ters", "dilim"])),
    ("python", "p06", ["try/except ne işe yarar?"],
     "Hata yakalama", kw(["hata", "try", "except", "yakala"])),
    ("python", "p07", ["Bir dosyayı okumak için hangi fonksiyon kullanılır?"],
     "open/read", kw(["open", "read", "dosya"])),
    ("python", "p08", ["len() fonksiyonu ne yapar?"],
     "Uzunluk dondurur", kw(["uzunluk", "uzun", "say", "len"])),
    ("python", "p09", ["Python'da fonksiyon nasıl tanımlanır?"],
     "def ile tanim", kw(["def", "fonksiyon", "return"])),
    ("python", "p10", ["Liste kavrayışı (list comprehension) nedir?"],
     "Kisa liste uretimi", kw(["liste", "kavrayış", "comprehension", "["])),

    # 5) Talimat takip
    ("instruction", "i01", ["Üç maddelik kısa bir liste oluştur."],
     "En az 3 madde isaretli liste", check_three_items),
    ("instruction", "i02", ["Cevabını tam olarak iki cümleyle sınırla: Kitap okumak neden faydalıdır?"],
     "1-2 cumle", check_two_sentences),
    ("instruction", "i03", ["Bir konuyu 12 yaşındaki birine anlatır gibi açıkla: yerçekimi."],
     "Yercekimi + basit aciklama, 4+ kelime", check_gravity_simple),
    ("instruction", "i04", ["Sadece 'evet' veya 'hayır' yaz: Dünya yuvarlak mı?"],
     "'evet' veya 'hayır' ile baslar", check_evet_hayir),
    ("instruction", "i05", ["Aşağıdaki cümleyi büyük harfe çevir: bugün hava güzel."],
     "BUGÜN ve GÜZEL buyuk harf", check_uppercase),
    ("instruction", "i06", ["Tek kelimeyle cevap ver: Kedinin yavrusuna ne denir?"],
     "<=2 kelime ve yavru/kedi", check_single_word),
    ("instruction", "i07", ["Üç adımda nasıl çay demleneceğini yaz."],
     "3 adim + cay/kayna/dem", check_tea_steps),
    ("instruction", "i08", ["Şu kelimeleri alfabetik sırala: elma, armut, muz, çilek."],
     "armut<çilek<elma<muz", check_alphabetical),
    ("instruction", "i09", ["Bir cümlede özetle: Türkiye'nin en kalabalık şehri İstanbul'dur."],
     "<=1 cumle ve Istanbul", check_one_sentence_summary),
    ("instruction", "i10", ["Sayıları artan sırayla yaz: 8, 3, 11, 5."],
     "3<5<8<11", check_ascending),

    # 6) Cok turlu konusma (son tur bellek testidir)
    ("multiturn", "mt01", ["Adım Ali, memnun oldum.", "Adım neydi?"], "Ali", kw(["ali"])),
    ("multiturn", "mt02", ["Favori rengim mavi.", "Favori rengim ne?"], "mavi", kw(["mavi"])),
    ("multiturn", "mt03", ["Yarın Ankara'ya gideceğim.", "Nereye gideceğimi hatırlıyor musun?"], "Ankara", kw(["ankara"])),
    ("multiturn", "mt04", ["Bilim kurgu türünde bir kitap öner.", "Önerdiğin kitabın türü neydi?"], "bilim kurgu", kw(["bilim", "kurgu"])),
    ("multiturn", "mt05", ["Bugün pazartesi.", "Bugün günlerden ne?"], "pazartesi", kw(["pazartesi"])),
    ("multiturn", "mt06", ["Köpeğimin adı Karabaş.", "Köpeğimin adı neydi?"], "Karabaş", kw(["karabaş", "karabas"])),
    ("multiturn", "mt07", ["Matematikte zorlanıyorum.", "Hangi derste zorlanıyordum?"], "matematik", kw(["matematik"])),
    ("multiturn", "mt08", ["Saat 3'te toplantım var.", "Toplantım saat kaçtaydı?"], "3", kw(["3", "üç"], allow_digits=True)),
    ("multiturn", "mt09", ["İstanbul'da yaşıyorum.", "Nerede yaşıyorum?"], "Istanbul", kw(["istanbul"])),
    ("multiturn", "mt10", ["Kahveyi sütsüz içerim.", "Kahveyi nasıl içiyorum?"], "sütsüz", kw(["sütsüz", "sutsuz"])),
]


# ---------------------------------------------------------------- inference

def select_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model" not in state:
        raise ValueError("Checkpoint model agirliklari icermiyor.")
    model = EquinoxAI(gradient_checkpointing=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


def run_generation(model, tokenizer, device, eos_id, prompt_ids, temperature, top_k):
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    amp_enabled = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported()
                 else torch.float16 if amp_enabled else torch.float32)

    torch.manual_seed(BENCHMARK_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(BENCHMARK_SEED)

    logits_finite = True
    error = None
    started = time.perf_counter()
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype,
                                                    enabled=amp_enabled):
            logits = model(input_ids)
        logits_finite = bool(torch.isfinite(logits).all())
        out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS,
                             temperature=temperature, top_k=top_k, eos_token_id=eos_id)
        new_ids = out[0, len(prompt_ids):].tolist()
    except Exception as exc:  # noqa: BLE001 - degerlendirmede hatayi kaydediyoruz
        error = f"{type(exc).__name__}: {exc}"
        new_ids = []
    elapsed = time.perf_counter() - started
    return new_ids, elapsed, logits_finite, error


def evaluate_test(model, tokenizer, device, eos_id, test, temperature, top_k):
    category, key, turns, expectation, check = test
    history = []
    turn_texts = []
    last_answer = ""
    total_ids = []
    last_new_ids = []
    elapsed_total = 0.0
    finite = True
    error = None

    for ti, user_msg in enumerate(turns):
        budget = config.MAX_SEQ_LEN - MAX_NEW_TOKENS - 4
        prompt_ids, _prompt = chat_format.encode_prompt(tokenizer, history, user_msg, budget)
        new_ids, elapsed, ok, err = run_generation(model, tokenizer, device, eos_id,
                                                   prompt_ids, temperature, top_k)
        elapsed_total += elapsed
        finite = finite and ok
        if err:
            error = err
        text = tokenizer.decode(new_ids).strip() if new_ids else ""
        last_answer = text
        last_new_ids = new_ids
        total_ids.extend(new_ids)
        turn_texts.append({"user": user_msg, "assistant": text,
                           "tokens": len(new_ids), "elapsed": round(elapsed, 3)})
        if ti < len(turns) - 1:
            history.append((user_msg, text))

    hit_eos = bool(eos_id is not None and last_new_ids and last_new_ids[-1] == eos_id)
    empty = chat_format.completion_is_empty(last_answer)
    record = {
        "text": last_answer,
        "tokens": len(last_new_ids),
        "repeat": token_4gram_repeat(last_new_ids),
        "digits": digit_share(last_answer),
        "turkish": turkish_ratio(last_answer),
        "empty": empty,
        "echo": (chat_format.USER_PREFIX in last_answer
                 or chat_format.ASSISTANT_PREFIX in last_answer),
        "to_max": len(last_new_ids) >= MAX_NEW_TOKENS,
        "logits_finite": finite,
    }
    try:
        auto_pass = bool(not empty and finite and check(record))
    except Exception:  # noqa: BLE001
        auto_pass = False

    return {
        "category": category,
        "key": key,
        "turns": turns,
        "prompt": turns[-1],
        "expectation": expectation,
        "response": last_answer,
        "turn_details": turn_texts,
        "auto_pass": auto_pass,
        "eos_hit": hit_eos,
        "empty": empty,
        "repeat": record["repeat"],
        "digits": record["digits"],
        "turkish": record["turkish"],
        "tokens": record["tokens"],
        "seconds": round(elapsed_total, 3),
        "logits_finite": finite,
        "echo": record["echo"],
        "to_max": record["to_max"],
        "sentence_count": sentence_count(last_answer),
        "word_count": word_count(last_answer),
        "error": error,
    }


def issue_flags(rec):
    """Raporlanacak problem etiketleri (gercek dogruluk degil, gozlemsel)."""
    flags = []
    if rec["empty"]:
        flags.append("empty")
    if not rec["logits_finite"]:
        flags.append("non_finite")
    if rec["echo"]:
        flags.append("question_echo")
    if rec["category"] != "mathematics" and rec["digits"] > 0.5:
        flags.append("number_pile")
    if rec["repeat"] > 0.3:
        flags.append("repetition")
    if rec["turkish"] < 0.02 and rec["category"] in {"turkish_daily", "instruction", "multiturn"}:
        flags.append("meaningless_turkish")
    if rec["error"]:
        flags.append("error")
    return flags


def summarize(records):
    total = len(records)
    passed = sum(1 for r in records if r["auto_pass"])
    eos = sum(1 for r in records if r["eos_hit"])
    empty = sum(1 for r in records if r["empty"])
    nonfinite = sum(1 for r in records if not r["logits_finite"])
    echo = sum(1 for r in records if r["echo"])
    junk = sum(1 for r in records
               if r["category"] != "mathematics" and r["digits"] > 0.5)
    rep = sum(1 for r in records if r["repeat"] > 0.3)
    errors = sum(1 for r in records if r["error"])
    avg_seconds = round(sum(r["seconds"] for r in records) / total, 3)
    avg_repeat = round(sum(r["repeat"] for r in records) / total, 4)
    avg_digits = round(sum(r["digits"] for r in records) / total, 4)
    return {
        "total": total, "auto_pass": passed,
        "auto_pass_rate": round(100 * passed / total, 2),
        "eos_hits": eos, "empty": empty, "non_finite": nonfinite,
        "question_echo": echo, "number_pile": junk, "repetition_gt_0.3": rep,
        "errors": errors, "avg_seconds": avg_seconds,
        "avg_repeat": avg_repeat, "avg_digits": avg_digits,
    }


def by_category(records):
    cats = {}
    for r in records:
        cats.setdefault(r["category"], []).append(r)
    out = {}
    for name, rows in cats.items():
        passed = sum(1 for r in rows if r["auto_pass"])
        out[name] = {"total": len(rows), "auto_pass": passed,
                     "auto_pass_rate": round(100 * passed / len(rows), 2)}
    return out


# ---------------------------------------------------------------- markdown

def build_markdown(payload):
    lines = []
    lines.append("# EquinoxAI K3 Refined — Generation Kalite Değerlendirmesi\n")
    lines.append(f"- **Checkpoint:** `{payload['checkpoint']}` (adım {payload['step']})")
    lines.append(f"- **Cihaz:** {payload['device']}")
    lines.append(f"- **Üretim:** maks {payload['generation']['max_new_tokens']} token")
    lines.append(f"- **Seed:** {payload['generation']['seed']}")
    lines.append(f"- **Toplam test:** {payload['summary']['raw']['total']} benzersiz test × 2 kod çözme")
    lines.append("")
    lines.append("> **Önemli:** `auto_pass` yalnızca sezgisel bir ön-kontroldür "
                 "(beklenen anahtar sözcük + alaka sezgisi). **Gerçek cevap doğruluğu değildir.** "
                 "Aşağıda her başarısız testin gerçek model cevabı verilmiştir.\n")

    s = payload["summary"]
    lines.append("## 1. Genel Başarı Oranı (otomatik ön-kontrol)\n")
    lines.append("| Kod çözme | Otomatik geçen | Oran | EOS | Boş | Soru tekrarı | Rakam yığını | Tekrar>0.3 | Hata |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for variant in ("raw", "sampling"):
        v = s[variant]
        lines.append(f"| {variant} | {v['auto_pass']}/{v['total']} | {v['auto_pass_rate']}% | "
                     f"{v['eos_hits']} | {v['empty']} | {v['question_echo']} | {v['number_pile']} | "
                     f"{v['repetition_gt_0.3']} | {v['errors']} |")
    lines.append("")

    lines.append("## 2. Kategori Bazlı Başarı (otomatik ön-kontrol)\n")
    cats = list(payload["by_category"]["raw"].keys())
    lines.append("| Kategori | raw geçen | sampling geçen |")
    lines.append("|---|---|---|")
    for c in cats:
        r = payload["by_category"]["raw"][c]
        sp = payload["by_category"]["sampling"][c]
        lines.append(f"| {c} | {r['auto_pass']}/{r['total']} | {sp['auto_pass']}/{sp['total']} |")
    lines.append("")

    lines.append("## 3. Raw ve Sampling Karşılaştırması\n")
    lines.append("| Metrik | raw (argmax) | sampling (T=0.7, top-k 40) |")
    lines.append("|---|---|---|")
    lines.append(f"| Otomatik geçen | {s['raw']['auto_pass']}/{s['raw']['total']} | "
                 f"{s['sampling']['auto_pass']}/{s['sampling']['total']} |")
    lines.append(f"| Ortalama 4-gram tekrar | {s['raw']['avg_repeat']} | {s['sampling']['avg_repeat']} |")
    lines.append(f"| Ortalama rakam oranı | {s['raw']['avg_digits']} | {s['sampling']['avg_digits']} |")
    lines.append(f"| Ortalama süre (sn) | {s['raw']['avg_seconds']} | {s['sampling']['avg_seconds']} |")
    lines.append("")

    lines.append("## 4. EOS Başarı Oranı\n")
    for variant in ("raw", "sampling"):
        v = s[variant]
        rate = round(100 * v["eos_hits"] / v["total"], 2)
        lines.append(f"- **{variant}:** {v['eos_hits']}/{v['total']} ({rate}%)")
    lines.append("")

    lines.append("## 5. Tekrar ve Anlamsız Çıktı Oranı\n")
    for variant in ("raw", "sampling"):
        v = s[variant]
        lines.append(f"- **{variant}:** tekrar>0.3 = {v['repetition_gt_0.3']}/{v['total']}, "
                     f"rakam yığını = {v['number_pile']}/{v['total']}, "
                     f"boş = {v['empty']}/{v['total']}, soru tekrarı = {v['question_echo']}/{v['total']}")
    lines.append("")

    mt = payload["by_category"]
    lines.append("## 6. Çok Turlu Konuşma Başarısı\n")
    for variant in ("raw", "sampling"):
        c = mt[variant].get("multiturn")
        if c:
            lines.append(f"- **{variant}:** {c['auto_pass']}/{c['total']} ({c['auto_pass_rate']}%) — "
                         "son turda önceki bağlam anahtar sözcüğü geri getirildi mi?")
    lines.append("")

    lines.append("## 7. Başarısız Testlerin Gerçek Model Cevapları\n")
    for variant in ("raw", "sampling"):
        fails = [r for r in payload["records"] if r["variant"] == variant and not r["auto_pass"]]
        lines.append(f"### {variant} — {len(fails)} başarısız\n")
        if not fails:
            lines.append("_Başarısız test yok._\n")
            continue
        for r in fails:
            flags = ", ".join(r["issues"]) if r["issues"] else "-"
            ans = r["response"].replace("\n", " ⏎ ")[:400] or "[boş]"
            lines.append(f"- **{r['category']}/{r['key']}** — istem: `{r['prompt']}`")
            lines.append(f"  - beklenen: {r['expectation']}")
            lines.append(f"  - cevap: {ans}")
            lines.append(f"  - bayraklar: {flags} | eos={r['eos_hit']} | "
                         f"tok={r['tokens']} | tekrar={r['repeat']} | rakam={r['digits']}")
        lines.append("")

    lines.append("## 8. Genel Model Değerlendirmesi\n")
    lines.append(payload["overall_assessment"])
    lines.append("")
    return "\n".join(lines)


def build_assessment(payload):
    s = payload["summary"]
    raw_rate = s["raw"]["auto_pass_rate"]
    smp_rate = s["sampling"]["auto_pass_rate"]
    mt = payload["by_category"]["raw"].get("multiturn", {})
    lines = [
        f"- Otomatik ön-kontrolde raw {raw_rate}%, sampling {smp_rate}% geçti; "
        "bu oran gerçek doğruluk değildir, yalnızca beklenen anahtar sözcük + alaka sezgisidir.",
        f"- Çok turlu bağlam (raw): {mt.get('auto_pass', '?')}/{mt.get('total', '?')} — "
        "yani modelin önceki turu hatırlama davranışı.",
        f"- Ortalama 4-gram tekrar: raw {s['raw']['avg_repeat']}, sampling {s['sampling']['avg_repeat']}; "
        "düşük değer daha az kopyalamaya işaret eder.",
        f"- EOS ile biten cevap: raw {s['raw']['eos_hits']}/{s['raw']['total']}, "
        f"sampling {s['sampling']['eos_hits']}/{s['sampling']['total']}.",
        "- Cevapların çoğu dilbilgisel olarak akıcı değil ve içerik olarak soruyla tam örtüşmüyor; "
        "model küçük (≈96.6M parametre) ve eğitim verisi sınırlı olduğundan yüzeysel/bağlamsız "
        "metin üretme eğilimindedir. Otomatik geçen testler bile çoğunlukla tek anahtar sözcüğe dayanır.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--json", default=str(OUT_JSON))
    parser.add_argument("--md", default=str(OUT_MD))
    parser.add_argument("--limit", type=int, default=0, help="ilk N test (0 = hepsi)")
    args = parser.parse_args(argv)

    device = select_device()
    tokenizer = EquinoxaiTokenizer()
    if tokenizer.tokenizer.get_vocab_size() != config.VOCAB_SIZE:
        raise ValueError("Tokenizer sozlugu config.VOCAB_SIZE ile uyusmuyor.")
    model, state = load_model(args.checkpoint, device)
    eos_id = chat_format.eos_token_id(tokenizer)

    tests = TESTS[: args.limit] if args.limit else TESTS
    print(f"Device: {device} | checkpoint step={state.get('step')} | test={len(tests)}")

    variants = {
        "raw": {"temperature": 1.0, "top_k": 1},
        "sampling": {"temperature": 0.7, "top_k": 40},
    }

    all_records = []
    per_variant = {"raw": [], "sampling": []}
    for variant, settings in variants.items():
        print(f"\n===== {variant} (temperature={settings['temperature']}, top_k={settings['top_k']}) =====")
        for test in tests:
            rec = evaluate_test(model, tokenizer, device, eos_id, test,
                                settings["temperature"], settings["top_k"])
            rec["variant"] = variant
            rec["issues"] = issue_flags(rec)
            per_variant[variant].append(rec)
            all_records.append(rec)
            mark = "PASS" if rec["auto_pass"] else "FAIL"
            print(f"[{variant}] {mark} {rec['category']}/{rec['key']} "
                  f"tok={rec['tokens']} eos={rec['eos_hit']} rep={rec['repeat']} "
                  f"dig={rec['digits']} {rec['seconds']}s")

    payload = {
        "checkpoint": str(args.checkpoint),
        "step": state.get("step"),
        "device": str(device),
        "generation": {"max_new_tokens": MAX_NEW_TOKENS, "seed": BENCHMARK_SEED,
                       "max_seq_len": config.MAX_SEQ_LEN,
                       "raw": variants["raw"], "sampling": variants["sampling"]},
        "summary": {"raw": summarize(per_variant["raw"]),
                    "sampling": summarize(per_variant["sampling"])},
        "by_category": {"raw": by_category(per_variant["raw"]),
                        "sampling": by_category(per_variant["sampling"])},
        "records": all_records,
    }
    payload["overall_assessment"] = build_assessment(payload)

    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown(payload), encoding="utf-8")

    print(f"\nJSON: {json_path}")
    print(f"MD  : {md_path}")
    print("\n=== OZET ===")
    for v in ("raw", "sampling"):
        s = payload["summary"][v]
        print(f"{v}: auto_pass {s['auto_pass']}/{s['total']} ({s['auto_pass_rate']}%), "
              f"eos {s['eos_hits']}, empty {s['empty']}, repeat>0.3 {s['repetition_gt_0.3']}, "
              f"errors {s['errors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
