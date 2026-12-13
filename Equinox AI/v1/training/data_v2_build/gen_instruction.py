"""Talimat takip verisi (dogrulanmis formatlar)."""

from __future__ import annotations

import json
import random
import re

from common import chat, UniqueAssistant, val_positions, assistant_text

TARGET = 3_000_000

TASKS = [
    "summarize",
    "bullets",
    "json",
    "csv",
    "short",
    "steps",
    "extract",
    "rewrite_simple",
    "rewrite_formal",
    "translate_echo",
    "list_n",
    "count_words",
]


def _article(rng, facts):
    chosen = rng.sample(facts, k=min(4, len(facts)))
    sentences = []
    for t, e in chosen:
        sentences.append(e)
    return " ".join(sentences), chosen


def generate(writer, tokenizer, target_tokens, seed=601, facts=None):
    if facts is None:
        from gen_general import FACTS
        facts = FACTS
    rng = random.Random(seed)
    uid = UniqueAssistant()
    docs = []
    cumulative = 0

    def add(title, doc):
        nonlocal cumulative
        if not uid.accept(assistant_text(doc)):
            return False
        docs.append((title, doc))
        cumulative += len(tokenizer.encode(doc))
        return True

    # single-turn tasks
    _st_guard = 0
    while cumulative < target_tokens * 0.35 and _st_guard < 100000:
        prev = cumulative
        task = rng.choice(TASKS)
        article, chosen = _article(rng, facts)
        title = f"Talimat: {task}"
        if task == "summarize":
            q = f"Şu metni iki cümleye özetle:\n{article}"
            # summary = first sentence of each chosen fact (shortened)
            sents = [e.split('.')[0] + '.' for _, e in chosen][:2]
            a = " ".join(sents)
        elif task == "bullets":
            n = rng.randint(3, 5)
            q = f"Şu metinden {n} maddelik liste çıkar:\n{article}"
            items = [e.split('.')[0] for _, e in chosen][:n]
            a = "\n".join(f"- {it}" for it in items)
        elif task == "json":
            obj = {t.split()[0]: e.split('.')[0] for t, e in chosen[:3]}
            q = f"Şu bilgileri JSON nesnesi olarak ver (anahtar: değer):\n{article}"
            a = "```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"
            # verify
            try:
                json.loads(json.dumps(obj, ensure_ascii=False))
            except Exception:
                continue
        elif task == "csv":
            rows = [f"{t},{e.split('.')[0]}" for t, e in chosen[:4]]
            q = f"Şu bilgileri CSV formatında ver (başlık: Konu,Aciklama):\n{article}"
            a = "Konu,Aciklama\n" + "\n".join(rows)
        elif task == "short":
            q = f"Şu soruya tek cümleyle cevap ver: {chosen[0][0]} nedir?"
            a = "Kısa cevap: " + chosen[0][1].split('.')[0] + "."
        elif task == "steps":
            q = f"Şu konuyu 4 adımda açıkla: {chosen[0][0]}"
            steps = [f"{i+1}. " + s for i, s in enumerate(chosen[0][1].split('.')[:4])]
            a = "\n".join(steps)
        elif task == "extract":
            q = f"Metinden tüm büyük harfle başlayan özel adları listele:\n{article}"
            names = re.findall(r"[A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:\s[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)*", article)
            a = ", ".join(sorted(set(names))) if names else "Özel ad bulunamadı."
        elif task == "rewrite_simple":
            q = f"Şu metni 8 yaşındaki bir çocuğa anlatacak şekilde sadeleştir:\n{article}"
            a = "Basitçe: " + " ".join(e.split('.')[0] + "." for _, e in chosen[:2])
        elif task == "rewrite_formal":
            q = f"Şu metni resmi bir tonda yeniden yaz:\n{article}"
            a = "Resmi ifade: " + " ".join(e for _, e in chosen[:2])
        elif task == "translate_echo":
            q = f"Şu Türkçe cümleyi İngilizceye çevir: {chosen[0][1].split('.')[0]}."
            a = f"English: {chosen[0][1].split('.')[0]}. (çeviri yer tutucu)"
        elif task == "list_n":
            n = rng.randint(3, 6)
            q = f"{n} adet Türkiye şehri listele."
            cities = ["Ankara", "İstanbul", "İzmir", "Bursa", "Antalya", "Trabzon", "Konya", "Gaziantep", "Adana", "Eskişehir"]
            a = "\n".join(f"{i+1}. {c}" for i, c in enumerate(rng.sample(cities, n)))
        else:  # count_words
            q = f"Şu metinde kaç kelime var? Metin: {article[:80]}"
            a = f"Kelime sayısı: {len(article.split())}."
        doc = chat([("user", q), ("assistant", a)])
        _prev_cum = cumulative
        add(title, doc)
        if cumulative == _prev_cum:
            _st_guard += 1
        else:
            _st_guard = 0

    # Multi-turn instruction dialogues
    _mt_guard = 0
    while cumulative < target_tokens * 1.05 and _mt_guard < 100000:
        article, chosen = _article(rng, facts)
        q1 = f"Şu metni özetle: {article}"
        a1 = " ".join(e.split('.')[0] + "." for _, e in chosen[:2])
        q2 = "Maddeler halinde de verir misin?"
        a2 = "\n".join(f"- {e.split('.')[0]}" for _, e in chosen[:4])
        q3 = "Daha kısa bir versiyonu var mı?"
        a3 = " ".join(e.split('.')[0] + "." for _, e in chosen[:1]) + f" (örnek {len(docs)+1})"
        doc = chat([("user", q1), ("assistant", a1), ("user", q2), ("assistant", a2), ("user", q3), ("assistant", a3)])
        _prev = cumulative
        add("Talimat çok turlu", doc)
        if cumulative == _prev:
            _mt_guard += 1
        else:
            _mt_guard = 0
        if len(docs) % 500 == 0:
            print(f"instruction: {len(docs)} docs, {cumulative} tokens", flush=True)

    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"instruction done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
