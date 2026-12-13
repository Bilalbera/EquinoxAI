"""Matematik ve mantik verisi uretimi (dogrulanmis)."""

from __future__ import annotations

import random
from fractions import Fraction
from math import pi

from common import USER_TAG, ASSISTANT_TAG, chat, UniqueAssistant, val_positions, assistant_text

TARGET = 2_000_000


def _fmt(x):
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{x.numerator}/{x.denominator}"
    if isinstance(x, float):
        if x == int(x) and abs(x) < 1e9:
            return str(int(x))
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


def _check(expr_value, stated):
    """Stated cevap ile hesaplanan degeri karsilastirir."""
    return str(stated).strip() == _fmt(expr_value)


def gen_basic(rng, uid):
    a = rng.randint(1, 99)
    b = rng.randint(1, 99)
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        res = a + b
        q = f"{a} + {b} işleminin sonucu kaçtır?"
        steps = [f"İlk sayı {a}, ikinci sayı {b}.", f"{a} + {b} = {res}."]
    elif op == "-":
        if a < b:
            a, b = b, a
        res = a - b
        q = f"{a} - {b} işleminin sonucu kaçtır?"
        steps = [f"Büyük sayıdan küçük sayıyı çıkarırız: {a} - {b} = {res}."]
    else:
        res = a * b
        q = f"{a} × {b} işleminin sonucu kaçtır?"
        steps = [f"Çarpma işlemi: {a} × {b} = {res}."]
    ans = f"Sonuç {res}’dir. " + " ".join(steps)
    doc = chat([("user", q), ("assistant", ans)])
    return "Temel aritmetik", doc


def gen_division(rng, uid):
    b = rng.randint(2, 20)
    res = rng.randint(1, 30)
    a = b * res
    q = f"{a} ÷ {b} işleminin sonucu kaçtır?"
    ans = (f"Sonuç {res}’dir. Çünkü {b} × {res} = {a}, yani {a} ÷ {b} = {res}.")
    return "Bölme", chat([("user", q), ("assistant", ans)])


def gen_fraction(rng, uid):
    a = rng.randint(1, 9)
    b = rng.randint(2, 12)
    c = rng.randint(1, 9)
    d = rng.randint(2, 12)
    op = rng.choice(["+", "-", "*"])
    f1 = Fraction(a, b)
    f2 = Fraction(c, d)
    if op == "+":
        res = f1 + f2
        q = f"{_fmt(f1)} + {_fmt(f2)} kesir toplamı kaçtır?"
    elif op == "-":
        if f1 < f2:
            f1, f2 = f2, f1
        res = f1 - f2
        q = f"{_fmt(f1)} - {_fmt(f2)} kesir farkı kaçtır?"
    else:
        res = f1 * f2
        q = f"{_fmt(f1)} × {_fmt(f2)} kesir çarpımı kaçtır?"
    ans = (f"Sonuç {_fmt(res)}’dir. Kesirleri ortak payda veya doğrudan işlem "
           f"ile hesapladığımızda {_fmt(f1)} {op} {_fmt(f2)} = {_fmt(res)} elde edilir.")
    return "Kesirler", chat([("user", q), ("assistant", ans)])


def gen_percent(rng, uid):
    base = rng.randint(50, 500)
    pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75])
    res = base * pct / 100
    q = f"{base} sayısının %{pct}’i kaçtır?"
    ans = (f"Sonuç {_fmt(Fraction(base * pct, 100))}’dir. "
           f"{base} × {pct} / 100 = {base * pct} / 100 = {_fmt(Fraction(base * pct, 100))}.")
    return "Yüzde", chat([("user", q), ("assistant", ans)])


def gen_linear(rng, uid):
    a = rng.randint(2, 9)
    x = rng.randint(-9, 9)
    b = rng.randint(-20, 20)
    c = a * x + b
    q = f"{a}x + {b} = {c} denkleminde x kaçtır?"
    ans = (f"x = {x}’dir. Denklemi çözmek için: {a}x = {c} - {b} = {c - b}, "
           f"yani x = {c - b} / {a} = {x}. Kontrol: {a}×{x} + {b} = {c}.")
    return "Denklem", chat([("user", q), ("assistant", ans)])


def gen_rectangle(rng, uid):
    w = rng.randint(2, 30)
    h = rng.randint(2, 30)
    area = w * h
    peri = 2 * (w + h)
    q = f"Genişliği {w} cm, yüksekliği {h} cm olan dikdörtgenin alanı ve çevresi kaçtır?"
    ans = (f"Alan {area} cm², çevre {peri} cm’dir. Alan = genişlik × yükseklik = {w} × {h} = {area}. "
           f"Çevre = 2 × (genişlik + yükseklik) = 2 × ({w} + {h}) = {peri}.")
    return "Geometri", chat([("user", q), ("assistant", ans)])


def gen_triangle(rng, uid):
    base = rng.randint(3, 20)
    height = rng.randint(2, 15)
    area = Fraction(base * height, 2)
    q = f"Tabanı {base} cm, yüksekliği {height} cm olan üçgenin alanı kaç cm²’dir?"
    ans = (f"Alan {_fmt(area)} cm²’dir. Üçgen alanı = taban × yükseklik / 2 = "
           f"{base} × {height} / 2 = {base * height} / 2 = {_fmt(area)}.")
    return "Geometri", chat([("user", q), ("assistant", ans)])


def gen_circle(rng, uid):
    r = rng.randint(2, 12)
    circ = Fraction(2) * Fraction(22, 7) * r  # approximate using 22/7
    area = Fraction(22, 7) * r * r
    q = f"Yarıçapı {r} cm olan çemberin çevresi ve alanı kaçtır? (π ≈ 22/7)"
    ans = (f"Çevre ≈ {_fmt(circ)} cm, alan ≈ {_fmt(area)} cm²’dir. "
           f"Çevre = 2πr = 2 × (22/7) × {r} = {_fmt(circ)}. "
           f"Alan = πr² = (22/7) × {r}² = {_fmt(area)}.")
    return "Geometri", chat([("user", q), ("assistant", ans)])


def gen_sequence(rng, uid):
    start = rng.randint(1, 6)
    diff = rng.randint(2, 7)
    n = rng.randint(6, 9)
    terms = [start + i * diff for i in range(n)]
    ask = rng.randint(1, 3)
    if ask == 1:
        idx = rng.randint(1, n)
        val = terms[idx - 1]
        q = f"{', '.join(map(str, terms[:4]))}, ... dizisinde {idx}. terim kaçtır?"
        ans = (f"{idx}. terim {val}’dir. Dizi {diff} farkla artan aritmetik dizidir; "
               f"{idx}. terim = {start} + ({idx}-1)×{diff} = {val}.")
    elif ask == 2:
        q = f"{', '.join(map(str, terms[:5]))}, ... dizisinde bir sonraki terim kaçtır?"
        val = terms[5]
        ans = (f"Sonraki terim {val}’dir. Her terim öncekinden {diff} fazladır: {terms[4]} + {diff} = {val}.")
    else:
        q = f"{', '.join(map(str, terms[:4]))}, ... dizisinin genel terimi nedir?"
        ans = (f"Genel terim a_n = {start} + (n-1)×{diff} = {diff}n + {start - diff}’dir. "
               f"Örneğin 4. terim = {start} + 3×{diff} = {terms[3]}.")
    return "Mantık", chat([("user", q), ("assistant", ans)])


def gen_word(rng, uid):
    item = rng.choice(["elma", "portakal", "kalem", "defter", "kitap", "top", "bilye"])
    price = rng.randint(2, 15)
    qty = rng.randint(2, 8)
    total = price * qty
    style = rng.choice(["cost", "remaining", "comparison"])
    if style == "cost":
        q = f"Bir {item} {price} TL. {qty} {item} alırsam toplam kaç TL öderim?"
        ans = (f"Toplam {total} TL ödersiniz. {qty} × {price} = {total}.")
    elif style == "remaining":
        money = rng.randint(total + 5, total + 40)
        q = f"Cebimde {money} TL var. Bir {item} {price} TL. {qty} {item} aldıktan sonra kaç TL kalır?"
        ans = (f"{money - total} TL kalır. {qty} {item} = {total} TL; {money} - {total} = {money - total}.")
    else:
        other_price = rng.randint(2, 15)
        q = (f"Bir {item} {price} TL, başka bir ürün {other_price} TL. "
             f"İkisinden birer tane alırsam toplam kaç TL öderim?")
        ans = (f"Toplam {price + other_price} TL ödersiniz. {price} + {other_price} = {price + other_price}.")
    return "Sözel problem", chat([("user", q), ("assistant", ans)])


def gen_logic(rng, uid):
    a = rng.randint(1, 9)
    b = rng.randint(1, 9)
    templates = [
        ("Her iki sayıdan büyük olanı seçerseniz sonuç ne olur?", max(a, b),
         f"{a} ve {b} sayılarından büyük olan {max(a, b)}’dir."),
        ("İki sayının toplamının iki katı kaçtır?", 2 * (a + b),
         f"({a} + {b}) × 2 = {a + b} × 2 = {2 * (a + b)}."),
        ("İki sayının farkının mutlak değeri kaçtır?", abs(a - b),
         f"|{a} - {b}| = {abs(a - b)}."),
    ]
    qtail, res, expl = rng.choice(templates)
    q = f"a = {a}, b = {b} olsun. {qtail}"
    ans = f"Sonuç {res}’dir. {expl}"
    return "Mantık", chat([("user", q), ("assistant", ans)])


def gen_speed(rng, uid):
    dist = rng.randint(60, 400)
    speed = rng.choice([40, 50, 60, 80, 100])
    time = Fraction(dist, speed)
    q = f"Bir araç {speed} km/s hızla {dist} km yol alırsa kaç saatte varır?"
    ans = (f"Süre {_fmt(time)} saattir. Süre = yol / hız = {dist} / {speed} = {_fmt(time)}.")
    return "Hız-zaman", chat([("user", q), ("assistant", ans)])


FAMILIES = [gen_basic, gen_division, gen_fraction, gen_percent, gen_linear,
            gen_rectangle, gen_triangle, gen_circle, gen_sequence, gen_word,
            gen_logic, gen_speed]


def generate(writer, tokenizer, target_tokens, seed=101):
    rng = random.Random(seed)
    uid = UniqueAssistant()
    cumulative = 0
    attempts = 0
    val_set = None
    total_planned = None
    # We don't know final count; generate then mark validation positions.
    docs = []
    while cumulative < target_tokens * 1.05:
        family = rng.choice(FAMILIES)
        title, doc = family(rng, len(docs))
        if not uid.accept(assistant_text(doc)):
            attempts += 1
            if attempts > 50000:
                break
            continue
        attempts = 0
        docs.append((title, doc))
        cumulative += len(tokenizer.encode(doc))
        if len(docs) % 2000 == 0:
            print(f"math: {len(docs)} docs, {cumulative} tokens", flush=True)
    # mark validation
    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"math done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
