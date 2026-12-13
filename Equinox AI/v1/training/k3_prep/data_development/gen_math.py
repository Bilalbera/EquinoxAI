"""Matematik soruları üreticisi (math_qa + math_reasoning).

Her aile iki bağımsız kod yoluyla hesaplanır:

* ``BUILDERS`` çözüm metnini üretirken ``decimal.Decimal`` kullanır.
* ``VERIFIERS`` yalnızca parametrelerden, ``fractions.Fraction`` ile cevabı
  yeniden hesaplar.

Bu iki yol üretim sırasında karşılaştırılır; tutmazsa örnek üretilmez.
``validate_new_data.py`` de doğrulamayı yalnızca ``VERIFIERS`` üzerinden
yeniden çalıştırır, yani çözüm metnindeki sayılara güvenmez.
"""

from __future__ import annotations

import random
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

# ---------------------------------------------------------------- biçimleme


def pair(a, b):
    """İki değerli cevap (ör. alan ve çevre) için doğrulayıcı çıktısı."""
    return ("pair", Fraction(a), Fraction(b))


def fmt(value) -> str:
    """Türkçe sayı biçimi: 1234.5 -> '1.234,5'; 3.0 -> '3'."""
    dec = Decimal(str(value)).normalize()
    if dec == dec.to_integral_value():
        text = f"{int(dec):,}".replace(",", ".")
    else:
        text = f"{dec:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return text


def money(value) -> str:
    return fmt(value) + " TL"


def frac(value: Fraction) -> str:
    return fmt(Decimal(value.numerator) / Decimal(value.denominator))


TEMPLATES = {
    "q": [
        "{body} Sonuç kaçtır?",
        "{body} Hesaplayabilir misin?",
        "{body} Buna göre sonuç nedir?",
        "{body} Cevabı nedir?",
        "{body} Kaç çıkar?",
        "{body} Bu durumda hangi sayıya ulaşırız?",
        "{body} Sonucu bulur musun?",
        "{body} Ne kadar olur?",
    ],
    "r": [
        "{body} Çözümü adım adım gösterir misin?",
        "{body} Adım adım hesaplar mısın?",
        "{body} Nasıl çözüldüğünü aşama aşama anlatır mısın?",
        "{body} Çözüm yolunu adım adım yazar mısın?",
        "{body} İşlemleri sırasıyla açıklar mısın?",
        "{body} Her adımı göstererek çözer misin?",
        "{body} Mantığını ve ara işlemleri adım adım anlatır mısın?",
        "{body} Adım adım giderek sonuca ulaşır mısın?",
    ],
}

PRODUCTS = ["bir elektrikli süpürge", "bir bisiklet", "bir masa lambası",
            "bir kahve makinesi", "bir kışlık mont", "bir spor ayakkabı",
            "bir yazıcı", "bir kulaklık"]
VEHICLES = ["bir otobüs", "bir kamyonet", "bir minibüs", "bir tır",
            "bir servis aracı", "bir taksi"]
NAMES = ["Ayşe", "Mehmet", "Zeynep", "Elif", "Burak", "Selin", "Kerem",
         "Deniz", "Merve", "Onur"]
PLACES = ["Ankara", "İzmir", "Bursa", "Antalya", "Konya", "Eskişehir",
          "Trabzon", "Adana"]


# ---------------------------------------------------------------- aileler
# Her builder (rng) -> dict döndürür: params, body, steps, answer_value.
# ``body`` sorunun gövdesi, ``steps`` çözüm satırlarıdır (son satır hariç).


def b_indirim(rng):
    price = rng.choice([120, 180, 240, 300, 450, 600, 750, 880])
    pct = rng.choice([10, 15, 20, 25, 30, 40])
    item = rng.choice(PRODUCTS)
    paid = Decimal(price) * (100 - pct) / 100
    body = (f"Bir mağazada etiketi {money(price)} olan {item} yüzde {pct} indirimle satılıyor.")
    steps = [f"İndirim oranı %{pct} olduğu için ödenen tutar fiyatın %{100 - pct} kadarıdır.",
             f"{fmt(price)} × {100 - pct} ÷ 100 = {money(paid)}."]
    return {"params": {"price": price, "pct": pct}, "body": body, "steps": steps,
            "answer": money(paid)}


def v_indirim(p):
    return Fraction(p["price"]) * Fraction(100 - p["pct"], 100)


def b_kdv(rng):
    net = rng.choice([200, 340, 480, 650, 900])
    pct = rng.choice([1, 8, 10, 18, 20])
    gross = Decimal(net) * (100 + pct) / 100
    body = (f"Net fiyatı {money(net)} olan bir ürüne yüzde {pct} KDV ekleniyor. "
            "Satış fiyatı ne olur?")
    steps = [f"KDV tutarı {fmt(net)} × {pct} ÷ 100 = {money(Decimal(net) * pct / 100)}.",
             f"Toplam {fmt(net)} + {fmt(Decimal(net) * pct / 100)} = {money(gross)}."]
    return {"params": {"net": net, "pct": pct}, "body": body, "steps": steps,
            "answer": money(gross)}


def v_kdv(p):
    return Fraction(p["net"]) * Fraction(100 + p["pct"], 100)


def b_kar(rng):
    cost = rng.choice([150, 240, 360, 500, 750])
    pct = rng.choice([10, 20, 25, 30, 50])
    seller = rng.choice(NAMES)
    price = Decimal(cost) * (100 + pct) / 100
    body = (f"{seller}, {money(cost)} alış fiyatlı bir ürünü yüzde {pct} kârla satıyor. "
            "Satış fiyatı kaç TL olur?")
    steps = [f"Kâr {fmt(cost)} × {pct} ÷ 100 = {money(Decimal(cost) * pct / 100)}.",
             f"Satış fiyatı {fmt(cost)} + {fmt(Decimal(cost) * pct / 100)} = {money(price)}."]
    return {"params": {"cost": cost, "pct": pct}, "body": body, "steps": steps,
            "answer": money(price)}


def v_kar(p):
    return Fraction(p["cost"]) * Fraction(100 + p["pct"], 100)


def b_hesap(rng):
    total = rng.choice([240, 360, 480, 600, 750, 900])
    people = rng.choice([3, 4, 5, 6])
    tip = rng.choice([0, 10, 15])
    leader = rng.choice(NAMES)
    grand = Decimal(total) * (100 + tip) / 100
    each = grand / people
    body = (f"{leader} ve {people - 1} arkadaşı, {money(total)} tutarındaki hesabı "
            "eşit paylaşıyor. "
            + (f"Hesaba yüzde {tip} bahşiş de eklenecekse" if tip else "Bahşiş verilmeyecekse")
            + " kişi başı ne kadar öder?")
    steps = [f"Toplam ödeme {fmt(total)} × {100 + tip} ÷ 100 = {money(grand)}."
             if tip else f"Toplam ödeme {money(total)}.",
             f"{fmt(grand)} ÷ {people} = {money(each)}."]
    return {"params": {"total": total, "people": people, "tip": tip}, "body": body,
            "steps": steps, "answer": money(each)}


def v_hesap(p):
    return Fraction(p["total"]) * Fraction(100 + p["tip"], 100) / p["people"]


def b_hiz(rng):
    speed = rng.choice([60, 70, 80, 90, 100, 120])
    hours = rng.choice([2, 3, 4, 5, 6])
    vehicle = rng.choice(VEHICLES)
    place = rng.choice(PLACES)
    dist = speed * hours
    body = (f"{place} yönüne giden {vehicle} sabit {speed} km/sa hızla {hours} saat "
            "yol alıyor. Kaç kilometre yol gider?")
    steps = [f"Yol = hız × süre = {speed} × {hours} = {dist} km."]
    return {"params": {"speed": speed, "hours": hours}, "body": body, "steps": steps,
            "answer": f"{fmt(dist)} km"}


def v_hiz(p):
    return Fraction(p["speed"] * p["hours"])


def b_yakit(rng):
    per100 = rng.choice([5, 6, 7, 8, 9])
    dist = rng.choice([180, 240, 320, 400, 450])
    price = rng.choice([38, 41, 43, 45])
    vehicle = rng.choice(VEHICLES)
    litres = Decimal(per100) * dist / 100
    cost = litres * price
    body = (f"100 kilometrede {per100} litre yakıt tüketen {vehicle} {dist} km yol gidiyor. "
            f"Yakıtın litresi {money(price)} ise yolculuğun yakıt maliyeti nedir?")
    steps = [f"Tüketilen yakıt {per100} × {dist} ÷ 100 = {frac(Fraction(per100 * dist, 100))} litre.",
             f"Maliyet {frac(Fraction(per100 * dist, 100))} × {fmt(price)} = {money(cost)}."]
    return {"params": {"per100": per100, "dist": dist, "price": price}, "body": body,
            "steps": steps, "answer": money(cost)}


def v_yakit(p):
    return Fraction(p["per100"] * p["dist"], 100) * p["price"]


def b_aritmetik(rng):
    first = rng.choice([3, 5, 7, 8, 11, 14])
    diff = rng.choice([2, 3, 4, 5, 6])
    n = rng.randint(8, 20)
    nth = first + (n - 1) * diff
    total = n * (2 * first + (n - 1) * diff) // 2
    body = (f"İlk terimi {first}, ortak farkı {diff} olan aritmetik dizinin "
            f"{n}. terimi ile ilk {n} teriminin toplamı kaçtır?")
    steps = [f"{n}. terim = {first} + ({n} − 1) × {diff} = {nth}.",
             f"Toplam = {n} × ({first} + {nth}) ÷ 2 = {total}."]
    return {"params": {"first": first, "diff": diff, "n": n}, "body": body,
            "steps": steps, "answer": f"{nth} ve {total}"}


def v_aritmetik(p):
    nth = p["first"] + (p["n"] - 1) * p["diff"]
    total = p["n"] * (2 * p["first"] + (p["n"] - 1) * p["diff"]) // 2
    return pair(nth, total)


def b_geometrik(rng):
    first = rng.choice([2, 3, 4, 5])
    ratio = rng.choice([2, 3])
    n = rng.randint(5, 8)
    nth = first * ratio ** (n - 1)
    body = (f"İlk terimi {first}, ortak çarpanı {ratio} olan geometrik dizinin "
            f"{n}. terimi kaçtır?")
    steps = [f"Terim = {first} × {ratio}^({n} − 1) = {first} × {ratio ** (n - 1)} = {nth}."]
    return {"params": {"first": first, "ratio": ratio, "n": n}, "body": body,
            "steps": steps, "answer": fmt(nth)}


def v_geometrik(p):
    return Fraction(p["first"] * p["ratio"] ** (p["n"] - 1))


def b_ortalama(rng):
    base = rng.choice([60, 70, 75, 80, 85])
    values = [base + rng.randint(-9, 9) for _ in range(5)]
    total = sum(values)
    mean = Fraction(total, 5)
    listed = ", ".join(str(v) for v in values)
    body = f"Bir öğrencinin beş sınav notu {listed}. Bu notların ortalaması kaçtır?"
    steps = [f"Toplam = {' + '.join(str(v) for v in values)} = {total}.",
             f"Ortalama = {total} ÷ 5 = {frac(mean)}."]
    return {"params": {"values": values}, "body": body, "steps": steps,
            "answer": frac(mean)}


def v_ortalama(p):
    return Fraction(sum(p["values"]), len(p["values"]))


def b_yuzde_degisim(rng):
    old = rng.choice([200, 250, 400, 500, 800])
    pct = rng.choice([10, 20, 25, 40, 50])
    new = old * (100 + pct) // 100 if rng.random() < 0.5 else old * (100 - pct) // 100
    change = Fraction(new - old, old) * 100
    direction = "artmıştır" if new > old else "azalmıştır"
    body = (f"Bir ürünün fiyatı {money(old)} iken {money(new)} olmuş. "
            "Fiyat yüzde kaç değişmiştir?")
    steps = [f"Değişim miktarı {fmt(new)} − {fmt(old)} = {fmt(new - old)} TL.",
             f"Oran = {fmt(new - old)} ÷ {fmt(old)} × 100 = %{frac(change)}."]
    return {"params": {"old": old, "new": new}, "body": body, "steps": steps,
            "answer": f"%{frac(change)} {direction}"}


def v_yuzde_degisim(p):
    return Fraction(p["new"] - p["old"], p["old"]) * 100


def b_oran(rng):
    a, b = rng.choice([(2, 3), (3, 4), (1, 4), (2, 5), (3, 5), (5, 7)])
    part = rng.choice([40, 60, 90, 120, 150])
    total = (a + b) * part
    body = (f"Bir sepet elma ve armut {a} sayısının {b} sayısına oranıyla doldurulmuş. "
            f"Sepette toplam {total} meyve varsa kaç elma vardır?")
    steps = [f"Toplam oran parçası {a} + {b} = {a + b}; bir parça {total} ÷ {a + b} = {part}.",
             f"Elma sayısı {a} × {part} = {a * part}."]
    return {"params": {"a": a, "b": b, "total": total}, "body": body, "steps": steps,
            "answer": fmt(a * part)}


def v_oran(p):
    return Fraction(p["a"] * p["total"], p["a"] + p["b"])


def b_ters_oran(rng):
    workers = rng.choice([4, 5, 6, 8, 10])
    days = rng.choice([12, 15, 18, 20, 24])
    new_workers = rng.choice([w for w in (5, 6, 8, 10, 12) if w != workers])
    new_days = Fraction(workers * days, new_workers)
    body = (f"{workers} işçi bir işi {days} günde bitiriyor. Aynı hızla çalışan "
            f"{new_workers} işçi aynı işi kaç günde bitirir?")
    steps = [f"Toplam iş {workers} × {days} = {workers * days} işçi-gün.",
             f"{new_workers} işçi için {workers * days} ÷ {new_workers} = {frac(new_days)} gün."]
    return {"params": {"workers": workers, "days": days, "new": new_workers},
            "body": body, "steps": steps, "answer": f"{frac(new_days)} gün"}


def v_ters_oran(p):
    return Fraction(p["workers"] * p["days"], p["new"])


def b_havuz(rng):
    a = rng.choice([4, 6, 8, 12])
    b = rng.choice([3, 4, 6, 12])
    together = Fraction(1, a) + Fraction(1, b)
    hours = 1 / together
    body = (f"Bir havuzu birinci musluk {a} saatte, ikinci musluk {b} saatte dolduruyor. "
            "İkisi birlikte açılırsa havuz kaç saatte dolar?")
    steps = [f"Bir saatte dolan kısım 1/{a} + 1/{b} = {frac(together)}.",
             f"Süre 1 ÷ {frac(together)} = {frac(Fraction(hours))} saat."]
    return {"params": {"a": a, "b": b}, "body": body, "steps": steps,
            "answer": f"{frac(Fraction(hours))} saat"}


def v_havuz(p):
    return 1 / (Fraction(1, p["a"]) + Fraction(1, p["b"]))


def b_karisim(rng):
    m1 = rng.choice([20, 30, 40, 50])
    m2 = rng.choice([10, 20, 30, 40])
    t1 = rng.choice([200, 300, 400])
    t2 = rng.choice([100, 200, 300])
    amount = Fraction(m1 * t1 + m2 * t2, t1 + t2)
    body = (f"%{m1} tuzlu {t1} gram çözelti ile %{m2} tuzlu {t2} gram çözelti karıştırılıyor. "
            "Yeni karışım yüzde kaç tuzludur?")
    steps = [f"Tuz miktarı {m1} × {t1} ÷ 100 + {m2} × {t2} ÷ 100 = "
             f"{frac(Fraction(m1 * t1 + m2 * t2, 100))} gram.",
             f"Toplam kütle {t1} + {t2} = {t1 + t2} gram; oran = "
             f"{frac(Fraction(m1 * t1 + m2 * t2, 100))} ÷ {t1 + t2} × 100 = %{frac(amount)}."]
    return {"params": {"m1": m1, "m2": m2, "t1": t1, "t2": t2}, "body": body,
            "steps": steps, "answer": f"%{frac(amount)}"}


def v_karisim(p):
    return Fraction(p["m1"] * p["t1"] + p["m2"] * p["t2"], p["t1"] + p["t2"])


def b_yas(rng):
    child = rng.choice([8, 10, 12, 14])
    gap = rng.choice([24, 26, 28, 30])
    parent = child + gap
    years = rng.choice([4, 6, 8])
    later_parent = parent + years
    later_child = child + years
    body = (f"Bir baba {parent}, çocuğu {child} yaşında. {years} yıl sonra "
            "babasının yaşı çocuğunun yaşının kaç katı olur?")
    steps = [f"{years} yıl sonra baba {later_parent}, çocuk {later_child} yaşında olur.",
             f"Oran {later_parent} ÷ {later_child} = {frac(Fraction(later_parent, later_child))}."]
    return {"params": {"parent": parent, "child": child, "years": years}, "body": body,
            "steps": steps, "answer": f"{frac(Fraction(later_parent, later_child))} kat"}


def v_yas(p):
    return Fraction(p["parent"] + p["years"], p["child"] + p["years"])


def b_alan(rng):
    w = rng.choice([6, 9, 12, 15, 18])
    h = rng.choice([4, 7, 8, 10, 11])
    area = w * h
    per = 2 * (w + h)
    body = (f"Kenar uzunlukları {w} metre ve {h} metre olan dikdörtgen bir bahçenin "
            "alanı ve çevresi kaçtır?")
    steps = [f"Alan = {w} × {h} = {area} metrekare.",
             f"Çevre = 2 × ({w} + {h}) = {per} metre."]
    return {"params": {"w": w, "h": h}, "body": body, "steps": steps,
            "answer": f"{area} metrekare, {per} metre"}


def v_alan(p):
    return pair(p["w"] * p["h"], 2 * (p["w"] + p["h"]))


def b_daire(rng):
    r = rng.choice([2, 3, 4, 5, 7, 10])
    area = Decimal(314) * r * r / 100
    circ = Decimal(628) * r / 100
    body = (f"Yarıçapı {r} cm olan bir dairenin alanı ve çevresi kaçtır? "
            "(π = 3,14 alınacak.)")
    steps = [f"Alan = π × r² = 3,14 × {r}² = {fmt(area)} santimetrekare.",
             f"Çevre = 2 × π × r = 2 × 3,14 × {r} = {fmt(circ)} santimetre."]
    return {"params": {"r": r}, "body": body, "steps": steps,
            "answer": f"{fmt(area)} santimetrekare, {fmt(circ)} santimetre"}


def v_daire(p):
    return pair(Fraction(314 * p["r"] ** 2, 100), Fraction(628 * p["r"], 100))


def b_pisagor(rng):
    a, b, c = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17), (9, 12, 15)])
    body = (f"Dik kenar uzunlukları {a} cm ve {b} cm olan bir dik üçgenin "
            "hipotenüsü kaç santimetredir?")
    steps = [f"Hipotenüs² = {a}² + {b}² = {a * a} + {b * b} = {a * a + b * b}.",
             f"Karekök {a * a + b * b} = {c}."]
    return {"params": {"a": a, "b": b}, "body": body, "steps": steps,
            "answer": f"{c} cm"}


def v_pisagor(p):
    total = p["a"] ** 2 + p["b"] ** 2
    root = int(total ** 0.5)
    return Fraction(root) if root * root == total else None


def b_olasilik(rng):
    kind = rng.choice(["zar", "bilye", "kart"])
    if kind == "zar":
        target = rng.choice([6, 7, 8, 9])
        ways = 6 - abs(7 - target)
        p = Fraction(ways, 36)
        body = (f"İki zar birlikte atılıyor. Üst yüzlerin toplamının {target} olma "
                "olasılığı nedir?")
        steps = [f"Toplam {target} veren {ways} farklı zar çifti vardır.",
                 f"Toplam durum 36; olasılık {ways}/36 = {frac(p)}."]
        params = {"num": ways, "den": 36}
    elif kind == "bilye":
        red, blue = rng.choice([(3, 5), (4, 6), (5, 7), (2, 6), (6, 9)])
        p = Fraction(red, red + blue)
        body = (f"Bir torbada {red} kırmızı ve {blue} mavi bilye var. Rastgele çekilen "
                "bir bilyenin kırmızı olma olasılığı nedir?")
        steps = [f"Kırmızı {red}, toplam {red + blue} bilye.",
                 f"Olasılık {red}/{red + blue} = {frac(p)}."]
        params = {"num": red, "den": red + blue}
    else:
        total_cards, target_cards, label = rng.choice(
            [(52, 13, "kupa"), (52, 4, "as"), (52, 26, "kırmızı"), (40, 10, "kupa")])
        p = Fraction(target_cards, total_cards)
        body = (f"Standart {total_cards} kartlık bir desteden rastgele bir kart çekiliyor. "
                f"Kartın {label} olma olasılığı nedir?")
        steps = [f"{label.capitalize()} kart sayısı {target_cards}, toplam {total_cards}.",
                 f"Olasılık {target_cards}/{total_cards} = {frac(p)}."]
        params = {"num": target_cards, "den": total_cards}
    return {"params": params, "body": body, "steps": steps, "answer": frac(p)}


def v_olasilik(p):
    return Fraction(p["num"], p["den"])


def b_kombinasyon(rng):
    n = rng.choice([5, 6, 7, 8, 9, 10])
    k = rng.choice([2, 3])
    from math import comb
    value = comb(n, k)
    body = (f"{n} kişilik bir gruptan {k} kişilik bir komisyon kaç farklı şekilde "
            "seçilebilir?")
    steps = [f"C({n}, {k}) = {n}! ÷ ({k}! × {n - k}!) = {value}."]
    return {"params": {"n": n, "k": k}, "body": body, "steps": steps,
            "answer": fmt(value)}


def v_kombinasyon(p):
    from math import comb
    return Fraction(comb(p["n"], p["k"]))


def b_faiz(rng):
    principal = rng.choice([2000, 3000, 5000, 8000, 10000])
    rate = rng.choice([5, 8, 10, 12])
    years = rng.choice([2, 3, 4])
    owner = rng.choice(NAMES)
    interest = Decimal(principal) * rate * years / 100
    body = (f"{owner}, {money(principal)} anaparayı yıllık %{rate} basit faizle {years} yıl "
            "bankada tutuyor. Toplam faiz ne kadar olur?")
    steps = [f"Faiz = anapara × oran × süre ÷ 100.",
             f"{fmt(principal)} × {rate} × {years} ÷ 100 = {money(interest)}."]
    return {"params": {"principal": principal, "rate": rate, "years": years},
            "body": body, "steps": steps, "answer": money(interest)}


def v_faiz(p):
    return Fraction(p["principal"] * p["rate"] * p["years"], 100)


def b_birim(rng):
    km = rng.choice([2, 3, 4, 5, 7])
    extra_m = rng.choice([250, 400, 500, 750])
    total_m = km * 1000 + extra_m
    body = (f"{km} kilometre {extra_m} metrelik bir yolun tamamı kaç metredir?")
    steps = [f"{km} km = {km * 1000} metre.",
             f"{km * 1000} + {extra_m} = {total_m} metre."]
    return {"params": {"km": km, "extra": extra_m}, "body": body, "steps": steps,
            "answer": f"{fmt(total_m)} metre"}


def v_birim(p):
    return Fraction(p["km"] * 1000 + p["extra"])


def b_sicaklik(rng):
    c = rng.choice([-10, -5, 0, 15, 20, 25, 30, 37])
    f = Decimal(c) * 9 / 5 + 32
    body = f"{c} santigrat derece kaç Fahrenheit'tir?"
    steps = [f"F = C × 9 ÷ 5 + 32.",
             f"F = {c} × 9 ÷ 5 + 32 = {fmt(f)}."]
    return {"params": {"c": c}, "body": body, "steps": steps, "answer": f"{fmt(f)} °F"}


def v_sicaklik(p):
    return Fraction(p["c"] * 9, 5) + 32


def b_butce(rng):
    income = rng.choice([12000, 15000, 18000, 24000, 30000])
    rent_pct = rng.choice([25, 30, 35, 40])
    food_pct = rng.choice([15, 20, 25])
    person = rng.choice(NAMES)
    rent = income * rent_pct // 100
    food = income * food_pct // 100
    rest = income - rent - food
    body = (f"Aylık {money(income)} geliri olan {person}, gelirinin %{rent_pct}'ini kiraya, "
            f"%{food_pct}'ini gıdaya ayırıyor. Kalan parası ne kadardır?")
    steps = [f"Kira {fmt(income)} × {rent_pct} ÷ 100 = {money(rent)}; "
             f"gıda {fmt(income)} × {food_pct} ÷ 100 = {money(food)}.",
             f"Kalan {fmt(income)} − {fmt(rent)} − {fmt(food)} = {money(rest)}."]
    return {"params": {"income": income, "rent_pct": rent_pct, "food_pct": food_pct},
            "body": body, "steps": steps, "answer": money(rest)}


def v_butce(p):
    return Fraction(p["income"]) * (1 - Fraction(p["rent_pct"], 100)
                                    - Fraction(p["food_pct"], 100))


def b_hacim(rng):
    w = rng.choice([2, 3, 4, 5])
    d = rng.choice([2, 3, 4])
    h = rng.choice([1, 2, 3])
    litres = w * d * h * 1000
    body = (f"Boyutları {w} m, {d} m ve {h} m olan dikdörtgenler prizması biçimindeki "
            "bir su deposu kaç litre su alır?")
    steps = [f"Hacim = {w} × {d} × {h} = {w * d * h} metreküp.",
             f"1 metreküp 1000 litre olduğundan {w * d * h} × 1000 = {fmt(litres)} litre."]
    return {"params": {"w": w, "d": d, "h": h}, "body": body, "steps": steps,
            "answer": f"{fmt(litres)} litre"}


def v_hacim(p):
    return Fraction(p["w"] * p["d"] * p["h"] * 1000)


def b_dogal(rng):
    n = rng.choice([24, 36, 48, 60, 72, 90])
    # iki farklı asal çarpanlı sayı seçilir; EBOB/EKOK anlamlı olur
    pairs = [(12, 18), (15, 20), (16, 24), (18, 30), (24, 36), (20, 30)]
    a, b_ = rng.choice(pairs)
    from math import gcd
    g = gcd(a, b_)
    l = a * b_ // g
    body = (f"{a} ve {b_} sayılarının en büyük ortak böleni ile en küçük ortak katı "
            "kaçtır?")
    steps = [f"Asal çarpanlara ayırma ile EBOB({a}, {b_}) = {g}.",
             f"EKOK = {a} × {b_} ÷ {g} = {l}."]
    return {"params": {"a": a, "b": b_}, "body": body, "steps": steps,
            "answer": f"EBOB {g}, EKOK {l}"}


def v_dogal(p):
    from math import gcd
    g = gcd(p["a"], p["b"])
    return pair(g, p["a"] * p["b"] // g)


BUILDERS = {
    "indirim": b_indirim, "kdv": b_kdv, "kar": b_kar, "hesap": b_hesap,
    "hiz": b_hiz, "yakit": b_yakit, "aritmetik": b_aritmetik,
    "geometrik": b_geometrik, "ortalama": b_ortalama,
    "yuzde_degisim": b_yuzde_degisim, "oran": b_oran, "ters_oran": b_ters_oran,
    "havuz": b_havuz, "karisim": b_karisim, "yas": b_yas, "alan": b_alan,
    "daire": b_daire, "pisagor": b_pisagor, "olasilik": b_olasilik,
    "kombinasyon": b_kombinasyon, "faiz": b_faiz, "birim": b_birim,
    "sicaklik": b_sicaklik, "butce": b_butce, "hacim": b_hacim, "dogal": b_dogal,
}

VERIFIERS = {
    "indirim": v_indirim, "kdv": v_kdv, "kar": v_kar, "hesap": v_hesap,
    "hiz": v_hiz, "yakit": v_yakit, "aritmetik": v_aritmetik,
    "geometrik": v_geometrik, "ortalama": v_ortalama,
    "yuzde_degisim": v_yuzde_degisim, "oran": v_oran, "ters_oran": v_ters_oran,
    "havuz": v_havuz, "karisim": v_karisim, "yas": v_yas, "alan": v_alan,
    "daire": v_daire, "pisagor": v_pisagor, "olasilik": v_olasilik,
    "kombinasyon": v_kombinasyon, "faiz": v_faiz, "birim": v_birim,
    "sicaklik": v_sicaklik, "butce": v_butce, "hacim": v_hacim, "dogal": v_dogal,
}


def answer_number(text: str):
    """Metindeki ilk sayıyı Fraction olarak döndürür (binlik/ondalık ayraç Türkçe)."""
    import re
    match = re.search(r"-?\d[\d.]*(?:,\d+)?", text)
    if not match:
        return None
    raw = match.group(0)
    # 1.234,5 -> 1234.5 ; 3,14 -> 3.14 ; 1.500 -> 1500
    if "," in raw:
        raw = raw.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+", raw):
        raw = raw.replace(".", "")
    try:
        return Fraction(Decimal(raw))
    except Exception:
        return None


def verify(family: str, params: dict, solution_text: str) -> tuple[bool, str]:
    """Bağımsız doğrulama: params -> beklenen değer; metindeki 'Cevap:' ile karşılaştır."""
    verifier = VERIFIERS.get(family)
    if verifier is None:
        return False, "bilinmeyen aile"
    expected = verifier(params)
    if expected is None:
        return False, "doğrulayıcı bu parametreleri desteklemiyor"
    idx = solution_text.rfind("Cevap:")
    if idx < 0:
        return False, "çözümde 'Cevap:' satırı yok"
    tail = solution_text[idx + len("Cevap:"):]
    if isinstance(expected, tuple) and expected and expected[0] == "pair":
        _, left, right = expected
        found = re_find_numbers(tail)
        if len(found) < 2:
            return False, "iki değer bekleniyordu"
        ok = found[0] == left and found[1] == right
        return ok, "" if ok else f"beklenen {left}, {right}; bulunan {found[:2]}"
    found = answer_number(tail)
    if found is None:
        return False, "cevap metninde sayı yok"
    if Fraction(expected) != found:
        return False, f"beklenen {expected}, bulunan {found}"
    return True, ""


def re_find_numbers(text):
    import re
    out = []
    for raw in re.findall(r"\d[\d.]*(?:,\d+)?", text):
        if raw.count(",") == 0 and re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
            raw = raw.replace(".", "")
        else:
            raw = raw.replace(".", "").replace(",", ".")
        try:
            out.append(Fraction(Decimal(raw)))
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- üretim


def _doc(family, builder_out, assistant_text, mode):
    return {
        "family": family,
        "params": builder_out["params"],
        "question": builder_out["body"],
        "assistant": assistant_text,
        "mode": mode,
        "answer_text": builder_out["answer"],
    }


def generate(mode: str, count_per_family: int, seed: int = 7717):
    """``mode``: 'qa' (kısa çözüm) veya 'reasoning' (adım adım)."""
    rng = random.Random(f"{seed}:{mode}")
    docs = []
    for family, builder in BUILDERS.items():
        produced = 0
        attempts = 0
        seen = set()
        while produced < count_per_family and attempts < count_per_family * 40:
            attempts += 1
            out = builder(rng)
            key = tuple(sorted((k, str(v)) for k, v in out["params"].items()))
            if key in seen:
                continue
            seen.add(key)
            question_tpl = TEMPLATES["q" if mode == "qa" else "r"]
            question = question_tpl[rng.randrange(len(question_tpl))].format(body=out["body"])
            if mode == "qa":
                lines = list(out["steps"])
                assistant = "\n".join(lines + [f"Cevap: {out['answer']}"])
            else:
                numbered = [f"{i}. {line}" for i, line in enumerate(out["steps"], 1)]
                assistant = ("Adım adım ilerleyelim.\n" + "\n".join(numbered)
                             + f"\n\nSonuç olarak cevap: {out['answer']}")
            ok, why = verify(family, out["params"], assistant if mode == "qa"
                             else assistant.replace("Sonuç olarak cevap:", "Cevap:"))
            if not ok:
                continue
            docs.append(_doc(family, out, assistant, mode))
            produced += 1
    return docs


def to_messages(doc):
    return [("user", doc["question"]), ("assistant", doc["assistant"])]
