"""Mathematics and logic records. Every answer is computed by Python.

Each family builds its own word problem texts. A family is capped, so the
dataset does not grow by millions of copies of one template. Solutions show
intermediate steps in Turkish.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

from common import make_record

FAMILY_CAP = 300


def _num(x):
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{x.numerator}/{x.denominator}"
    return str(x)


def _fmt_money(x):
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    return f"{x} lira"


def _arith_chain(rng, i):
    a, b, c = rng.randint(3, 40), rng.randint(2, 30), rng.randint(2, 12)
    style = rng.choice(["parantez", "duz"])
    if style == "parantez":
        user = f"({a} + {b}) × {c} işleminin sonucu kaçtır?"
        ans = f"Önce parantez içini hesaplarız: {a} + {b} = {a + b}. Sonra çarparız: {a + b} × {c} = {(a + b) * c}. Sonuç {(a + b) * c}."
    else:
        user = f"{a} + {b} × {c} işleminin sonucu kaçtır?"
        ans = (f"Çarpma toplamadan önce gelir: {b} × {c} = {b * c}. "
               f"Sonra toplarız: {a} + {b * c} = {a + b * c}. Sonuç {a + b * c}.")
    return user, ans


def _three_add(rng, i):
    a, b, c = rng.randint(120, 900), rng.randint(120, 900), rng.randint(50, 400)
    user = f"Bir depoda {a} kutu, ikinci depoda {b} kutu, üçüncü depoda {c} kutu var. Toplam kaç kutu vardır?"
    ans = f"Üç depodaki kutuları toplarız: {a} + {b} + {c} = {a + b + c}. Toplam {a + b + c} kutu vardır."
    return user, ans


def _budget(rng, i):
    budget = rng.randrange(500, 3000, 50)
    rent = rng.randrange(200, budget // 2, 10)
    food = rng.randrange(100, 600, 10)
    rest = budget - rent - food
    user = f"Aylık bütçesi {budget} lira olan biri kiraya {rent} lira, yemeğe {food} lira ayırıyor. Geriye kaç lirası kalır?"
    ans = (f"Önce harcamaları toplarız: {rent} + {food} = {rent + food} lira. "
           f"Sonra bütçeden çıkarırız: {budget} - {rent + food} = {rest}. Geriye {rest} lira kalır.")
    return user, ans


def _multiplication_context(rng, i):
    item = rng.choice(["kalem", "defter", "kitap", "silgi", "bardak", "tabak"])
    count = rng.randint(4, 36)
    price = rng.randint(3, 45)
    user = f"Bir {item} {price} liradır. {count} {item} alan biri kaç lira öder?"
    ans = f"Birim fiyat ile adedi çarparız: {price} × {count} = {price * count}. Toplam {price * count} lira öder."
    return user, ans


def _division_context(rng, i):
    groups = rng.choice([2, 3, 4, 5, 6, 8])
    each = rng.randint(3, 40)
    total = groups * each
    user = f"{total} kalem {groups} öğrenciye eşit dağıtılırsa her öğrenci kaç kalem alır?"
    ans = f"Toplamı grup sayısına böleriz: {total} ÷ {groups} = {each}. Her öğrenci {each} kalem alır."
    return user, ans


def _mixed(rng, i):
    a, b, c = rng.randint(6, 30), rng.randint(2, 9), rng.randint(2, 9)
    user = f"{a} + {b} × {c} - {b} işleminin sonucu kaçtır?"
    ans = (f"Önce çarpmayı yaparız: {b} × {c} = {b * c}. "
           f"Sonra soldan sağa ilerleriz: {a} + {b * c} = {a + b * c}; "
           f"{a + b * c} - {b} = {a + b * c - b}. Sonuç {a + b * c - b}.")
    return user, ans


def _fraction_add(rng, i):
    d1, d2 = rng.randint(2, 9), rng.randint(2, 9)
    n1, n2 = rng.randint(1, d1 - 1), rng.randint(1, d2 - 1)
    f1, f2 = Fraction(n1, d1), Fraction(n2, d2)
    total = f1 + f2
    lcm = d1 * d2 // math.gcd(d1, d2)
    user = f"{n1}/{d1} + {n2}/{d2} işleminin sonucu kaçtır?"
    ans = (f"Paydaları eşitleriz. Ortak payda {lcm}: "
           f"{n1}/{d1} = {n1 * (lcm // d1)}/{lcm}, {n2}/{d2} = {n2 * (lcm // d2)}/{lcm}. "
           f"Payları toplarız: {n1 * (lcm // d1)} + {n2 * (lcm // d2)} = {total.numerator * (lcm // total.denominator)}. "
           f"Sonuç {_num(total)}.")
    return user, ans


def _fraction_sub(rng, i):
    d1, d2 = rng.randint(2, 9), rng.randint(2, 9)
    n1, n2 = rng.randint(1, d1 - 1), rng.randint(1, d2 - 1)
    diff = Fraction(n1, d1) - Fraction(n2, d2)
    lcm = d1 * d2 // math.gcd(d1, d2)
    user = f"{n1}/{d1} - {n2}/{d2} işleminin sonucu kaçtır?"
    ans = (f"Ortak payda {lcm}. Kesirleri genişletiriz: "
           f"{n1 * (lcm // d1)}/{lcm} - {n2 * (lcm // d2)}/{lcm}. "
           f"Payları çıkarırız: {n1 * (lcm // d1)} - {n2 * (lcm // d2)} = "
           f"{diff.numerator * (lcm // diff.denominator)}. Sonuç {_num(diff)}.")
    return user, ans


def _fraction_mul(rng, i):
    d1, d2 = rng.randint(2, 9), rng.randint(2, 9)
    n1, n2 = rng.randint(1, 9), rng.randint(1, 9)
    prod = Fraction(n1, d1) * Fraction(n2, d2)
    user = f"{n1}/{d1} × {n2}/{d2} işleminin sonucu kaçtır?"
    ans = (f"Payları kendi aralarında, paydaları kendi aralarında çarparız: "
           f"{n1} × {n2} = {n1 * n2}, {d1} × {d2} = {d1 * d2}. "
           f"Sonuç {n1 * n2}/{d1 * d2} = {_num(prod)}.")
    return user, ans


def _fraction_of(rng, i):
    total = rng.choice([24, 36, 48, 60, 72, 90, 120, 150, 180, 240])
    d = rng.choice([2, 3, 4, 5, 6, 8])
    n = rng.randint(1, d - 1)
    if total % d:
        return None
    part = total // d * n
    user = f"{total} sayısının {n}/{d} kadarı kaçtır?"
    ans = (f"Önce sayıyı paydaya böleriz: {total} ÷ {d} = {total // d}. "
           f"Sonra pay ile çarparız: {total // d} × {n} = {part}. Sonuç {part}.")
    return user, ans


def _decimal_money(rng, i):
    a = rng.randint(5, 90) + rng.choice([0.5, 0.25, 0.75])
    b = rng.randint(5, 90) + rng.choice([0.5, 0.25, 0.75])
    total = round(a + b, 2)
    user = f"Bir ürün {a} lira, bir başka ürün {b} liradır. İkisi birlikte kaç lira eder?"
    ans = f"Ondalık kısımları hizalayarak toplarız: {a} + {b} = {total}. Toplam {total} lira eder."
    return user, ans


def _percent_of(rng, i):
    base = rng.choice([80, 120, 160, 200, 240, 300, 400, 500, 600, 800, 1200])
    pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    value = Fraction(base * pct, 100)
    user = f"{base} sayısının %{pct} kadarı kaçtır?"
    ans = (f"Yüzdeyi kesre çeviririz: %{pct} = {pct}/100. "
           f"Sonra çarparız: {base} × {pct}/100 = {_num(value)}. Sonuç {_num(value)}.")
    return user, ans


def _percent_discount(rng, i):
    price = rng.choice([120, 150, 200, 240, 250, 300, 400, 500, 600, 800])
    pct = rng.choice([10, 15, 20, 25, 30, 40, 50])
    cut = price * pct // 100
    user = f"Fiyatı {price} lira olan bir ürüne %{pct} indirim yapılıyor. Yeni fiyat kaç lira olur?"
    ans = (f"İndirim tutarı: {price} × {pct}/100 = {cut} lira. "
           f"Yeni fiyat: {price} - {cut} = {price - cut} lira.")
    return user, ans


def _percent_increase(rng, i):
    price = rng.choice([80, 100, 150, 200, 250, 300, 400, 500])
    pct = rng.choice([10, 20, 25, 30, 50])
    add = price * pct // 100
    user = f"Fiyatı {price} lira olan bir ürüne %{pct} zam yapılıyor. Yeni fiyat kaç lira olur?"
    ans = (f"Zam tutarı: {price} × {pct}/100 = {add} lira. "
           f"Yeni fiyat: {price} + {add} = {price + add} lira.")
    return user, ans


def _find_base(rng, i):
    pct = rng.choice([10, 20, 25, 40, 50])
    base = rng.choice([40, 80, 120, 160, 200, 240, 300])
    part = base * pct // 100
    user = f"Bir sayının %{pct} kadarı {part} ise sayının kendisi kaçtır?"
    ans = (f"%{pct} = {part} ise tamamı {part} ÷ {pct}/100 olur. "
           f"Yani {part} × 100 ÷ {pct} = {base}. Sayı {base}.")
    return user, ans


def _equation_plus(rng, i):
    a = rng.randint(2, 12)
    x = rng.randint(2, 30)
    b = rng.randint(1, 40)
    c = a * x + b
    user = f"{a}x + {b} = {c} denkleminde x kaçtır?"
    ans = (f"Önce {b} sayısını karşı tarafa atarız: {a}x = {c} - {b} = {c - b}. "
           f"Sonra iki tarafı {a} sayısına böleriz: x = {c - b} ÷ {a} = {x}. x = {x}.")
    return user, ans


def _equation_minus(rng, i):
    a = rng.randint(2, 12)
    x = rng.randint(2, 30)
    b = rng.randint(1, 40)
    c = a * x - b
    user = f"{a}x - {b} = {c} denkleminde x kaçtır?"
    ans = (f"İki tarafa {b} ekleriz: {a}x = {c} + {b} = {c + b}. "
           f"Sonra {a} sayısına böleriz: x = {c + b} ÷ {a} = {x}. x = {x}.")
    return user, ans


def _equation_both(rng, i):
    a = rng.randint(3, 10)
    c = rng.randint(1, a - 1)
    x = rng.randint(2, 25)
    b = rng.randint(1, 30)
    d = (a - c) * x + b
    user = f"{a}x + {b} = {c}x + {d} denkleminde x kaçtır?"
    ans = (f"x'li terimleri bir tarafa toplarız: {a}x - {c}x = {d} - {b}, yani {a - c}x = {d - b}. "
           f"Böleriz: x = {d - b} ÷ {a - c} = {x}. x = {x}.")
    return user, ans


def _equation_fraction(rng, i):
    a = rng.choice([2, 3, 4, 5, 6])
    x = rng.randint(2, 20) * a
    b = rng.randint(1, 20)
    c = x // a + b
    user = f"x/{a} + {b} = {c} denkleminde x kaçtır?"
    ans = (f"Önce {b} sayısını çıkarırız: x/{a} = {c} - {b} = {c - b}. "
           f"Sonra iki tarafı {a} ile çarparız: x = {c - b} × {a} = {x}. x = {x}.")
    return user, ans


def _rectangle(rng, i):
    a, b = rng.randint(3, 25), rng.randint(3, 25)
    kind = rng.choice(["çevre", "alan"])
    if kind == "çevre":
        user = f"Kenar uzunlukları {a} cm ve {b} cm olan dikdörtgenin çevresi kaç santimetredir?"
        ans = f"Dikdörtgenin çevresi 2 × (kısa kenar + uzun kenar) formülüyle bulunur. 2 × ({a} + {b}) = 2 × {a + b} = {2 * (a + b)} cm."
    else:
        user = f"Kenar uzunlukları {a} cm ve {b} cm olan dikdörtgenin alanı kaç santimetrekaredir?"
        ans = f"Dikdörtgenin alanı kısa kenar ile uzun kenarın çarpımıdır. {a} × {b} = {a * b} cm²."
    return user, ans


def _triangle_area(rng, i):
    base = rng.randrange(4, 40, 2)
    height = rng.randint(3, 25)
    area = base * height / 2
    area_text = str(int(area)) if area.is_integer() else str(area)
    user = f"Taban uzunluğu {base} cm, yüksekliği {height} cm olan üçgenin alanı kaç santimetrekaredir?"
    ans = f"Üçgenin alanı taban × yükseklik ÷ 2 formülüyle bulunur. {base} × {height} = {base * height}; {base * height} ÷ 2 = {area_text} cm²."
    return user, ans


def _circle(rng, i):
    r = rng.randint(2, 15)
    kind = rng.choice(["çevre", "alan"])
    if kind == "çevre":
        user = f"Yarıçapı {r} cm olan dairenin çevresi kaç santimetredir? (π = 3 alın.)"
        ans = f"Dairenin çevresi 2 × π × r formülüyle bulunur. 2 × 3 × {r} = {6 * r} cm."
    else:
        user = f"Yarıçapı {r} cm olan dairenin alanı kaç santimetrekaredir? (π = 3 alın.)"
        ans = f"Dairenin alanı π × r² formülüyle bulunur. Önce r² = {r} × {r} = {r * r}. Sonra 3 × {r * r} = {3 * r * r} cm²."
    return user, ans


def _cube_volume(rng, i):
    a = rng.randint(2, 12)
    user = f"Bir kenarı {a} cm olan küpün hacmi kaç santimetreküptür?"
    ans = f"Küpün hacmi kenarın küpüdür: {a} × {a} × {a} = {a ** 3} cm³."
    return user, ans


def _triangle_angle(rng, i):
    a = rng.randint(30, 80)
    b = rng.randint(30, 80)
    if a + b >= 170:
        return None
    c = 180 - a - b
    user = f"Bir üçgenin iki iç açısı {a} derece ve {b} derecedir. Üçüncü açı kaç derecedir?"
    ans = f"Üçgenin iç açıları toplamı 180 derecedir. {a} + {b} = {a + b}; 180 - {a + b} = {c}. Üçüncü açı {c} derecedir."
    return user, ans


def _dice_prob(rng, i):
    target = rng.randint(1, 6)
    user = f"Adil bir zar bir kez atılıyor. {target} gelme olasılığı kaçtır?"
    ans = f"Zarın 6 eşit olası sonucu vardır ve {target} bunlardan biridir. Olasılık 1/6'dır."
    return user, ans


def _coin_prob(rng, i):
    n = rng.choice([2, 3])
    user = f"Adil bir madeni para {n} kez atılıyor. Hepsinin yazı gelme olasılığı kaçtır?"
    denom = 2 ** n
    ans = (f"Her atışta yazı olasılığı 1/2'dir. Bağımsız atışların olasılıkları çarpılır: "
           f"(1/2)^{n} = 1/{denom}. Olasılık 1/{denom}'dir.")
    return user, ans


def _marble_prob(rng, i):
    red = rng.randint(2, 10)
    blue = rng.randint(2, 10)
    total = red + blue
    g = math.gcd(red, total)
    user = f"Bir torbada {red} kırmızı ve {blue} mavi bilye var. Rastgele çekilen bir bilyenin kırmızı olma olasılığı kaçtır?"
    ans = (f"Toplam bilye sayısı {red} + {blue} = {total}. Kırmızı bilye {red} tanedir. "
           f"Olasılık {red}/{total} olur" + (f", sadeleştirince {red // g}/{total // g}." if g > 1 else "."))
    return user, ans


def _pattern_arith(rng, i):
    start = rng.randint(1, 20)
    step = rng.randint(2, 12)
    seq = [start + step * k for k in range(5)]
    nxt = start + step * 5
    user = f"{', '.join(map(str, seq))}, ? sayı örüntüsünde soru işaretinin yerine hangi sayı gelir?"
    ans = f"Her adımda {step} ekleniyor: {seq[-1]} + {step} = {nxt}. Soru işaretinin yerine {nxt} gelir."
    return user, ans


def _pattern_geom(rng, i):
    start = rng.randint(1, 4)
    ratio = rng.randint(2, 4)
    seq = [start * ratio ** k for k in range(4)]
    nxt = start * ratio ** 4
    user = f"{', '.join(map(str, seq))}, ? sayı örüntüsünde soru işaretinin yerine hangi sayı gelir?"
    ans = f"Her sayı bir öncekinin {ratio} katıdır: {seq[-1]} × {ratio} = {nxt}. Cevap {nxt}."
    return user, ans


def _gcd(rng, i):
    a = rng.randint(6, 90)
    b = rng.randint(6, 90)
    if a == b:
        return None
    g = math.gcd(a, b)
    user = f"{a} ve {b} sayılarının en büyük ortak böleni kaçtır?"
    ans = (f"İki sayıyı asal çarpanlarına ayırırız; ortak çarpanların en büyüğü {g} olur. "
           f"Kontrol: {a} ÷ {g} = {a // g}, {b} ÷ {g} = {b // g}. EBOB = {g}.")
    return user, ans


def _lcm(rng, i):
    a = rng.randint(2, 20)
    b = rng.randint(2, 20)
    if a == b:
        return None
    l = math.lcm(a, b)
    user = f"{a} ve {b} sayılarının en küçük ortak katı kaçtır?"
    ans = f"İki sayının ortak katlarının en küçüğü {l} olur. Kontrol: {l} ÷ {a} = {l // a}, {l} ÷ {b} = {l // b}. EKOK = {l}."
    return user, ans


def _recipe(rng, i):
    base = rng.choice([2, 3, 4, 6])
    factor = rng.choice([2, 3, 4, 5])
    flour = base * 2
    user = (f"Bir kek tarifi {base} kişilik ve {flour} su bardağı un istiyor. "
            f"Aynı tarif {base * factor} kişilik yapılırsa kaç bardak un gerekir?")
    ans = (f"Tarif {factor} katına çıkıyor. Un miktarı da {factor} ile çarpılır: "
           f"{flour} × {factor} = {flour * factor} bardak un gerekir.")
    return user, ans


def _scale(rng, i):
    scale = rng.choice([100000, 200000, 250000, 500000])
    cm = rng.randint(2, 9)
    km = cm * scale // 100000
    user = f"Ölçeği 1/{scale} olan bir haritada iki nokta arası {cm} cm'dir. Gerçek uzaklık kaç kilometredir?"
    ans = f"1 cm, haritada {scale} cm'ye karşılık gelir. {cm} cm = {cm * scale} cm. 1 km 100000 cm olduğu için {cm * scale} ÷ 100000 = {km} km."
    return user, ans


def _mean(rng, i):
    count = rng.choice([3, 4, 5])
    values = [rng.randint(10, 90) for _ in range(count)]
    total = sum(values)
    # Make the mean exact by adjusting one value.
    values[-1] += (-total) % count
    total = sum(values)
    mean = total // count
    user = f"{', '.join(map(str, values))} sayılarının aritmetik ortalaması kaçtır?"
    ans = f"Önce sayıları toplarız: {' + '.join(map(str, values))} = {total}. Sonra {count} sayıya böleriz: {total} ÷ {count} = {mean}. Ortalama {mean}."
    return user, ans


def _median(rng, i):
    count = rng.choice([5, 7])
    values = [rng.randrange(10, 100, 2) for _ in range(count)]
    ordered = sorted(values)
    med = ordered[count // 2]
    user = f"{', '.join(map(str, values))} sayılarının medyanı kaçtır?"
    ans = (f"Sayıları küçükten büyüğe sıralarız: {', '.join(map(str, ordered))}. "
           f"Tam ortadaki değer {med} olur.")
    return user, ans


def _speed(rng, i):
    speed = rng.choice([30, 40, 50, 60, 70, 80, 90, 100])
    hours = rng.randint(2, 8)
    dist = speed * hours
    user = f"Saatte {speed} kilometre hızla giden bir araç {hours} saatte kaç kilometre yol alır?"
    ans = f"Yol = hız × zaman. {speed} × {hours} = {dist}. Araç {dist} kilometre yol alır."
    return user, ans


def _time(rng, i):
    dist = rng.choice([120, 150, 180, 240, 300, 360])
    speed = rng.choice([40, 50, 60, 80, 90, 120])
    if dist % speed:
        return None
    hours = dist // speed
    user = f"{dist} kilometrelik yolu saatte {speed} kilometre hızla giden bir araç kaç saatte tamamlar?"
    ans = f"Zaman = yol ÷ hız. {dist} ÷ {speed} = {hours}. Araç yolu {hours} saatte tamamlar."
    return user, ans


def _work(rng, i):
    a = rng.choice([6, 8, 10, 12])
    b = rng.choice([12, 15, 20, 24])
    total = math.lcm(a, b)
    rate = total // a + total // b
    if total % rate:
        return None
    hours = total // rate
    user = f"Bir işi bir işçi {a} günde, başka bir işçi {b} günde bitiriyor. İkisi birlikte çalışırsa iş kaç günde biter?"
    ans = (f"Bir günde birinci işçi işin 1/{a}, ikinci işçi 1/{b} kadarını yapar. "
           f"Toplam hız 1/{a} + 1/{b} = {rate}/{total}. Süre {total}/{rate} = {hours} gün olur.")
    return user, ans


def _age(rng, i):
    now = rng.randint(10, 45)
    diff = rng.randint(3, 20)
    years = rng.randint(2, 15)
    user = f"Ali {now} yaşında, kardeşi ondan {diff} yaş küçüktür. {years} yıl sonra Ali ile kardeşinin yaşları toplamı kaç olur?"
    ans = (f"Kardeşi şimdi {now} - {diff} = {now - diff} yaşındadır. {years} yıl sonra Ali {now + years}, "
           f"kardeşi {now - diff + years} yaşında olur. Toplam {now + years} + {now - diff + years} = {2 * now - diff + 2 * years}.")
    return user, ans


def _shopping_change(rng, i):
    item = rng.choice(["kitap", "defter", "çanta", "ayakkabı"])
    price = rng.randrange(40, 400, 10)
    paid = price + rng.choice([50, 100, 150, 200])
    user = f"{price} liralık bir {item} için {paid} lira verildi. Para üstü kaç lira olur?"
    ans = f"Verilen paradan fiyatı çıkarırız: {paid} - {price} = {paid - price}. Para üstü {paid - price} lira olur."
    return user, ans


def _unit(rng, i):
    kind = rng.choice(["km", "kg", "litre", "saat"])
    value = rng.randint(2, 25)
    if kind == "km":
        user = f"{value} kilometre kaç metredir?"
        ans = f"1 kilometre 1000 metredir. {value} × 1000 = {value * 1000}. Cevap {value * 1000} metre."
    elif kind == "kg":
        user = f"{value} kilogram kaç gramdır?"
        ans = f"1 kilogram 1000 gramdır. {value} × 1000 = {value * 1000}. Cevap {value * 1000} gram."
    elif kind == "litre":
        user = f"{value} litre kaç mililitredir?"
        ans = f"1 litre 1000 mililitredir. {value} × 1000 = {value * 1000}. Cevap {value * 1000} mililitre."
    else:
        user = f"{value} saat kaç dakikadır?"
        ans = f"1 saat 60 dakikadır. {value} × 60 = {value * 60}. Cevap {value * 60} dakika."
    return user, ans


def _power(rng, i):
    base = rng.randint(2, 12)
    exp = rng.choice([2, 3, 4])
    value = base ** exp
    user = f"{base} sayısının {exp}. kuvveti kaçtır?"
    ans = f"{base}^{exp} demek {exp} tane {base} sayısını çarpmak demektir: {' × '.join([str(base)] * exp)} = {value}. Sonuç {value}."
    return user, ans


def _sqrt(rng, i):
    root = rng.randint(2, 20)
    n = root * root
    user = f"{n} sayısının karekökü kaçtır?"
    ans = f"Hangi sayının kendisiyle çarpımı {n} eder diye bakarız: {root} × {root} = {n}. Karekök {root} olur."
    return user, ans


def _negative(rng, i):
    a = rng.randint(-20, -2)
    b = rng.randint(2, 25)
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        result, detail = a + b, f"{a} + {b} = {a + b}"
    elif op == "-":
        result, detail = a - b, f"{a} - {b} = {a - b}"
    else:
        result, detail = a * b, f"{a} × {b} = {a * b}"
    user = f"{a} {op} {b} işleminin sonucu kaçtır?"
    ans = f"İşaretlere dikkat ederiz. {detail}. Sonuç {result}."
    return user, ans


def _interest(rng, i):
    principal = rng.choice([1000, 2000, 3000, 4000, 5000, 8000, 10000])
    rate = rng.choice([5, 10, 12, 15, 20])
    years = rng.randint(1, 5)
    interest = principal * rate * years // 100
    user = f"{principal} lira, yıllık %{rate} basit faizle {years} yıl bankada kalıyor. Toplam faiz kaç liradır?"
    ans = (f"Basit faiz = anapara × oran × süre ÷ 100. "
           f"{principal} × {rate} × {years} ÷ 100 = {interest}. Toplam faiz {interest} lira olur.")
    return user, ans


def _perimeter_missing(rng, i):
    a, b = rng.randint(4, 20), rng.randint(4, 20)
    perimeter = 2 * (a + b)
    user = f"Çevresi {perimeter} cm olan bir dikdörtgenin bir kenarı {a} cm'dir. Diğer kenar kaç santimetredir?"
    ans = (f"Çevre = 2 × (a + b). Önce yarı çevreyi buluruz: {perimeter} ÷ 2 = {perimeter // 2}. "
           f"Sonra bilinen kenarı çıkarırız: {perimeter // 2} - {a} = {b}. Diğer kenar {b} cm'dir.")
    return user, ans


def _composite_area(rng, i):
    a, b = rng.randint(3, 12), rng.randint(3, 12)
    c = rng.randint(2, 8)
    area = a * b + c * c
    user = (f"Bir bahçe, kenarları {a} m ve {b} m olan bir dikdörtgen ile kenarı {c} m olan bir kareden oluşuyor. "
            f"Bahçenin toplam alanı kaç metrekaredir?")
    ans = (f"Dikdörtgenin alanı {a} × {b} = {a * b} m². Karenin alanı {c} × {c} = {c * c} m². "
           f"Toplam {a * b} + {c * c} = {area} m².")
    return user, ans


def _order_logic(rng, i):
    names = rng.sample(["Ali", "Ayşe", "Mehmet", "Zeynep", "Can", "Elif"], 3)
    heights = sorted(rng.sample(range(150, 190), 3))
    # names[0] is shortest, names[2] tallest by construction of clues.
    user = (f"{names[0]}, {names[1]} ve {names[2]} boy sırasına göre karşılaştırılıyor. "
            f"{names[0]}, {names[1]}'den kısa; {names[2]}, {names[1]}'den uzundur. En uzun kimdir?")
    ans = (f"{names[1]}, {names[0]}'den uzun ve {names[2]} de {names[1]}'den uzundur. "
           f"Bu yüzden sıralama {names[0]} < {names[1]} < {names[2]} olur. En uzun {names[2]}'dir.")
    return user, ans


def _truth_logic(rng, i):
    a = rng.randint(2, 12)
    b = rng.randint(2, 12)
    total = a + b
    user = (f"Bir kutuda {a} kırmızı ve {b} mavi top var. Kutudan en az kaç top alınırsa "
            f"kesinlikle bir kırmızı top alınmış olur?")
    ans = (f"En kötü durumda önce tüm mavi toplar gelebilir: {b} top. "
           f"Bir sonraki top kesinlikle kırmızıdır. Bu yüzden en az {b + 1} top alınmalıdır.")
    return user, ans


def _average_speed(rng, i):
    d1 = rng.choice([60, 90, 120, 150])
    s1 = rng.choice([30, 40, 60])
    d2 = rng.choice([60, 90, 120, 150])
    s2 = rng.choice([60, 80, 90])
    if d1 % s1 or d2 % s2:
        return None
    t1, t2 = d1 // s1, d2 // s2
    total_d, total_t = d1 + d2, t1 + t2
    if total_d % total_t:
        return None
    avg = total_d // total_t
    user = (f"Bir araç {d1} kilometreyi saatte {s1} km hızla, {d2} kilometreyi saatte {s2} km hızla gidiyor. "
            f"Yolculuğun ortalama hızı kaç km/saattir?")
    ans = (f"Önce süreleri buluruz: {d1} ÷ {s1} = {t1} saat, {d2} ÷ {s2} = {t2} saat. "
           f"Toplam yol {total_d} km, toplam süre {total_t} saat. Ortalama hız {total_d} ÷ {total_t} = {avg} km/saat.")
    return user, ans


def _percent_change(rng, i):
    old = rng.choice([100, 200, 250, 400, 500, 800])
    new = old + rng.choice([20, 50, 100, 150])
    change = (new - old) * 100 // old
    user = f"Bir ürünün fiyatı {old} liradan {new} liraya çıktı. Yüzde kaç artış olmuştur?"
    ans = (f"Artış miktarı {new} - {old} = {new - old} lira. "
           f"Yüzde artış ({new - old}) × 100 ÷ {old} = {change}. Fiyat %{change} artmıştır.")
    return user, ans


BUILDERS = [
    ("math-parantezli-islem", "işlem sırası", _arith_chain, 100),
    ("math-uc-sayili-toplama", "toplama", _three_add, 80),
    ("math-butce", "çıkarma", _budget, 80),
    ("math-birim-fiyat", "çarpma", _multiplication_context, 80),
    ("math-esit-paylastirma", "bölme", _division_context, 80),
    ("math-karisik-islem", "işlem sırası", _mixed, 100),
    ("math-kesir-toplama", "kesirler", _fraction_add, 100),
    ("math-kesir-cikarma", "kesirler", _fraction_sub, 100),
    ("math-kesir-carpma", "kesirler", _fraction_mul, 80),
    ("math-kesir-parca", "kesirler", _fraction_of, 80),
    ("math-ondalik-para", "ondalık sayılar", _decimal_money, 60),
    ("math-yuzde-hesap", "yüzde", _percent_of, 100),
    ("math-yuzde-indirim", "yüzde", _percent_discount, 80),
    ("math-yuzde-zam", "yüzde", _percent_increase, 80),
    ("math-yuzde-taban", "yüzde", _find_base, 60),
    ("math-denkem-arti", "denklem", _equation_plus, 100),
    ("math-denkem-eksi", "denklem", _equation_minus, 80),
    ("math-denkem-iki-taraf", "denklem", _equation_both, 80),
    ("math-denkem-kesir", "denklem", _equation_fraction, 60),
    ("math-dikdortgen", "geometri", _rectangle, 80),
    ("math-ucgen-alan", "geometri", _triangle_area, 60),
    ("math-daire", "geometri", _circle, 60),
    ("math-kup-hacim", "geometri", _cube_volume, 40),
    ("math-ucgen-aci", "geometri", _triangle_angle, 60),
    ("math-zar-olasilik", "olasılık", _dice_prob, 30),
    ("math-madeni-para", "olasılık", _coin_prob, 30),
    ("math-bilye-olasilik", "olasılık", _marble_prob, 80),
    ("math-oruntu-aritmetik", "örüntü", _pattern_arith, 80),
    ("math-oruntu-geometrik", "örüntü", _pattern_geom, 60),
    ("math-ebob", "sayılar", _gcd, 60),
    ("math-ekok", "sayılar", _lcm, 60),
    ("math-tarif-oran", "oran", _recipe, 50),
    ("math-harita-olcek", "oran", _scale, 50),
    ("math-ortalama", "istatistik", _mean, 60),
    ("math-medyan", "istatistik", _median, 50),
    ("math-hiz", "problem", _speed, 60),
    ("math-sure", "problem", _time, 50),
    ("math-isci", "problem", _work, 40),
    ("math-yas", "problem", _age, 60),
    ("math-para-ustu", "problem", _shopping_change, 50),
    ("math-birim-cevrim", "ölçü", _unit, 40),
    ("math-kuvvet", "üs", _power, 40),
    ("math-karekok", "kök", _sqrt, 40),
    ("math-negatif", "tam sayılar", _negative, 40),
    ("math-faiz", "yüzde", _interest, 40),
    ("math-cevre-eksik", "geometri", _perimeter_missing, 50),
    ("math-bilesik-alan", "geometri", _composite_area, 50),
    ("math-sira-mantik", "mantık", _order_logic, 40),
    ("math-kesin-sayi", "mantık", _truth_logic, 40),
    ("math-ortalama-hiz", "problem", _average_speed, 40),
    ("math-yuzde-degisim", "yüzde", _percent_change, 50),
]


def build() -> list:
    rng = random.Random(20261212)
    records = []
    for family, subtopic, builder, count in BUILDERS:
        made = 0
        for index in range(count * 6):
            if made >= min(count * 3, FAMILY_CAP):
                break
            item = builder(rng, index)
            if not item:
                continue
            user, answer = item
            records.append(make_record(
                "mathematics_logic", family,
                [("user", user), ("assistant", answer)],
                subtopic, origin="programmatic-verified",
                verification="computed-python",
            ))
            made += 1
    return records


if __name__ == "__main__":
    from common import dedupe
    rows = dedupe(build())
    print(len(rows), sum(r["tokens"] for r in rows))
    print(rows[0]["text"])
