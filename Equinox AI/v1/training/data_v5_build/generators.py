"""Programmatic content generators for the V5 clean dataset.

Every answer produced here is computed by the same code that writes the
record, and ``verify_v5_clean.py`` recomputes a sample independently.
Nothing is hard-coded from memory: arithmetic, sorting, counting, formatting
and percentage results all come from Python itself.
"""

from __future__ import annotations

import json
import random
from fractions import Fraction


def _join(items):
    return ", ".join(str(item) for item in items)


# ---------------------------------------------------------------- mathematics
def math_items(seed=20261208):
    rng = random.Random(seed)
    items = []

    def add(topic, q, a):
        items.append({"category": "mathematics_logic", "topic": topic, "q": q, "a": a})

    # addition / subtraction / multiplication
    seen = set()
    for _ in range(700):
        a, b = rng.randint(11, 999), rng.randint(11, 999)
        op = rng.choice(["+", "-", "*"])
        q = f"{a} {op} {b} kaçtır?"
        if q in seen:
            continue
        seen.add(q)
        value = a + b if op == "+" else a - b if op == "-" else a * b
        add(f"math-{op}", q, f"{a} {op} {b} = {value}.")

    # exact division
    for _ in range(250):
        b = rng.randint(2, 40)
        result = rng.randint(2, 500)
        a = b * result
        q = f"{a} ÷ {b} kaçtır?"
        if q in seen:
            continue
        seen.add(q)
        add("math-div", q, f"{a} ÷ {b} = {result}.")

    # percentages (exact)
    for _ in range(250):
        base = rng.choice([50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200])
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
        value = base * pct // 100
        if base * pct % 100:
            continue
        q = f"{base} sayısının %{pct}'si kaçtır?"
        if q in seen:
            continue
        seen.add(q)
        add("math-percent", q, f"{base} sayısının %{pct}'si {value}'tir.")

    # fractions
    for _ in range(250):
        a, b = rng.randint(1, 9), rng.randint(2, 9)
        c, d = rng.randint(1, 9), rng.randint(2, 9)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            value = Fraction(a, b) + Fraction(c, d)
        elif op == "-":
            value = Fraction(a, b) - Fraction(c, d)
        else:
            value = Fraction(a, b) * Fraction(c, d)
        q = f"{a}/{b} {op} {c}/{d} kaçtır?"
        if q in seen:
            continue
        seen.add(q)
        text = f"{value.numerator}/{value.denominator}" if value.denominator != 1 else str(value.numerator)
        add("math-fraction", q, f"{a}/{b} {op} {c}/{d} = {text}.")

    # linear equations with integer solutions
    for _ in range(250):
        x = rng.randint(1, 40)
        a = rng.randint(2, 12)
        b = rng.randint(0, 60)
        c = a * x + b
        q = f"{a}x + {b} = {c} ise x kaçtır?"
        if q in seen:
            continue
        seen.add(q)
        add("math-equation", q, f"{a}x + {b} = {c} denkleminde x = {x} olur.")

    # number patterns
    for _ in range(200):
        start = rng.randint(1, 20)
        step = rng.randint(2, 12)
        seq = [start + step * i for i in range(5)]
        nxt = start + step * 5
        q = f"{_join(seq[:-1])}, ? örüntüsünde soru işaretinin yerine hangi sayı gelir?"
        if q in seen:
            continue
        seen.add(q)
        add("math-pattern", q, f"Örüntü her adımda {step} artıyor, bu yüzden sonraki sayı {nxt} olur.")

    # geometric patterns
    for _ in range(100):
        start = rng.randint(1, 5)
        ratio = rng.randint(2, 4)
        seq = [start * ratio ** i for i in range(5)]
        nxt = start * ratio ** 5
        q = f"{_join(seq[:-1])}, ? örüntüsünde soru işaretinin yerine hangi sayı gelir?"
        if q in seen:
            continue
        seen.add(q)
        add("math-pattern", q, f"Örüntü her adımda {ratio} ile çarpılıyor, bu yüzden sonraki sayı {nxt} olur.")

    # word problems (exact integer answers)
    goods = ["kalem", "kitap", "defter", "silgi", "elma", "armut", "masa", "sandalye"]
    for _ in range(250):
        item = rng.choice(goods)
        count = rng.randint(3, 60)
        price = rng.randint(2, 80)
        total = count * price
        q = f"Bir {item} {price} liradır. {count} {item} kaç lira eder?"
        if q in seen:
            continue
        seen.add(q)
        add("math-word", q, f"{count} × {price} = {total} lira eder.")

    for _ in range(200):
        total = rng.randint(24, 400)
        groups = rng.choice([2, 3, 4, 5, 6, 8])
        if total % groups:
            continue
        each = total // groups
        q = f"{total} bilye {groups} çocuğa eşit paylaştırılırsa her çocuğa kaç bilye düşer?"
        if q in seen:
            continue
        seen.add(q)
        add("math-word", q, f"{total} ÷ {groups} = {each} bilye düşer.")

    for _ in range(150):
        speed = rng.choice([40, 50, 60, 70, 80, 90])
        hours = rng.randint(2, 9)
        distance = speed * hours
        q = f"Saatte {speed} kilometre giden bir araç {hours} saatte kaç kilometre yol alır?"
        if q in seen:
            continue
        seen.add(q)
        add("math-word", q, f"{speed} × {hours} = {distance} kilometre yol alır.")

    # logic
    for _ in range(100):
        a = rng.randint(20, 80)
        b = rng.randint(20, 80)
        if a == b:
            continue
        bigger, smaller = max(a, b), min(a, b)
        q = f"Ali {a} yaşında, Ayşe {b} yaşındadır. Hangisi daha büyüktür ve kaç yaş büyüktür?"
        if q in seen:
            continue
        seen.add(q)
        add("math-logic", q, f"Daha büyük olan {bigger} yaşındadır ve {bigger - smaller} yaş büyüktür.")

    return items


# ---------------------------------------------------------------- instruction following
UPPER_SENTENCES = [
    "bugün hava çok güzel", "yarın okula gideceğim", "bu kitabı çok sevdim",
    "kahve içmek ister misin", "kütüphane nerede", "saat kaç",
    "bilgisayarım çalışmıyor", "lütfen kapıyı kapat", "bugün çok yorgunum",
    "bana bir bardak su getir", "yeni bir dil öğreniyorum", "hafta sonu ne yapıyorsun",
    "çocuklar bahçede oynuyor", "annem her sabah erken kalkar", "bu soruyu anlamadım",
    "lütfen biraz yavaş konuş", "ne zaman başlıyoruz", "spor yapmak sağlığa iyi gelir",
    "ders çalışmayı bitirdim", "bu şehirde kaç müze var", "yolculuk üç saat sürdü",
    "telefon numaranı unuttum", "kardeşim doktor olmak istiyor", "bu cümle çok uzun",
    "her gün yarım saat yürüyorum", "toplantı yarına ertelendi", "faturaları ödedim",
    "bu köprü çok eski", "mağaza saat onda açılıyor", "yemek pişirmeyi seviyorum",
    "sınav sonuçları açıklandı", "bir kedi bahçede uyuyor", "bu iş çok zaman alıyor",
    "bilgisayarı kapatmayı unutma", "deniz bugün çok sakin", "gökyüzü bulutsuz ve mavi",
    "odamı temizlemem gerekiyor", "yeni bir bilgisayar aldım", "ders saat üçte başlıyor",
    "bir şey söylemek istiyorum", "kütüphanede sessiz olmalısın", "sabah erken kalkmak zordur",
    "bana kitabın adını söyle", "su içmek sağlık için önemlidir", "bu sokakta park yok",
    "bilgisayar programı hata verdi", "bu sorunun cevabını biliyorum", "haftaya yeni bir proje başlıyor",
    "bu şehirde hava çok sıcak", "ağaçlar sonbaharda yapraklarını döker",
]

FIRST_SENTENCE_TEXTS = [
    "Ankara, Türkiye'nin başkentidir. İç Anadolu Bölgesi'nde yer alır. Ülkenin ikinci en kalabalık şehridir.",
    "Python, genel amaçlı bir programlama dilidir. Okunabilir sözdizimi ile tanınır. Veri biliminde yaygın kullanılır.",
    "Su, iki hidrojen ve bir oksijen atomundan oluşur. Oda sıcaklığında sıvıdır. Deniz seviyesinde 100 derecede kaynar.",
    "Güneş, Güneş Sistemi'nin merkezindeki yıldızdır. Enerjisini çekirdeğindeki füzyondan alır. Dünya'ya ışık ve ısı verir.",
    "İnternet, birbirine bağlı ağlardan oluşur. Veri paketler hâlinde taşınır. Ortak protokoller kullanılır.",
    "Kitap okumak kelime dağarcığını genişletir. Aynı zamanda odaklanmayı güçlendirir. Düzenli okuma alışkanlığı gerektirir.",
    "Fotosentez, bitkilerin ışıkla besin ürettiği süreçtir. Karbondioksit ve su kullanılır. Oksijen açığa çıkar.",
    "Algoritma, bir problemin çözüm adımlarıdır. Sonlu olmalıdır. Her adım açıkça tanımlanmalıdır.",
    "Deprem, yer kabuğundaki kırılmalarla oluşur. Enerji dalgalar hâlinde yayılır. Şiddeti ölçeklerle belirtilir.",
    "Bilgisayar, komutları işlemcide yürütür. Veriyi bellekte tutar. Sonucu giriş ve çıkış birimleriyle gösterir.",
    "Türkiye yedi coğrafi bölgeye ayrılır. Her bölgenin iklimi farklıdır. Bölgeler idari değil coğrafi sınıflandırmadır.",
    "Elektrik akımı, yüklü parçacıkların hareketidir. İletken üzerinden akar. Gerilim akımı sürer.",
    "Müzik, seslerin düzenli bir biçimde bir araya gelmesidir. Ritim ve melodi temel öğelerdir. Kültürden kültüre değişir.",
    "Spor, düzenli hareket gerektirir. Sağlığı korur. Sosyal bağları güçlendirir.",
    "Bir yıl on iki aydan oluşur. Şubat artık yıllarda 29 gün olur. Diğer aylar sabit gün sayısına sahiptir.",
    "Dil, insanlar arasında iletişimi sağlar. Sesli ve yazılı biçimleri vardır. Zamanla değişir.",
    "Gökyüzü neden mavidir? Güneş ışığı atmosferde saçılır. Kısa dalga boyları daha çok saçılır.",
    "Buz, suyun katı hâlidir. 0 derecede oluşur. SudAN daha az yoğundur, bu yüzden suda yüzer.",
    "Tren, raylar üzerinde hareket eden bir ulaşım aracıdır. Yolcu ve yük taşır. Elektrik veya dizel ile çalışabilir.",
    "Yapay zekâ, veriden örüntü öğrenir. Karar verme ve tahmin yapar. Eğitim verisine bağlıdır.",
]

WORD_LISTS = [
    ["elma", "armut", "muz", "çilek"], ["masa", "sandalye", "dolap", "kanepe"],
    ["kırmızı", "mavi", "yeşil", "sarı"], ["kedi", "köpek", "kuş", "balık"],
    ["kalem", "defter", "silgi", "cetvel"], ["araba", "otobüs", "tren", "uçak"],
    ["İstanbul", "Ankara", "İzmir", "Bursa"], ["matematik", "fizik", "kimya", "biyoloji"],
    ["pazartesi", "salı", "çarşamba", "perşembe"], ["ocak", "şubat", "mart", "nisan"],
    ["portakal", "mandalina", "limon", "greyfurt"], ["basketbol", "futbol", "tenis", "voleybol"],
    ["gitar", "piyano", "keman", "flüt"], ["deniz", "göl", "nehir", "okyanus"],
    ["bilgisayar", "telefon", "tablet", "yazıcı"], ["kahve", "çay", "süt", "su"],
    ["doktor", "mühendis", "öğretmen", "avukat"], ["kış", "ilkbahar", "yaz", "sonbahar"],
]

CLASSIFY_LISTS = {
    "meyve": ["elma", "armut", "muz", "çilek", "portakal", "kiraz", "üzüm"],
    "sebze": ["domates", "salatalık", "patates", "havuç", "biber", "soğan"],
    "renk": ["kırmızı", "mavi", "yeşil", "sarı", "mor", "turuncu"],
    "araç": ["araba", "otobüs", "tren", "uçak", "gemi", "bisiklet"],
    "hayvan": ["kedi", "köpek", "kuş", "balık", "at", "inek"],
}

NUMBER_LISTS = [
    [7, 3, 9, 1, 5], [42, 17, 88, 5, 23], [100, 250, 75, 300, 150],
    [12, 4, 19, 8, 15], [64, 32, 96, 16, 48], [3, 11, 7, 2, 13],
    [500, 125, 375, 250, 625], [8, 24, 16, 40, 32], [90, 45, 60, 30, 75],
    [2, 5, 8, 11, 14], [1000, 100, 500, 250, 750], [6, 18, 12, 24, 30],
]

PEOPLE = [
    ("Ayşe", 28, "İstanbul"), ("Mehmet", 34, "Ankara"), ("Elif", 22, "İzmir"),
    ("Ali", 41, "Bursa"), ("Zeynep", 19, "Antalya"), ("Can", 30, "Eskişehir"),
    ("Selin", 26, "Konya"), ("Emre", 37, "Trabzon"), ("Deniz", 24, "Mersin"),
    ("Burak", 45, "Adana"),
]


def instruction_items():
    items = []

    def add(topic, q, a):
        items.append({"category": "instruction_following", "topic": topic, "q": q, "a": a})

    for text in UPPER_SENTENCES:
        add("inst-upper", f"Şu cümleyi büyük harfe çevir: {text}", text.upper() + ".")
        add("inst-count", f"Şu cümlede kaç kelime var? Cümle: {text}", f"Cümlede {len(text.split())} kelime var.")
        add("inst-charcount", f"Şu cümlede kaç harf var (boşluklar hariç)? Cümle: {text}",
            f"Cümlede {sum(1 for ch in text if not ch.isspace())} harf var.")

    for text in FIRST_SENTENCE_TEXTS:
        first = text.split(".")[0].strip() + "."
        add("inst-summary", f"Şu metnin ilk cümlesini yaz: {text}", first)
        add("inst-summary", f"Şu metni tek cümleyle özetle: {text}", f"Özet: {first}")

    for words in WORD_LISTS:
        ordered = sorted(words)
        add("inst-sort", f"Şu kelimeleri alfabetik olarak sırala: {_join(words)}", _join(ordered) + ".")
        add("inst-list", f"Şu kelimeleri madde işaretli liste olarak yaz: {_join(words)}",
            "\n".join(f"- {word}" for word in words))
        add("inst-comma", f"Şu kelimeleri virgülle ayırarak tek satırda yaz: {' | '.join(words)}",
            ", ".join(words) + ".")

    for numbers in NUMBER_LISTS:
        add("inst-numsort", f"Şu sayıları büyükten küçüğe sırala: {_join(numbers)}",
            _join(sorted(numbers, reverse=True)) + ".")
        add("inst-numsort", f"Şu sayıları küçükten büyüğe sırala: {_join(numbers)}",
            _join(sorted(numbers)) + ".")
        add("inst-numsum", f"Şu sayıların toplamını yaz: {_join(numbers)}",
            f"Toplam: {sum(numbers)}.")

    for category_name, words in CLASSIFY_LISTS.items():
        for word in words:
            add("inst-classify", f"'{word}' kelimesi {category_name} kategorisine girer mi? Yalnızca evet veya hayır yaz.",
                "Evet." if word in words else "Hayır.")

    for name, age, city in PEOPLE:
        add("inst-extract", f"Şu bilgiden adı çıkar: Ad: {name}, Yaş: {age}, Şehir: {city}", f"Ad: {name}")
        add("inst-extract", f"Şu bilgiden şehri çıkar: Ad: {name}, Yaş: {age}, Şehir: {city}", f"Şehir: {city}")
        add("inst-format", f"Şu bilgiyi 'ad - yaş - şehir' biçiminde yaz: Ad: {name}, Yaş: {age}, Şehir: {city}",
            f"{name} - {age} - {city}")
        add("inst-json", f"Şu bilgiyi JSON biçimine çevir: Ad: {name}, Yaş: {age}, Şehir: {city}",
            json.dumps({"ad": name, "yas": age, "sehir": city}, ensure_ascii=False))

    for text in UPPER_SENTENCES[:25]:
        target = text.split()[0]
        add("inst-keyword", f"Şu cümlede '{target}' kelimesi kaç kez geçiyor? Cümle: {text}",
            f"Cümlede '{target}' kelimesi {text.split().count(target)} kez geçiyor.")

    for text in UPPER_SENTENCES[25:]:
        add("inst-transform", f"Şu cümleyi soru cümlesine çevir: {text}", f"{text.capitalize()} mi?")

    return items


# ---------------------------------------------------------------- coding variants
def coding_variants():
    """Unique, executable Python and JavaScript arithmetic tasks."""
    items = []
    pairs = [(a, b) for a in range(7, 57, 7) for b in range(11, 60, 11)][:120]
    ops = [("topla", "+", "toplamını"), ("cikar", "-", "farkını"), ("carp", "*", "çarpımını")]
    for name, symbol, label in ops:
        for a, b in pairs[:40]:
            value = a + b if symbol == "+" else a - b if symbol == "-" else a * b
            items.append({
                "category": "coding_programming",
                "topic": "code-python-uret",
                "q": f"Python'da {a} ile {b} sayılarının {label} döndüren bir fonksiyon yaz.",
                "a": f"def {name}_{a}_{b}():\n    return {a} {symbol} {b}",
                "language": "python",
                "code": f"def {name}_{a}_{b}():\n    return {a} {symbol} {b}",
                "call": f"{name}_{a}_{b}()",
                "expected": value,
            })
    for a, b in pairs[:60]:
        value = a * b
        items.append({
            "category": "coding_programming",
            "topic": "code-js-uret",
            "q": f"JavaScript'te {a} ile {b} sayılarının çarpımını döndüren bir fonksiyon yaz.",
            "a": f"function carp{a}_{b}() {{\n    return {a} * {b};\n}}",
            "language": "javascript",
            "code": f"function carp{a}_{b}() {{\n    return {a} * {b};\n}}",
        })
    return items
