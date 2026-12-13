"""Instruction-following records.

Most answers are computed from the instruction text itself: sorting, counting,
case conversion, extraction, filtering, JSON output, number-to-word and
arithmetic. Curated summarize/rewrite/error tasks are marked manual-review.
"""

from __future__ import annotations

import json
import random

from common import make_record

NUMS_TR = {
    0: "sıfır", 1: "bir", 2: "iki", 3: "üç", 4: "dört", 5: "beş", 6: "altı",
    7: "yedi", 8: "sekiz", 9: "dokuz", 10: "on", 20: "yirmi", 30: "otuz",
    40: "kırk", 50: "elli", 60: "altmış", 70: "yetmiş", 80: "seksen", 90: "doksan",
    100: "yüz",
}


def number_to_words(n: int) -> str:
    if n < 0 or n > 999:
        raise ValueError(n)
    if n in NUMS_TR:
        return NUMS_TR[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return NUMS_TR[tens * 10] + " " + NUMS_TR[ones]
    hundreds, rest = divmod(n, 100)
    text = ("yüz" if hundreds == 1 else NUMS_TR[hundreds] + " yüz")
    if rest:
        if rest < 10:
            text += " " + NUMS_TR[rest]
        else:
            tens, ones = divmod(rest, 10)
            text += " " + NUMS_TR[tens * 10]
            if ones:
                text += " " + NUMS_TR[ones]
    return text


WORDS = [
    "kitap", "kalem", "masa", "bahçe", "deniz", "bulut", "çiçek", "köpek",
    "kedi", "yol", "kapı", "pencere", "araba", "şehir", "orman", "güneş",
    "yıldız", "nehir", "dağ", "kuş", "ekmek", "peynir", "elma", "portakal",
    "defter", "çanta", "sandalye", "telefon", "bilgisayar", "müzik",
]

FRUITS = ["elma", "armut", "kiraz", "çilek", "muz", "portakal", "üzüm", "şeftali"]
VEGETABLES = ["havuç", "patates", "soğan", "domates", "biber", "salatalık", "lahana", "kabak"]

SENTENCES = [
    "Bugün hava çok güzel.",
    "Kedi halının üzerinde uyuyor.",
    "Yarın sabah erken kalkacağım.",
    "Kütüphaneden üç kitap aldım.",
    "Bu akşam ailemle yemek yiyeceğim.",
    "Yağmur yağdığı için dışarı çıkmadık.",
    "Öğretmen tahtaya bir soru yazdı.",
    "Çocuklar bahçede top oynuyor.",
    "Trende boş yer bulmak zor oldu.",
    "Yeni bir dil öğrenmek sabır ister.",
    "Sabah kahvaltıda peynir ve zeytin vardı.",
    "Bilgisayarın pili çabuk bitiyor.",
    "Bu kitap geçen yüzyılda yazılmış.",
    "Dağın zirvesinde kar var.",
    "Arkadaşıma uzun bir mektup yazdım.",
    "Sınav sonuçları yarın açıklanacak.",
]

NAMES = ["Ali", "Ayşe", "Mehmet", "Zeynep", "Can", "Elif", "Murat", "Selin", "Burak", "Deniz"]


def add(records, family, subtopic, user, answer, origin="programmatic", verification="computed-python", extra=None):
    records.append(make_record(
        "instruction_following", family,
        [("user", user), ("assistant", answer)], subtopic,
        origin=origin, verification=verification, extra=extra,
    ))


def _number_tasks(records, rng):
    for _ in range(240):
        values = rng.sample(range(1, 200), 5)
        asc = rng.random() < 0.5
        order = sorted(values) if asc else sorted(values, reverse=True)
        direction = "küçükten büyüğe" if asc else "büyükten küçüğe"
        user = f"Şu sayıları {direction} sırala: {', '.join(map(str, values))}"
        add(records, "inst-sayi-sirala", "sıralama", user, ", ".join(map(str, order)) + ".",
            verification="computed-sort")
    for _ in range(180):
        words = rng.sample(WORDS, 5)
        order = sorted(words)
        user = f"Şu kelimeleri alfabetik sıraya diz: {', '.join(words)}"
        add(records, "inst-kelime-sirala", "sıralama", user, ", ".join(order) + ".",
            verification="computed-sort")
    for _ in range(150):
        values = rng.sample(range(1, 500), 4)
        user = f"Şu sayılardan en büyüğünü ve en küçüğünü yaz: {', '.join(map(str, values))}"
        answer = f"En büyük: {max(values)}. En küçük: {min(values)}."
        add(records, "inst-min-max", "karşılaştırma", user, answer)
    for _ in range(100):
        values = rng.sample(range(1, 100), 5)
        user = f"Şu liste içinde tekrar eden var mı: {', '.join(map(str, values))}? Varsa yaz."
        dup = sorted({v for v in values if values.count(v) > 1})
        answer = ("Tekrar eden sayı yok." if not dup
                  else "Tekrar eden: " + ", ".join(map(str, dup)) + ".")
        add(records, "inst-tekrar-kontrol", "kontrol", user, answer)


def _text_tasks(records, rng):
    for _ in range(200):
        sentence = rng.choice(SENTENCES)
        user = f"Şu cümlede kaç kelime var: {sentence}"
        add(records, "inst-kelime-say", "sayma", user,
            f"Cümlede {len(sentence.split())} kelime var.", verification="computed-count")
    for _ in range(140):
        sentence = rng.choice(SENTENCES)
        count = sum(1 for ch in sentence if ch.isalpha())
        user = f"Şu cümlede kaç harf var (boşluklar hariç): {sentence}"
        add(records, "inst-harf-say", "sayma", user,
            f"Cümlede {count} harf var.", verification="computed-count")
    for _ in range(100):
        sentence = rng.choice(SENTENCES)
        upper = sentence.upper()
        user = f"Şu cümleyi büyük harflerle yaz: {sentence}"
        add(records, "inst-buyuk-harf", "dönüştürme", user, upper,
            verification="computed-transform")
    for _ in range(100):
        sentence = rng.choice(SENTENCES)
        user = f"Şu cümleyi küçük harflerle yaz: {sentence}"
        add(records, "inst-kucuk-harf", "dönüştürme", user, sentence.lower(),
            verification="computed-transform")
    for _ in range(120):
        words = rng.sample(WORDS, 5)
        user = f"Şu kelimeleri tersten yaz: {', '.join(words)}"
        add(records, "inst-ters-liste", "dönüştürme", user,
            ", ".join(reversed(words)) + ".", verification="computed-transform")
    for _ in range(100):
        sentence = rng.choice(SENTENCES)
        words = sentence.rstrip(".").split()
        user = f"Şu cümleyi kelime kelime alt alta yaz: {sentence}"
        add(records, "inst-madde", "biçim", user, "\n".join(f"- {w}" for w in words),
            verification="computed-format")


def _extraction_tasks(records, rng):
    for _ in range(120):
        sentence = rng.choice(SENTENCES)
        numbers = [w.strip(".,") for w in sentence.split() if w.strip(".,").isdigit()]
        answer = ("Cümlede sayı yok." if not numbers
                  else "Sayılar: " + ", ".join(numbers) + ".")
        add(records, "inst-sayi-cikar", "bilgi çıkarma", user := f"Şu cümledeki sayıları yaz: {sentence}", answer,
            verification="computed-extract")
    for _ in range(120):
        names = rng.sample(NAMES, 3)
        rng.shuffle(names)
        sentence = (f"{names[0]} parka gitti, {names[1]} kitap okudu ve "
                    f"{names[2]} müzik dinledi.")
        user = f"Şu cümledeki kişi adlarını yaz: {sentence}"
        add(records, "inst-ad-cikar", "bilgi çıkarma", user, ", ".join(names) + ".",
            verification="computed-extract")
    for _ in range(120):
        fruits = rng.sample(FRUITS, 3)
        vegetables = rng.sample(VEGETABLES, 3)
        items = fruits + vegetables
        rng.shuffle(items)
        user = (f"Şu listeden yalnızca meyveleri yaz: {', '.join(items)}")
        add(records, "inst-meyve-filtre", "filtreleme", user, ", ".join(fruits) + ".",
            verification="computed-filter")
    for _ in range(120):
        fruits = rng.sample(FRUITS, 2)
        vegetables = rng.sample(VEGETABLES, 3)
        items = fruits + vegetables
        rng.shuffle(items)
        user = (f"Şu listeden yalnızca sebzeleri yaz: {', '.join(items)}")
        add(records, "inst-sebze-filtre", "filtreleme", user, ", ".join(vegetables) + ".",
            verification="computed-filter")


def _format_tasks(records, rng):
    for _ in range(120):
        name = rng.choice(NAMES)
        age = rng.randint(18, 65)
        city = rng.choice(["Ankara", "İzmir", "Bursa", "Antalya", "Konya", "Adana"])
        user = f"Şu bilgileri JSON biçiminde yaz: Adı {name}, yaşı {age}, şehri {city}."
        answer = json.dumps({"ad": name, "yas": age, "sehir": city}, ensure_ascii=False)
        add(records, "inst-json", "biçim", user, answer, verification="computed-format")
    for _ in range(100):
        items = rng.sample(WORDS, 4)
        user = f"Şu listeyi numaralandır: {', '.join(items)}"
        answer = "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))
        add(records, "inst-numara", "biçim", user, answer, verification="computed-format")
    for _ in range(120):
        n = rng.randint(0, 999)
        user = f"Şu sayıyı yazıyla yaz: {n}"
        add(records, "inst-sayi-yazi", "dönüştürme", user,
            number_to_words(n) + ".", verification="computed-transform")


def _conditional_tasks(records, rng):
    for _ in range(90):
        n = rng.randint(10, 99)
        user = (f"Eğer sayı çiftse 'çift', tekse 'tek' yaz. Sayı: {n}")
        add(records, "inst-kosul-tek-cift", "koşullu", user,
            "çift" if n % 2 == 0 else "tek", verification="computed-rule")
    for _ in range(90):
        n = rng.randint(-20, 40)
        user = f"Sayı sıfırdan büyükse 'pozitif', değilse 'pozitif değil' yaz. Sayı: {n}"
        add(records, "inst-kosul-isaret", "koşullu", user,
            "pozitif" if n > 0 else "pozitif değil", verification="computed-rule")
    for _ in range(90):
        word = rng.choice(WORDS)
        user = (f"Kelime üç harften uzunsa 'uzun', değilse 'kısa' yaz. Kelime: {word}")
        add(records, "inst-kosul-uzunluk", "koşullu", user,
            "uzun" if len(word) > 3 else "kısa", verification="computed-rule")
    for _ in range(80):
        a, b = rng.randint(1, 50), rng.randint(1, 50)
        user = (f"İki sayıyı topla. Sonuç 50'den büyükse 'büyük', değilse 'küçük' yaz. "
                f"Sayılar: {a} ve {b}")
        total = a + b
        add(records, "inst-kosul-iki-adim", "koşullu", user,
            f"{a} + {b} = {total}. Sonuç 50'den {'büyük' if total > 50 else 'küçük'}.",
            verification="computed-rule")


CURATED = [
    ("Şu metni özetle: Denizler, yer kabuğunun çökük kısımlarında biriken geniş su kütleleridir. Deniz suyu tuzludur ve dalgalarla hareket eder. Denizler iklimi etkiler.",
     "Metin, denizlerin ne olduğunu, suyunun tuzlu olduğunu ve iklimi etkilediğini anlatıyor.", "özetleme"),
    ("Şu metni özetle: Fotosentez, bitkilerin güneş ışığıyla besin üretmesidir. Karbondioksit ve su, şeker ve oksijene dönüşür.",
     "Metin, fotosentezin bitkilerde besin ürettiğini ve bu sırada oksijen açığa çıktığını anlatıyor.", "özetleme"),
    ("Şu metni tek cümleyle özetle: Kediler sevimli hayvanlardır. Uyumayı ve oynamayı severler. Evde beslenmeleri yaygındır.",
     "Kediler uyumayı ve oynamayı seven, evde yaygın beslenen sevimli hayvanlardır.", "özetleme"),
    ("Şu metni madde madde özetle: Deprem yer kabuğunun kırılmasıyla oluşur. Can kaybına yol açabilir. Dayanıklı binalar kaybı azaltır.",
     "- Deprem yer kabuğunun kırılmasıyla oluşur.\n- Can kaybına yol açabilir.\n- Dayanıklı binalar kaybı azaltır.", "özetleme"),
    ("Şu cümleyi daha kibar bir üslupla yeniden yaz: Bana hemen cevap ver!",
     "Lütfen bana en kısa sürede cevap verebilir misin?", "yeniden yazma"),
    ("Şu mesajı daha resmî bir üslupla yeniden yaz: Selam, yarın buluşalım mı?",
     "Merhaba, yarın görüşmemiz uygun olur mu?", "yeniden yazma"),
    ("Şu cümleyi daha sade bir biçimde yeniden yaz: Toplantıda alınan kararların uygulanması hususunda gerekli adımların ivedilikle atılması elzemdir.",
     "Toplantıda alınan kararlar hemen uygulanmalıdır.", "yeniden yazma"),
    ("Şu cümledeki yazım hatalarını bul ve düzelt: Bugün hava çok güzeldi ama dışarı cıkamadım.",
     "Hata: 'cıkamadım' yazımı yanlış. Doğrusu 'çıkamadım'. Düzeltilmiş cümle: Bugün hava çok güzeldi ama dışarı çıkamadım.", "hata bulma"),
    ("Şu cümledeki yazım hatalarını bul ve düzelt: Kitabı okumak için sabırsızlanıyorum, çünkü konusu çok ilginç.",
     "Cümlede yazım hatası yok.", "hata bulma"),
    ("Şu cümledeki noktalama hatasını bul: Yarın, okula gideceğim.",
     "Gereksiz virgül var. Doğrusu: Yarın okula gideceğim.", "hata bulma"),
    ("Aşağıdaki iki cümleyi birleştir: Ali okula gitti. Ali kitap aldı.",
     "Ali okula gitti ve kitap aldı.", "birleştirme"),
    ("Şu uzun cümleyi iki kısa cümleye böl: Sabah erken kalkıp kahvaltımı yaptım ve okula gittim.",
     "Sabah erken kalktım ve kahvaltımı yaptım. Sonra okula gittim.", "bölme"),
    ("Şu metinden ana fikri çıkar: Kitap okumak zihni geliştirir. Kelime dağarcığını artırır ve hayal gücünü zenginleştirir.",
     "Ana fikir: Kitap okumak zihni geliştirir ve hayal gücünü zenginleştirir.", "ana fikir"),
    ("Bana üç meyve say ve her birini ayrı satıra yaz.",
     "elma\narmut\nkiraz", "liste"),
    ("Bana dört renk say, virgülle ayırarak yaz.",
     "kırmızı, mavi, yeşil, sarı", "liste"),
    ("Bana beş araba markası say, numaralı liste yap.",
     "1. Toyota\n2. Ford\n3. Volkswagen\n4. Hyundai\n5. Renault", "liste"),
    ("Aşağıdaki metni yalnızca 10 kelimeyle özetle: Türkiye, üç tarafı denizlerle çevrili, dağları ve ovaları olan bir ülkedir. İklimi bölgeden bölgeye değişir.",
     "Türkiye denizlerle çevrili, dağlı ve ovalı bir ülkedir.", "özetleme"),
    ("Şu paragraftaki renkleri bul: Kırmızı bir araba gördüm. Gökyüzü maviydi ve ağaçlar yeşildi.",
     "Renkler: kırmızı, mavi, yeşil.", "bilgi çıkarma"),
    ("Şu cümleyi soru cümlesine çevir: Yarın okula geleceksin.",
     "Yarın okula gelecek misin?", "dönüştürme"),
    ("Şu cümleyi olumsuz yap: Bugün ödevimi yaptım.",
     "Bugün ödevimi yapmadım.", "dönüştürme"),
    ("Şu cümleyi geçmiş zamana çevir: Her gün parka giderim.",
     "Dün parka gittim.", "dönüştürme"),
    ("Şu kelimenin eş anlamlısını yaz: güzel",
     "hoş, alımlı.", "kelime"),
    ("Şu kelimenin zıt anlamlısını yaz: sıcak",
     "soğuk.", "kelime"),
    ("Şu kelimeyi çoğul yap: kitap",
     "kitaplar.", "kelime"),
    ("Şu soruya tek kelimeyle cevap ver: Başkenti Ankara olan ülke hangisidir?",
     "Türkiye.", "kısıtlı biçim"),
    ("Şu soruya yalnızca evet veya hayır yaz: Su H2O'dur.",
     "Evet.", "kısıtlı biçim"),
    ("Şu soruya yalnızca evet veya hayır yaz: Dünya düzdür.",
     "Hayır.", "kısıtlı biçim"),
    ("Şu metni üç maddeye ayır: Sabah erken kalktım. Kahvaltı yaptım. Okula gittim.",
     "1. Sabah erken kalktım.\n2. Kahvaltı yaptım.\n3. Okula gittim.", "biçim"),
    ("Şu cümleyi büyük harfle başlat ve sonuna nokta koy: bugün hava çok güzel",
     "Bugün hava çok güzel.", "biçim"),
]


def build() -> list:
    rng = random.Random(20261212)
    records = []
    _number_tasks(records, rng)
    _text_tasks(records, rng)
    _extraction_tasks(records, rng)
    _format_tasks(records, rng)
    _conditional_tasks(records, rng)
    for user, answer, subtopic in CURATED:
        add(records, f"inst-curated-{subtopic}", subtopic, user, answer,
            origin="authored", verification="manual-review")
    return records


if __name__ == "__main__":
    rows = build()
    print(len(rows), sum(r["tokens"] for r in rows))
    print(rows[0]["text"])
