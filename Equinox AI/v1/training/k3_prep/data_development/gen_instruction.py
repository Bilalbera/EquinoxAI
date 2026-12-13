"""Talimat takibi ve genel muhakeme üreticisi.

Talimat örneklerinde cevap, talimatın kendisi tarafından belirlenir ve
``check()`` fonksiyonu cevabın gerçekten kurala uyduğunu doğrular. Muhakeme
örneklerinde cevap, kurulan modelden (sıralama, dizi kuralı, kısıt çözümü)
hesaplanır; metindeki sayı ile karşılaştırılır.
"""

from __future__ import annotations

import json
import random
import re

# ------------------------------------------------------------- talimatlar

WORDS = ["kalem", "defter", "masa", "sandalye", "lamba", "perde", "halı", "tabak",
         "bardak", "kaşık", "çatal", "tencere", "sürahi", "vazo", "saat", "ayna"]
CITIES = ["Ankara", "İzmir", "Bursa", "Antalya", "Konya", "Trabzon", "Adana",
          "Eskişehir", "Samsun", "Kayseri"]
NUMBERS_TEXT = [
    "Dün 14 kişi geldi, bugün 27 kişi bekleniyor ve salonda 8 masa var.",
    "Kargolar 3 gün içinde ulaştı; 12 paketten 5'i iade edildi.",
    "Toplantı 09.30'da başladı, 45 dakika sürdü ve 6 karar alındı.",
    "Depoda 120 kutu var, bunların 48'i bu hafta sevk edilecek.",
    "Bütçenin 2500 lirası ulaşıma, 1750 lirası yakıta ayrıldı.",
]


def t_sort(rng):
    items = rng.sample(WORDS, 6)
    ordered = sorted(items)
    answer = ", ".join(ordered)
    prompt = ("Şu kelimeleri alfabetik olarak sırala ve yalnızca sıralanmış listeyi "
              "virgülle ayırarak yaz:\n" + ", ".join(items))
    def check(text):
        return text.strip() == answer
    return prompt, answer, check


def t_upper(rng):
    sentence = rng.choice([
        "yarın sabah erken kalkacağım",
        "bu kitap çok ilginç",
        "hava bugün oldukça serin",
        "toplantı saat üçte başlıyor",
    ])
    answer = sentence.upper()
    prompt = f"Şu cümleyi tamamen büyük harfe çevir, başka hiçbir şey yazma:\n{sentence}"
    def check(text):
        return text.strip().upper() == answer and text.strip() == answer
    return prompt, answer, check


def t_count_words(rng):
    sentence = rng.choice([
        "Küçük bir kasabada yaşayan insanlar her sabah pazara giderdi.",
        "Yeni açılan kütüphane hafta sonları da hizmet veriyor.",
        "Uzun bir yolculuktan sonra eve döndüğünde her şey değişmişti.",
        "Öğrenciler proje sunumlarını üç dakikada tamamlamak zorunda.",
    ])
    answer = str(len(sentence.split()))
    prompt = ("Aşağıdaki cümlede kaç kelime var? Yalnızca sayıyı yaz.\n" + sentence)
    def check(text):
        return text.strip() == answer
    return prompt, answer, check


def t_extract_numbers(rng):
    text = rng.choice(NUMBERS_TEXT)
    numbers = re.findall(r"\d+(?:[.,]\d+)?", text)
    answer = ", ".join(numbers)
    prompt = ("Aşağıdaki metindeki tüm sayıları, geçiş sırasıyla ve virgülle ayrılmış "
              "olarak yaz. Başka açıklama ekleme:\n" + text)
    def check(out):
        return out.strip() == answer
    return prompt, answer, check


def t_json(rng):
    name = rng.choice(["Ayşe", "Mehmet", "Zeynep", "Kerem", "Elif"])
    age = rng.randint(20, 45)
    city = rng.choice(CITIES)
    payload = {"ad": name, "yas": age, "sehir": city}
    answer = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    prompt = (f"Şu bilgileri JSON nesnesi olarak yaz: ad={name}, yas={age}, "
              f"sehir={city}. Yalnızca JSON çıktısı ver, açıklama ekleme.")
    def check(text):
        try:
            return json.loads(text.strip()) == payload
        except json.JSONDecodeError:
            return False
    return prompt, answer, check


def t_items(rng):
    count = rng.choice([3, 4, 5])
    topic = rng.choice(["sabah rutini için öneri", "verimli çalışma için ipucu",
                        "evde tasarruf yöntemi", "kitap okuma alışkanlığı için adım"])
    answer = "\n".join(f"{i}. {line}" for i, line in enumerate([
        "Küçük ve ölçülebilir bir hedef belirle",
        "Günlük aynı saatte tekrar et",
        "İlerlemeyi kısa notlarla kaydet",
        "Engelleri önceden belirleyip planla",
        "Haftada bir gözden geçir",
    ][:count], 1))
    prompt = (f"{topic.capitalize()} için tam olarak {count} madde yaz. "
              "Maddeleri 1'den başlayarak numaralandır.")
    def check(text):
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if len(lines) != count:
            return False
        return all(re.match(rf"^{i}\.", l.strip()) for i, l in enumerate(lines, 1))
    return prompt, answer, check


def t_limit_words(rng):
    topic = rng.choice(["kahve demleme", "bisiklet bakımı", "ders çalışma", "uyku düzeni"])
    answer = rng.choice([
        "Küçük adımlarla başla, düzeni koru ve sonucu haftada bir kontrol et.",
        "Önce temel ihtiyacı belirle, sonra en basit çözümü uygula.",
        "Kısa bir plan yap, uygula ve not al; sonra planı güncelle.",
    ])
    prompt = (f"{topic} hakkında en fazla 12 kelimelik tek bir cümle yaz. "
              "Cümle dışında hiçbir şey yazma.")
    def check(text):
        stripped = text.strip()
        return (len(stripped.split()) <= 12 and stripped.count(".") <= 1
                and stripped.endswith("."))
    return prompt, answer, check


def t_snake(rng):
    phrase = rng.choice(["Kullanıcı Adı", "Toplam Fiyat", "Sipariş Numarası",
                         "Kayıt Tarihi", "Ürün Kodu"])
    answer = "_".join(phrase.lower().split())
    prompt = (f"'{phrase}' ifadesini snake_case biçimine çevir. "
              "Yalnızca dönüştürülmüş metni yaz.")
    def check(text):
        return text.strip() == answer
    return prompt, answer, check


def t_reverse_words(rng):
    sentence = rng.choice([
        "bugün hava çok güzel",
        "kitabı masanın üstüne bıraktım",
        "yarın erken kalkmam gerekiyor",
        "bu soruyu anlamadım",
    ])
    answer = " ".join(reversed(sentence.split()))
    prompt = ("Aşağıdaki cümlenin kelime sırasını tersine çevir, kelimelerin kendisini "
              "değiştirme:\n" + sentence)
    def check(text):
        return text.strip() == answer
    return prompt, answer, check


def t_duplicates(rng):
    values = rng.sample([3, 7, 11, 15, 22, 31, 44, 58], 5) + rng.sample([3, 7, 11], 2)
    rng.shuffle(values)
    seen, answer_list = set(), []
    for value in values:
        if value not in seen:
            seen.add(value)
            answer_list.append(value)
    answer = ", ".join(str(v) for v in answer_list)
    prompt = ("Şu sayı listesindeki tekrarları, ilk görülme sırasını koruyarak sil ve "
              "kalanları virgülle yaz:\n" + ", ".join(str(v) for v in values))
    def check(text):
        return text.strip() == answer
    return prompt, answer, check


def t_yesno(rng):
    question, answer = rng.choice([
        ("Bir üçgenin iç açıları toplamı 180 derece midir?", "Evet"),
        ("Suyun kimyasal formülü H2O mudur?", "Evet"),
        ("Bir yıl 300 gün müdür?", "Hayır"),
        ("Python bir programlama dilidir, doğru mu?", "Evet"),
        ("Bir saatin 100 dakikası vardır, doğru mu?", "Hayır"),
    ])
    prompt = f"{question} Yalnızca 'Evet' veya 'Hayır' yaz."
    def check(text):
        return text.strip() == answer
    return prompt, answer, check


def t_sentences(rng):
    count = rng.choice([2, 3])
    topic = rng.choice(["sabah yürüyüşü", "bir kitap", "şehirde bisiklet kullanımı",
                        "evde bitki bakımı"])
    base = {
        "sabah yürüyüşü": ["Güne hareketle başlamak gün boyu enerjiyi artırır.",
                           "Kısa bir yürüyüş bile dikkati toplamaya yardımcı olur.",
                           "Rotayı önceden belirlemek kararı kolaylaştırır."],
        "bir kitap": ["İyi bir kitap okuru kendi sorularını kurmaya iter.",
                      "Karakterlerin seçimleri hikâyenin yönünü belirler.",
                      "Bitirdikten sonra kısa bir not almak hatırlamayı güçlendirir."],
        "şehirde bisiklet kullanımı": ["Bisiklet kısa mesafelerde hızlı bir ulaşım aracıdır.",
                                       "Güvenli şeritler kullanımı artırır.",
                                       "Kask ve ışık temel güvenlik gereğidir."],
        "evde bitki bakımı": ["Bitkiler düzenli ama ölçülü sulama ister.",
                              "Işık yönü büyümeyi doğrudan etkiler.",
                              "Saksı altlığında su birikmemelidir."],
    }[topic]
    answer = " ".join(base[:count])
    prompt = f"{topic.capitalize()} konusunda tam olarak {count} cümle yaz."
    def check(text):
        stripped = text.strip()
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", stripped) if s]
        return len(sentences) == count
    return prompt, answer, check


INSTRUCTIONS = [t_sort, t_upper, t_count_words, t_extract_numbers, t_json, t_items,
                t_limit_words, t_snake, t_reverse_words, t_duplicates, t_yesno,
                t_sentences]


def instruction_docs(variants: int = 6, seed: int = 3301):
    rng = random.Random(f"{seed}:instr")
    docs = []
    for fn in INSTRUCTIONS:
        seen = set()
        made = 0
        attempts = 0
        while made < variants and attempts < variants * 20:
            attempts += 1
            prompt, answer, check = fn(rng)
            if prompt in seen:
                continue
            seen.add(prompt)
            if not check(answer):
                raise RuntimeError(f"üretici kendi cevabını doğrulayamadı: {fn.__name__}")
            docs.append({"kind": fn.__name__, "prompt": prompt,
                         "assistant": answer, "check": check})
            made += 1
    return docs


# ------------------------------------------------------------- muhakeme

PEOPLE = ["Ayşe", "Burak", "Cem", "Deniz", "Ece", "Furkan", "Gizem", "Hakan"]


def r_ordering(rng):
    """İkili karşılaştırmalardan kesin sıralama."""
    chosen = rng.sample(PEOPLE, 4)
    rng.shuffle(chosen)
    # chosen listesi en uzundan en kısaya sıralı kabul edilir
    facts = []
    for i in range(len(chosen) - 1):
        facts.append(f"{chosen[i]} {chosen[i + 1]}'den daha uzun.")
    # ek bir dolaylı bilgi
    facts.append(f"{chosen[0]} {chosen[-1]}'den daha uzun.")
    rng.shuffle(facts)
    question = ("Aşağıdaki bilgilere göre en uzun kişi kimdir?\n" + "\n".join(facts))
    answer = chosen[0]
    def check(text):
        return answer in text
    return question, answer, f"{answer}, çünkü verilen karşılaştırmaların zinciri onu en üste taşıyor.", check


def r_sequence(rng):
    kind = rng.choice(["aritmetik", "geometrik", "kare", "fibonacci", "artış"])
    if kind == "aritmetik":
        start, step = rng.randint(1, 9), rng.randint(2, 9)
        seq = [start + i * step for i in range(5)]
        nxt = seq[-1] + step
        rule = f"her terim bir öncekine {step} eklenerek bulunuyor"
    elif kind == "geometrik":
        start, ratio = rng.randint(1, 4), rng.choice([2, 3])
        seq = [start * ratio ** i for i in range(4)]
        nxt = seq[-1] * ratio
        rule = f"her terim bir öncekinin {ratio} katı"
    elif kind == "kare":
        base = rng.randint(1, 4)
        seq = [(base + i) ** 2 for i in range(4)]
        nxt = (base + 4) ** 2
        rule = "terimler ardışık sayıların kareleri"
    elif kind == "fibonacci":
        a, b = rng.randint(1, 3), rng.randint(2, 5)
        seq = [a, b]
        while len(seq) < 5:
            seq.append(seq[-1] + seq[-2])
        nxt = seq[-1] + seq[-2]
        rule = "her terim kendinden önceki iki terimin toplamı"
    else:
        start = rng.randint(2, 6)
        seq = [start]
        for i in range(1, 5):
            seq.append(seq[-1] + i)
        nxt = seq[-1] + 5
        rule = "eklenen miktar her adımda bir artıyor"
    question = ("Şu sayı dizisinde bir sonraki terim kaçtır?\n"
                + ", ".join(str(v) for v in seq))
    answer = str(nxt)
    def check(text):
        return re.search(rf"\b{nxt}\b", text) is not None
    return question, answer, f"Dizi kuralı: {rule}. Bu kurala göre sonraki terim {nxt}.", check


def r_schedule(rng):
    """Üç kişi ve üç görev; kesin atama üretir."""
    people = rng.sample(PEOPLE, 3)
    tasks = rng.sample(["rapor", "sunum", "bütçe", "planlama", "denetim"], 3)
    order = list(range(3))
    rng.shuffle(order)
    first, second, third = tasks[order[0]], tasks[order[1]], tasks[order[2]]
    facts = []
    facts.append(f"{people[0]} {second} işini yapıyor.")
    facts.append(f"{people[1]} {second} işini yapmıyor.")
    facts.append(f"{people[2]} ne {first} ne de {second} işini yapmıyor.")
    rng.shuffle(facts)
    target = people[1]
    answer = first
    question = ("Üç kişi arasında görev dağılımı yapılıyor. Bilgiler:\n"
                + "\n".join(facts) + f"\nBuna göre {target} hangi işi yapıyor?")
    def check(text):
        return answer in text
    solution = (f"{people[2]} {first} ve {second} işlerini yapmıyor; üçüncü görev olan "
                f"{third} işini alır. {people[0]} {second} işini yaptığına göre geriye kalan "
                f"{answer} işi {target} tarafından yapılır.")
    return question, answer, solution, check


def r_balance(rng):
    """Terazi denklemleriyle bilinmeyen ağırlık."""
    unit = rng.randint(2, 6)
    a = rng.randint(2, 5)
    b = rng.randint(1, 3)
    # 2 elma = 3 armut, 1 armut = b limon; 1 elma kaç limon?
    if (3 * b) % 2:
        b = 2
    apple = 3 * b // 2
    question = (f"Terazide {a} elma, {a * 3} armuta denk geliyor. "
                f"Bir armut {b} limona denkse bir elma kaç limona denk gelir?")
    answer = str(apple)
    def check(text):
        return re.search(rf"\b{apple}\b", text) is not None
    solution = (f"{a} elma = {a * 3} armut olduğundan 1 elma = 3 armut. "
                f"1 armut {b} limon ise 1 elma = 3 × {b} = {apple} limon.")
    return question, answer, solution, check


def r_deduction(rng):
    # (öğe, grup tekil, grup çoğul, yüklemi uygun cümle)
    groups = rng.choice([
        ("gül", "çiçek", "çiçekler"), ("serçe", "kuş", "kuşlar"),
        ("meşe", "ağaç", "ağaçlar"), ("levrek", "balık", "balıklar"),
    ])
    item, singular, plural = groups
    question = (f"Tüm {plural} canlıdır. {item.capitalize()} bir {singular}dır. "
                f"Buna göre {item} canlı mıdır? Kısa gerekçeyle yanıtla.")
    answer = "Evet"
    def check(text):
        return text.strip().lower().startswith("evet")
    solution = (f"Evet. {item.capitalize()} bir {singular} olduğuna ve tüm {plural} canlı "
                f"olduğuna göre {item} da canlıdır.")
    return question, answer, solution, check


def r_odd_one(rng):
    sets = [
        (["elma", "armut", "kiraz", "havuç"], "havuç", "diğerleri meyve, havuç sebze"),
        (["kare", "üçgen", "daire", "dikdörtgen"], "daire", "dairenin kenarı yok"),
        (["pazartesi", "salı", "mart", "cuma"], "mart", "diğerleri hafta günü"),
        (["kırmızı", "mavi", "yeşil", "daire"], "daire", "diğerleri renk"),
        (["2", "4", "7", "10"], "7", "diğerleri çift sayı"),
        (["Ankara", "İzmir", "Türkiye", "Bursa"], "Türkiye", "diğerleri şehir"),
        (["kalem", "defter", "bardağ", "silgi"], "bardak", "diğerleri kırtasiye"),
        (["portakal", "limon", "mandalina", "patates"], "patates", "diğerleri narenciye"),
    ]
    items, odd, reason = rng.choice(sets)
    rng.shuffle(items)
    question = ("Şu listede diğerlerinden farklı olanı bul ve nedenini tek cümleyle "
                "açıkla:\n" + ", ".join(items))
    answer = odd
    def check(text):
        return odd in text
    return question, odd, f"Farklı olan {odd}; {reason}.", check


REASONING = [r_ordering, r_sequence, r_schedule, r_balance, r_deduction, r_odd_one]


def reasoning_docs(variants: int = 14, seed: int = 5501):
    rng = random.Random(f"{seed}:reason")
    docs = []
    for fn in REASONING:
        seen = set()
        made = 0
        attempts = 0
        while made < variants and attempts < variants * 30:
            attempts += 1
            question, answer, solution, check = fn(rng)
            if question in seen:
                continue
            seen.add(question)
            if not check(answer):
                raise RuntimeError(f"muhakeme üreticisi kendi cevabını doğrulayamadı: {fn.__name__}")
            docs.append({"kind": fn.__name__, "prompt": question, "answer": answer,
                         "assistant": solution, "check": check})
            made += 1
    return docs
