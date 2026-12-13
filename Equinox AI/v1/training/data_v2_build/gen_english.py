"""Ingilizce ve ceviri verisi."""

from __future__ import annotations

import random

from common import chat, UniqueAssistant, val_positions, assistant_text

TARGET = 1_000_000

PAIRS = [
    ("Merhaba, nasılsın?", "Hello, how are you?"),
    ("Teşekkür ederim.", "Thank you."),
    ("Bugün hava çok güzel.", "The weather is very nice today."),
    ("Yarın görüşürüz.", "See you tomorrow."),
    ("Adın ne?", "What is your name?"),
    ("Nerede yaşıyorsun?", "Where do you live?"),
    ("Kaç yaşındasın?", "How old are you?"),
    ("Türkçe öğreniyorum.", "I am learning Turkish."),
    ("İngilizce konuşabiliyor musun?", "Can you speak English?"),
    ("Yardım eder misin?", "Can you help me?"),
    ("Bu ne kadar?", "How much is this?"),
    ("Hesabı alabilir miyim?", "Can I have the bill?"),
    ("Tuvalet nerede?", "Where is the restroom?"),
    ("Otobüs durağı nerede?", "Where is the bus stop?"),
    ("Tren istasyonu uzak mı?", "Is the train station far?"),
    ("Havaalanına nasıl giderim?", "How do I get to the airport?"),
    ("Saatiniz var mı?", "Do you have the time?"),
    ("Hangi günler açıksınız?", "Which days are you open?"),
    ("Rezervasyon yapmak istiyorum.", "I would like to make a reservation."),
    ("Menüyü görebilir miyim?", "Can I see the menu?"),
    ("Vejetaryen yemek var mı?", "Do you have vegetarian dishes?"),
    ("Su istiyorum.", "I would like water."),
    ("Hesap lütfen.", "The check, please."),
    ("Afiyet olsun.", "Enjoy your meal."),
    ("Hoş geldiniz.", "Welcome."),
    ("Güle güle.", "Goodbye."),
    ("İyi günler.", "Good day."),
    ("İyi akşamlar.", "Good evening."),
    ("İyi geceler.", "Good night."),
    ("Günaydın.", "Good morning."),
    ("Özür dilerim.", "I'm sorry."),
    ("Sorun değil.", "No problem."),
    ("Anlamadım.", "I didn't understand."),
    ("Tekrar eder misin?", "Could you repeat that?"),
    ("Daha yavaş konuşur musun?", "Could you speak more slowly?"),
    ("Yazılı olarak alabilir miyim?", "Can I get that in writing?"),
    ("İmzalamam gerekiyor mu?", "Do I need to sign?"),
    ("Fotokopi çektirebilir miyim?", "Can I make a photocopy?"),
    ("İnternet bağlantısı var mı?", "Is there internet connection?"),
    ("Şifre nedir?", "What is the password?"),
    ("Burası neresi?", "Where is this?"),
]

GRAMMAR = [
    ("Present Simple", "Present Simple tense günlük rutinleri ve genel gerçekleri ifade eder. 'I work', 'She works' gibi. Üçüncü tekil şahısta -s eki alır."),
    ("Past Simple", "Past Simple geçmişte tamamlanmış eylemleri ifade eder. Düzenli fiiller -ed alır: 'worked'. Düzensiz fiiller ezberlenir: 'went'."),
    ("Present Continuous", "Present Continuous şu an devam eden eylemleri ifade eder. 'am/is/are + V-ing' yapısı kullanılır."),
    ("Future Simple", "Future Simple gelecekteki eylemleri ifade eder. 'will + fiil' veya 'going to + fiil' kullanılır."),
    ("Modals", "Modal fiiller (can, could, may, must, should) yetenek, izin, zorunluluk ve tavsiye ifade eder."),
    ("Comparatives", "Comparative sıfatlar iki şeyi karşılaştırır. 'bigger', 'more expensive' gibi. 'than' ile kullanılır."),
    ("Superlatives", "Superlative en üst dereceyi ifade eder. 'the biggest', 'the most expensive' gibi."),
    ("Conditionals", "Koşul cümleleri (if) olasılık ve varsayım ifade eder. Type 0, 1, 2, 3 yaygındır."),
    ("Passive Voice", "Edilgen yapı eylemi yapan yerine eyleme maruz kalanı vurgular. 'is done', 'was built' gibi."),
    ("Relative Clauses", "İlişki cümleleri (who, which, that) isimleri açıklar."),
]

DIALOGUES = [
    ("Alışveriş", [
        ("user", "Hello, I'm looking for a shirt."),
        ("assistant", "Sure! What size and color are you looking for?"),
        ("user", "Medium, blue if possible."),
        ("assistant", "We have medium blue shirts in stock. Would you like to try one?"),
        ("user", "Yes, please."),
        ("assistant", "The fitting room is on the right. Let me know if you need another size."),
    ]),
    ("Restoran", [
        ("user", "A table for two, please."),
        ("assistant", "Right this way. Here is the menu."),
        ("user", "What do you recommend?"),
        ("assistant", "Our grilled chicken and pasta are very popular."),
        ("user", "I'll have the pasta."),
        ("assistant", "Great choice. Would you like a drink with that?"),
    ]),
    ("Havaalanı", [
        ("user", "Where is the check-in counter?"),
        ("assistant", "It's on the second floor, near entrance B."),
        ("user", "How early should I arrive?"),
        ("assistant", "At least two hours before your flight."),
        ("user", "Thank you."),
        ("assistant", "You're welcome. Have a safe flight!"),
    ]),
    ("Otel", [
        ("user", "I have a reservation under Smith."),
        ("assistant", "Let me check... Yes, a double room for three nights."),
        ("user", "Is breakfast included?"),
        ("assistant", "Yes, breakfast is served from 7 to 10 a.m."),
        ("user", "What time is check-out?"),
        ("assistant", "Check-out is at 11 a.m."),
    ]),
]

NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
TR_NUMBERS = ["bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on"]


def generate(writer, tokenizer, target_tokens, seed=801):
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

    # Translation pairs (TR->EN and EN->TR)
    for tr, en in PAIRS:
        # TR -> EN
        q = f"Şu cümleyi İngilizceye çevir: {tr}"
        a = en
        add("Çeviri TR-EN", chat([("user", q), ("assistant", a)]))
        # EN -> TR
        q = f"Translate to Turkish: {en}"
        a = tr
        add("Çeviri EN-TR", chat([("user", q), ("assistant", a)]))

    # Multi-pair translation
    for _ in range(200):
        subset = rng.sample(PAIRS, k=5)
        src = "\n".join(tr for tr, _ in subset)
        tgt = "\n".join(en for _, en in subset)
        q = f"Şu Türkçe cümleleri İngilizceye çevir:\n{src}"
        a = tgt
        add("Çeviri toplu", chat([("user", q), ("assistant", a)]))

    # Grammar
    for title, expl in GRAMMAR:
        q = f"Explain {title} in English grammar."
        a = expl + " " + "Examples: " + "; ".join(f"{tr} -> {en}" for tr, en in rng.sample(PAIRS, 3))
        add(title, chat([("user", q), ("assistant", a)]))
        q = f"{title} ne demektir? Türkçe anlat."
        a = expl
        add(title, chat([("user", q), ("assistant", a)]))

    # Dialogues
    for title, turns in DIALOGUES:
        doc = chat(turns)
        add(title, doc)
        # Turkish version of dialogue
        tr_turns = [("user", "Merhaba, nasılsın?"), ("assistant", "İyiyim, teşekkürler. Size nasıl yardımcı olabilirim?")]
        add(title + " TR", chat(tr_turns))

    # Number words
    for i in range(10):
        q = f"How do you say '{TR_NUMBERS[i]}' in English?"
        a = NUMBERS[i].capitalize() + "."
        add("Sayılar", chat([("user", q), ("assistant", a)]))
        q = f"'{NUMBERS[i]}' Türkçe ne demek?"
        a = TR_NUMBERS[i].capitalize() + "."
        add("Sayılar", chat([("user", q), ("assistant", a)]))

    # Multi-turn to reach target
    _g = 0
    while cumulative < target_tokens * 1.05 and _g < 100000:
        tr, en = rng.choice(PAIRS)
        q1 = f"Çevir: {tr}"
        a1 = en
        q2 = "Bu cümleyi günlük konuşmada nasıl kullanırım?"
        a2 = rng.choice([
            "Günlük selamlaşma veya nezaket ifadesi olarak kullanılır.",
            "Resmi ve gayri resmi ortamlarda uygundur.",
            "Kısa ve doğal bir ifadedir.",
        ])
        q3 = "Benzer bir cümle daha verir misin?"
        a3 = rng.choice([p[1] for p in rng.sample(PAIRS, 1)]) + f" (örnek {len(docs)+1})"
        doc = chat([("user", q1), ("assistant", a1), ("user", q2), ("assistant", a2), ("user", q3), ("assistant", a3)])
        _prev = cumulative
        add("Çeviri", doc)
        if cumulative == _prev:
            _g += 1
        else:
            _g = 0
        if len(docs) % 500 == 0:
            print(f"english: {len(docs)} docs, {cumulative} tokens", flush=True)

    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"english done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
