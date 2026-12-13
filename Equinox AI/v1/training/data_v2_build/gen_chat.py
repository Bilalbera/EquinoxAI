"""Turkce sohbet verisi (dogal diyaloglar)."""

from __future__ import annotations

import random

from common import chat, UniqueAssistant, val_positions, assistant_text

TARGET = 3_000_000

CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Trabzon", "Konya", "Gaziantep", "Adana", "Eskişehir"]
NAMES = ["Ali", "Ayşe", "Mehmet", "Zeynep", "Ahmet", "Elif", "Can", "Selin", "Burak", "Deniz"]
HOBBIES = ["kitap okumak", "yürüyüş yapmak", "yemek yapmak", "fotoğraf çekmek", "müzik dinlemek", "bisiklete binmek", "resim yapmak", "bahçe ile uğraşmak"]
FOODS = ["makarna", "çorba", "pilav", "köfte", "börek", "salata", "dolma", "mantı"]
WEATHER = ["güneşli", "yağmurlu", "bulutlu", "rüzgarlı", "karlı", "sisli"]
MOODS = ["iyi", "biraz yorgun", "harika", "idare eder", "mutlu", "stresli"]


def _greeting(rng):
    name = rng.choice(NAMES)
    turns = [
        ("user", f"Merhaba, ben {name}. Sana birkaç soru sormak istiyorum."),
        ("assistant", f"Merhaba {name}! Tabii, sormak istediğin her şeyi sorabilirsin. Nasıl yardımcı olabilirim?"),
    ]
    return turns


def scenario_weather(rng):
    city = rng.choice(CITIES)
    w = rng.choice(WEATHER)
    temp = rng.randint(-5, 35)
    turns = _greeting(rng) + [
        ("user", f"Bugün {city}'da hava nasıl?"),
        ("assistant", f"{city}'da bugün hava {w} ve sıcaklık yaklaşık {temp} derece. Dışarı çıkacaksan ona göre giyinmeyi unutma."),
        ("user", "Peki yarın için ne önerirsin?"),
        ("assistant", rng.choice([
            "Yarın da benzer koşullar bekleniyor; şemsiye veya güneş gözlüğü almanı öneririm.",
            "Hava biraz değişebilir; hafif bir ceket almak iyi olur.",
            "Tahminlere göre yarın daha iyi olacak; keyifli bir gün geçirebilirsin.",
        ])),
    ]
    return "Hava durumu", turns


def scenario_cooking(rng):
    dish = rng.choice(FOODS)
    minutes = rng.randint(15, 60)
    turns = _greeting(rng) + [
        ("user", f"Bugün {dish} yapmak istiyorum, ne önerirsin?"),
        ("assistant", f"{dish.capitalize()} için malzemeleri önceden hazırla ve {minutes} dakika pişirme süresi ayır. Baharatları son eklemek lezzeti artırır."),
        ("user", "Yanında ne servis edebilirim?"),
        ("assistant", rng.choice([
            "Yanında taze salata ve yoğurt iyi gider.",
            "Sıcak ekmek ve ayran güzel bir tamamlayıcı olur.",
            "Mevsim salatası ve turşu ile servis edebilirsin.",
        ])),
    ]
    return "Yemek", turns


def scenario_shopping(rng):
    item = rng.choice(["telefon", "laptop", "kulaklık", "ayakkabı", "ceket", "çanta"])
    budget = rng.choice([500, 1000, 2000, 3000, 5000])
    turns = _greeting(rng) + [
        ("user", f"{item} almak istiyorum, bütçem {budget} TL. Ne önerirsin?"),
        ("assistant", f"{budget} TL bütçe ile orta segment bir {item} bulabilirsin. Özellikleri karşılaştır, garanti ve iade politikasını kontrol et."),
        ("user", "Online mı mağazadan mı almalıyım?"),
        ("assistant", rng.choice([
            "Online'da fiyat karşılaştırması kolay; mağazada deneyerek seçebilirsin.",
            "Mağazada ürünün fiziksel kalitesini görebilirsin; online'da yorumları oku.",
            "Her iki seçeneği de değerlendir; iade kolaylığı olanı tercih et.",
        ])),
    ]
    return "Alışveriş", turns


def scenario_travel(rng):
    city = rng.choice(CITIES)
    days = rng.randint(2, 7)
    turns = _greeting(rng) + [
        ("user", f"{city}'ya {days} günlük bir gezi planlıyorum. Neler yapmalıyım?"),
        ("assistant", f"{city}'da {days} gün için tarihi merkezi, yerel yemekleri ve çevredeki doğa noktalarını planla. Ulaşım ve konaklama erken rezerve et."),
        ("user", "Bütçe nasıl yönetilirim?"),
        ("assistant", rng.choice([
            "Günlük harcama limiti belirle; toplu taşıma kullan.",
            "Yemekleri yerel lokantalardan seç; müze kartı indirim sağlar.",
            "Konaklama merkeze yakın olursa ulaşım maliyeti düşer.",
        ])),
    ]
    return "Seyahat", turns


def scenario_health(rng):
    issue = rng.choice(["uyku", "stres", "beslenme", "egzersiz", "su tüketimi"])
    turns = _greeting(rng) + [
        ("user", f"Son zamanlarda {issue} konusunda sorun yaşıyorum. Ne önerirsin?"),
        ("assistant", rng.choice([
            f"{issue.capitalize()} için düzenli rutin oluştur; küçük adımlarla ilerle.",
            f"Uzman görüşü almak faydalı olabilir; günlük alışkanlıkları gözden geçir.",
            f"Kayıt tutmak (günlük) sorunun kaynağını bulmana yardımcı olur.",
        ])),
        ("user", "Ne kadar sürede düzelir?"),
        ("assistant", rng.choice([
            "Alışkanlıklar 3-4 haftada oturur; sabırlı ol.",
            "Her birey farklı; düzenli takip önemli.",
            "Küçük iyileşmeleri kutla; motivasyonu koru.",
        ])),
    ]
    return "Sağlık", turns


def scenario_work(rng):
    task = rng.choice(["rapor", "sunum", "toplantı", "proje", "e-posta"])
    turns = _greeting(rng) + [
        ("user", f"Yarın bir {task} teslim etmem gerekiyor. Nasıl hazırlanmalıyım?"),
        ("assistant", f"{task.capitalize()} için outline oluştur, ana noktaları belirle ve zamanlama yap. Taslağı tamamla, sonra gözden geçir."),
        ("user", "Stres olmamak için ne yapabilirim?"),
        ("assistant", rng.choice([
            "Küçük molalar ver; derin nefes al.",
            "İşleri parçalara böl; tek seferde bir adım.",
            "Mükemmeliyetçilik yerine tamamlamaya odaklan.",
        ])),
    ]
    return "İş", turns


def scenario_study(rng):
    subject = rng.choice(["matematik", "tarih", "fizik", "İngilizce", "programlama"])
    turns = _greeting(rng) + [
        ("user", f"{subject} dersine çalışıyorum ama odaklanamıyorum. Ne yapmalıyım?"),
        ("assistant", rng.choice([
            "25 dakika çalış, 5 dakika mola (Pomodoro). Telefonu uzaklaştır.",
            "Aktif hatırlama yap; notları kapatıp kendini test et.",
            "Zor konuları sabah çalış; tekrarı akşam yap.",
        ])),
        ("user", "Notlarımı nasıl organize edeyim?"),
        ("assistant", rng.choice([
            "Cornell yöntemi ile ana fikir ve detayları ayır.",
            "Zihin haritası ile konuları görselleştir.",
            "Her konu için özet kart (flashcard) hazırla.",
        ])),
    ]
    return "Ders çalışma", turns


def scenario_hobby(rng):
    hobby = rng.choice(HOBBIES)
    turns = _greeting(rng) + [
        ("user", f"{hobby.capitalize()} konusunda yeni başladım. Nasıl ilerlemeliyim?"),
        ("assistant", rng.choice([
            f"{hobby.capitalize()} için temel kaynaklardan başla; günlük küçük pratik yap.",
            f"Topluluklara katıl; deneyimli kişilerden öğren.",
            f"Hatalardan korkma; tutarlılık en önemli faktör.",
        ])),
        ("user", "Ne kadar sürede iyi olurum?"),
        ("assistant", rng.choice([
            "Düzenli pratikle 3-6 ayda temel seviyeye gelirsin.",
            "Herkesin temposu farklı; kendinle yarış.",
            "Keyif aldığın sürece süre önemli değil.",
        ])),
    ]
    return "Hobi", turns


def scenario_tech(rng):
    issue = rng.choice(["telefon depolama", "pil ömrü", "internet hızı", "bilgisayar yavaşlığı"])
    turns = _greeting(rng) + [
        ("user", f"{issue.capitalize()} sorunu yaşıyorum. Ne yapabilirim?"),
        ("assistant", rng.choice([
            "Gereksiz uygulamaları kaldır, önbelleği temizle.",
            "Güncellemeleri kontrol et; arka plan uygulamalarını kapat.",
            "Yeniden başlatıp deneyin; sorun devam ederse servise götürün.",
        ])),
        ("user", "Bu kalıcı bir çözüm mü?"),
        ("assistant", rng.choice([
            "Kısmen; düzenli bakım gerekir.",
            "Donanım ömrüne bağlı; uzun vadede değişim gerekebilir.",
            "Yazılım güncellemeleri sorunu çözebilir.",
        ])),
    ]
    return "Teknoloji", turns


def scenario_emotion(rng):
    mood = rng.choice(MOODS)
    turns = _greeting(rng) + [
        ("user", f"Bugün kendimi {mood} hissediyorum. Ne yapmalıyım?"),
        ("assistant", rng.choice([
            "Duygularını kabul et; kısa bir yürüyüş iyi gelebilir.",
            "Güvendiğin biriyle konuşmak rahatlatabilir.",
            "Sevdiğin bir aktiviteye zaman ayır.",
        ])),
        ("user", "Teşekkürler, iyi geldi."),
        ("assistant", rng.choice([
            "Rica ederim. Kendine iyi bak.",
            "Ne mutlu. İhtiyacın olursa buradayım.",
            "Güzel. Sağlıklı günler dilerim.",
        ])),
    ]
    return "Duygusal destek", turns


def scenario_recommendation(rng):
    category = rng.choice(["film", "kitap", "müzik", "podcast", "oyun"])
    turns = _greeting(rng) + [
        ("user", f"Bana bir {category} önerir misin?"),
        ("assistant", rng.choice([
            f"Tür ve ruh haline göre değişir; klasik bir {category} ile başlayabilirsin.",
            f"Popüler {category} listelerine göz at; yorumları oku.",
            f"Arkadaşlarının favorilerini sor; yeni türler keşfet.",
        ])),
        ("user", "Neden onu önerdin?"),
        ("assistant", rng.choice([
            "Geniş kitle tarafından beğeniliyor ve kaliteli.",
            "Farklı bir bakış açısı sunuyor.",
            "Kolay bulunabilir ve erişilebilir.",
        ])),
    ]
    return "Öneri", turns


def scenario_family(rng):
    topic = rng.choice(["temizlik", "alışveriş listesi", "akşam yemeği", "hafta sonu planı", "tatil"])
    turns = _greeting(rng) + [
        ("user", f"Evde {topic} konusunda yardımına ihtiyacım var."),
        ("assistant", rng.choice([
            f"{topic.capitalize()} için öncelik listesi oluştur; görevleri paylaş.",
            f"Küçük adımlarla ilerle; herkesin katkısını al.",
            f"Plan yap, zaman çizelgesi oluştur.",
        ])),
        ("user", "Çocuklar da dahil olmalı mı?"),
        ("assistant", rng.choice([
            "Yaşa uygun görevler ver; sorumluluk öğretir.",
            "Eğlenceli hale getir; birlikte yapın.",
            "Güvenlik öncelikli; tehlikeli işlerden uzak tut.",
        ])),
    ]
    return "Aile", turns


def scenario_neighbor(rng):
    turns = _greeting(rng) + [
        ("user", "Komşularımla ilişkilerimi nasıl geliştirebilirim?"),
        ("assistant", rng.choice([
            "Selamlaşma ve küçük sohbetlerle başla; ortak alanları temiz tut.",
            "Davetler ve yardımlaşma ile güven oluştur.",
            "Sınır ve saygıyı koru; gürültüye dikkat et.",
        ])),
        ("user", "Sorun yaşarsam ne yapmalıyım?"),
        ("assistant", rng.choice([
            "Önce doğrudan ve nazikçe konuş.",
            "Yönetici veya site yönetimi ile iletişime geç.",
            "Yazılı kayıt tut; gerekirse resmi kanalları kullan.",
        ])),
    ]
    return "Komşuluk", turns


SCENARIOS = [scenario_weather, scenario_cooking, scenario_shopping, scenario_travel,
             scenario_health, scenario_work, scenario_study, scenario_hobby,
             scenario_tech, scenario_emotion, scenario_recommendation, scenario_family,
             scenario_neighbor]


def generate(writer, tokenizer, target_tokens, seed=701):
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

    _g = 0
    while cumulative < target_tokens * 1.05 and _g < 100000:
        scen = rng.choice(SCENARIOS)
        title, turns = scen(rng)
        doc = chat(turns)
        _prev = cumulative
        add(title, doc)
        if cumulative == _prev:
            _g += 1
        else:
            _g = 0
        if len(docs) % 500 == 0:
            print(f"chat: {len(docs)} docs, {cumulative} tokens", flush=True)

    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"chat done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
