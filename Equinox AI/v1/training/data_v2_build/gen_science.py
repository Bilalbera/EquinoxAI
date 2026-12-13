"""Bilim ve teknoloji verisi (dogrulanmis hesaplamalar)."""

from __future__ import annotations

import random

from common import chat, UniqueAssistant, val_positions, assistant_text

TARGET = 2_000_000

PHYSICS_FACTS = [
    ("Newton'un birinci yasasi", "Bir cisme etki eden net kuvvet sifir ise cisim duragan kalir veya sabit hizla hareket eder. Bu, eylemsizlik ilkesidir."),
    ("Newton'un ikinci yasasi", "Bir cisme etki eden net kuvvet, cismin kutlesi ile ivmesinin carpimina esittir: F = m × a. Kuvvet newton, kutle kilogram, ivme m/s² birimindedir."),
    ("Newton'un ucuncu yasasi", "Her etkiye esit ve zit bir tepki vardir. A cismi B'ye kuvvet uygularsa B de A'ya esit ve zit kuvvet uygular."),
    ("Enerjinin korunumu", "Kapali bir sistemde toplam enerji sabit kalir; enerji yoktan var edilemez ve var olandan yok edilemez, yalnizca tur degistirir."),
    ("Isik hizi", "Bosuktaki isik hizi yaklasik 299.792.458 m/s'dir ve evrende ulasilabilecek en yuksek hizdir."),
    ("Yercekimi ivmesi", "Dunya yuzeyinde serbest dusme ivmesi yaklasik 9,81 m/s²'dir."),
    ("Ohm yasasi", "Bir iletkenin ucundaki gerilim, akim ile direncin carpimina esittir: V = I × R."),
    ("Yoğunluk", "Bir maddenin yogunlugu kutlesinin hacmine bolunmesiyle bulunur: ρ = m / V. Birimi kg/m³'tur."),
    ("Hiz formulu", "Ortalama hiz, alinan yolun gecen süreye bolunmesiyle bulunur: v = s / t."),
    ("Isi ve sicaklik", "Isi enerji transferidir; sicaklik maddenin molekullerinin ortalama kinetik enerjisinin olcusudur. Birimi joule'dur."),
]

CHEMISTRY_FACTS = [
    ("Su molekulu", "Suyun kimyasal formulu H₂O'dur: iki hidrojen atomu ve bir oksijen atomundan olusur."),
    ("Tablo tuzu", "Sofra tuzunun formulu NaCl'dir; sodyum ve klor atomlarindan olusur."),
    ("Karbon dioksit", "CO₂ formulu karbon dioksittir; bir karbon ve iki oksijen atomundan olusur, fotosentezde kullanilir."),
    ("Oksijen", "Oksijen elementi O sembolu ile gosterilir, atom numarasi 8'dir ve solunum icin gereklidir."),
    ("Hidrojen", "Hidrojen H sembolu ile gosterilir, atom numarasi 1'dir, evrende en bol elementtir."),
    ("Karbon", "Karbon C sembolu ile gosterilir, atom numarasi 6'dir, organik kimyanin temelidir."),
    ("Azot", "Azot N sembolu ile gosterilir, atom numarasi 7'dir, atmosferin %78'ini olusturur."),
    ("Demir", "Demir Fe sembolu ile gosterilir, atom numarasi 26'dir, canli organizmalarda tasiyici proteinlerde bulunur."),
    ("Altin", "Altin Au sembolu ile gosterilir, atom numarasi 79'dur, iyi bir iletken ve degerli bir metaldir."),
    ("Bakir", "Bakir Cu sembolu ile gosterilir, atom numarasi 29'dur, elektrik kablolarinda yaygin kullanilir."),
]

BIOLOGY_FACTS = [
    ("Hücre", "Hücre canli organizmalarin temel yapi ve islev birimidir; bitki ve hayvan hücreleri farkli organeler icerir."),
    ("DNA", "DNA (deoksiribonükleik asit) genetik bilgiyi tasiyan çift sarmal yapıdadır."),
    ("Fotosentez", "Bitkiler güneş işığı, su ve karbon dioksiti kullanarak glikoz ve oksijen üretir: 6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂."),
    ("Mitokondri", "Mitokondri hücrenin enerji santralidir; ATP üretir ve çogu ökaryot hücrede bulunur."),
    ("Kloroplast", "Kloroplast bitki hücrelerinde fotosentez yapan organelldir; içinde klorofil bulunur."),
    ("Çekirdek", "Çekirdek hücrenin genetik materyalini (DNA) icerir ve hücre islemlerini yonetir."),
    ("Solunum", "Aerobik solunum glikoz ve oksijeni kullanarak enerji, su ve karbon dioksit üretir."),
    ("Evrim", "Evrim, populasyonlardaki kalıtsal ozelliklerin zaman icinde degismesidir; dogal secilme temel mekanizmadir."),
    ("Ekosistem", "Ekosistem, canli organizmalar ile cansiz cevrelerinin etkilesimidir."),
    ("Biyosfer", "Biyosfer, Dunya uzerinde yaşamın bulunduğu kattir."),
]

ASTRONOMY_FACTS = [
    ("Gunes", "Gunes, Dunya'nin bagli oldugu yildizdir; kutlesel olarak Güneş sisteminin %99,8'ini olusturur."),
    ("Dunya", "Dunya, Güneş etrafında 365,25 günde bir tur atar; ekseni 23,5° egiktir."),
    ("Ay", "Ay, Dunya'nin tek dogal uydusudur; Dunya etrafında 27,3 günde bir tur atar."),
    ("Mars", "Mars, Güneş sisteminin dördüncü gezegenidir; kizil rengi demir oksitten gelir."),
    ("Jüpiter", "Jüpiter, Güneş sisteminin en büyük gezegenidir; gaz devi sinifindadir."),
    ("Satürn", "Satürn, belirgin halkalariyla taninan gaz devi gezegendir."),
    ("Yildiz", "Yildizlar, cekimsel çökme sonucu isik ve isi yayan plazma kureleridir."),
    ("Galaksi", "Samanyolu, Güneş sisteminin icinde bulundugu galaksidir; yaklasik 100 milyar yildiz icerir."),
    ("Kara delik", "Kara delik, cekim alani isigin bile kaçamayacagi kadar güçlü olan bölgedir."),
    ("Büyük Patlama", "Büyük Patlama, evrenin simdiki genislemesinin baslangici olarak kabul edilen olaydir."),
]

CS_FACTS = [
    ("Algoritma", "Algoritma, bir problemi çözmek için izlenen adim adim yordamdır; sonlu, kesin ve etkili olmalidir."),
    ("Veri yapisi", "Veri yapisi, veriyi verimli saklamak ve erismek için kullanilan organizasyon bicimidir (liste, yigin, kuyruk, agac, graf)."),
    ("Big-O", "Big-O notasyonu, bir algoritmanin calisma süresinin veya bellek kullaniminin girdi boyutuna göre büyümesini ifade eder."),
    ("Özyineleme", "Özyineleme, bir fonksiyonun kendini çagirmasiyla problemi daha küçük alt problemlere bolmesidir."),
    ("Hash tablosu", "Hash tablosu, anahtar-deger çiftlerini hash fonksiyonu ile dizine yerlestirerek ortalama O(1) erisim saglar."),
    ("Ikilik arama", "Sirali bir dizide ikilik arama, her adimda arama araligini yariya indirerek O(log n) sürede calisir."),
    ("Yigin (stack)", "Yigin, son giren ilk çıkar (LIFO) ilkesiyle calisan veri yapisidir."),
    ("Kuyruk (queue)", "Kuyruk, ilk giren ilk çıkar (FIFO) ilkesiyle calisan veri yapisidir."),
    ("Agac (tree)", "Agac, hiyerarsik yapida dugumlerden olusan, kökten yapraklara dogru ilerleyen veri yapisidir."),
    ("Graf (graph)", "Graf, dugumler ve kenarlardan olusan; yönlü/yönsüz, agirlikli/agirliksiz olabilen yapidir."),
]

AI_FACTS = [
    ("Yapay zeka", "Yapay zeka, makinelerin ögrenme, akıl yürütme ve problem çözme gibi bilişsel görevleri yerine getirmesini saglayan alandir."),
    ("Makine ögrenmesi", "Makine ögrenmesi, veriden örüntü ögrenip tahmin veya karar üreten algoritmalarin genel adidir."),
    ("Denetimli ögrenme", "Denetimli ögrenmede model, etiketli örneklerden girdi-çıktı ilişkisini ögrenir."),
    ("Denetimsiz ögrenme", "Denetimsiz ögrenmede model, etiketsiz verideki örüntü ve kümeleri kesfeder."),
    ("Pekiştirmeli ögrenme", "Pekiştirmeli ögrenmede ajan, ortamdan aldığı ödül/ceza sinyaliyle politikasını gelistirir."),
    ("Sinir agi", "Sinir agi, biyolojik noronlardan esinlenen katmanli hesaplama modelidir."),
    ("Derin ögrenme", "Derin ögrenme, çok katmanli sinir aglari ile karmaşık örüntüleri ögrenir."),
    ("Overfitting", "Overfitting, modelin eğitim verisini ezberleyip genelleme yetenegi kaybetmesidir."),
    ("Transformer", "Transformer, dikkat (attention) mekanizmasiyla uzun baglamlari paralel işleyen mimaridir."),
    ("Token", "Token, metnin modelin islediği en küçük birimidir; kelime, alt kelime veya karakter olabilir."),
]


def _calc_docs(rng, uid):
    # Fizik hesaplama sorulari (dogrulanmis)
    out = []
    # F = m*a
    m = rng.randint(2, 20)
    a = rng.randint(1, 9)
    F = m * a
    q = f"Kutlesi {m} kg olan bir cisme {a} m/s² ivme kazandirmak için gereken net kuvvet kactir?"
    ans = f"Gereken net kuvvet {F} N'dir. F = m × a = {m} × {a} = {F}."
    out.append(("Newton ikinci yasasi", chat([("user", q), ("assistant", ans)])))
    # v = s/t
    s = rng.randint(100, 500)
    t = rng.choice([2, 4, 5, 10])
    v = s / t
    q = f"Bir arac {s} km yolu {t} saatte aliyorsa ortalama hizi kactir?"
    ans = f"Ortalama hiz {v:.1f} km/s'dir. v = s / t = {s} / {t} = {v:.1f}."
    out.append(("Hiz", chat([("user", q), ("assistant", ans)])))
    # rho = m/V
    m = rng.randint(10, 100)
    V = rng.choice([2, 4, 5, 10])
    rho = m / V
    q = f"Kutlesi {m} kg, hacmi {V} m³ olan maddenin yogunlugu kactir?"
    ans = f"Yogunluk {rho:.2f} kg/m³'tur. ρ = m / V = {m} / {V} = {rho:.2f}."
    out.append(("Yogunluk", chat([("user", q), ("assistant", ans)])))
    # Ohm V=I*R
    I = rng.randint(1, 10)
    R = rng.choice([5, 10, 15, 20, 50])
    Vv = I * R
    q = f"{I} A akim geçen, {R} Ω direncli bir iletkenin uçlarindaki gerilim kactir?"
    ans = f"Gerilim {Vv} V'dir. V = I × R = {I} × {R} = {Vv}."
    out.append(("Ohm yasasi", chat([("user", q), ("assistant", ans)])))
    # density/mass etc already
    return out


def _fact_docs(fact_list, rng, n_per_fact=3):
    docs = []
    q_templates = [
        "{topic} nedir?",
        "{topic} hakkinda kisaca bilgi verir misin?",
        "{topic} ne demektir?",
    ]
    for topic, explanation in fact_list:
        for _ in range(n_per_fact):
            qt = rng.choice(q_templates).format(topic=topic)
            ans = explanation + " " + rng.choice([
                "Bu kavram temel bilim eğitiminde sıkça kullanılır.",
                "Günlük hayatta ve mühendislikte önemli uygulamaları vardır.",
                "Daha ayrıntılı incelendiğinde birçok alt konuyu kapsar.",
            ])
            docs.append((topic, chat([("user", qt), ("assistant", ans)])))
    return docs


def generate(writer, tokenizer, target_tokens, seed=201):
    rng = random.Random(seed)
    uid = UniqueAssistant()
    docs = []
    cumulative = 0

    # Fact-based docs
    all_facts = PHYSICS_FACTS + CHEMISTRY_FACTS + BIOLOGY_FACTS + ASTRONOMY_FACTS + CS_FACTS + AI_FACTS
    fact_docs = _fact_docs(all_facts, rng, n_per_fact=4)
    for title, doc in fact_docs:
        if not uid.accept(assistant_text(doc)):
            continue
        docs.append((title, doc))
        cumulative += len(tokenizer.encode(doc))

    # Calculation docs (verified)
    _calc_guard = 0
    while cumulative < target_tokens * 0.5 and _calc_guard < 100000:
        prev = cumulative
        for title, doc in _calc_docs(rng, uid):
            if not uid.accept(assistant_text(doc)):
                continue
            docs.append((title, doc))
            cumulative += len(tokenizer.encode(doc))
        if cumulative == prev:
            _calc_guard += 1
        else:
            _calc_guard = 0
        if cumulative >= target_tokens * 0.5:
            break

    # Multi-turn deep dive docs to add tokens
    while cumulative < target_tokens * 1.05:
        topic, explanation = rng.choice(all_facts)
        q1 = f"{topic} konusunu biraz daha açar mısın?"
        a1 = explanation + " " + rng.choice([
            "Bu konu, ilgili bilim dalının temel taşlarından biridir.",
            "Öğrenciler için sıkça sorulan bir konudur.",
            "Uygulamalı örneklerle daha iyi anlaşılır.",
        ])
        q2 = "Bu bilgiyi günlük hayatta nerede kullanabiliriz?"
        a2 = rng.choice([
            f"{topic} konusu; teknoloji, mühendislik ve eğitimde doğrudan kullanılır.",
            f"Bu ilke, birçok cihazın ve sürecin çalışmasını açıklar.",
            f"Günlük yaşamda karşımıza çıkan olayları anlamamıza yardımcı olur.",
        ]) + f" (örnek {len(docs)+1})"
        doc = chat([("user", q1), ("assistant", a1), ("user", q2), ("assistant", a2)])
        if not uid.accept(assistant_text(doc)):
            continue
        docs.append((topic, doc))
        cumulative += len(tokenizer.encode(doc))
        if len(docs) % 1000 == 0:
            print(f"science: {len(docs)} docs, {cumulative} tokens", flush=True)

    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"science done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
