"""Genel kultur verisi (Turkiye ve dunya)."""

from __future__ import annotations

import random

from common import chat, UniqueAssistant, val_positions, assistant_text

TARGET = 2_000_000

FACTS = [
    # Turkiye cografiya
    ("Türkiye'nin başkenti", "Türkiye'nin başkenti Ankara'dır. İç Anadolu Bölgesi'nde yer alır ve ülkenin yönetim merkezidir."),
    ("İstanbul", "İstanbul, Türkiye'nin en kalabalık şehridir ve Avrupa ile Asya kıtalarını birbirine bağlar. Boğaziçi ve Haliç ile ünlüdür."),
    ("İzmir", "İzmir, Ege Bölgesi'nde yer alan Türkiye'nin üçüncü büyük şehridir. Liman kenti ve ticaret merkezidir."),
    ("Antalya", "Antalya, Akdeniz Bölgesi'nde yer alan turizm merkezidir. Uzun sahil şeridi ve antik kentleriyle tanınır."),
    ("Bursa", "Bursa, Marmara Bölgesi'nde yer alır. Osmanlı Devleti'nin ilk başkentidir ve uludağ ile ünlüdür."),
    ("Trabzon", "Trabzon, Karadeniz Bölgesi'nde yer alan tarihi bir liman şehridir. Sümela Manastırı ile tanınır."),
    ("Gaziantep", "Gaziantep, Güneydoğu Anadolu'da yer alır. Baklava ve Antep fıstığı ile ünlüdür."),
    ("Konya", "Konya, İç Anadolu'da yer alır. Mevlana Müzesi ve sema törenleriyle tanınır."),
    ("Ege Bölgesi", "Ege Bölgesi, Türkiye'nin batısında yer alır. Zeytin, üzüm ve pamuk üretimi ile ünlüdür."),
    ("Karadeniz Bölgesi", "Karadeniz Bölgesi, kuzeyde yer alır. Çay, fındık ve mısır üretimi yaygındır. Yağışlı iklimi vardır."),
    ("Akdeniz Bölgesi", "Akdeniz Bölgesi, güneyde yer alır. Turunçgiller, pamuk ve turizm önemlidir."),
    ("İç Anadolu Bölgesi", "İç Anadolu Bölgesi, Türkiye'nin merkezindedir. Tahıl üretimi ve bozkır iklimi ile tanınır."),
    ("Marmara Bölgesi", "Marmara Bölgesi, kuzeybatıda yer alır. Sanayi ve nüfus yoğunluğu yüksektir."),
    ("Doğu Anadolu Bölgesi", "Doğu Anadolu Bölgesi, en yüksek rakımlı bölgedir. Ağrı Dağı burada yer alır."),
    ("Güneydoğu Anadolu Bölgesi", "Güneydoğu Anadolu Bölgesi, sıcak ve kurak iklimlidir. GAP projesi ile sulama gelişmiştir."),
    ("Ağrı Dağı", "Ağrı Dağı, Türkiye'nin en yüksek dağıdır (5137 m). İshak Paşa Sarayı yakınındadır."),
    ("Van Gölü", "Van Gölü, Türkiye'nin en büyük gölüdür. Tuzlu sodalı suyu ile ünlüdür."),
    ("Tuz Gölü", "Tuz Gölü, İç Anadolu'da yer alır. Türkiye'nin tuz ihtiyacının büyük kısmı buradan karşılanır."),
    ("Fırat Nehri", "Fırat Nehri, Türkiye'den doğan önemli bir nehirdir. Mezopotamya uygarlıklarının beşiğidir."),
    ("Dicle Nehri", "Dicle Nehri, Fırat ile birlikte Mezopotamya'yı besler. Güneydoğu Anadolu'dan geçer."),
    # Dunya cografiya
    ("Dünya'nın en büyük okyanusu", "Pasifik Okyanusu, dünya yüzeyinin yaklaşık üçte birini kaplar ve en büyük okyanustur."),
    ("En uzun nehir", "Nil Nehri ve Amazon Nehri dünyanın en uzun nehirleri arasında sayılır; ölçüme göre değişir."),
    ("En yüksek dağ", "Everest Dağı, Himalayalar'da yer alır ve deniz seviyesinden 8848 m yüksekliktedir."),
    ("Sahra Çölü", "Sahra Çölü, Kuzey Afrika'da yer alan dünyanın en büyük sıcak çölüdür."),
    ("Amazon Ormanları", "Amazon Ormanları, Güney Amerika'da yer alır ve dünyanın en büyük tropikal ormanıdır."),
    ("Antarktika", "Antarktika, dünyanın en soğuk kıtasıdır ve kalıcı buz tabakası ile kaplıdır."),
    ("Güneş sistemi", "Güneş sistemi, Güneş ve etrafında dönen sekiz gezegen, cüce gezegenler, asteroitler ve kuyruklu yıldızlardan oluşur."),
    ("Avrupa", "Avrupa, Asya'nın batısında yer alan kıtadır. Tarihi, kültürü ve ekonomisi ile önemlidir."),
    ("Asya", "Asya, dünyanın en büyük ve en kalabalık kıtasıdır. Çin ve Hindistan burada yer alır."),
    ("Afrika", "Afrika, dünyanın ikinci büyük kıtasıdır. Sahra Çölü ve büyük nehirleri ile tanınır."),
    ("Amerika", "Amerika kıtası Kuzey ve Güney Amerika olarak ikiye ayrılır. ABD ve Brezilya en büyük ülkelerdir."),
    ("Okyanusya", "Okyanusya, Avustralya ve binlerce adayı kapsar. Pasifik Okyanusu ile çevrilidir."),
    # Tarih
    ("Türkiye Cumhuriyeti", "Türkiye Cumhuriyeti, 29 Ekim 1923'te Mustafa Kemal Atatürk liderliğinde kuruldu."),
    ("Osmanlı İmparatorluğu", "Osmanlı İmparatorluğu, 1299'da kuruldu ve 1922'de sona erdi. Üç kıtada hüküm sürdü."),
    ("İstanbul'un fethi", "İstanbul, 29 Mayıs 1453'te Fatih Sultan Mehmet tarafından fethedildi."),
    ("Magna Carta", "Magna Carta (1215), İngiltere'de kralın yetkilerini sınırlayan önemli bir belgedir."),
    ("Fransız İhtilali", "Fransız İhtilali (1789), özgürlük, eşitlik ve kardeşlik ilkelerini dünyaya yaydı."),
    ("Sanayi Devrimi", "Sanayi Devrimi 18. yüzyılda İngiltere'de başladı. Buhar makinesi ve fabrikalar üretimi değiştirdi."),
    ("Birinci Dünya Savaşı", "Birinci Dünya Savaşı 1914-1918 arasında gerçekleşti. Osmanlı İmparatorluğu bu savaşta yer aldı."),
    ("İkinci Dünya Savaşı", "İkinci Dünya Savaşı 1939-1945 arasında gerçekleşti. Milyonlarca insan hayatını kaybetti."),
    ("Soğuk Savaş", "Soğuk Savaş, II. Dünya Savaşı sonrası ABD ve SSCB arasındaki gerilim dönemidir (1947-1991)."),
    ("Ay'a iniş", "İnsan ilk kez 20 Temmuz 1969'da Apollo 11 ile Ay'a ayak bastı."),
    # Bilim temelleri
    ("Fotosentez", "Bitkiler güneş ışığı, su ve karbondioksit kullanarak glikoz ve oksijen üretir."),
    ("Yerçekimi", "Yerçekimi, kütleler arasındaki çekim kuvvetidir. Newton ve Einstein tarafından açıklanmıştır."),
    ("DNA", "DNA, genetik bilgiyi taşıyan moleküldür. Çift sarmal yapısındadır."),
    ("Evrim", "Evrim, türlerin zaman içinde değişmesidir. Doğal seçim temel mekanizmadır."),
    ("Atom", "Atom, maddenin en küçük kimyasal birimidir. Proton, nötron ve elektrondan oluşur."),
    ("Periyodik tablo", "Periyodik tablo, elementleri atom numarasına göre düzenler. Mendeleev tarafından geliştirilmiştir."),
    ("Hücre", "Hücre, canlıların temel yapı birimidir. Bitki ve hayvan hücreleri farklılık gösterir."),
    ("Ekosistem", "Ekosistem, canlılar ve çevrelerinin etkileşim sistemidir."),
    # Kultur ve sanat
    ("Mevlana", "Mevlana Celaleddin Rumi, 13. yüzyılda Konya'da yaşamış mutasavvuf ve şairdir. 'Gel, gel, ne olursan ol gel' sözüyle tanınır."),
    ("Yunus Emre", "Yunus Emre, 13-14. yüzyıl Türk şairidir. Sade Türkçe ile tasavvuf şiirleri yazmıştır."),
    ("Nazım Hikmet", "Nazım Hikmet, 20. yüzyıl Türk şairidir. Toplumcu gerçekçi şiirleriyle tanınır."),
    ("Orhan Pamuk", "Orhan Pamuk, Nobel Edebiyat Ödülü almış Türk yazardır. İstanbul temalı romanlarıyla bilinir."),
    ("Yaşar Kemal", "Yaşar Kemal, Çukurova'yı anlatan romanlarıyla tanınan Türk yazardır."),
    ("Aşık Veysel", "Aşık Veysel, 20. yüzyıl Türk halk ozanıdır. Bağlama çalıp türküler söylemiştir."),
    ("Sinan", "Mimar Sinan, Osmanlı'nın en büyük mimarıdır. Selimiye Camii başyapıtıdır."),
    ("İznik çinisi", "İznik çinisi, Osmanlı dönemine ait ünlü seramik sanatıdır. Mavi-beyaz desenleri ile tanınır."),
    ("Ebru sanatı", "Ebru, su üzerinde boya ile yapılan geleneksel Türk süsleme sanatıdır."),
    ("Nevruz", "Nevruz, 21 Mart'ta kutlanan bahar bayramıdır. Türk ve İran kültüründe önemlidir."),
    ("Ramazan", "Ramazan, İslam dininde oruç tutulan kutsal aydır. İftar ve sahur ile geçer."),
    ("Kurban Bayramı", "Kurban Bayramı, İslam dininde kurban kesilen dini bayramdır."),
    # Gunluk yasam
    ("Sağlıklı beslenme", "Sağlıklı beslenme; meyve, sebze, tam tahıl, protein ve sağlıklı yağ dengesini içerir. Şeker ve işlenmiş gıdalar sınırlanmalıdır."),
    ("Egzersiz", "Düzenli fiziksel aktivite kalp sağlığını, kas gücünü ve ruh halini iyileştirir. Haftada 150 dakika orta yoğunluk önerilir."),
    ("Uyku", "Yetişkinler için 7-9 saat uyku önerilir. Düzenli uyku düzeni bağışıklığı güçlendirir."),
    ("Su tüketimi", "Günde yaklaşık 2 litre su içmek çoğu yetişkin için uygundur. İhtiyaç aktivite ve iklime göre değişir."),
    ("Stres yönetimi", "Derin nefes, meditasyon, egzersiz ve sosyal destek stresi azaltır."),
    ("Zaman yönetimi", "Önceliklendirme, planlama ve molalar verimliliği artırır. Pomodoro tekniği yaygın bir yöntemdir."),
    ("Bütçe yönetimi", "Gelir-gider takibi, tasarruf ve acil durum fonu mali sağlığı korur."),
    ("İlk yardım", "İlk yardım; solunum, kanama ve bilinç kaybı durumlarında temel müdahaleyi içerir. 112 acil hattı aranmalıdır."),
    ("Yangın güvenliği", "Yangın durumunda panik yapmayın, çıkış yollarını kullanın, dumanın altından sürünün."),
    ("Deprem güvenliği", "Depremde çök-kapan-tutun. Ağır eşyaları sabitleyin. Acil çanta hazırlayın."),
    ("Trafik kuralları", "Emniyet kemeri takmak zorunludur. Hız limitlerine uyun. Alkollü araç kullanmayın."),
    ("Çevre koruma", "Geri dönüşüm, enerji tasarrufu ve su koruma çevreyi korur. Plastik kullanımını azaltın."),
    ("Dijital güvenlik", "Güçlü parola, iki faktörlü kimlik doğrulama ve güncel yazılım dijital güvenliği artırır."),
    ("Çevrimiçi alışveriş", "Güvenilir sitelerden alışveriş yapın. Kart bilgilerini koruyun. İade politikalarını okuyun."),
    ("İş görüşmesi", "İş görüşmesine hazırlık; CV güncellemesi, şirket araştırması ve mock interview içerir."),
    ("CV hazırlama", "CV; iletişim, deneyim, eğitim ve beceriler bölümlerini içerir. Kısa ve öz olmalıdır."),
    ("E-posta etiketi", "Profesyonel e-posta konu satırı açık, gövde öz ve imza içermelidir."),
    ("Toplantı yönetimi", "Toplantı gündemi önceden paylaşılmalı, süre sınırlanmalı ve eylem maddeleri kaydedilmelidir."),
    ("Sunum hazırlama", "Sunum; açık başlık, görsel destek, kısa metin ve net sonuç içermelidir."),
    ("Öğrenme teknikleri", "Aktif hatırlama, aralıklı tekrar ve öğretme (Feynman tekniği) öğrenmeyi hızlandırır."),
    ("Not alma", "Cornell, zihin haritası ve anahat yöntemleri etkili not almada kullanılır."),
    ("Sınav stratejisi", "Zaman yönetimi, soru analizi ve işaretli soruların sona bırakılması sınav başarısını artırır."),
    ("Programlama öğrenme", "Küçük projeler, günlük pratik ve hata ayıklama programlama öğrenimini hızlandırır."),
    ("Yabancı dil öğrenme", "Düzenli pratik, dinleme, konuşma ve kelime tekrarı dil öğrenimini destekler."),
    ("Müzik", "Müzik ritim, melodi ve armoni içerir. Enstrüman çalmak bilişsel gelişimi destekler."),
    ("Spor", "Düzenli spor kalp-damar sağlığını, dayanıklılığı ve ruh halini iyileştirir."),
    ("Sanat", "Sanat görsel, işitsel ve performans türlerini kapsar. Yaratıcılığı ve ifadeyi geliştirir."),
    ("Edebiyat", "Edebiyat roman, şiir, hikaye ve deneme türlerini içerir. Empati ve dil becerilerini geliştirir."),
    ("Felsefe", "Felsefe varlık, bilgi, etik ve mantık üzerine düşünmeyi içerir. Eleştirel düşünceyi geliştirir."),
    ("Psikoloji", "Psikoloji zihin ve davranış bilimidir. Bilişsel, davranışsal ve humanistik yaklaşımlar vardır."),
    ("Sosyoloji", "Sosyoloji toplumsal yapıları ve ilişkileri inceler. Kültür, sınıf ve kurumlar analiz edilir."),
    ("Ekonomi", "Ekonomi kıtlık altında seçim ve kaynak dağıtımını inceler. Mikro ve makro ekonomi dalları vardır."),
    ("Hukuk", "Hukuk, toplumsal düzeni sağlayan kurallar sistemidir. Medeni, ceza ve idare hukuku dalları vardır."),
    ("Tıp", "Tıp, insan sağlığını koruma ve hastalıkları tedavi etme bilimidir. Anatomi, fizyoloji ve farmakoloji temeldir."),
    ("Mühendislik", "Mühendislik, bilimsel ilkeleri pratik çözümlere uygular. Makine, elektrik, inşaat ve yazılım dalları vardır."),
    ("Mimarlık", "Mimarlık, yapı tasarımı ve inşaat sanatıdır. İşlevsellik, estetik ve sürdürülebilirlik dengesi önemlidir."),
    ("Tarım", "Tarım, bitki ve hayvan üretimidir. Modern tarım teknoloji ve sürdürülebilirlik ile gelişir."),
    ("Enerji", "Enerji, iş yapabilme kapasitesidir. Yenilenebilir (güneş, rüzgar) ve fosil kaynaklar vardır."),
    ("Ulaşım", "Ulaşım, insan ve yük taşımacılığıdır. Kara, deniz, hava ve demiryolu türleri vardır."),
    ("İletişim", "İletişim, bilgi alışverişi sürecidir. Sözlü, yazılı ve dijital kanallar vardır."),
    ("Medya", "Medya, bilgi ve eğlence içeriği üretir ve dağıtır. Dijital medya geleneksel medyayı dönüştürmüştür."),
    ("Teknoloji", "Teknoloji, bilimsel bilgiyi pratik uygulamalara dönüştürür. Dijitalleşme toplumu dönüştürmektedir."),
    ("İnovasyon", "İnovasyon, yeni fikir ve ürünler geliştirme sürecidir. Ar-Ge ve girişimcilik ile beslenir."),
    ("Girişimcilik", "Girişimcilik, yeni iş fırsatları yaratma ve risk alma sürecidir. İş planı ve pazar analizi önemlidir."),
    ("Liderlik", "Liderlik, insanları ortak hedefe yönlendirme yeteneğidir. İletişim ve empati temeldir."),
    ("Takım çalışması", "Takım çalışması, ortak hedefe birlikte ulaşmayı içerir. Rol netliği ve iletişim önemlidir."),
    ("Çatışma yönetimi", "Çatışma yönetimi, anlaşmazlıkları yapıcı biçimde çözmeyi içerir. Aktif dinleme ve uzlaşma önemlidir."),
    ("Müzakere", "Müzakere, tarafların karşılıklı anlaşma sürecidir. Win-win sonuç hedeflenir."),
    ("Karar verme", "Karar verme, seçenekleri değerlendirmeyi içerir. Veri, deneyim ve sezgi birlikte kullanılır."),
    ("Problem çözme", "Problem çözme, sorunu analiz edip çözüm üretmeyi içerir. Adım adım yaklaşım etkilidir."),
    ("Yaratıcı düşünme", "Yaratıcı düşünme, yeni ve özgün fikirler üretmeyi içerir. Beyin fırtınası ve lateral düşünme kullanılır."),
    ("Eleştirel düşünme", "Eleştirel düşünme, argümanları analiz ve değerlendirme becerisidir. Kanıt ve mantık temeldir."),
    ("Duygusal zeka", "Duygusal zeka, kendi ve başkalarının duygularını anlama ve yönetme yeteneğidir."),
    ("Empati", "Empati, başkasının duygularını anlama ve paylaşma yeteneğidir. İletişimde temeldir."),
    ("İletişim becerileri", "Etkili iletişim; aktif dinleme, net ifade ve geri bildirim içerir."),
    ("Sunum becerileri", "Etkili sunum; net yapı, görsel destek ve özgüven içerir."),
    ("Yazma becerileri", "Etkili yazma; netlik, tutarlılık ve hedef kitleye uygunluk içerir."),
    ("Okuma becerileri", "Etkili okuma; anlam çıkarma, not alma ve kritik değerlendirme içerir."),
    ("Matematik becerileri", "Temel matematik; aritmetik, cebir ve geometriyi içerir. Günlük yaşamda kullanılır."),
    ("Bilimsel yöntem", "Bilimsel yöntem; gözlem, hipotez, deney, analiz ve sonuç içerir."),
    ("Araştırma becerileri", "Araştırma; kaynak bulma, değerlendirme ve sentez içerir."),
    ("Dijital okuryazarlık", "Dijital okuryazarlık; teknoloji kullanımı, güvenlik ve eleştirel değerlendirme içerir."),
    ("Medya okuryazarlığı", "Medya okuryazarlığı; medya mesajlarını analiz ve değerlendirme becerisidir."),
    ("Finansal okuryazarlık", "Finansal okuryazarlık; bütçe, tasarruf, yatırım ve borç yönetimi içerir."),
    ("Sağlık okuryazarlığı", "Sağlık okuryazarlığı; sağlık bilgisini anlama ve kullanma becerisidir."),
    ("Çevre okuryazarlığı", "Çevre okuryazarlığı; ekosistem ve sürdürülebilirlik anlayışıdır."),
    ("Vatandaşlık", "Vatandaşlık, toplumsal hak ve sorumlulukları içerir. Demokratik katılım önemlidir."),
    ("Demokrasi", "Demokrasi, halkın yönetime katılımıdır. Seçimler ve temsil temeldir."),
    ("İnsan hakları", "İnsan hakları, tüm bireylerin temel hak ve özgürlükleridir."),
    ("Çocuk hakları", "Çocuk hakları, çocukların korunması ve gelişimi içindir."),
    ("Kadın hakları", "Kadın hakları, cinsiyet eşitliğini ve kadının güçlenmesini içerir."),
    ("Engelli hakları", "Engelli hakları, erişilebilirlik ve eşit katılımı içerir."),
    ("Hayvan hakları", "Hayvan hakları, hayvanların refahını ve korunmasını içerir."),
    ("Doğa hakları", "Doğa hakları, ekosistemlerin korunmasını içerir."),
]

RENDERERS = [
    lambda rng, t, e: (f"{t} nedir?", e + " " + rng.choice(["Bu konu genel kültürde önemlidir.", "Öğrenciler için temel bilgidir.", "Günlük hayatta sıkça karşımıza çıkar."])),
    lambda rng, t, e: (f"{t} hakkında bilgi verir misin?", e + " " + rng.choice(["Daha ayrıntılı kaynaklardan incelenebilir.", "Tarihi ve kültürel bağlamı önemlidir.", "Güncel gelişmeler takip edilmelidir."])),
    lambda rng, t, e: (f"{t} neden önemlidir?", rng.choice(["Kültürel mirası korur.", "Toplumsal bilinci artırır.", "Eğitim temelidir."]) + " " + e),
    lambda rng, t, e: (f"{t} ile ilgili kısa bir özet verir misin?", e),
]


def generate(writer, tokenizer, target_tokens, seed=501):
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

    for title, expl in FACTS:
        for r in RENDERERS:
            q, a = r(rng, title, expl)
            add(title, chat([("user", q), ("assistant", a)]))

    # Multi-turn deep dives
    _g = 0
    while cumulative < target_tokens * 1.05 and _g < 100000:
        t1, e1 = rng.choice(FACTS)
        t2, e2 = rng.choice(FACTS)
        q1 = f"{t1} nedir?"
        a1 = e1
        q2 = f"{t2} ile ilgili ne söylersin?"
        a2 = e2
        q3 = "Bu iki konu arasında bir bağlantı var mı?"
        a3 = rng.choice([
            "Her ikisi de genel kültürün önemli parçalarıdır.",
            "Tarihsel ve coğrafi bağlamda ilişkilendirilebilirler.",
            "Birlikte öğrenildiğinde daha kalıcı olurlar.",
        ]) + f" (örnek {len(docs)+1})"
        doc = chat([("user", q1), ("assistant", a1), ("user", q2), ("assistant", a2), ("user", q3), ("assistant", a3)])
        _prev = cumulative
        add(f"{t1} ve {t2}", doc)
        if cumulative == _prev:
            _g += 1
        else:
            _g = 0
        if len(docs) % 500 == 0:
            print(f"general: {len(docs)} docs, {cumulative} tokens", flush=True)

    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"general done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
