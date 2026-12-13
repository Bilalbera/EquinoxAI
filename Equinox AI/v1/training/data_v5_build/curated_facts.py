"""Curated fact content for the V5 clean dataset build.

Every entry here is authored for this project from widely known, stable
reference facts (geography, science, computing). No statistics, quotes or
citations are invented. Entries that cannot be checked mechanically carry
``verification="authored"`` in the built dataset and are listed in the report.

Structure: ``ITEMS`` is a list of dicts with keys
    topic   -- fine grained split group (near-duplicates share a topic)
    q       -- user question (Turkish)
    a       -- assistant answer (Turkish)
"""

# ---------------------------------------------------------------- geography
COUNTRY_CAPITALS = {
    "Türkiye": "Ankara",
    "Almanya": "Berlin",
    "Fransa": "Paris",
    "İtalya": "Roma",
    "İspanya": "Madrid",
    "Portekiz": "Lizbon",
    "Yunanistan": "Atina",
    "Bulgaristan": "Sofya",
    "Romanya": "Bükreş",
    "Macaristan": "Budapeşte",
    "Avusturya": "Viyana",
    "İsviçre": "Bern",
    "Hollanda": "Amsterdam",
    "Belçika": "Brüksel",
    "Danimarka": "Kopenhag",
    "İsveç": "Stockholm",
    "Norveç": "Oslo",
    "Finlandiya": "Helsinki",
    "Polonya": "Varşova",
    "Çekya": "Prag",
    "Slovakya": "Bratislava",
    "Sırbistan": "Belgrad",
    "Hırvatistan": "Zagreb",
    "Arnavutluk": "Tiran",
    "Ukrayna": "Kiev",
    "Rusya": "Moskova",
    "Gürcistan": "Tiflis",
    "Azerbaycan": "Bakü",
    "Ermenistan": "Erivan",
    "İran": "Tahran",
    "Irak": "Bağdat",
    "Suriye": "Şam",
    "Lübnan": "Beyrut",
    "Ürdün": "Amman",
    "Suudi Arabistan": "Riyad",
    "Mısır": "Kahire",
    "Fas": "Rabat",
    "Cezayir": "Cezayir",
    "Tunus": "Tunus",
    "Libya": "Trablus",
    "Hindistan": "Yeni Delhi",
    "Pakistan": "İslamabad",
    "Afganistan": "Kabil",
    "Çin": "Pekin",
    "Japonya": "Tokyo",
    "Güney Kore": "Seul",
    "Tayland": "Bangkok",
    "Vietnam": "Hanoi",
    "Endonezya": "Cakarta",
    "Malezya": "Kuala Lumpur",
    "Avustralya": "Kanberra",
    "Yeni Zelanda": "Wellington",
    "Kanada": "Ottava",
    "Amerika Birleşik Devletleri": "Washington",
    "Meksika": "Meksiko",
    "Brezilya": "Brazilya",
    "Arjantin": "Buenos Aires",
    "Şili": "Santiago",
    "Peru": "Lima",
    "Kolombiya": "Bogota",
    "Kenya": "Nairobi",
    "Etiyopya": "Addis Ababa",
    "Nijerya": "Abuja",
    "Güney Afrika": "Pretoria",
}

# ---------------------------------------------------------------- elements
ELEMENT_SYMBOLS = {
    "Hidrojen": "H", "Helyum": "He", "Karbon": "C", "Azot": "N",
    "Oksijen": "O", "Sodyum": "Na", "Magnezyum": "Mg", "Alüminyum": "Al",
    "Silisyum": "Si", "Fosfor": "P", "Kükürt": "S", "Klor": "Cl",
    "Potasyum": "K", "Kalsiyum": "Ca", "Demir": "Fe", "Bakır": "Cu",
    "Çinko": "Zn", "Gümüş": "Ag", "Kalay": "Sn", "İyot": "I",
    "Altın": "Au", "Cıva": "Hg", "Kurşun": "Pb", "Uranyum": "U",
}

# ---------------------------------------------------------------- planets
PLANETS = [
    ("Merkür", "Güneş'e en yakın gezegendir ve yüzeyi kraterlerle kaplıdır."),
    ("Venüs", "Güneş Sistemi'nin en sıcak gezegenidir; yoğun karbondioksit atmosferi ısıyı tutar."),
    ("Dünya", "Üzerinde sıvı su bulunduğu bilinen tek gezegendir."),
    ("Mars", "Yüzeyindeki demir oksit nedeniyle kızıl görünür; iki uydusu vardır."),
    ("Jüpiter", "Güneş Sistemi'nin en büyük gezegenidir ve Büyük Kırmızı Leke adlı fırtınaya sahiptir."),
    ("Satürn", "Belirgin halka sistemiyle tanınır; yoğunluğu sudan küçüktür."),
    ("Uranüs", "Yan yatmış eksen eğikliğiyle bilinir; atmosferinde metan bulunur."),
    ("Neptün", "Güneş'ten en uzak gezegendir ve en güçlü rüzgârlara sahiptir."),
]

# ---------------------------------------------------------------- units
UNIT_FACTS = [
    ("1 kilometre kaç metredir?", "1 kilometre 1000 metredir."),
    ("1 metre kaç santimetredir?", "1 metre 100 santimetredir."),
    ("1 kilogram kaç gramdır?", "1 kilogram 1000 gramdır."),
    ("1 ton kaç kilogramdır?", "1 ton 1000 kilogramdır."),
    ("1 saat kaç dakikadır?", "1 saat 60 dakikadır."),
    ("1 dakika kaç saniyedir?", "1 dakika 60 saniyedir."),
    ("1 gün kaç saattir?", "1 gün 24 saattir."),
    ("1 litre kaç mililitredir?", "1 litre 1000 mililitredir."),
    ("1 byte kaç bittir?", "1 byte 8 bittir."),
    ("1 kilobyte kaç bytedır?", "1 kilobyte 1024 bytedır."),
    ("1 megabyte kaç kilobyte'tır?", "1 megabyte 1024 kilobyte'tır."),
    ("1 gigabyte kaç megabyte'tır?", "1 gigabyte 1024 megabyte'tır."),
    ("1 hektar kaç metrekaredir?", "1 hektar 10.000 metrekaredir."),
    ("1 kilometre kaç milimetredir?", "1 kilometre 1.000.000 milimetredir."),
    ("Bir üçgenin iç açıları toplamı kaç derecedir?", "Bir üçgenin iç açıları toplamı 180 derecedir."),
    ("Bir dörtgenin iç açıları toplamı kaç derecedir?", "Bir dörtgenin iç açıları toplamı 360 derecedir."),
    ("Bir dik açı kaç derecedir?", "Bir dik açı 90 derecedir."),
    ("Bir tam açı kaç derecedir?", "Bir tam açı 360 derecedir."),
]

# ---------------------------------------------------------------- general knowledge
GENERAL_ITEMS = [
    # geography
    ("gk-geography", "Dünyanın en büyük okyanusu hangisidir?", "Dünyanın en büyük okyanusu Büyük Okyanus'tur."),
    ("gk-geography", "Dünyanın en uzun nehri hangisidir?", "Dünyanın en uzun nehri Nil Nehri'dir."),
    ("gk-geography", "Dünyanın en yüksek dağı hangisidir?", "Dünyanın en yüksek dağı Everest'tir."),
    ("gk-geography", "Türkiye'nin en uzun nehri hangisidir?", "Türkiye'nin en uzun nehri Kızılırmak'tır."),
    ("gk-geography", "Türkiye'nin en büyük gölü hangisidir?", "Türkiye'nin en büyük gölü Van Gölü'dür."),
    ("gk-geography", "Türkiye'nin en yüksek dağı hangisidir?", "Türkiye'nin en yüksek dağı Ağrı Dağı'dır."),
    ("gk-geography", "Türkiye kaç coğrafi bölgeye ayrılır?", "Türkiye 7 coğrafi bölgeye ayrılır: Marmara, Ege, Akdeniz, İç Anadolu, Karadeniz, Doğu Anadolu ve Güneydoğu Anadolu."),
    ("gk-geography", "İstanbul hangi iki kıta arasında yer alır?", "İstanbul, Avrupa ve Asya kıtaları arasında yer alır."),
    ("gk-geography", "Türkiye'nin en kalabalık şehri hangisidir?", "Türkiye'nin en kalabalık şehri İstanbul'dur."),
    ("gk-geography", "Türkiye'nin başkenti neresidir?", "Türkiye'nin başkenti Ankara'dır."),
    ("gk-geography", "Ankara hangi coğrafi bölgede yer alır?", "Ankara, İç Anadolu Bölgesi'nde yer alır."),
    ("gk-geography", "Türkiye'nin en büyük adası hangisidir?", "Türkiye'nin en büyük adası Gökçeada'dır."),
    ("gk-geography", "Akdeniz'e kıyısı olan ülkelerden üçünü say.", "Akdeniz'e kıyısı olan ülkeler arasında Türkiye, Yunanistan, İtalya, İspanya, Fransa, Mısır ve Fas bulunur."),
    ("gk-geography", "Dünyanın en büyük çölü hangisidir?", "Dünyanın en büyük sıcak çölü Sahra'dır."),
    ("gk-geography", "Dünyanın en büyük adası hangisidir?", "Dünyanın en büyük adası Grönland'dır."),
    ("gk-geography", "Dünyanın en derin noktası neresidir?", "Dünyanın en derin noktası Büyük Okyanus'taki Mariana Çukuru'dur."),
    # history
    ("gk-history", "Türkiye Cumhuriyeti hangi yıl kuruldu?", "Türkiye Cumhuriyeti 29 Ekim 1923'te kuruldu."),
    ("gk-history", "Türkiye Cumhuriyeti'nin kurucusu kimdir?", "Türkiye Cumhuriyeti'nin kurucusu Mustafa Kemal Atatürk'tür."),
    ("gk-history", "İkinci Dünya Savaşı hangi yıllar arasında sürdü?", "İkinci Dünya Savaşı 1939 ile 1945 yılları arasında sürdü."),
    ("gk-history", "Birinci Dünya Savaşı hangi yıl başladı?", "Birinci Dünya Savaşı 1914 yılında başladı."),
    ("gk-history", "İstanbul'un fethi hangi yılda gerçekleşti?", "İstanbul'un fethi 1453 yılında gerçekleşti."),
    ("gk-history", "Osmanlı Devleti'nin kurucusu kimdir?", "Osmanlı Devleti'nin kurucusu Osman Bey'dir."),
    ("gk-history", "Yazının bulunuşu hangi uygarlıkla ilişkilendirilir?", "Yazının ilk biçimleri Sümerler tarafından kullanıldı."),
    ("gk-history", "Magna Carta hangi ülkede imzalandı?", "Magna Carta 1215 yılında İngiltere'de imzalandı."),
    ("gk-history", "Fransız Devrimi hangi yıl başladı?", "Fransız Devrimi 1789 yılında başladı."),
    ("gk-history", "Ay'a ilk ayak basan insan kimdir?", "Ay'a ilk ayak basan insan Neil Armstrong'dur."),
    # culture / language
    ("gk-culture", "Türkçe hangi dil ailesine aittir?", "Türkçe, Ural-Altay dilleri içinde Altay koluna bağlı Türk dilleri grubundadır."),
    ("gk-culture", "Türk alfabesinde kaç harf vardır?", "Türk alfabesinde 29 harf vardır."),
    ("gk-culture", "Türkçede kaç ünlü harf vardır?", "Türkçede 8 ünlü harf vardır: a, e, ı, i, o, ö, u, ü."),
    ("gk-culture", "Nobel Ödülü hangi alanlarda verilir?", "Nobel Ödülleri fizik, kimya, fizyoloji veya tıp, edebiyat, barış ve ekonomi alanlarında verilir."),
    ("gk-culture", "Dünyanın en çok konuşulan ana dili hangisidir?", "Ana dili konuşucu sayısına göre dünyanın en çok konuşulan dili Çince'dir."),
    ("gk-culture", "Klasik müzikte senfoni nedir?", "Senfoni, genellikle dört bölümden oluşan ve orkestra için yazılan büyük ölçekli bir müzik eseridir."),
    ("gk-culture", "Rönesans hangi ülkede başladı?", "Rönesans İtalya'da başladı."),
    ("gk-culture", "Tiyatroda monolog ne demektir?", "Monolog, tek bir karakterin sahnede uzun bir konuşma yapmasıdır."),
    # everyday knowledge
    ("gk-daily", "Bir yılda kaç ay vardır?", "Bir yılda 12 ay vardır."),
    ("gk-daily", "Bir yılda kaç gün vardır?", "Normal bir yılda 365 gün, artık yılda 366 gün vardır."),
    ("gk-daily", "Şubat ayı artık yıllarda kaç gün olur?", "Şubat ayı artık yıllarda 29 gün olur."),
    ("gk-daily", "Haftanın kaç günü vardır?", "Bir haftada 7 gün vardır."),
    ("gk-daily", "Trafikte kırmızı ışık ne anlama gelir?", "Kırmızı ışık durmayı gerektirir."),
    ("gk-daily", "Su deniz seviyesinde kaç derecede kaynar?", "Su deniz seviyesinde 100 santigrat derecede kaynar."),
    ("gk-daily", "Su kaç derecede donar?", "Su 0 santigrat derecede donar."),
    ("gk-daily", "İnsan vücudunun normal sıcaklığı kaç derecedir?", "İnsan vücudunun normal sıcaklığı yaklaşık 36,5 ile 37 santigrat derece arasındadır."),
    ("gk-daily", "Bir satranç tahtasında kaç kare vardır?", "Bir satranç tahtasında 64 kare vardır."),
    ("gk-daily", "Bir futbol takımı sahada kaç oyuncuyla oynar?", "Bir futbol takımı sahada 11 oyuncuyla oynar."),
]

# ---------------------------------------------------------------- science
SCIENCE_ITEMS = [
    ("sci-physics", "Newton'un birinci hareket yasası ne der?", "Bir cisme net kuvvet etki etmiyorsa cisim durur ya da sabit hızla hareketine devam eder."),
    ("sci-physics", "Newton'un ikinci hareket yasası ne der?", "Bir cisme etki eden net kuvvet, kütlesi ile ivmesinin çarpımına eşittir: F = m·a."),
    ("sci-physics", "Newton'un üçüncü hareket yasası ne der?", "Her etkiye eşit büyüklükte ve zıt yönde bir tepki vardır."),
    ("sci-physics", "Yerçekimi nedir?", "Yerçekimi, kütlesi olan cisimlerin birbirini çekmesidir. Dünya'da serbest düşme ivmesi yaklaşık 9,8 m/s²'dir."),
    ("sci-physics", "Işık boşlukta hangi hızla yayılır?", "Işık boşlukta saniyede yaklaşık 299.792 kilometre hızla yayılır."),
    ("sci-physics", "Ses boşlukta yayılır mı?", "Hayır. Sesin yayılması için maddesel bir ortam gerekir; boşlukta yayılmaz."),
    ("sci-physics", "Elektrik akımı nedir?", "Elektrik akımı, yüklü parçacıkların bir iletken boyunca yönlü hareketidir."),
    ("sci-physics", "Ohm yasası nedir?", "Ohm yasası bir iletkende gerilim, akım ve direnç arasındaki ilişkiyi tanımlar: V = I·R."),
    ("sci-physics", "Enerjinin korunumu ilkesi ne der?", "Enerji yoktan var olmaz, vardan yok olmaz; yalnızca bir biçimden başka bir biçime dönüşür."),
    ("sci-physics", "Kütle ile ağırlık arasındaki fark nedir?", "Kütle madde miktarıdır ve değişmez; ağırlık kütleye etki eden yerçekimi kuvvetidir ve yere göre değişir."),
    ("sci-physics", "Yoğunluk nasıl hesaplanır?", "Yoğunluk, kütlenin hacme bölünmesiyle hesaplanır: d = m / V."),
    ("sci-physics", "Bir elektrik devresinde seri bağlantı ne demektir?", "Seri bağlantıda bileşenler tek bir yol üzerinde art arda bağlanır; akım her bileşende aynıdır."),
    ("sci-chemistry", "Suyun kimyasal formülü nedir?", "Suyun kimyasal formülü H₂O'dur."),
    ("sci-chemistry", "Karbondioksitin kimyasal formülü nedir?", "Karbondioksitin kimyasal formülü CO₂'dir."),
    ("sci-chemistry", "Tuzun yaygın adıyla bilinen bileşiğin formülü nedir?", "Yemek tuzu sodyum klorürdür ve formülü NaCl'dir."),
    ("sci-chemistry", "Amonyağın formülü nedir?", "Amonyağın formülü NH₃'tür."),
    ("sci-chemistry", "Asit ile bazı karıştırınca ne olur?", "Asit ile baz birbirini nötralize eder; genellikle tuz ve su oluşur."),
    ("sci-chemistry", "pH ölçeği neyi gösterir?", "pH ölçeği bir çözeltinin asitlik veya bazlık derecesini gösterir. 7 nötrdür; 7'den küçük değerler asidik, büyük değerler baziktir."),
    ("sci-chemistry", "Periyodik tabloda atomlar neye göre sıralanır?", "Periyodik tabloda elementler artan atom numarasına, yani proton sayısına göre sıralanır."),
    ("sci-chemistry", "Kimyasal tepkimede kütle korunur mu?", "Evet. Kapalı bir sistemde tepkimeye giren maddelerin toplam kütlesi ürünlerin toplam kütlesine eşittir."),
    ("sci-chemistry", "Molekül nedir?", "Molekül, iki veya daha fazla atomun kimyasal bağlarla bir araya gelmesiyle oluşan taneciktir."),
    ("sci-chemistry", "Oksijenin atmosferdeki yaklaşık oranı nedir?", "Kuru havanın hacimce yaklaşık %21'i oksijendir."),
    ("sci-chemistry", "Altının kimyasal sembolü nedir?", "Altının kimyasal sembolü Au'dur."),
    ("sci-biology", "Hücre nedir?", "Hücre, canlıların yapısal ve işlevsel en küçük birimidir."),
    ("sci-biology", "Fotosentez nedir?", "Fotosentez, bitkilerin ışık enerjisiyle karbondioksit ve suyu şekere ve oksijene dönüştürdüğü süreçtir."),
    ("sci-biology", "DNA'nın görevi nedir?", "DNA, kalıtım bilgisini taşır ve protein üretimi için gerekli bilgiyi saklar."),
    ("sci-biology", "İnsan vücudunda kaç kromozom vardır?", "İnsan vücut hücrelerinde 46 kromozom bulunur."),
    ("sci-biology", "Kanı oluşturan hücrelerden biri hangisidir?", "Kan, alyuvar, akyuvar ve trombositlerden oluşur."),
    ("sci-biology", "Solunum sisteminin temel görevi nedir?", "Solunum sistemi oksijen alışverişini sağlar: oksijen alınır, karbondioksit verilir."),
    ("sci-biology", "Virüs nedir?", "Virüs, tek başına çoğalamayan ve çoğalmak için bir konak hücreye ihtiyaç duyan çok küçük bir bulaşıcı taneciktir."),
    ("sci-biology", "Bakteri ile virüs arasındaki temel fark nedir?", "Bakteriler canlı hücrelerdir ve kendi başlarına çoğalabilir; virüsler hücresel yapıya sahip değildir ve konak hücreye ihtiyaç duyar."),
    ("sci-biology", "Bağışıklık sistemi ne yapar?", "Bağışıklık sistemi vücudu hastalık yapan etkenlere karşı savunur."),
    ("sci-biology", "Mitoz ile mayoz arasındaki fark nedir?", "Mitozda bir hücreden iki özdeş hücre oluşur; mayozda kromozom sayısı yarıya inen dört hücre oluşur."),
    ("sci-biology", "İnsan kalbi kaç odacıklıdır?", "İnsan kalbi dört odacıklıdır: iki kulakçık ve iki karıncık."),
    ("sci-tech", "Yapay zekâ nedir?", "Yapay zekâ, bilgisayar sistemlerinin öğrenme, çıkarım yapma ve karar verme gibi insana özgü sayılan görevleri yerine getirmesini sağlayan alandır."),
    ("sci-tech", "Makine öğrenmesi nedir?", "Makine öğrenmesi, bir sistemin açık kurallar yerine veriden örüntü öğrenerek görevleri iyileştirmesini sağlayan yöntemler bütünüdür."),
    ("sci-tech", "Sinir ağı nedir?", "Sinir ağı, katmanlar hâlinde düzenlenmiş ve birbirine bağlı yapay nöronlardan oluşan bir makine öğrenmesi modelidir."),
    ("sci-tech", "Veritabanı nedir?", "Veritabanı, verilerin düzenli biçimde saklandığı ve sorgulanabildiği sistemdir."),
    ("sci-tech", "İnternet nasıl çalışır?", "İnternet, birbirine bağlı bilgisayar ağlarının ortak protokollerle veri alışverişi yapmasıyla çalışır."),
    ("sci-tech", "IP adresi nedir?", "IP adresi, bir ağdaki cihazı tanımlayan sayısal adrestir."),
    ("sci-tech", "DNS ne işe yarar?", "DNS, alan adlarını IP adreslerine çevirir."),
    ("sci-tech", "HTTP ile HTTPS arasındaki fark nedir?", "HTTPS, HTTP trafiğinin şifrelenmiş biçimidir; veri aktarımı TLS ile korunur."),
    ("sci-tech", "Bulut bilişim nedir?", "Bulut bilişim, hesaplama ve depolama kaynaklarının internet üzerinden hizmet olarak sunulmasıdır."),
    ("sci-tech", "Açık kaynak yazılım ne demektir?", "Açık kaynak yazılım, kaynak kodunun incelenebildiği, değiştirilebildiği ve genellikle yeniden dağıtılabildiği yazılımdır."),
]

# ---------------------------------------------------------------- technical explanations
TECHNICAL_ITEMS = [
    ("tech-programming", "Değişken nedir?", "Değişken, bir programda değer saklamak için kullanılan adlandırılmış bir bellek konumudur. Değeri okunabilir ve genellikle değiştirilebilir."),
    ("tech-programming", "Fonksiyon nedir?", "Fonksiyon, belirli bir işi yapan ve gerektiğinde yeniden çağrılabilen kod bloğudur. Girdi alır, işler ve sonuç döndürebilir."),
    ("tech-programming", "Döngü nedir?", "Döngü, bir kod bloğunun belirli bir koşul sağlandığı sürece veya belirli sayıda tekrar çalıştırılmasını sağlayan yapıdır."),
    ("tech-programming", "Koşul ifadesi nedir?", "Koşul ifadesi, bir ifadenin doğru ya da yanlış olmasına göre farklı kod dallarının çalıştırılmasını sağlar."),
    ("tech-programming", "Dizi nedir?", "Dizi, aynı türden birden çok değeri sıralı biçimde saklayan veri yapısıdır. Elemanlara indeksle erişilir."),
    ("tech-programming", "Nesne yönelimli programlama nedir?", "Nesne yönelimli programlama, veriyi ve o veri üzerinde çalışan işlevleri sınıf ve nesne adı verilen birimlerde toplayan yaklaşımdır."),
    ("tech-programming", "Sınıf ile nesne arasındaki fark nedir?", "Sınıf bir şablondur; nesne o şablondan üretilen ve kendi durumunu taşıyan örnektir."),
    ("tech-programming", "Kalıtım nedir?", "Kalıtım, bir sınıfın başka bir sınıfın özelliklerini ve davranışlarını devralmasını sağlayan mekanizmadır."),
    ("tech-programming", "Kapsülleme nedir?", "Kapsülleme, bir nesnenin iç durumunu dışarıdan doğrudan erişime kapatıp yalnızca tanımlı arayüz üzerinden erişim sunmaktır."),
    ("tech-programming", "Özyineleme nedir?", "Özyineleme, bir fonksiyonun kendisini çağırarak problemi daha küçük alt problemlere bölmesidir. Her özyinelemede bir taban durumu gerekir."),
    ("tech-programming", "Algoritma nedir?", "Algoritma, bir problemi çözmek için izlenen sonlu ve açık adımlar dizisidir."),
    ("tech-programming", "Zaman karmaşıklığı nedir?", "Zaman karmaşıklığı, bir algoritmanın çalışma süresinin girdi boyutuyla nasıl büyüdüğünü gösteren ölçüdür."),
    ("tech-programming", "Bellek sızıntısı nedir?", "Bellek sızıntısı, ayrılmış belleğin işi bitince serbest bırakılmaması ve zamanla tükenmesidir."),
    ("tech-programming", "Hata ayıklama nedir?", "Hata ayıklama, bir programdaki hatanın nedenini bulma ve giderme sürecidir."),
    ("tech-programming", "Sürüm kontrolü nedir?", "Sürüm kontrolü, dosya değişikliklerini izleyen ve gerektiğinde eski sürümlere dönmeyi sağlayan sistemdir."),
    ("tech-programming", "API nedir?", "API, iki yazılımın birbirleriyle konuşmasını sağlayan tanımlı arayüzdür."),
    ("tech-programming", "JSON nedir?", "JSON, veriyi anahtar-değer çiftleri ve listeler hâlinde saklayan, metin tabanlı bir veri biçimidir."),
    ("tech-programming", "Derleyici ile yorumlayıcı arasındaki fark nedir?", "Derleyici kodu çalıştırmadan önce makine koduna çevirir; yorumlayıcı kodu satır satır çalıştırır."),
    ("tech-programming", "Asenkron programlama nedir?", "Asenkron programlama, uzun süren bir işin bitmesini beklemeden başka işlerin sürdürülmesini sağlar; sonuç hazır olduğunda işlenir."),
    ("tech-programming", "Test nedir?", "Test, bir kod parçasının beklenen davranışı verip vermediğini otomatik olarak kontrol eden koddur."),
    ("tech-data", "Veri ön işleme nedir?", "Veri ön işleme, ham veriyi temizleme, dönüştürme ve modele uygun biçime getirme adımlarının tümüdür."),
    ("tech-data", "Normalizasyon nedir?", "Normalizasyon, değerleri ortak bir ölçeğe taşır; örneğin tüm sayıları 0 ile 1 arasına sıkıştırır."),
    ("tech-data", "Aşırı öğrenme nedir?", "Aşırı öğrenme, modelin eğitim verisini ezberleyip yeni veride kötü performans göstermesidir."),
    ("tech-data", "Eğitim, doğrulama ve test kümesi nedir?", "Eğitim kümesi modeli öğretir, doğrulama kümesi ayarları seçer, test kümesi ise son performansı ölçer."),
    ("tech-data", "Veri sızıntısı nedir?", "Veri sızıntısı, test veya doğrulama bilgisinin eğitim verisine karışması ve ölçümü yanıltmasıdır."),
    ("tech-data", "Sınıflandırma ile regresyon arasındaki fark nedir?", "Sınıflandırma ayrık etiketler üretir; regresyon sürekli sayısal değer üretir."),
    ("tech-data", "Özellik nedir?", "Özellik, bir gözlemi tanımlayan ve modelin kullandığı ölçülebilir niteliktir."),
    ("tech-data", "Kayıp fonksiyonu nedir?", "Kayıp fonksiyonu, modelin tahmini ile gerçek değer arasındaki farkı sayıya çevirir; eğitim bu sayıyı azaltır."),
    ("tech-data", "Gradyan inişi nedir?", "Gradyan inişi, kaybı azaltmak için parametreleri kaybın türevinin ters yönünde adım adım güncelleyen yöntemdir."),
    ("tech-data", "Öğrenme oranı nedir?", "Öğrenme oranı, her güncellemede parametrelerin ne kadar değişeceğini belirleyen katsayıdır."),
    ("tech-data", "Yığın boyutu nedir?", "Yığın boyutu, tek bir güncellemede kullanılan örnek sayısıdır."),
    ("tech-data", "Gömme nedir?", "Gömme, ayrık öğeleri anlam ilişkilerini koruyan yoğun sayı vektörlerine çevirir."),
    ("tech-data", "Dikkat mekanizması nedir?", "Dikkat mekanizması, bir çıktı üretilirken girdinin hangi bölümlerine daha çok ağırlık verileceğini öğrenir."),
    ("tech-systems", "İşletim sistemi nedir?", "İşletim sistemi, donanımı yöneten ve programlara ortak hizmetler sunan temel yazılımdır."),
    ("tech-systems", "Süreç ile iş parçacığı arasındaki fark nedir?", "Süreç kendi bellek alanına sahiptir; iş parçacığı aynı süreç içinde belleği paylaşır."),
    ("tech-systems", "Önbellek nedir?", "Önbellek, sık kullanılan veriyi daha hızlı erişilebilen bir yerde tutan ara bellektir."),
    ("tech-systems", "Sanal bellek nedir?", "Sanal bellek, fiziksel bellekten bağımsız bir adres alanı sunar; işletim sistemi disk ile bellek arasında sayfa taşır."),
    ("tech-systems", "Şifreleme nedir?", "Şifreleme, veriyi yalnızca anahtarı olan tarafların okuyabileceği biçime dönüştürür."),
    ("tech-systems", "Simetrik ile asimetrik şifreleme arasındaki fark nedir?", "Simetrik şifrelemede aynı anahtar kullanılır; asimetrik şifrelemede açık ve özel anahtar çifti kullanılır."),
    ("tech-systems", "Özet fonksiyonu nedir?", "Özet fonksiyonu, girdiyi sabit uzunlukta bir değere çevirir; aynı girdi her zaman aynı özeti verir."),
    ("tech-systems", "Yük dengeleme nedir?", "Yük dengeleme, gelen istekleri birden çok sunucuya dağıtarak yanıt süresini ve dayanıklılığı iyileştirir."),
    ("tech-systems", "Konteyner nedir?", "Konteyner, bir uygulamayı bağımlılıklarıyla birlikte paketleyen ve izole biçimde çalıştıran hafif bir birimdir."),
    ("tech-systems", "Sürekli entegrasyon nedir?", "Sürekli entegrasyon, kod değişikliklerinin düzenli olarak birleştirilip otomatik derleme ve testlerden geçirilmesidir."),
]

ITEMS = []
for _topic, _q, _a in GENERAL_ITEMS:
    ITEMS.append({"category": "general_knowledge", "topic": _topic, "q": _q, "a": _a})
for _topic, _q, _a in SCIENCE_ITEMS:
    ITEMS.append({"category": "science_technology", "topic": _topic, "q": _q, "a": _a})
for _topic, _q, _a in TECHNICAL_ITEMS:
    ITEMS.append({"category": "technical_explanations", "topic": _topic, "q": _q, "a": _a})

for _country, _capital in COUNTRY_CAPITALS.items():
    ITEMS.append({
        "category": "general_knowledge",
        "topic": "gk-capitals",
        "q": f"{_country} ülkesinin başkenti neresidir?",
        "a": f"{_country} ülkesinin başkenti {_capital}'dır.",
    })

for _name, _symbol in ELEMENT_SYMBOLS.items():
    ITEMS.append({
        "category": "general_knowledge",
        "topic": "gk-elements",
        "q": f"{_name} elementinin kimyasal sembolü nedir?",
        "a": f"{_name} elementinin kimyasal sembolü {_symbol}'dir.",
    })

for _planet, _fact in PLANETS:
    ITEMS.append({
        "category": "science_technology",
        "topic": "sci-planets",
        "q": f"{_planet} gezegeni hakkında kısa bilgi ver.",
        "a": f"{_planet}: {_fact}",
    })

for _q, _a in UNIT_FACTS:
    ITEMS.append({"category": "general_knowledge", "topic": "gk-units", "q": _q, "a": _a})
