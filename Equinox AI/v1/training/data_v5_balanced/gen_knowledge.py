"""General knowledge records: history, geography, culture, art, literature,
technology, astronomy, nature, animals, economy, daily life and education.

Factual entries are stable, widely documented facts. No invented sources are
claimed; provenance is the project itself.
"""

from common import make_record

RECORDS = []


def add(family, subtopic, user, answer):
    RECORDS.append(make_record(
        "general_knowledge", family,
        [("user", user), ("assistant", answer)], subtopic,
        origin="authored", verification="manual-review",
    ))


CURATED = [
    # coğrafya
    ("gk-cografya", "coğrafya", "Türkiye'nin başkenti neresidir?", "Türkiye'nin başkenti Ankara'dır."),
    ("gk-cografya", "coğrafya", "Türkiye'nin en kalabalık ili hangisidir?", "Türkiye'nin en kalabalık ili İstanbul'dur."),
    ("gk-cografya", "coğrafya", "Türkiye'nin en yüksek dağı hangisidir?", "Türkiye'nin en yüksek dağı Ağrı Dağı'dır."),
    ("gk-cografya", "coğrafya", "Türkiye'nin en büyük gölü hangisidir?", "Türkiye'nin en büyük gölü Van Gölü'dür."),
    ("gk-cografya", "coğrafya", "Türkiye'nin en uzun nehri hangisidir?", "Türkiye sınırları içindeki en uzun nehir Kızılırmak'tır."),
    ("gk-cografya", "coğrafya", "Türkiye kaç coğrafi bölgeye ayrılır?", "Türkiye yedi coğrafi bölgeye ayrılır: Marmara, Ege, Akdeniz, İç Anadolu, Karadeniz, Doğu Anadolu ve Güneydoğu Anadolu."),
    ("gk-cografya", "coğrafya", "Türkiye hangi kıtalarda toprağa sahiptir?", "Türkiye hem Asya hem Avrupa kıtasında toprağa sahiptir."),
    ("gk-cografya", "coğrafya", "İstanbul Boğazı hangi iki denizi bağlar?", "İstanbul Boğazı Karadeniz ile Marmara Denizi'ni bağlar."),
    ("gk-cografya", "coğrafya", "Çanakkale Boğazı hangi iki denizi bağlar?", "Çanakkale Boğazı Ege Denizi ile Marmara Denizi'ni bağlar."),
    ("gk-cografya", "coğrafya", "Kapadokya hangi illeri kapsar?", "Kapadokya ağırlıklı olarak Nevşehir, Kayseri, Aksaray ve Niğde illerini kapsar."),
    ("gk-cografya", "coğrafya", "Pamukkale hangi ilimizdedir?", "Pamukkale Denizli ilindedir."),
    ("gk-cografya", "coğrafya", "Göbeklitepe hangi ilimizdedir?", "Göbeklitepe Şanlıurfa ilindedir."),
    ("gk-cografya", "coğrafya", "Dünyanın en büyük okyanusu hangisidir?", "Dünyanın en büyük okyanusu Büyük Okyanus'tur (Pasifik)."),
    ("gk-cografya", "coğrafya", "Dünyanın en uzun nehri hangisidir?", "Genel kabul gören ölçümlere göre dünyanın en uzun nehri Nil Nehri'dir."),
    ("gk-cografya", "coğrafya", "Dünyanın en yüksek dağı hangisidir?", "Dünyanın deniz seviyesinden en yüksek dağı Everest'tir."),
    ("gk-cografya", "coğrafya", "En büyük kıta hangisidir?", "Yüzölçümü bakımından en büyük kıta Asya'dır."),
    ("gk-cografya", "coğrafya", "En küçük kıta hangisidir?", "En küçük kıta Avustralya'dır."),
    ("gk-cografya", "coğrafya", "Sahra Çölü hangi kıtadadır?", "Sahra Çölü Afrika kıtasının kuzeyinde yer alır."),
    ("gk-cografya", "coğrafya", "Amazon yağmur ormanları hangi kıtadadır?", "Amazon yağmur ormanları Güney Amerika kıtasındadır."),
    ("gk-cografya", "coğrafya", "Süveyş Kanalı hangi iki denizi bağlar?", "Süveyş Kanalı Akdeniz ile Kızıldeniz'i bağlar."),
    ("gk-cografya", "coğrafya", "Panama Kanalı hangi iki okyanusu bağlar?", "Panama Kanalı Atlas Okyanusu ile Büyük Okyanus'u bağlar."),
    ("gk-cografya", "coğrafya", "Türkiye'nin yüzölçümü yaklaşık kaç kilometrekaredir?", "Türkiye'nin yüzölçümü yaklaşık 783 bin 562 kilometrekaredir."),
    ("gk-cografya", "coğrafya", "Dünyanın en kalabalık ülkesi hangisidir?", "2023 sonrası verilere göre dünyanın en kalabalık ülkesi Hindistan'dır."),
    ("gk-cografya", "coğrafya", "Dünyanın en küçük ülkesi hangisidir?", "Yüzölçümü bakımından dünyanın en küçük ülkesi Vatikan'dır."),
    ("gk-cografya", "coğrafya", "Denize kıyısı olmayan ülkelere üç örnek ver.", "Nepal, Bolivya ve Çad denize kıyısı olmayan ülkelerdendir."),
    ("gk-cografya", "coğrafya", "Türkiye'nin en büyük adası hangisidir?", "Türkiye'nin en büyük adası Gökçeada'dır."),
    ("gk-cografya", "coğrafya", "Tuz Gölü hangi bölgededir?", "Tuz Gölü İç Anadolu Bölgesi'ndedir."),
    ("gk-cografya", "coğrafya", "Uludağ hangi ilimizdedir?", "Uludağ Bursa ilindedir."),
    ("gk-cografya", "coğrafya", "Nemrut Dağı hangi ilimizdedir?", "Nemrut Dağı Adıyaman ilindedir."),
    ("gk-cografya", "coğrafya", "Efes Antik Kenti hangi ilimizdedir?", "Efes Antik Kenti İzmir'in Selçuk ilçesindedir."),

    # tarih
    ("gk-tarih", "tarih", "Türkiye Cumhuriyeti hangi yıl kuruldu?", "Türkiye Cumhuriyeti 29 Ekim 1923'te kuruldu."),
    ("gk-tarih", "tarih", "Kurtuluş Savaşı hangi yıllarda gerçekleşti?", "Kurtuluş Savaşı 1919-1922 yılları arasında gerçekleşti."),
    ("gk-tarih", "tarih", "Çanakkale Zaferi hangi yıl kazanıldı?", "Çanakkale Zaferi 1915 yılında kazanıldı."),
    ("gk-tarih", "tarih", "İstanbul'un fethi hangi yıl oldu?", "İstanbul'un fethi 1453 yılında gerçekleşti."),
    ("gk-tarih", "tarih", "Malazgirt Zaferi hangi yıl kazanıldı?", "Malazgirt Zaferi 1071 yılında kazanıldı."),
    ("gk-tarih", "tarih", "Osmanlı Devleti hangi yüzyılda kuruldu?", "Osmanlı Devleti 13. yüzyılın sonlarında kuruldu."),
    ("gk-tarih", "tarih", "Fransız Devrimi hangi yıl başladı?", "Fransız Devrimi 1789 yılında başladı."),
    ("gk-tarih", "tarih", "Birinci Dünya Savaşı hangi yıllarda oldu?", "Birinci Dünya Savaşı 1914-1918 yılları arasında oldu."),
    ("gk-tarih", "tarih", "İkinci Dünya Savaşı hangi yıllarda oldu?", "İkinci Dünya Savaşı 1939-1945 yılları arasında oldu."),
    ("gk-tarih", "tarih", "Rönesans hangi ülkede başladı?", "Rönesans 14. yüzyılda İtalya'da başladı."),
    ("gk-tarih", "tarih", "Matbaa Osmanlı'ya hangi yılda geldi?", "Matbaa Osmanlı'ya 1727 yılında İbrahim Müteferrika ile geldi."),
    ("gk-tarih", "tarih", "Saltanat hangi yıl kaldırıldı?", "Saltanat 1 Kasım 1922'de kaldırıldı."),
    ("gk-tarih", "tarih", "Halifelik hangi yıl kaldırıldı?", "Halifelik 3 Mart 1924'te kaldırıldı."),
    ("gk-tarih", "tarih", "Latin alfabesine hangi yıl geçildi?", "Türkiye'de Latin alfabesine 1928 yılında geçildi."),
    ("gk-tarih", "tarih", "Soyadı Kanunu hangi yıl kabul edildi?", "Soyadı Kanunu 21 Haziran 1934'te kabul edildi."),
    ("gk-tarih", "tarih", "Türk Medeni Kanunu hangi yıl kabul edildi?", "Türk Medeni Kanunu 17 Şubat 1926'da kabul edildi."),
    ("gk-tarih", "tarih", "Cumhuriyet'in ilk nüfus sayımı hangi yıl yapıldı?", "Cumhuriyet döneminin ilk nüfus sayımı 1927 yılında yapıldı."),
    ("gk-tarih", "tarih", "İlk Türkçe gazete hangisidir?", "İlk Türkçe gazete 1831'de yayımlanan Takvim-i Vekayi'dir."),
    ("gk-tarih", "tarih", "İstiklâl Marşı'nın yazarı kimdir?", "İstiklâl Marşı'nı Mehmet Âkif Ersoy yazmıştır."),
    ("gk-tarih", "tarih", "Türkiye'nin ilk kadın pilotu kimdir?", "Türkiye'nin ilk kadın pilotu Sabiha Gökçen'dir."),
    ("gk-tarih", "tarih", "Yazının bulunuşu hangi uygarlıkla ilişkilendirilir?", "Yazı, Mezopotamya'da Sümerler döneminde MÖ 4. binyılın sonlarında ortaya çıktı."),
    ("gk-tarih", "tarih", "Piramitler hangi ülkededir?", "Giza Piramitleri Mısır'dadır."),
    ("gk-tarih", "tarih", "Roma İmparatorluğu'nun başkenti neresiydi?", "Roma İmparatorluğu'nun başkenti Roma'ydı; doğu bölümünün başkenti Konstantinopolis oldu."),
    ("gk-tarih", "tarih", "Sanayi Devrimi hangi ülkede başladı?", "Sanayi Devrimi 18. yüzyılın ikinci yarısında İngiltere'de başladı."),
    ("gk-tarih", "tarih", "Magna Carta hangi ülkede imzalandı?", "Magna Carta 1215 yılında İngiltere'de imzalandı."),

    # kültür sanat
    ("gk-kultur", "kültür ve sanat", "Mona Lisa tablosu kime aittir?", "Mona Lisa tablosu Leonardo da Vinci'ye aittir."),
    ("gk-kultur", "kültür ve sanat", "Sistine Şapeli'nin tavan resmini kim yaptı?", "Sistine Şapeli'nin tavan resmini Michelangelo yaptı."),
    ("gk-kultur", "kültür ve sanat", "Çini sanatı hangi şehirlerle özdeşleşir?", "Çini sanatı özellikle İznik ve Kütahya ile özdeşleşir."),
    ("gk-kultur", "kültür ve sanat", "Minyatür sanatı nedir?", "Minyatür, küçük boyutlu ve ayrıntılı resim sanatıdır. Osmanlı'da kitap süslemede kullanıldı."),
    ("gk-kultur", "kültür ve sanat", "Tezhip sanatı nedir?", "Tezhip, kitap kenarlarını ve başlıklarını altın varak ve boya ile süsleme sanatıdır."),
    ("gk-kultur", "kültür ve sanat", "Karagöz ve Hacivat hangi sanat türüdür?", "Karagöz ve Hacivat bir gölge oyunudur."),
    ("gk-kultur", "kültür ve sanat", "Meddah nedir?", "Meddah, tek başına hikâye anlatan geleneksel Türk anlatıcısıdır."),
    ("gk-kultur", "kültür ve sanat", "Kırkpınar yağlı güreşleri hangi ilimizde yapılır?", "Kırkpınar yağlı güreşleri Edirne'de yapılır."),
    ("gk-kultur", "kültür ve sanat", "Nevruz hangi gün kutlanır?", "Nevruz, baharın başlangıcı kabul edilen 21 Mart'ta kutlanır."),
    ("gk-kultur", "kültür ve sanat", "23 Nisan neden önemlidir?", "23 Nisan 1920'de TBMM'nin açılışını anar ve çocuk bayramı olarak kutlanır."),
    ("gk-kultur", "kültür ve sanat", "29 Ekim neyi kutlar?", "29 Ekim 1923'te Cumhuriyet'in ilanını kutlar."),
    ("gk-kultur", "kültür ve sanat", "Türk kahvesi UNESCO listesine hangi yıl girdi?", "Türk kahvesi ve geleneği 2013 yılında UNESCO Somut Olmayan Kültürel Miras listesine girdi."),
    ("gk-kultur", "kültür ve sanat", "Hat sanatı hangi araçlarla yapılır?", "Hat sanatı kamış kalem, is mürekkebi ve özel kâğıtla yapılır."),
    ("gk-kultur", "kültür ve sanat", "Roman nedir?", "Roman, olayları ve kişileri geniş biçimde anlatan uzun edebî türdür."),
    ("gk-kultur", "kültür ve sanat", "Öykü ile roman arasındaki fark nedir?", "Öykü daha kısa ve tek etkiye odaklanır; roman daha uzun ve çok katmanlıdır."),
    ("gk-kultur", "kültür ve sanat", "Şiirde ölçü ne demektir?", "Ölçü, dizedeki hece veya vurgu düzenidir."),
    ("gk-kultur", "kültür ve sanat", "Destan nedir?", "Destan, kahramanlık olaylarını olağanüstü ögelerle anlatan uzun halk anlatısıdır."),
    ("gk-kultur", "kültür ve sanat", "Masal ile efsane arasındaki fark nedir?", "Masal hayal ürünüdür ve belirli kalıplarla anlatılır; efsane kısmen gerçek yer ve kişilere bağlanır."),

    # bilim genel
    ("gk-bilim", "bilim", "Suyun kimyasal formülü nedir?", "Suyun kimyasal formülü H2O'dur."),
    ("gk-bilim", "bilim", "Güneş Sistemi'nde kaç gezegen vardır?", "Güneş Sistemi'nde sekiz gezegen vardır."),
    ("gk-bilim", "bilim", "Dünya'nın tek doğal uydusu nedir?", "Dünya'nın tek doğal uydusu Ay'dır."),
    ("gk-bilim", "bilim", "Işık hızı yaklaşık kaçtır?", "Işık hızı boşlukta saniyede yaklaşık 300 bin kilometredir."),
    ("gk-bilim", "bilim", "Bir kilometre kaç metredir?", "Bir kilometre 1000 metredir."),
    ("gk-bilim", "bilim", "Bir kilogram kaç gramdır?", "Bir kilogram 1000 gramdır."),
    ("gk-bilim", "bilim", "Bir litre kaç mililitredir?", "Bir litre 1000 mililitredir."),
    ("gk-bilim", "bilim", "Bir saat kaç saniyedir?", "Bir saat 3600 saniyedir."),
    ("gk-bilim", "bilim", "Bir yıl kaç gündür?", "Normal bir yıl 365 gündür; artık yıl 366 gündür."),
    ("gk-bilim", "bilim", "Dünya Güneş'in etrafındaki turunu kaç günde tamamlar?", "Dünya bu turu yaklaşık 365,25 günde tamamlar."),
    ("gk-bilim", "bilim", "Ay Dünya'nın etrafındaki turunu kaç günde tamamlar?", "Ay bu turu yaklaşık 27,3 günde tamamlar."),
    ("gk-bilim", "bilim", "İnsan vücudunda kaç kemik vardır?", "Yetişkin bir insanda genellikle 206 kemik vardır."),
    ("gk-bilim", "bilim", "Kanı kırmızı yapan nedir?", "Kanı kırmızı yapan, alyuvarlardaki hemoglobindir."),
    ("gk-bilim", "bilim", "Fotosentez nedir?", "Fotosentez, bitkilerin güneş ışığıyla su ve karbondioksitten şeker üretmesidir."),
    ("gk-bilim", "bilim", "Yerçekimi nedir?", "Yerçekimi, kütlesi olan cisimlerin birbirini çekmesidir."),

    # teknoloji genel
    ("gk-teknoloji", "teknoloji", "İnternet nedir?", "İnternet, dünya genelindeki bilgisayar ağlarının birbirine bağlandığı iletişim ağıdır."),
    ("gk-teknoloji", "teknoloji", "Yapay zekâ nedir?", "Yapay zekâ, makinelerin öğrenme ve karar verme gibi insan benzeri görevleri yapabilmesidir."),
    ("gk-teknoloji", "teknoloji", "Akıllı telefon nedir?", "Akıllı telefon, telefon işlevlerinin yanında uygulama çalıştırabilen taşınabilir cihazdır."),
    ("gk-teknoloji", "teknoloji", "Elektrikli araç nedir?", "Elektrikli araç, yakıt yerine bataryadaki elektrikle çalışan araçtır."),
    ("gk-teknoloji", "teknoloji", "GPS ne işe yarar?", "GPS, uydu sinyalleriyle konum ve saat bilgisi sağlar."),
    ("gk-teknoloji", "teknoloji", "Bulut depolama nedir?", "Bulut depolama, dosyaların internet üzerinden uzak sunucularda saklanmasıdır."),
    ("gk-teknoloji", "teknoloji", "Bluetooth nedir?", "Bluetooth, yakın mesafedeki cihazların kablosuz veri alışverişi yapmasını sağlayan teknolojidir."),
    ("gk-teknoloji", "teknoloji", "Wi-Fi nedir?", "Wi-Fi, cihazların kablosuz yerel ağa bağlanmasını sağlayan teknolojidir."),

    # doğa ve hayvanlar
    ("gk-doga", "doğa ve hayvanlar", "Balinalar balık mıdır?", "Hayır, balinalar memelidir. Akciğerle solunur ve yavrularını emzirir."),
    ("gk-doga", "doğa ve hayvanlar", "Yarasalar memeli midir?", "Evet, yarasalar uçabilen tek memeli grubudur."),
    ("gk-doga", "doğa ve hayvanlar", "Develer hörgücünde ne taşır?", "Devenin hörgücünde yağ bulunur; bu yağ enerji deposu olarak kullanılır."),
    ("gk-doga", "doğa ve hayvanlar", "Penguenler nerede yaşar?", "Penguenler çoğunlukla Güney Yarım Küre'de, özellikle Antarktika ve çevresinde yaşar."),
    ("gk-doga", "doğa ve hayvanlar", "Arılar neden önemlidir?", "Arılar çiçeklerin tozlaşmasını sağlar. Bu, birçok bitkinin ve tarım ürününün üremesi için gereklidir."),
    ("gk-doga", "doğa ve hayvanlar", "Bukalemun neden renk değiştirir?", "Renk değişimi kamufle olma ve duygusal durumun ifadesi için kullanılır."),
    ("gk-doga", "doğa ve hayvanlar", "Ağaçlar geceleri oksijen üretir mi?", "Ağaçlar geceleri fotosentez yapmaz. Solunum nedeniyle oksijen tüketir, gündüz ise fotosentezle oksijen üretir."),
    ("gk-doga", "doğa ve hayvanlar", "Karıncalar nasıl iletişim kurar?", "Karıncalar büyük ölçüde kimyasal izler (feromon) ve dokunma ile iletişim kurar."),
    ("gk-doga", "doğa ve hayvanlar", "Deniz kaplumbağaları nereye yumurta bırakır?", "Deniz kaplumbağaları çıktıkları kumsala yumurta bırakır."),
    ("gk-doga", "doğa ve hayvanlar", "Kutup ayıları neden beyaz görünür?", "Tüyleri ışığı yansıttığı için beyaz görünür; derileri aslında siyahtır."),
    ("gk-doga", "doğa ve hayvanlar", "Ormanlar neden önemlidir?", "Ormanlar oksijen üretir, erozyonu azaltır, su dengesini korur ve birçok canlıya yaşam alanı sağlar."),
    ("gk-doga", "doğa ve hayvanlar", "Mevsimler neden oluşur?", "Mevsimler, Dünya'nın eksen eğikliği nedeniyle güneş ışığının açısının değişmesiyle oluşur."),

    # ekonomi
    ("gk-ekonomi", "ekonomi", "Enflasyon nedir?", "Enflasyon, genel fiyat düzeyinin zaman içinde artması ve paranın satın alma gücünün azalmasıdır."),
    ("gk-ekonomi", "ekonomi", "Arz ve talep nedir?", "Arz satıcıların sunmak istediği miktardır; talep alıcıların almak istediği miktardır."),
    ("gk-ekonomi", "ekonomi", "Bütçe nedir?", "Bütçe, belirli bir dönem için gelir ve giderlerin planlanmasıdır."),
    ("gk-ekonomi", "ekonomi", "Tasarruf neden önemlidir?", "Tasarruf beklenmedik giderlere karşı güvence sağlar ve büyük hedefleri finanse eder."),
    ("gk-ekonomi", "ekonomi", "Faiz nedir?", "Faiz, borç alınan paranın kullanımı karşılığında ödenen bedeldir."),
    ("gk-ekonomi", "ekonomi", "Gayrisafi yurt içi hasıla nedir?", "GSYH, bir ülkede belirli dönemde üretilen nihai mal ve hizmetlerin toplam değeridir."),
    ("gk-ekonomi", "ekonomi", "Vergi nedir?", "Vergi, kamu hizmetlerini finanse etmek için devletin topladığı zorunlu ödemedir."),
    ("gk-ekonomi", "ekonomi", "İşsizlik nedir?", "İşsizlik, çalışma isteğinde ve yeteneğinde olan kişilerin iş bulamaması durumudur."),

    # eğitim / günlük yaşam
    ("gk-egitim", "eğitim", "Etkili öğrenme nasıl olur?", "Etkili öğrenme, düzenli tekrar, aktif uygulama ve kısa aralıklarla çalışmayla olur."),
    ("gk-egitim", "eğitim", "Not almak öğrenmeyi artırır mı?", "Evet, kendi cümlelerinle not almak bilgiyi işlemeyi ve hatırlamayı kolaylaştırır."),
    ("gk-egitim", "eğitim", "Aralıklı tekrar nedir?", "Aralıklı tekrar, bilgiyi artan zaman aralıklarıyla tekrar etme yöntemidir. Kalıcı öğrenmeyi artırır."),
    ("gk-egitim", "eğitim", "Öğrenmede uyku neden önemlidir?", "Uyku sırasında beyin yeni bilgileri pekiştirir. Yetersiz uyku öğrenmeyi zayıflatır."),
    ("gk-gunluk", "günlük yaşam", "Su içmek neden önemlidir?", "Su, vücut sıcaklığını düzenler, besinleri taşır ve atık maddelerin çıkmasına yardım eder."),
    ("gk-gunluk", "günlük yaşam", "Dengeli beslenme ne demektir?", "Dengeli beslenme, farklı besin gruplarından yeterli ve ölçülü tüketmektir."),
    ("gk-gunluk", "günlük yaşam", "Gıda etiketinde nelere bakılır?", "Son kullanma tarihi, içindekiler, besin değerleri ve alerjen bilgisine bakılır."),
    ("gk-gunluk", "günlük yaşam", "Evde yangın güvenliği için ne yapılır?", "Duman dedektörü takılır, elektrik hatları kontrol edilir ve yangın söndürücü bulundurulur."),
    ("gk-gunluk", "günlük yaşam", "İlk yardımda önce ne yapılır?", "Önce ortam güvenliği kontrol edilir, sonra yardım çağrılır ve bilinç ile solunum değerlendirilir."),
]

COMPARISONS = [
    ("gk-karsilastirma", "karşılaştırma", "Buz ile kar arasındaki fark nedir?", "Buz, suyun donmuş hâlidir. Kar ise su buharının soğuk havada doğrudan kristalleşmesiyle oluşur."),
    ("gk-karsilastirma", "karşılaştırma", "Göl ile deniz arasındaki fark nedir?", "Göl karalarla çevrili durgun su kütlesidir; deniz okyanusa bağlı büyük tuzlu su kütlesidir."),
    ("gk-karsilastirma", "karşılaştırma", "Kasaba ile şehir arasındaki fark nedir?", "Kasaba nüfus ve hizmet bakımından küçüktür; şehir daha kalabalık ve kurumsal hizmetleri daha gelişmiştir."),
    ("gk-karsilastirma", "karşılaştırma", "Rüzgâr ile fırtına arasındaki fark nedir?", "Rüzgâr hava hareketidir; fırtına ise çok güçlü rüzgâr ve olumsuz hava koşullarını ifade eder."),
    ("gk-karsilastirma", "karşılaştırma", "Bilgi ile veri arasındaki fark nedir?", "Veri işlenmemiş ham kayıttır. Bilgi, verinin anlamlandırılmış ve yorumlanmış hâlidir."),
    ("gk-karsilastirma", "karşılaştırma", "İklim ile hava durumu arasındaki fark nedir?", "Hava durumu kısa süreli koşullardır; iklim uzun yılların ortalamasıdır."),
    ("gk-karsilastirma", "karşılaştırma", "Nehir ile dere arasındaki fark nedir?", "Dere daha küçük akarsudur; nehir daha geniş ve uzun akarsu sistemidir."),
    ("gk-karsilastirma", "karşılaştırma", "Ada ile yarımada arasındaki fark nedir?", "Ada her yönden suyla çevrilidir; yarımada bir yönden karaya bağlıdır."),
]

CAUSES = [
    ("gk-neden", "neden-sonuç", "Mevsimler neden oluşur?", "Dünya'nın eksen eğikliği nedeniyle farklı bölgeler yıl boyunca farklı açıyla güneş ışığı alır."),
    ("gk-neden", "neden-sonuç", "Gökyüzü neden mavidir?", "Atmosferdeki moleküller güneş ışığının mavi dalga boylarını daha çok saçar."),
    ("gk-neden", "neden-sonuç", "Deniz suyu neden tuzludur?", "Kayaların aşınmasıyla açığa çıkan mineraller nehirlerle denize taşınır ve zamanla birikir."),
    ("gk-neden", "neden-sonuç", "Geceleri neden serinler?", "Güneş ışığı kesildiğinde yer yüzeyi ısıyı uzaya yayar ve hava soğur."),
    ("gk-neden", "neden-sonuç", "Bitkiler neden yeşildir?", "Yapraklardaki klorofil mavi ve kırmızı ışığı emer, yeşil ışığı yansıtır."),
    ("gk-neden", "neden-sonuç", "Demir neden paslanır?", "Demir, oksijen ve suyla tepkimeye girerek demir oksit oluşturur."),
    ("gk-neden", "neden-sonuç", "Depremler neden olur?", "Yer kabuğundaki fay hatlarında biriken gerilim aniden boşalır."),
    ("gk-neden", "neden-sonuç", "Yağmur nasıl oluşur?", "Su buharı yükselip soğur, yoğunlaşarak damlacık oluşturur; damlalar ağırlaşınca yağış başlar."),
    ("gk-neden", "neden-sonuç", "Buz neden suda yüzer?", "Buzun yoğunluğu sıvı sudan daha azdır."),
    ("gk-neden", "neden-sonuç", "Ses neden boşlukta yayılmaz?", "Ses bir maddesel ortamın titreşimiyle yayılır; boşlukta titreşecek parçacık yoktur."),
]

LONG = [
    ("gk-uzun", "uzun açıklama", "Türkiye'nin coğrafi konumunu kısaca anlat.",
     "Türkiye, Asya ile Avrupa'nın kesiştiği bir konumda yer alır. Üç tarafı denizlerle çevrilidir: "
     "kuzeyde Karadeniz, batıda Ege Denizi, güneyde Akdeniz. Yüksek dağlar ve geniş ovalar ülkenin "
     "iklimini bölgeden bölgeye değiştirir. Bu konum, ticaret yolları ve kültürel etkileşim açısından "
     "tarih boyunca önemli olmuştur."),
    ("gk-uzun", "uzun açıklama", "Tarih öğrenmek neden önemlidir?",
     "Tarih, geçmişteki olayların neden ve sonuçlarını anlamayı sağlar. Bu sayede bugünkü kurumların "
     "ve toplumların nasıl oluştuğunu görürüz. Tarih ayrıca tekrar eden hataları fark etmeye yardım eder. "
     "Farklı kaynakları karşılaştırmak, tek bir anlatıya bağlı kalmadan düşünmeyi öğretir."),
    ("gk-uzun", "uzun açıklama", "Kültür nedir ve neden korunmalıdır?",
     "Kültür, bir toplumun dil, gelenek, sanat, yemek ve yaşam biçimleriyle oluşturduğu birikimdir. "
     "Kültür kuşaktan kuşağa aktarılır ve topluma kimlik kazandırır. Dil ve el sanatları gibi unsurlar "
     "korunmadığında kaybolabilir. Bu yüzden kayıt altına almak ve öğretmek önemlidir."),
    ("gk-uzun", "uzun açıklama", "Bilimsel düşünme nasıl işler?",
     "Bilimsel düşünme gözlemle başlar. Gözlemden bir soru ve geçici bir açıklama çıkar. "
     "Bu açıklama test edilebilir tahminlere dönüştürülür. Deney veya gözlem sonuçları açıklamayı "
     "destekler ya da çürütür. Sonuçlar paylaşılır ve başkaları tarafından tekrar denenir. "
     "Yeni kanıt çıkınca fikir değiştirilebilir; bu, bilimin gücüdür."),
    ("gk-uzun", "uzun açıklama", "Ekonomide tasarruf ve yatırım ilişkisini anlat.",
     "Tasarruf, gelirin harcanmayan kısmıdır. Biriken para beklenmedik giderlere karşı güvence sağlar. "
     "Yatırım ise bu birikimin gelir getirecek bir alana yönlendirilmesidir. Yatırım getiri kadar risk "
     "de taşır. Bu yüzden harcama, tasarruf ve yatırım arasında denge kurmak gerekir."),
    ("gk-uzun", "uzun açıklama", "Edebiyatın insana katkısı nedir?",
     "Edebiyat, farklı hayatları ve bakış açılarını tanıma imkânı verir. Dil becerisini ve hayal gücünü "
     "geliştirir. Duyguları adlandırmayı ve ifade etmeyi kolaylaştırır. İyi bir metin, okuru kendi "
     "düşünceleri üzerine düşündürür. Bu nedenle okumak yalnızca bilgi değil, anlayış da kazandırır."),
    ("gk-uzun", "uzun açıklama", "Şehirlerde yaşamı kolaylaştıran unsurlar nelerdir?",
     "Ulaşım ağı, sağlık hizmetleri, eğitim kurumları ve yeşil alanlar şehir yaşamını kolaylaştırır. "
     "Düzenli atık yönetimi ve güvenli yollar da önemlidir. Şehir planlaması yapılırken yaya erişimi "
     "ve toplu taşıma öncelik almalıdır. Bu unsurlar hem zaman hem sağlık açısından fark yaratır."),
]

for family, subtopic, user, answer in CURATED:
    add(family, subtopic, user, answer)
for family, subtopic, user, answer in COMPARISONS:
    add(family, subtopic, user, answer)
for family, subtopic, user, answer in CAUSES:
    add(family, subtopic, user, answer)
for family, subtopic, user, answer in LONG:
    add(family, subtopic, user, answer)


# Başkent bilgileri: doğrulanabilir, tek tek farklı olgular.
CAPITALS = [
    ("Türkiye", "Ankara"), ("Fransa", "Paris"), ("Japonya", "Tokyo"),
    ("Avustralya", "Canberra"), ("Kanada", "Ottawa"), ("İtalya", "Roma"),
    ("İspanya", "Madrid"), ("Almanya", "Berlin"), ("Mısır", "Kahire"),
    ("Hindistan", "Yeni Delhi"), ("Çin", "Pekin"), ("Rusya", "Moskova"),
    ("Brezilya", "Brasília"), ("Arjantin", "Buenos Aires"), ("Meksika", "Meksiko"),
    ("Güney Kore", "Seul"), ("Endonezya", "Cakarta"), ("Norveç", "Oslo"),
    ("İsveç", "Stokholm"), ("Finlandiya", "Helsinki"), ("Danimarka", "Kopenhag"),
    ("Hollanda", "Amsterdam"), ("Belçika", "Brüksel"), ("Portekiz", "Lizbon"),
    ("Yunanistan", "Atina"), ("Macaristan", "Budapeşte"), ("Polonya", "Varşova"),
    ("Avusturya", "Viyana"), ("İsviçre", "Bern"), ("İrlanda", "Dublin"),
    ("Fas", "Rabat"), ("Cezayir", "Cezayir"), ("Tunus", "Tunus"),
    ("Kenya", "Nairobi"), ("Etiyopya", "Addis Ababa"), ("Nijerya", "Abuja"),
    ("Güney Afrika", "Pretoria"), ("Suudi Arabistan", "Riyad"),
    ("İran", "Tahran"), ("Irak", "Bağdat"), ("Ürdün", "Amman"),
    ("Lübnan", "Beyrut"), ("Azerbaycan", "Bakü"), ("Gürcistan", "Tiflis"),
    ("Kazakistan", "Astana"), ("Özbekistan", "Taşkent"), ("Pakistan", "İslamabad"),
    ("Bangladeş", "Dakka"), ("Tayland", "Bangkok"), ("Vietnam", "Hanoi"),
    ("Malezya", "Kuala Lumpur"), ("Filipinler", "Manila"), ("Yeni Zelanda", "Wellington"),
    ("Şili", "Santiago"), ("Peru", "Lima"), ("Kolombiya", "Bogota"),
    ("Venezuela", "Karakas"), ("Küba", "Havana"), ("Ukrayna", "Kiev"),
    ("Romanya", "Bükreş"), ("Bulgaristan", "Sofya"), ("Sırbistan", "Belgrad"),
]

for country, capital in CAPITALS:
    add("gk-baskent", "coğrafya", f"{country}'nın başkenti neresidir?",
        f"{country}'nın başkenti {capital}'dır.")

ELEMENTS = [
    ("Hidrojen", "H"), ("Helyum", "He"), ("Lityum", "Li"), ("Berilyum", "Be"),
    ("Bor", "B"), ("Karbon", "C"), ("Azot", "N"), ("Oksijen", "O"),
    ("Flor", "F"), ("Neon", "Ne"), ("Sodyum", "Na"), ("Magnezyum", "Mg"),
    ("Alüminyum", "Al"), ("Silisyum", "Si"), ("Fosfor", "P"), ("Kükürt", "S"),
    ("Klor", "Cl"), ("Argon", "Ar"), ("Potasyum", "K"), ("Kalsiyum", "Ca"),
    ("Titanyum", "Ti"), ("Krom", "Cr"), ("Manganez", "Mn"), ("Demir", "Fe"),
    ("Kobalt", "Co"), ("Nikel", "Ni"), ("Bakır", "Cu"), ("Çinko", "Zn"),
    ("Gümüş", "Ag"), ("Kalay", "Sn"), ("İyot", "I"), ("Altın", "Au"),
    ("Cıva", "Hg"), ("Kurşun", "Pb"), ("Uranyum", "U"),
]

for name, symbol in ELEMENTS:
    add("gk-element", "bilim", f"{name} elementinin kimyasal sembolü nedir?",
        f"{name} elementinin kimyasal sembolü {symbol}'dir.")


if __name__ == "__main__":
    print(len(RECORDS), sum(r["tokens"] for r in RECORDS))
