"""Technical explanations: OS, hardware, GPU/CPU/RAM, CUDA, Python, AI
architectures, databases, networking, servers and software development.

Several topics are explained at beginner, intermediate and advanced level.
"""

from common import make_record

RECORDS = []


def add(family, subtopic, user, answer):
    RECORDS.append(make_record(
        "technical_explanations", family,
        [("user", user), ("assistant", answer)], subtopic,
        origin="authored", verification="manual-review",
    ))


ITEMS = [
    # donanım
    ("tech-donanim", "donanım", "CPU nedir?",
     "CPU, programın komutlarını yürüten merkezi işlem birimidir. Getir, çöz ve uygula döngüsüyle çalışır. Çekirdek sayısı ve saat hızı başarımı etkiler."),
    ("tech-donanim", "donanım", "GPU nedir?",
     "GPU, çok sayıda basit hesaplamayı paralel yapan işlemcidir. Grafik işlemede ve yapay zekâ eğitiminde kullanılır."),
    ("tech-donanim", "donanım", "RAM nedir?",
     "RAM, çalışan programların ve verilerin tutulduğu geçici bellektir. Güç kesilince içeriği silinir."),
    ("tech-donanim", "donanım", "SSD ile HDD arasındaki fark nedir?",
     "SSD elektronik bellek kullanır ve hareketli parçası yoktur. HDD manyetik plaka kullanır. SSD genelde çok daha hızlıdır."),
    ("tech-donanim", "donanım", "Anakart ne işe yarar?",
     "İşlemci, bellek, depolama ve diğer bileşenleri birbirine bağlar; veri yollarını ve güç dağıtımını sağlar."),
    ("tech-donanim", "donanım", "PSU nedir?",
     "Güç kaynağı birimidir. Şebeke elektriğini bileşenlerin ihtiyaç duyduğu gerilimlere çevirir."),
    ("tech-donanim", "donanım", "Termal macun ne işe yarar?",
     "İşlemci ile soğutucu arasındaki küçük boşlukları doldurur ve ısı aktarımını iyileştirir."),
    ("tech-donanim", "donanım", "Bilgisayar neden yavaşlar?",
     "Yetersiz RAM, dolu disk, arka plan programları, ısınma ve eski sürücüler başlıca nedenlerdir."),
    ("tech-donanim", "donanım", "GPU belleği neden önemlidir?",
     "Model ve veri parçaları GPU belleğinde tutulur. Bellek yetmezse eğitim durur veya parti boyu küçültülür."),
    ("tech-donanim", "donanım", "CPU ile GPU arasındaki fark nedir?",
     "CPU az sayıda karmaşık işi sırayla hızlı yapar. GPU çok sayıda basit işi paralel yapar."),

    # işletim sistemi
    ("tech-os", "işletim sistemi", "İşletim sistemi nedir?",
     "Donanımı yöneten, dosya ve bellek işlemlerini düzenleyen, uygulamalara ortam sağlayan temel yazılımdır."),
    ("tech-os", "işletim sistemi", "Süreç ile iş parçacığı arasındaki fark nedir?",
     "Süreç kendi belleğine sahiptir. İş parçacığı aynı sürecin belleğini paylaşır ve daha hafiftir."),
    ("tech-os", "işletim sistemi", "Sanal bellek nedir?",
     "Diskin bir bölümünün RAM gibi kullanılmasıdır. RAM dolunca sayfalar diske taşınır; bu yavaşlama yaratır."),
    ("tech-os", "işletim sistemi", "Dosya sistemi nedir?",
     "Diskte dosyaların adlandırılmasını, saklanmasını ve bulunmasını düzenleyen yapıdır."),
    ("tech-os", "işletim sistemi", "Çekirdek (kernel) nedir?",
     "İşletim sisteminin donanıma en yakın parçasıdır. Bellek, süreç ve aygıt yönetimini yapar."),
    ("tech-os", "işletim sistemi", "Linux nedir?",
     "Açık kaynaklı bir işletim sistemi çekirdeğidir. Sunucularda ve gömülü sistemlerde yaygındır."),
    ("tech-os", "işletim sistemi", "Kabuk (shell) nedir?",
     "Kullanıcının komutlarını işletim sistemine ileten metin arayüzüdür."),
    ("tech-os", "işletim sistemi", "Ortam değişkeni nedir?",
     "Programların çalışma ortamını tanımlayan anahtar-değer çiftidir. Yol ve ayar bilgisi taşır."),

    # ağ
    ("tech-ag", "ağ teknolojileri", "IP adresi nedir?",
     "Bir cihazın ağdaki mantıksal adresidir. IPv4 32 bit, IPv6 128 bit kullanır."),
    ("tech-ag", "ağ teknolojileri", "DNS ne işe yarar?",
     "Alan adlarını IP adreslerine çevirir. Böylece site adları akılda kalır."),
    ("tech-ag", "ağ teknolojileri", "TCP ile UDP arasındaki fark nedir?",
     "TCP sıralı ve güvenilir teslimat sağlar. UDP hızlıdır ama kayıp veya sıra garantisi vermez."),
    ("tech-ag", "ağ teknolojileri", "HTTP ile HTTPS arasındaki fark nedir?",
     "HTTPS, HTTP trafiğinin TLS ile şifrelenmiş hâlidir. Veri yolda okunamaz."),
    ("tech-ag", "ağ teknolojileri", "Router ile switch arasındaki fark nedir?",
     "Switch aynı ağdaki cihazları bağlar. Router farklı ağlar arasında paket yönlendirir."),
    ("tech-ag", "ağ teknolojileri", "Port nedir?",
     "Bir cihazda belirli bir hizmeti gösteren numaradır. Örneğin 443 HTTPS için kullanılır."),
    ("tech-ag", "ağ teknolojileri", "VPN ne sağlar?",
     "Trafiği şifreli bir tünelden geçirir. Uzak ağa güvenli bağlantı sağlar."),
    ("tech-ag", "ağ teknolojileri", "Güvenlik duvarı nedir?",
     "Ağ trafiğini kurallara göre süzen ve izin vermeyen bağlantıları engelleyen sistemdir."),
    ("tech-ag", "ağ teknolojileri", "Wi-Fi sinyali neden zayıflar?",
     "Mesafe, duvarlar, metal yüzeyler ve aynı kanaldaki diğer ağlar sinyali zayıflatır."),
    ("tech-ag", "ağ teknolojileri", "Gecikme (latency) nedir?",
     "Bir paketin hedefe ulaşma süresidir. Oyun ve görüntülü görüşmede önemlidir."),

    # veritabanı
    ("tech-veritabani", "veritabanı", "SQL nedir?",
     "İlişkisel veritabanlarında veri tanımlama ve sorgulama dilidir."),
    ("tech-veritabani", "veritabanı", "İndeks neden kullanılır?",
     "Sorguları hızlandırmak için tabloda arama yapıyı oluşturur. Yazma maliyetini artırır."),
    ("tech-veritabani", "veritabanı", "Birincil anahtar nedir?",
     "Bir tablodaki her satırı benzersiz tanımlayan sütundur."),
    ("tech-veritabani", "veritabanı", "Yabancı anahtar nedir?",
     "Bir tablodaki satırı başka tablodaki satıra bağlayan sütundur; ilişki kurar."),
    ("tech-veritabani", "veritabanı", "Normalizasyon nedir?",
     "Veri tekrarını azaltmak ve tutarlılığı artırmak için tabloları düzenleme sürecidir."),
    ("tech-veritabani", "veritabanı", "İşlem (transaction) nedir?",
     "Birlikte başarılı veya birlikte geri alınan veritabanı işlemleri bütünüdür."),
    ("tech-veritabani", "veritabanı", "NoSQL nedir?",
     "İlişkisel olmayan veritabanı ailesidir. Belge, anahtar-değer ve grafik modelleri vardır."),
    ("tech-veritabani", "veritabanı", "Yedekleme stratejisi nasıl olmalı?",
     "Düzenli tam yedek, sık artımlı yedek ve farklı konumda kopya birlikte kullanılmalıdır. Geri yükleme denenmelidir."),

    # yazılım
    ("tech-yazilim", "yazılım geliştirme", "Sürüm kontrolü nedir?",
     "Kod değişikliklerinin geçmişini kaydeden sistemdir. Git en yaygın örnektir."),
    ("tech-yazilim", "yazılım geliştirme", "Git commit nedir?",
     "Değişikliklerin anlık görüntüsünü kaydeden kayıttır. Mesajı değişikliği açıklamalıdır."),
    ("tech-yazilim", "yazılım geliştirme", "Git branch nedir?",
     "Ana koddan ayrılan geliştirme hattıdır. Denemeleri izole eder."),
    ("tech-yazilim", "yazılım geliştirme", "API nedir?",
     "Yazılım bileşenlerinin birbirleriyle konuşmasını sağlayan arayüzdür."),
    ("tech-yazilim", "yazılım geliştirme", "REST API nedir?",
     "HTTP metotlarını kullanan, durumsuz ve kaynak odaklı API tasarımıdır."),
    ("tech-yazilim", "yazılım geliştirme", "JSON nedir?",
     "Anahtar-değer çiftleriyle veri taşıyan hafif metin biçimidir."),
    ("tech-yazilim", "yazılım geliştirme", "Birim testi nedir?",
     "Kodun küçük bir parçasını beklenen davranışa göre sınayan otomatik testtir."),
    ("tech-yazilim", "yazılım geliştirme", "Kod incelemesi neden yapılır?",
     "Hataları erken bulmak, bilgi paylaşmak ve kod kalitesini yükseltmek için yapılır."),
    ("tech-yazilim", "yazılım geliştirme", "Bağımlılık yönetimi nedir?",
     "Projenin kullandığı kütüphanelerin sürümlerini kaydetmek ve güncellemektir."),
    ("tech-yazilim", "yazılım geliştirme", "Sürüm numaralandırma nasıl yapılır?",
     "Yaygın biçim anlamsal sürümlemedir: büyük değişiklik, yeni özellik, hata düzeltmesi."),

    # yapay zekâ
    ("tech-yapayzeka", "yapay zekâ", "Yapay zekâ nedir?",
     "Makinelerin öğrenme, çıkarım ve karar verme gibi insan benzeri görevleri yapmasını sağlayan alandır."),
    ("tech-yapayzeka", "yapay zekâ", "Model eğitimi nedir?",
     "Modelin parametrelerini veriye göre güncelleyerek hatayı azaltma sürecidir."),
    ("tech-yapayzeka", "yapay zekâ", "Kayıp (loss) nedir?",
     "Modelin tahmini ile doğru değer arasındaki farkı ölçen sayıdır. Eğitim bu sayıyı düşürmeye çalışır."),
    ("tech-yapayzeka", "yapay zekâ", "Öğrenme oranı nedir?",
     "Her adımda parametrelerin ne kadar güncelleneceğini belirleyen sayıdır. Çok büyük veya çok küçük olması eğitimi bozar."),
    ("tech-yapayzeka", "yapay zekâ", "Transformer nedir?",
     "Dikkat mekanizmasıyla dizideki ilişkileri paralel işleyen sinir ağı mimarisidir."),
    ("tech-yapayzeka", "yapay zekâ", "Dikkat (attention) mekanizması nedir?",
     "Modelin hangi tokenlara daha çok bakacağını öğrenmesini sağlayan ağırlıklama yöntemidir."),
    ("tech-yapayzeka", "yapay zekâ", "Tokenizasyon nedir?",
     "Metnin modelin işleyebileceği küçük parçalara bölünmesidir."),
    ("tech-yapayzeka", "yapay zekâ", "Aşırı öğrenme neden olur?",
     "Model eğitim verisini ezberlediğinde oluşur. Veri çeşitliliğini artırmak ve düzenlileştirme kullanmak azaltır."),
    ("tech-yapayzeka", "yapay zekâ", "Doğrulama verisi ne işe yarar?",
     "Eğitim sırasında modelin görülmemiş verideki başarısını izler. Erken durdurma buna dayanır."),
    ("tech-yapayzeka", "yapay zekâ", "İnce ayar (fine-tuning) nedir?",
     "Önceden eğitilmiş modelin belirli bir görev veya alan için ek eğitimle uyarlanmasıdır."),
    ("tech-yapayzeka", "yapay zekâ", "Sıcaklık (temperature) parametresi nedir?",
     "Üretimde rastgeleliği ayarlar. Düşük değer daha tutarlı, yüksek değer daha çeşitli çıktı üretir."),
    ("tech-yapayzeka", "yapay zekâ", "GPU neden eğitimde kullanılır?",
     "Matris çarpımlarını çok sayıda çekirdekte paralel yapar. Bu, eğitimi belirgin biçimde hızlandırır."),

    # Python / CUDA
    ("tech-python", "python", "Python neden yaygındır?",
     "Okunabilir sözdizimi ve geniş kütüphane ekosistemi sayesinde öğrenmesi ve üretmesi kolaydır."),
    ("tech-python", "python", "Python'da sanal ortam nedir?",
     "Projenin kütüphanelerini diğer projelerden ayıran izole dizindir."),
    ("tech-python", "python", "Python'da liste ile demet arasındaki fark nedir?",
     "Liste değiştirilebilir, demet değiştirilemez. Demet daha hafif ve sabit veri için uygundur."),
    ("tech-python", "python", "Python'da sözlük nedir?",
     "Anahtar-değer çiftleri tutan veri yapısıdır. Anahtarlar benzersizdir."),
    ("tech-python", "python", "Python'da GIL nedir?",
     "Global yorumlayıcı kilidi, aynı anda tek iş parçacığının Python bayt kodu çalıştırmasını sınırlar."),
    ("tech-cuda", "cuda", "CUDA nedir?",
     "NVIDIA GPU'larında paralel hesaplama yapmayı sağlayan platformdur."),
    ("tech-cuda", "cuda", "CUDA çekirdeği nedir?",
     "GPU üzerinde çok sayıda iş parçacığıyla çalışan fonksiyondur."),
    ("tech-cuda", "cuda", "GPU belleği neden sınırlıdır?",
     "Model, gradyanlar ve ara hesaplar aynı anda bellekte tutulur. Parti boyu ve model boyu bu sınırı belirler."),
    ("tech-cuda", "cuda", "Karma duyarlılık (mixed precision) nedir?",
     "Hesapların bir kısmını daha az bitli sayılarla yaparak hız ve bellek kazancı sağlar."),
]

# Aynı konunun üç seviyede anlatımı.
LEVELS = [
    ("tech-seviye-ram", "donanım", "RAM",
     "RAM'i masa olarak düşün. Aynı anda açık işleri masaya koyarsın. Masa dolunca iş yavaşlar.",
     "RAM, çalışan süreçlerin verilerini geçici olarak tutar. Kapasite yetersizse sistem diske sayfa taşır; buna takas denir ve gecikme artar.",
     "RAM, DRAM hücrelerinden oluşur ve sürekli yenilenir. Erişim gecikmesi, bant genişliği ve kanal sayısı başarımı belirler. Bellek duvarı, hesaplama hızı ile veri taşıma hızı arasındaki farkı anlatır."),
    ("tech-seviye-gpu", "donanım", "GPU",
     "GPU, aynı işi binlerce kişiye bölüp yapan bir ekip gibidir. Bu yüzden görüntü ve yapay zekâda hızlıdır.",
     "GPU, çok sayıda iş parçacığını aynı anda çalıştırır. Matris ve vektör işlemlerinde CPU'ya göre büyük hız kazancı sağlar.",
     "GPU, çok çekirdekli SIMT yürütme modeli kullanır. Bellek hiyerarşisi, warp zamanlaması ve bant genişliği başarımı belirler. Eğitimde matris çarpımı ve dikkat hesapları bu paralelliğe uygundur."),
    ("tech-seviye-veritabani", "veritabanı", "veritabanı",
     "Veritabanı, bilgileri düzenli bir dolapta saklamak gibidir. Aradığını etikete göre hızlı bulursun.",
     "Veritabanı, veriyi tablolar ve ilişkiler hâlinde saklar. Sorgu dili ve indeksler erişimi hızlandırır.",
     "İlişkisel veritabanı, ACID işlemleri ve sorgu planlayıcısıyla tutarlılık sağlar. İndeks yapısı, kilitlenme düzeyi ve normalizasyon tasarım kararlarıdır."),
    ("tech-seviye-transformer", "yapay zekâ", "Transformer",
     "Transformer, bir cümledeki kelimelerin birbirine ne kadar bağlı olduğuna bakar. Bu sayede anlamı yakalar.",
     "Transformer, dikkat mekanizmasıyla her tokenın diğerlerine ağırlık vermesini öğrenir. Katmanlar paralel çalışabilir.",
     "Transformer, çok başlı öz-dikkat ve ileri beslemeli katmanlardan oluşur. Konum kodlaması, artık bağlantılar ve katman normalizasyonu eğitimi kararlı kılar; hesaplama maliyeti dizi uzunluğuyla karesel büyür."),
    ("tech-seviye-tcp", "ağ teknolojileri", "TCP",
     "TCP, paketlerin karşı tarafa sırayla ve eksiksiz ulaşmasını sağlar. Kargo takibi gibi düşünebilirsin.",
     "TCP, bağlantı kurar, paketleri numaralar ve kaybolanları yeniden gönderir. Bu güvenilirlik gecikme ekler.",
     "TCP, üç yönlü el sıkışma, pencereleme ve tıkanıklık kontrolü kullanır. Akış kontrolü alıcıyı, tıkanıklık kontrolü ağı korur."),
    ("tech-seviye-cache", "donanım", "önbellek",
     "Önbellek, sık kullandığın şeyleri yakınında tutmaktır. Böylece her seferinde uzağa gitmezsin.",
     "Önbellek, yavaş belleğe göre daha hızlı erişim sağlayan küçük ve hızlı bellektir. Sık kullanılan veriyi tutar.",
     "Önbellek hiyerarşisi L1-L3 düzeylerinde çalışır. Yerellik ilkesi, satır boyu ve değiştirme politikası isabet oranını belirler."),
]


for family, subtopic, user, answer in ITEMS:
    add(family, subtopic, user, answer)

for family, subtopic, topic, beginner, middle, advanced in LEVELS:
    add(family, subtopic, f"{topic} nedir? Başlangıç seviyesinde anlat.",
        beginner)
    add(family + "-orta", subtopic, f"{topic} kavramını orta seviyede açıkla.",
        middle)
    add(family + "-ileri", subtopic, f"{topic} konusunu ileri seviyede açıkla.",
        advanced)

TROUBLESHOOTING = [
    ("tech-sorun", "sorun giderme", "Bilgisayarım açılmıyor, ne kontrol etmeliyim?",
     "Önce güç kablosunu ve prizi kontrol et. Güç düğmesine basınca fan sesi gelmiyor mu bak. Ekran kablosunu ve monitör girişini de kontrol et."),
    ("tech-sorun", "sorun giderme", "İnternet bağlantım kopuyor, ne yapmalıyım?",
     "Modemi yeniden başlat, kabloları kontrol et ve Wi-Fi yerine kabloyla dene. Sorun sürerse sağlayıcıya başvur."),
    ("tech-sorun", "sorun giderme", "Bilgisayarım çok ısınıyor, ne yapmalıyım?",
     "Fanları ve havalandırmayı temizle, cihazı sert yüzeye koy. Termal macun eskimişse yenile."),
    ("tech-sorun", "sorun giderme", "Diskim doldu, neyi silmeliyim?",
     "Önce geçici dosyaları ve büyük indirmeleri kontrol et. Kullanılmayan uygulamaları kaldır, yedeklerini başka diske taşı."),
    ("tech-sorun", "sorun giderme", "Program açılmıyor, ne yapmalıyım?",
     "Yönetici olarak çalıştırmayı dene, güncellemeleri kontrol et ve hata mesajını oku. Gerekirse yeniden kur."),
    ("tech-sorun", "sorun giderme", "Wi-Fi sinyali zayıf, nasıl düzeltirim?",
     "Router'ı merkeze ve yükseğe koy, metal yüzeylerden uzaklaştır. Kanal değiştirmek ve tekrarlayıcı kullanmak yardımcı olur."),
    ("tech-sorun", "sorun giderme", "Şifremi unuttum, ne yapmalıyım?",
     "Hesabın kurtarma seçeneklerini kullan. Mümkünse iki adımlı doğrulama ile yeni şifre belirle."),
    ("tech-sorun", "sorun giderme", "Yazıcı çıktı vermiyor, ne kontrol edeyim?",
     "Kâğıt ve kartuş durumunu, bağlantıyı ve yazdırma kuyruğunu kontrol et. Kuyruğu temizleyip yeniden dene."),
    ("tech-sorun", "sorun giderme", "Bilgisayar açılışta çok yavaş, ne yapmalıyım?",
     "Başlangıç programlarını azalt, disk sağlığını kontrol et ve gereksiz hizmetleri kapat."),
    ("tech-sorun", "sorun giderme", "Ekran aniden kararıyor, sebebi ne olabilir?",
     "Güç ayarları, ekran kablosu, sürücü sorunu veya aşırı ısınma olabilir. Farklı kablo ve monitörle dene."),
    ("tech-sorun", "sorun giderme", "Python betiğim çalışmıyor, nasıl hata ayıklarım?",
     "Hata mesajının son satırını oku. Dosya yolunu, sanal ortamı ve eksik paketleri kontrol et. Küçük bir örnekle sorunu daralt."),
    ("tech-sorun", "sorun giderme", "Eğitim sırasında bellek yetersiz hatası alıyorum, ne yapmalıyım?",
     "Parti boyunu küçült, gradyan birikimini artır ve gereksiz değişkenleri serbest bırak. Karma duyarlılık da bellek kazandırır."),
]

for family, subtopic, user, answer in TROUBLESHOOTING:
    add(family, subtopic, user, answer)

COMPARISONS = [
    ("tech-karsilastirma", "karşılaştırma", "Monolitik mimari ile mikroservis arasındaki fark nedir?",
     "Monolitik yapı tek uygulamadır; geliştirmesi basit ama ölçeklemesi zordur. Mikroservis küçük bağımsız servislerdir; esneklik sağlar ama yönetimi karmaşıktır."),
    ("tech-karsilastirma", "karşılaştırma", "SQL ile NoSQL arasındaki fark nedir?",
     "SQL ilişkisel şema ve güçlü tutarlılık sunar. NoSQL esnek şema ve yatay ölçekleme sağlar; tutarlılık modeli değişebilir."),
    ("tech-karsilastirma", "karşılaştırma", "Sanal makine ile container arasındaki fark nedir?",
     "Sanal makine kendi işletim sistemini çalıştırır. Container çekirdeği paylaşır; daha hafif ve hızlıdır."),
    ("tech-karsilastirma", "karşılaştırma", "Derin öğrenme ile klasik makine öğrenmesi arasındaki fark nedir?",
     "Klasik yöntemler çoğunlukla elle seçilen özellikler kullanır. Derin öğrenme özellikleri veriden kendisi öğrenir; daha çok veri ister."),
    ("tech-karsilastirma", "karşılaştırma", "HTTP/1.1 ile HTTP/2 arasındaki fark nedir?",
     "HTTP/2 tek bağlantıda çoklu istek ve başlık sıkıştırma sağlar. Bu, sayfa yüklemeyi hızlandırır."),
    ("tech-karsilastirma", "karşılaştırma", "İşlemci çekirdeği ile iş parçacığı arasındaki fark nedir?",
     "Çekirdek fiziksel hesaplama birimidir. İş parçacığı işletim sisteminin planladığı yürütme birimidir."),
    ("tech-karsilastirma", "karşılaştırma", "Yedekleme ile arşivleme arasındaki fark nedir?",
     "Yedekleme kayıp durumunda geri dönmek içindir. Arşivleme uzun süre saklanacak veriyi düzenler."),
    ("tech-karsilastirma", "karşılaştırma", "Şifreleme ile özetleme arasındaki fark nedir?",
     "Şifreleme anahtarla geri çevrilebilir. Özetleme tek yönlüdür; içerik geri elde edilemez."),
]

for family, subtopic, user, answer in COMPARISONS:
    add(family, subtopic, user, answer)


if __name__ == "__main__":
    print(len(RECORDS), sum(r["tokens"] for r in RECORDS))
