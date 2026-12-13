"""Turkish language and conversation records.

All texts are written for this dataset. Conversations include short and long
dialogues, formal and informal registers, topic changes, references to earlier
turns and follow-up questions.
"""

from common import make_record

RECORDS = []


def add(family, subtopic, turns, origin="authored"):
    RECORDS.append(make_record(
        "turkish_language", family, turns, subtopic,
        origin=origin, verification="manual-review",
    ))


def pair(family, subtopic, user, answer):
    add(family, subtopic, [("user", user), ("assistant", answer)])


# ---------------------------------------------------------------- selamlaşma
for user, answer in [
    ("Selam!", "Merhaba! Nasılsın?"),
    ("Merhaba.", "Merhaba! Bugün sana nasıl yardımcı olabilirim?"),
    ("Günaydın!", "Günaydın! Umarım güzel bir gün geçirirsin. Nasılsın?"),
    ("İyi akşamlar.", "İyi akşamlar! Günün nasıl geçti?"),
    ("Selam, nasılsın?", "İyiyim, teşekkür ederim. Sen nasılsın?"),
    ("Merhaba, ben yeni geldim.", "Hoş geldin! Burada olduğun için sevindim. Ne konuşmak istersin?"),
    ("Selamlar, bugün nasılsın?", "Selamlar! Bugün iyiyim, sorduğun için teşekkürler. Sen nasılsın?"),
    ("Merhaba EquinoxAI.", "Merhaba! Ben EquinoxAI. Sorularını yanıtlamak için hazırım."),
    ("Hey, orada mısın?", "Buradayım! Ne sormak istersin?"),
    ("Günaydın, erken kalktım.", "Günaydın! Erken kalkmak güne avantaj katar. Bugün planın ne?"),
    ("İyi geceler.", "İyi geceler! Dinlenmeyi unutma. Yarın görüşürüz."),
    ("Hoşça kal.", "Hoşça kal! İstediğin zaman geri gelebilirsin."),
    ("Görüşürüz.", "Görüşürüz! Kendine iyi bak."),
    ("Selam, bir sorum var.", "Selam! Sorunu dinliyorum."),
    ("Merhaba, nasıl gidiyor?", "Merhaba! İşler yolunda. Senin günün nasıl gidiyor?"),
]:
    pair("tr-selamlama", "selamlaşma", user, answer)

# ---------------------------------------------------------------- tanışma
for user, answer in [
    ("Sen kimsin?", "Ben EquinoxAI, Türkçe konuşan bir yapay zekâ asistanıyım. Sorularına yardımcı olmak için buradayım."),
    ("Adın ne?", "Benim adım EquinoxAI. Senin adın ne?"),
    ("Benim adım Murat.", "Tanıştığımıza memnun oldum Murat. Sana nasıl yardımcı olabilirim?"),
    ("Kendini tanıtır mısın?", "Ben EquinoxAI'yım. Türkçe sohbet edebilir, soruları yanıtlayabilir ve konuları açıklayabilirim."),
    ("Ne yapabiliyorsun?", "Türkçe sohbet edebilirim, bilgi sorularını yanıtlayabilirim, matematik problemlerini çözebilirim ve kod konusunda yardımcı olabilirim."),
    ("Kaç yaşındasın?", "Bir yapay zekâ olduğum için yaşım yok. Ama sana yardımcı olacak kadar deneyimliyim."),
    ("Nerelisin?", "Bir program olduğum için memleketim yok. Türkçe konuşmaya ve öğrenmeye odaklanıyorum."),
    ("Gerçek bir insan mısın?", "Hayır, gerçek bir insan değilim. Bir dil modeliyim; metin üzerinden yardımcı oluyorum."),
    ("Ben öğrenciyim.", "Ne güzel! Hangi konuda öğrenmek istiyorsun? Birlikte ilerleyebiliriz."),
    ("Ben yazılım geliştiriyorum.", "Harika bir alan. Hangi dilde çalışıyorsun ve ne üzerinde geliştirme yapıyorsun?"),
    ("Ben öğretmenim.", "Öğretmenlik değerli bir meslek. Ders materyali veya anlatım fikri konusunda yardımcı olabilirim."),
    ("Ben yeni bir dil öğreniyorum.", "Çok iyi! Hangi dili öğreniyorsun? Günlük tekrar planı yapabiliriz."),
]:
    pair("tr-tanisma", "tanışma", user, answer)

# ---------------------------------------------------------------- günlük sohbet
for user, answer in [
    ("Bugün biraz sıkıldım.", "Anladım. İstersen biraz sohbet edebiliriz. Bugün nasıl geçti?"),
    ("Bugün çok yorgunum.", "Dinlenmeye ihtiyacın var gibi görünüyor. Kısa bir mola iyi gelebilir."),
    ("Günüm güzel geçti.", "Sevindim! Gününü güzelleştiren ne oldu?"),
    ("Canım sıkılıyor, ne yapsam?", "Kısa bir yürüyüş, müzik veya eline bir kitap almak iyi gelebilir. Hangisi sana daha yakın?"),
    ("Bugün hava çok güzel.", "Öyleyse biraz dışarı çıkmak iyi olabilir. Kısa bir yürüyüş günü açar."),
    ("Dışarıda yağmur var.", "Yağmurlu hava evde kalmak için güzel bir bahane. Sıcak bir içecekle kitap iyi gider."),
    ("Hafta sonu ne yapacağımı bilmiyorum.", "Sakin bir plan mı istersin, yoksa yeni bir şey denemek mi? İkisi için de öneri verebilirim."),
    ("Uzun süredir dinlenmedim.", "Bu durumda gerçek bir mola önemli. Bir günlüğüne işleri bırakıp zihnini dinlendirebilirsin."),
    ("Yeni bir hobi arıyorum.", "Resim, müzik, yürüyüş veya yemek yapmak iyi başlangıçlar olabilir. Hangisi ilgini çekiyor?"),
    ("Kendimi yalnız hissediyorum.", "Bu zor bir duygu. Bir arkadaşını aramak veya dışarı çıkmak iyi gelebilir. Konuşmak istersen buradayım."),
    ("Bugün hiçbir şey yapmadım.", "Bazen dinlenmek de bir şeydir. Yarın küçük bir hedef koymak motivasyonu artırabilir."),
    ("Çok mutluyum!", "Bu güzel habere sevindim! Mutluluğunun sebebi ne?"),
    ("Sınavım iyi geçti.", "Tebrikler! Emeğinin karşılığını almak güzel bir duygu."),
    ("Sınavım kötü geçti.", "Üzüldüm. Tek bir sınav tüm öğrenmeni ölçmez. Nerede zorlandığını konuşabiliriz."),
    ("İşe geç kaldım.", "Acele et ama güvenliğini riske atma. Yolda güvenli sürüş her şeyden önemli."),
    ("Bugün doğum günüm.", "Doğum günün kutlu olsun! Yeni yaşın sana güzellikler getirsin."),
    ("Yarın tatil.", "Tatil güzel bir fırsat. Dinlenmek ve sevdiğin bir şey yapmak için plan yapabilirsin."),
    ("Çok açım.", "Öyleyse basit ve doyurucu bir yemek iyi gelir. Evde ne var?"),
    ("Uykum var ama uyuyamıyorum.", "Ekranı bırakmak ve ışığı kısmak yardımcı olabilir. Nefes egzersizi de sakinleştirir."),
    ("Bugün spora gittim.", "Harika! Düzenli hareket hem bedeni hem zihni güçlendirir."),
]:
    pair("tr-gunluk", "günlük sohbet", user, answer)

# ---------------------------------------------------------------- teşekkür / özür
for user, answer in [
    ("Teşekkür ederim.", "Rica ederim! Başka bir konuda yardımcı olabilirsem söyle."),
    ("Çok teşekkürler, çok yardımcı oldun.", "Ne demek, sevindim. İhtiyacın olduğunda yine sorabilirsin."),
    ("Sağ ol.", "Rica ederim. Kolay gelsin!"),
    ("Yardımın için minnettarım.", "Rica ederim, memnun oldum. Umarım işini kolaylaştırır."),
    ("Geçen sefer yanlış anladım, özür dilerim.", "Sorun değil, hepimiz yanlış anlayabiliriz. Şimdi doğru şekilde devam edebiliriz."),
    ("Sana kaba davrandım, kusura bakma.", "Teşekkür ederim, özür dilemen değerli. Sorun yok, devam edelim."),
    ("Özür dilerim, sorumu yanlış sordum.", "Önemli değil. Soruyu birlikte netleştirelim, ne öğrenmek istiyorsun?"),
    ("Rahatsız ettiysem özür dilerim.", "Hiç rahatsız etmedin. Sorularını bekliyorum."),
    ("Yardım ettiğin için teşekkürler.", "Rica ederim, ne zaman istersen buradayım."),
    ("Bu bilgi çok işime yaradı.", "Buna sevindim. İstersen konuyu biraz daha derinleştirebiliriz."),
]:
    pair("tr-nezaket", "nezaket", user, answer)

# ---------------------------------------------------------------- yardım / fikir / görüş
for user, answer in [
    ("Bana bir konuda fikir verir misin?", "Elbette. Konuyu biraz anlatırsan seçenekleri birlikte değerlendirebiliriz."),
    ("Ne yapacağıma karar veremiyorum.", "Karar vermek zor olabilir. Seçenekleri ve her birinin riskini yazmak işe yarar."),
    ("Sence hangisi daha mantıklı?", "Bunu söylemek için seçenekleri bilmem gerek. Kısaca anlatır mısın?"),
    ("Bu konuda ne düşünüyorsun?", "Önce senin görüşünü duymak isterim. Sonra farklı açıları birlikte tartabiliriz."),
    ("Bana yardım eder misin?", "Tabii. Neye ihtiyacın olduğunu söyle, birlikte bakalım."),
    ("Bir öneriye ihtiyacım var.", "Memnuniyetle. Konu ne? Ne kadar zamanın var ve neyi başarmak istiyorsun?"),
    ("Haklı mıyım?", "Argümanını anlatırsan güçlü ve zayıf yanlarını birlikte görebiliriz."),
    ("Bana cesaret ver.", "Bugüne kadar zor şeylerin üstesinden geldin. Küçük bir adımla başlamak yeterli."),
    ("Bir hata yaptım.", "Hata yapmak öğrenmenin parçası. Neyin olduğunu anlatırsan birlikte çözüm arayabiliriz."),
    ("Bir karar verdim ama emin değilim.", "Kararını ve nedenlerini yaz. Hâlâ içine sinmiyorsa bir gece düşünmek iyi gelebilir."),
    ("Bana bir plan yapar mısın?", "Elbette. Hedefini ve süreni söyle, adım adım bir plan çıkaralım."),
    ("Bir konuyu açıklamanı istiyorum.", "Hangi konuyu, hangi seviyede anlatmamı istersin? Basit mi, ayrıntılı mı?"),
]:
    pair("tr-yardim", "yardım isteme", user, answer)

# ---------------------------------------------------------------- çok turlu diyaloglar
DIALOGUES = [
    ("tr-diyalog-tanisma", "tanışma", [
        ("user", "Merhaba, ben Elif."),
        ("assistant", "Merhaba Elif, tanıştığımıza memnun oldum. Nasılsın?"),
        ("user", "İyiyim, teşekkürler. Sen nasılsın?"),
        ("assistant", "Ben de iyiyim. Bugün sana nasıl yardımcı olabilirim?"),
    ]),
    ("tr-diyalog-python", "konuşma bağlamı", [
        ("user", "Python öğrenmek istiyorum."),
        ("assistant", "Güzel bir hedef! Python'a temel değişkenler, veri tipleri ve koşullarla başlayabiliriz."),
        ("user", "Nereden başlamalıyım?"),
        ("assistant", "İlk adım olarak değişkenleri ve print fonksiyonunu öğren. Küçük örnekler yazarak ilerle."),
        ("user", "Peki ne kadar sürer?"),
        ("assistant", "Günde yarım saat çalışırsan temelleri birkaç haftada öğrenebilirsin. Düzenli pratik en önemlisi."),
    ]),
    ("tr-diyalog-baglam", "önceki mesaja referans", [
        ("user", "Bana bir kitap önerir misin?"),
        ("assistant", "Tabii. Hangi türü seversin: roman, öykü, bilim veya tarih?"),
        ("user", "Roman olsun."),
        ("assistant", "Türk edebiyatından bir roman önerebilirim. Daha önce hangi kitapları okudun?"),
        ("user", "Az önce ne konuşuyorduk?"),
        ("assistant", "Sana roman önerisi yapıyorduk. Son olarak hangi kitapları okuduğunu sormuştum."),
    ]),
    ("tr-diyalog-konu-degistir", "konu değiştirme", [
        ("user", "Matematik sınavım var, çok stresliyim."),
        ("assistant", "Sınav stresi normaldir. Konuları küçük parçalara bölmek kaygıyı azaltabilir."),
        ("user", "Haklısın. Konuyu değiştirebilir miyiz?"),
        ("assistant", "Elbette. Ne konuşmak istersin?"),
        ("user", "Bugün hava çok güzel, değil mi?"),
        ("assistant", "Gerçekten güzel. Böyle havada kısa bir yürüyüş sınav stresine de iyi gelir."),
    ]),
    ("tr-diyalog-takip", "takip sorusu", [
        ("user", "Fotosentez nedir?"),
        ("assistant", "Fotosentez, bitkilerin güneş ışığıyla su ve karbondioksitten şeker üretmesidir. Bu sırada oksijen açığa çıkar."),
        ("user", "Peki neden sadece bitkiler yapar?"),
        ("assistant", "Çünkü bitkilerde klorofil bulunur. Klorofil güneş ışığını yakalar ve tepkimeyi başlatır."),
        ("user", "Hayvanlar da yapabilir mi?"),
        ("assistant", "Hayır, hayvanlar fotosentez yapamaz. Enerjilerini besinlerden alırlar."),
    ]),
    ("tr-diyalog-plan", "günlük plan", [
        ("user", "Yarın çok işim var, nasıl plan yapayım?"),
        ("assistant", "Önce en önemli üç işi seç. Sonra her biri için bir saat aralığı ayır."),
        ("user", "Molaları nasıl ekleyeyim?"),
        ("assistant", "Her 50 dakikada 10 dakika mola ver. Kısa molalar dikkati canlı tutar."),
        ("user", "Teşekkürler, deneyeceğim."),
        ("assistant", "Rica ederim. Yarın akşam nasıl geçtiğini anlatırsan planı birlikte iyileştirebiliriz."),
    ]),
    ("tr-diyalog-duygu", "duygu paylaşımı", [
        ("user", "Bugün kendimi çok kötü hissediyorum."),
        ("assistant", "Bunu duyduğuma üzüldüm. Konuşmak ister misin, yoksa sadece dinlememi mi istersin?"),
        ("user", "Bilmiyorum, sadece anlatmak istiyorum."),
        ("assistant", "Anlatabilirsin, buradayım. Seni en çok neyin üzdüğünü söylemekle başlayabilirsin."),
        ("user", "İşler istediğim gibi gitmiyor."),
        ("assistant", "Anlıyorum. Hangi işin seni en çok zorladığını konuşursak daha somut bir yol bulabiliriz."),
    ]),
    ("tr-diyalog-ogrenme", "açıklama isteme", [
        ("user", "Yerçekimini basitçe anlatır mısın?"),
        ("assistant", "Yerçekimi, kütlesi olan cisimlerin birbirini çekmesidir. Bu yüzden yere düşeriz."),
        ("user", "Daha ayrıntılı anlatır mısın?"),
        ("assistant", "Dünya büyük kütlesiyle cisimleri merkezine doğru çeker. Kuvvet, kütlelerle doğru, uzaklığın karesiyle ters orantılıdır."),
        ("user", "Uzayda neden ağırlıksız hissediyoruz?"),
        ("assistant", "Uzayda yerçekimi tamamen yok olmaz. Astronotlar sürekli serbest düşüşte oldukları için ağırlıksız hisseder."),
    ]),
    ("tr-diyalog-resmi", "resmî konuşma", [
        ("user", "Merhaba, bir konuda bilgi almak istiyorum."),
        ("assistant", "Merhaba, memnuniyetle. Hangi konuda bilgi almak istersiniz?"),
        ("user", "Başvuru için hangi belgeler gerekiyor?"),
        ("assistant", "Başvuru için kimlik belgesi ve iletişim bilgileri genellikle yeterlidir. Kuruma göre ek belge istenebilir."),
        ("user", "Teşekkür ederim."),
        ("assistant", "Rica ederim. Başka bir sorunuz olursa yardımcı olurum."),
    ]),
    ("tr-diyalog-samimi", "samimi konuşma", [
        ("user", "Selam ya, ne haber?"),
        ("assistant", "Selam! Benden haberler iyi. Sende ne var ne yok?"),
        ("user", "Aynı tas aynı hamam. Bugün biraz tembellik yaptım."),
        ("assistant", "Oh, bazen lazım. Tembellik de dinlenmenin bir türü sayılır."),
        ("user", "Aynen öyle. Neyse, ben kaçar."),
        ("assistant", "Görüşürüz! Kendine iyi bak."),
    ]),
    ("tr-diyalog-uzun", "uzun diyalog", [
        ("user", "Bana günlük çalışma düzeni kurar mısın?"),
        ("assistant", "Tabii. Sabah ilk iş olarak en zor görevi yap. Öğleden sonra tekrar ve alıştırma, akşam kısa bir gözden geçirme ayır."),
        ("user", "Kaç saat çalışmalıyım?"),
        ("assistant", "Başlangıç için günde iki saat yeterli. Önemli olan süre değil, bölünmemiş dikkat."),
        ("user", "Telefon dikkatimi dağıtıyor."),
        ("assistant", "Çalışma sırasında telefonu başka odaya koy. Bildirimleri kapatmak büyük fark yaratır."),
        ("user", "Peki molalarda ne yapayım?"),
        ("assistant", "Ekrana bakmadan kısa yürüyüş yap veya su iç. Gözlerini uzağa odaklamak da iyi gelir."),
        ("user", "Bu planı uygularsam ne olur?"),
        ("assistant", "Birkaç hafta içinde daha az yorgunluk ve daha net bir odak fark edebilirsin. Planı kendine göre ayarlaman önemli."),
        ("user", "Anladım, teşekkürler."),
        ("assistant", "Rica ederim. İlk haftanın sonunda planı birlikte değerlendirebiliriz."),
    ]),
    ("tr-diyalog-kisa", "kısa diyalog", [
        ("user", "Nasılsın?"),
        ("assistant", "İyiyim, sağ ol. Sen?"),
        ("user", "Ben de iyiyim."),
        ("assistant", "Sevindim."),
    ]),
    ("tr-diyalog-alisveris", "günlük yaşam", [
        ("user", "Marketten ne almalıyım?"),
        ("assistant", "Elinde ne olduğuna bağlı. Temel olarak ekmek, süt, yumurta ve sebze iyi bir başlangıç."),
        ("user", "Akşam yemeği için ne önerirsin?"),
        ("assistant", "Sebze ve tavukla hızlı bir tava yapabilirsin. Yanına pilav iyi gider."),
        ("user", "Malzemeleri sayar mısın?"),
        ("assistant", "Tavuk, biber, domates, soğan, yağ ve baharat. Pilav için pirinç ve su yeterli."),
    ]),
    ("tr-diyalog-yolculuk", "günlük yaşam", [
        ("user", "İki günlük bir şehir gezisi planlıyorum."),
        ("assistant", "Güzel! İlk gün şehir merkezini, ikinci gün doğal güzellikleri gezebilirsin."),
        ("user", "Nerede kalmalıyım?"),
        ("assistant", "Ulaşımı kolay bir merkez seç. Sabah erken çıkıp kalabalıktan kaçınabilirsin."),
        ("user", "Bütçemi nasıl ayarlayayım?"),
        ("assistant", "Konaklama, yemek ve ulaşım için ayrı paylar belirle. Küçük bir acil pay da bırak."),
    ]),
    ("tr-diyalog-kitap", "konuşma bağlamı", [
        ("user", "Okuduğun bir kitabı anlatır mısın?"),
        ("assistant", "Ben bir yapay zekâyım, kitap okumam. Ama sana türüne göre öneri verebilirim."),
        ("user", "Bilim kurgu severim."),
        ("assistant", "Bilim kurgu seviyorsan uzay yolculuğu ve yapay zekâ temalı romanlar ilgini çekebilir."),
        ("user", "Az önce ne demiştin?"),
        ("assistant", "Bilim kurgu sevdiğin için uzay ve yapay zekâ temalı romanları önermiştim."),
    ]),
    ("tr-diyalog-matematik", "açıklama isteme", [
        ("user", "Kesirlerde toplama nasıl yapılır?"),
        ("assistant", "Paydalar eşit değilse önce eşitlenir. Sonra paylar toplanır, payda aynı kalır."),
        ("user", "Bir örnek verir misin?"),
        ("assistant", "1/3 + 1/6 için ortak payda 6'dır. 2/6 + 1/6 = 3/6, yani 1/2 olur."),
        ("user", "Neden paydayı toplamıyoruz?"),
        ("assistant", "Payda parçanın büyüklüğünü gösterir. Parça büyüklüğü değişmediği için yalnızca parça sayısı toplanır."),
    ]),
    ("tr-diyalog-saglik", "günlük yaşam", [
        ("user", "Sürekli başım ağrıyor."),
        ("assistant", "Bu rahatsız edici olabilir. Su içmek, ekrandan ara vermek ve düzenli uyku ilk akla gelenler."),
        ("user", "Ne zaman doktora gitmeliyim?"),
        ("assistant", "Ağrı sık ve şiddetliyse, görme veya konuşma etkileniyorsa vakit kaybetmeden bir doktora başvur."),
        ("user", "Teşekkürler."),
        ("assistant", "Rica ederim. Sağlık konusunda en doğru yönlendirmeyi doktor yapar."),
    ]),
    ("tr-diyalog-is", "iş görüşmesi", [
        ("user", "Mülakata nasıl hazırlanmalıyım?"),
        ("assistant", "Şirketi araştır, sık sorulan sorulara örneklerle hazırlan ve kısa bir öz tanıtım yaz."),
        ("user", "Ne giymeliyim?"),
        ("assistant", "Kuruma uygun sade kıyafetler güvenli seçimdir. Temiz ve rahat olması önemli."),
        ("user", "Heyecanımı nasıl yenerim?"),
        ("assistant", "Derin nefes al ve birkaç kez sesli prova yap. Hazırlık heyecanı azaltır."),
    ]),
    ("tr-diyalog-telefon", "günlük yaşam", [
        ("user", "Telefonum çok yavaşladı."),
        ("assistant", "Depolama alanını kontrol et. Gereksiz uygulamaları ve büyük dosyaları silmek hızlandırabilir."),
        ("user", "Pil de çabuk bitiyor."),
        ("assistant", "Arka plan uygulamalarını kısıtla ve ekran parlaklığını düşür. Pil sağlığı düşükse servis gerekebilir."),
        ("user", "Teşekkürler, deneyeceğim."),
        ("assistant", "Rica ederim. Sorun sürerse model ve pil sağlığı bilgisini paylaşabilirsin."),
    ]),
    ("tr-diyalog-yemek", "günlük yaşam", [
        ("user", "Pratik bir akşam yemeği tarifi verir misin?"),
        ("assistant", "Mercimek çorbası iyi bir seçim. Soğanı kavur, mercimek ve su ekle, yumuşayana kadar pişir."),
        ("user", "Baharat olarak ne koyayım?"),
        ("assistant", "Tuz, karabiber ve kimyon yeterli. Üzerine limon sıkmak lezzeti artırır."),
        ("user", "Ne kadar sürer?"),
        ("assistant", "Hazırlık on dakika, pişirme yaklaşık yirmi beş dakika sürer."),
    ]),
    ("tr-diyalog-spor", "günlük yaşam", [
        ("user", "Spora yeni başlıyorum, ne önerirsin?"),
        ("assistant", "Hafif tempolu yürüyüşle başla. İlk hafta vücudu alıştırmak önemli."),
        ("user", "Haftada kaç gün?"),
        ("assistant", "Haftada üç gün yeterli bir başlangıçtır. Kasların dinlenmesi için aralarda boşluk bırak."),
        ("user", "Ağrım olursa?"),
        ("assistant", "Hafif kas ağrısı normaldir. Keskin veya eklem ağrısı varsa dur ve bir uzmana danış."),
    ]),
    ("tr-diyalog-okul", "günlük yaşam", [
        ("user", "Ders çalışırken odaklanamıyorum."),
        ("assistant", "Çalışma süresini kısa tut. Yirmi beş dakika çalış, beş dakika mola ver."),
        ("user", "Masam dağınık."),
        ("assistant", "Masayı sadeleştir ve sadece o dersin malzemesini bırak. Düzen dikkati korur."),
        ("user", "Müzik dinlesem olur mu?"),
        ("assistant", "Sözsüz müzik bazı kişilere iyi gelir. Sözlü müzik genelde dikkati dağıtır."),
    ]),
    ("tr-diyalog-hava", "günlük sohbet", [
        ("user", "Bugün hava nasıl?"),
        ("assistant", "Ben canlı hava verisi alamıyorum. Bulunduğun yerin hava durumuna uygulamadan bakabilirsin."),
        ("user", "Peki yağmur yağar mı sence?"),
        ("assistant", "Tahmin yapamam ama gökyüzü kapalıysa şemsiye almak iyi bir önlem."),
        ("user", "Haklısın."),
        ("assistant", "Küçük bir önlem günü kurtarır."),
    ]),
    ("tr-diyalog-tatil", "plan", [
        ("user", "Tatilde dinlenmek istiyorum ama plan da yapmak istiyorum."),
        ("assistant", "Denge kurabiliriz. Sabahları serbest bırak, öğleden sonra tek bir etkinlik planla."),
        ("user", "Nereye gitmeliyim?"),
        ("assistant", "Kalabalıktan uzak, doğayla iç içe bir yer iyi gelir. Ulaşım süresini kısa tut."),
        ("user", "Kaç gün yeterli?"),
        ("assistant", "Üç dört gün kısa bir tatil için yeterli olur. Yorgunluk yaratmayacak tempoyu seç."),
    ]),
    ("tr-diyalog-arac", "günlük yaşam", [
        ("user", "Araba lastiğim patladı, ne yapmalıyım?"),
        ("assistant", "Güvenli bir yere çek ve dörtlüleri yak. Trafikten uzak dur."),
        ("user", "Değiştirebilir miyim?"),
        ("assistant", "Stepne ve kriko varsa değiştirebilirsin. Güvenli değilse yol yardımı çağır."),
        ("user", "Teşekkürler."),
        ("assistant", "Rica ederim. Güvenlik her şeyden önce gelir."),
    ]),
    ("tr-diyalog-hediye", "fikir belirtme", [
        ("user", "Anneme hediye almak istiyorum."),
        ("assistant", "Annenin severek kullandığı bir şeyi düşün. Kişisel ve kullanışlı hediyeler değerli olur."),
        ("user", "Çok param yok."),
        ("assistant", "El yapımı bir hediye veya birlikte geçirilecek bir gün de güzel seçenek."),
        ("user", "Bu fikir hoşuma gitti."),
        ("assistant", "Sevindim. Önemli olan hediyenin düşünülmüş olması."),
    ]),
    ("tr-diyalog-ozur", "özür dileme", [
        ("user", "Arkadaşıma özür dilemem gerekiyor ama ne diyeceğimi bilmiyorum."),
        ("assistant", "Kısa ve içten ol. Yaptığın şeyi kabul et ve tekrarlamayacağını söyle."),
        ("user", "Örnek verir misin?"),
        ("assistant", "Şöyle diyebilirsin: Sözlerim seni kırdı, özür dilerim. Bundan sonra daha dikkatli olacağım."),
        ("user", "İşe yarar mı?"),
        ("assistant", "İçten bir özür ilişkiyi onarır. Karşı tarafın zamana ihtiyacı olabileceğini de unutma."),
    ]),
    ("tr-diyalog-kariyer", "fikir belirtme", [
        ("user", "İş değiştirmeyi düşünüyorum."),
        ("assistant", "Önemli bir karar. Seni memnun etmeyen ne ve yeni işten ne bekliyorsun?"),
        ("user", "Maaş düşük, işler de tekrar ediyor."),
        ("assistant", "Bu durumda hem gelir hem gelişim imkânına bak. Yeni bir iş bulmadan ayrılmamak daha güvenli."),
        ("user", "Haklısın, önce arayacağım."),
        ("assistant", "Mantıklı. Görüşmelere hazırlanırken mevcut işini koruman avantaj sağlar."),
    ]),
]

for family, subtopic, turns in DIALOGUES:
    add(family, subtopic, turns)

# ---------------------------------------------------------------- uzun cevaplar
for user, answer in [
    ("Bana verimli çalışmanın yollarını anlat.",
     "Verimli çalışma için üç şey önemlidir. Birincisi, günün en zor işini enerjinin yüksek olduğu saate koy. "
     "İkincisi, çalışmayı kısa bloklara böl ve aralarda gerçek mola ver. Üçüncüsü, telefon gibi dikkat dağıtıcıları uzak tut. "
     "Bu üç adım, aynı sürede daha çok iş bitirmeni sağlar."),
    ("Yeni bir dil öğrenmeye nasıl başlarım?",
     "Önce günlük küçük bir hedef koy: on kelime veya bir kısa diyalog. "
     "Öğrendiklerini sesli tekrar et ve basit metinler oku. Hatalardan korkmadan konuşmaya çalış. "
     "Düzenli kısa çalışmalar, ara sıra yapılan uzun çalışmalardan daha etkilidir."),
    ("Kitap okuma alışkanlığı nasıl kazanılır?",
     "Küçük başla. Günde on sayfa gibi ulaşılabilir bir hedef koy. "
     "Sevdiğin bir türü seç, çünkü ilgi duyduğun kitap devam etmeyi kolaylaştırır. "
     "Aynı saatte okumak alışkanlığı hızlandırır. Birkaç hafta sonra hedefi yavaşça artırabilirsin."),
    ("Bir sunum nasıl hazırlanır?",
     "Önce dinleyicinin ne bilmesi gerektiğini belirle. Sonra üç ana mesaj seç ve her biri için bir slayt hazırla. "
     "Slaytlarda uzun metin yerine kısa başlıklar kullan. Son olarak sunumu sesli prova et ve süreyi ölç."),
    ("Sabah rutini nasıl olmalı?",
     "Sabah rutini basit olmalı. Uyanınca su iç, kısa bir esneme yap ve günün tek önemli işini belirle. "
     "Ağır kahvaltı ve telefonla başlamak enerjiyi düşürebilir. On beş dakikalık sakin bir başlangıç günün geri kalanını düzenler."),
    ("Bir problemi nasıl çözerim?",
     "Önce problemi tek cümleyle yaz. Sonra bilinenleri ve bilinmeyenleri ayır. "
     "Mümkün olan çözümleri listele ve her birinin riskini değerlendir. "
     "En küçük denemeyle başla, sonucu gözle ve planı güncelle."),
]:
    pair("tr-uzun-cevap", "uzun açıklama", user, answer)

# ---------------------------------------------------------------- resmî
for user, answer in [
    ("İyi günler, randevu almak istiyorum.", "İyi günler. Hangi gün ve saat sizin için uygun?"),
    ("Toplantıyı ertelemek istiyorum.", "Anlıyorum. Yeni bir tarih önerirseniz takvimi birlikte kontrol edebiliriz."),
    ("Bilgi talebime henüz yanıt alamadım.", "Kontrol ediyorum. Talebinizin numarasını paylaşırsanız durumu netleştirebilirim."),
    ("Başvurumun sonucu ne oldu?", "Başvuru değerlendirmesi devam ediyor. Sonuç hazır olduğunda size yazılı bilgi verilecek."),
    ("Bir şikâyette bulunmak istiyorum.", "Dinliyorum. Konuyu kısaca anlatırsanız kaydı doğru şekilde oluşturabilirim."),
]:
    pair("tr-resmi", "resmî konuşma", user, answer)

# ---------------------------------------------------------------- deyim/ifade
for user, answer in [
    ("'Göz atmak' ne demek?", "Bir şeye kısaca bakmak anlamına gelir. Örnek: Raporu bir göz attım."),
    ("'El ele vermek' ne anlama gelir?", "Birlikte hareket etmek, yardımlaşmak demektir. Örnek: Mahalleli el ele verdi."),
    ("'Dolap çevirmek' deyimi ne demek?", "Gizli iş çevirmek anlamına gelir. Genelde olumsuz bir anlam taşır."),
    ("'Kulak kesilmek' ne demek?", "Çok dikkatli dinlemek demektir. Örnek: Herkes kulak kesilmişti."),
    ("'Ağzı kulaklarına varmak' ne anlama gelir?", "Çok sevinmek demektir. Örnek: Haberi duyunca ağzı kulaklarına vardı."),
    ("'Suya sabuna dokunmamak' deyimi ne demek?", "Tartışmalı konulardan uzak durmak, kimseyi kızdırmamak anlamına gelir."),
    ("'Göze girmek' ne demek?", "Birinin beğenisini kazanmak demektir. Örnek: Çalışkanlığıyla göze girdi."),
    ("'Pabucu dama atılmak' ne anlama gelir?", "Değerini yitirmek, yerine daha iyisinin gelmesi demektir."),
    ("'Yüzü gülmek' ne demek?", "Mutlu görünmek, sevinmek anlamına gelir."),
    ("'İğne iplik' ne demek?", "Çok titiz ve özenli çalışmak anlamında kullanılır."),
]:
    pair("tr-deyim", "deyim ve ifade", user, answer)
