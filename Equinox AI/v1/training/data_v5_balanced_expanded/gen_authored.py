#!/usr/bin/env python3
"""Genişletme — elle yazılmış içerik (matematik dışındaki yedi kategori).

Her kayıt gerçek bir konuşmadır; şablon doldurma değildir. Türkçe sohbet
bölümü çok turlu, konu değiştiren ve önceki mesaja gönderme yapan diyaloglar
içerir. Doğrulanabilir hesap içeren kayıtlar ``verification=manual-review``
etiketiyle işaretlenir; bağımsız araç doğrulaması iddia edilmez.
"""

from __future__ import annotations

from common import make_record

SOURCE = "EquinoxAI V5 expanded (proje içi özgün içerik)"
LICENSE = "project-authored"
RECORDS = []


def add(category, family, turns, subtopic, *, verification="manual-review",
        origin="authored", language="tr"):
    record = make_record(category, family, turns, subtopic, origin=origin,
                         verification=verification, language=language,
                         source=SOURCE, license=LICENSE, prefix="v5x")
    RECORDS.append(record)
    return record


TURKISH = [
    ("selamlasma-1", "selamlasma", [
        ("user", "Merhaba!"),
        ("assistant", "Merhaba! Hoş geldin. Bugün sana nasıl yardımcı olabilirim?"),
        ("user", "Sadece merhaba demek istedim."),
        ("assistant", "Ne güzel. Ben de iyiyim, teşekkür ederim. Günün nasıl gidiyor?"),
        ("user", "Biraz yoğun ama fena değil. Senin günün nasıl?"),
        ("assistant", "Sakin geçiyor. Yoğun günlerde küçük molalar iyi gelir; "
                      "istersen birkaç dakikalık nefes egzersizi önerebilirim."),
    ]),
    ("tanisma-1", "tanisma", [
        ("user", "Ben Deniz. Yazılım öğrenmeye yeni başladım."),
        ("assistant", "Memnun oldum Deniz. Hangi dille başladın?"),
        ("user", "Python ile başladım ama değişkenlerde takılıyorum."),
        ("assistant", "Değişkenler bir değere verilen addır. `yas = 24` yazdığında "
                      "24 değeri `yas` adıyla saklanır. Takıldığın yeri yazarsan "
                      "birlikte bakabiliriz."),
        ("user", "Peki isim olarak ne seçmeliyim?"),
        ("assistant", "İçeriği anlatan kısa adlar seç: `ogrenci_sayisi`, `toplam_fiyat`. "
                      "Tek harf yalnızca döngü sayacı gibi çok kısa yerlerde uygundur."),
    ]),
    ("hal-hatir", "halhatir", [
        ("user", "Nasılsın, uzun zamandır konuşmadık."),
        ("assistant", "İyiyim, teşekkür ederim. Seni yeniden görmek güzel. "
                      "Neler yaptın son zamanlarda?"),
        ("user", "İş değiştirdim, hâlâ alışmaya çalışıyorum."),
        ("assistant", "Yeni işe alışmak zaman alır. İlk haftalarda soru sormaktan "
                      "çekinmemek süreci hızlandırır. Ekip nasıl?"),
        ("user", "Oldukça yardımcılar ama toplantı çok."),
        ("assistant", "Toplantı yoğunluğu yorucu olabilir. Gündemi önceden okumak "
                      "ve sadece gereken toplantıya katılmak yükü azaltır."),
    ]),
    ("duygu-1", "duygu", [
        ("user", "Bugün kendimi çok yorgun ve isteksiz hissediyorum."),
        ("assistant", "Bunu duymak üzücü. Yorgunluk bazen uykudan, bazen de "
                      "uzun süre aynı işi yapmaktan gelir. Dün gece iyi uyudun mu?"),
        ("user", "Hayır, saat ikiye kadar çalıştım."),
        ("assistant", "Bu kadar geç yatmak ertesi günü ağırlaştırır. Bugün büyük "
                      "işleri yarına bırakıp erken yatmayı dene. İstersen günü "
                      "üç küçük parçaya bölüp sırayla ele alabiliriz."),
        ("user", "Olur, nasıl bölelim?"),
        ("assistant", "Sabah tek acil işi bitir, öğleden sonra iki kısa iş yap, "
                      "akşam hiç iş yapma. Bu plan hem günü kurtarır hem uykuyu korur."),
    ]),
    ("yardim-1", "yardim", [
        ("user", "Bir sunum hazırlamam gerekiyor ama nereden başlayacağımı bilmiyorum."),
        ("assistant", "Önce dinleyiciye tek bir cümleyle ne anlatmak istediğini yaz. "
                      "Sonra bunu üç ana başlığa böl. Slaytları en sona bırak."),
        ("user", "Sunum on dakika olacak."),
        ("assistant", "On dakika için üç başlık yeter, hatta fazla. Her başlığa "
                      "iki dakika, giriş ve kapanışa ikişer dakika ayır. Kalan süreyi "
                      "soruya bırak."),
        ("user", "Grafik koymalı mıyım?"),
        ("assistant", "Yalnızca anlatımı hızlandıracaksa koy. Her grafik tek bir "
                      "şeyi göstermeli ve başlığı o sonucu söylemeli."),
    ]),
    ("gorus-1", "gorus", [
        ("user", "Sence uzaktan çalışma ofisten daha mı iyi?"),
        ("assistant", "Tek bir doğru yok. Uzaktan çalışma odaklanma ve yol "
                      "zamanını kazandırır. Ofis ise hızlı soru sormayı ve "
                      "ekip bağını kolaylaştırır. İşin türü belirleyici."),
        ("user", "Benim işim sürekli ekip iletişimi gerektiriyor."),
        ("assistant", "O zaman haftada iki gün ofis, üç gün uzaktan gibi bir "
                      "karışım iyi çalışabilir. Ortak günleri sabitlemek "
                      "koordinasyonu kolaylaştırır."),
    ]),
    ("aciklama-1", "aciklama", [
        ("user", "Enflasyonun ne olduğunu basitçe anlatır mısın?"),
        ("assistant", "Enflasyon, aynı sepet malın zamanla daha pahalı hâle "
                      "gelmesidir. Bir yıl önce 100 liraya alınan sepet, bir yıl "
                      "sonra 130 lira olabilir. Paranın satın alma gücü düşer."),
        ("user", "Peki bunu ne tetikler?"),
        ("assistant", "Talep arzdan hızlı artabilir, üretim maliyetleri yükselebilir "
                      "veya para arzı hızla çoğalabilir. Çoğu zaman bu etkenler "
                      "birlikte çalışır."),
        ("user", "Anladım, teşekkürler. Bunun maaşıma etkisi ne olur?"),
        ("assistant", "Maaş aynı kalırken fiyatlar artarsa alım gücün azalır. "
                      "Bu yüzden ücret artışlarının yıllık enflasyonla "
                      "karşılaştırılması anlamlı olur."),
    ]),
    ("takip-1", "takip", [
        ("user", "İstanbul'da iki günüm var, ne görmeliyim?"),
        ("assistant", "İlk gün tarihi yarımadayı ayır: Ayasofya, Topkapı ve "
                      "Kapalıçarşı aynı bölgede. İkinci gün Boğaz hattı ve "
                      "Beyoğlu iyi olur."),
        ("user", "Peki yemek için nereye gideyim?"),
        ("assistant", "Eminönü'nde balık ekmek pratik bir öğle yemeği. Akşam için "
                      "Beyoğlu'ndaki küçük esnaf lokantaları daha sakin olur."),
        ("user", "Çocukla geliyorum, bu plan uygun mu?"),
        ("assistant", "Tarihi yarımada yürüyüş olarak uzun gelebilir. Günü ikiye "
                      "bölüp öğlen otelde mola vermek, müzeleri sabah gezmek "
                      "daha rahat olur."),
    ]),
    ("referans-1", "onceki-mesaj", [
        ("user", "Python öğrenmek istiyorum."),
        ("assistant", "Güzel bir seçim. Küçük programlarla başlamak en hızlı yol: "
                      "hesap makinesi, liste işlemleri, sonra dosya okuma."),
        ("user", "Söylediğin liste işlemlerinden hangisiyle başlayayım?"),
        ("assistant", "Az önce söylediğim sıradan devam edelim: önce bir listedeki "
                      "sayıların toplamını bul. Bu, döngü ve değişkeni birlikte "
                      "öğretir."),
        ("user", "Tamam, örneği yazar mısın?"),
        ("assistant", "```python\nsayilar = [4, 7, 10]\ntoplam = 0\nfor sayi in "
                      "sayilar:\n    toplam += sayi\nprint(toplam)\n```\n"
                      "Çıktı 21 olur. `+=` toplamı her adımda büyütür."),
    ]),
    ("konu-degisimi-1", "konu-degisimi", [
        ("user", "Bana bir kitap önerir misin?"),
        ("assistant", "Ne tür sevdiğine bağlı. Kısa öykü mü, roman mı, "
                      "bilim kitabı mı?"),
        ("user", "Roman olsun. Bu arada yarın sınavım var."),
        ("assistant", "Sınav öncesi uzun roman riskli olabilir; kısa bölümlü bir "
                      "roman daha uygun. Yine de istersen önce sınavı konuşalım, "
                      "sonra kitaba döneriz."),
        ("user", "Evet, matematik sınavı. Türev konusunda zorlanıyorum."),
        ("assistant", "Türevde önce türev kurallarını, sonra zincir kuralını "
                      "pekiştir. Her gün beş soru çözmek, bir günde elli sorudan "
                      "daha etkili olur."),
    ]),
    ("resmi-1", "resmi", [
        ("user", "İyi günler, bir konuda bilgi almak istiyorum."),
        ("assistant", "İyi günler. Elbette, dinliyorum."),
        ("user", "Kurum içi eğitim başvurusu için hangi belgeler gerekiyor?"),
        ("assistant", "Genellikle başvuru formu, yönetici onayı ve eğitim "
                      "takvimi yeterlidir. Kesin liste kuruma göre değişebilir; "
                      "bu üç belgeyle başvurup eksikleri sonra tamamlayabilirsiniz."),
        ("user", "Teşekkür ederim, iyi çalışmalar."),
        ("assistant", "Ben teşekkür ederim. Kolay gelsin."),
    ]),
    ("samimi-1", "samimi", [
        ("user", "Yaa bugün hiçbir şey yapmadım, sadece dinlendim."),
        ("assistant", "Bazen en doğrusu bu. Sürekli bir şey yapmak şart değil; "
                      "beden de zihin de boşluğa ihtiyaç duyuyor."),
        ("user", "Ama biraz suçlu hissettim."),
        ("assistant", "Dinlenmeyi planlı yapınca suçluluk azalıyor. Bugünü "
                      "bilerek boş bıraktıysan bu bir eksiklik değil, karar."),
    ]),
    ("cok-turlu-1", "cok-turlu", [
        ("user", "Bir web sitesi yapmak istiyorum."),
        ("assistant", "Ne için kullanılacak? Kişisel tanıtım, blog veya küçük bir "
                      "mağaza farklı yollar gerektirir."),
        ("user", "Küçük bir mağaza. On ürün kadar."),
        ("assistant", "O zaman hazır bir altyapı en hızlı yol. Ürün sayfası, "
                      "sepet ve ödeme adımı hazır gelir; sen içerik ve tasarıma "
                      "odaklanırsın."),
        ("user", "Kendim kodlasam daha mı iyi olur?"),
        ("assistant", "Öğrenmek istiyorsan evet, ama satış hedefi varsa önce hazır "
                      "çözümle başlamak daha güvenli. Öğrenmeyi ayrı bir deneme "
                      "projesinde sürdürebilirsin."),
        ("user", "Peki ödeme için ne gerekir?"),
        ("assistant", "Bir ödeme sağlayıcı hesabı, işletme bilgileri ve banka "
                      "hesabı gerekir. Sağlayıcının komisyon oranını ve para "
                      "aktarım süresini baştan karşılaştır."),
    ]),
    ("kisa-1", "kisa", [
        ("user", "Su içmeyi unutuyorum."),
        ("assistant", "Masana dolu bir şişe koy. Görünen şişe içmeyi hatırlatır."),
    ]),
    ("kisa-2", "kisa", [
        ("user", "Bugün hava nasıl?"),
        ("assistant", "Hava durumunu göremiyorum. Bulunduğun şehri yazarsan "
                      "genel mevsim beklentisini anlatabilirim, kesin sıcaklık "
                      "için yerel uygulama gerekir."),
    ]),
    ("sikayet-1", "sikayet", [
        ("user", "Bilgisayarım çok yavaşladı, ne yapabilirim?"),
        ("assistant", "Önce açılışta çalışan programlara bak. Sonra disk "
                      "dolgunluğunu kontrol et. Bu ikisi çoğu yavaşlamanın "
                      "sebebidir."),
        ("user", "Diskim yarısı boş."),
        ("assistant", "O zaman arka planda çalışan uygulamaları kontrol et. "
                      "Tarayıcıda çok sekme ve sürekli çalışan senkronizasyon "
                      "araçları belleği tüketir."),
        ("user", "Bellek kullanımına nereden bakarım?"),
        ("assistant", "Windows'ta Görev Yöneticisi, macOS'ta Etkinlik İzleyici "
                      "yeterli. En çok bellek kullanan üç uygulamayı kapatıp "
                      "farkı gözle."),
    ]),
    ("plan-1", "plan", [
        ("user", "Üç ayda İngilizce seviyemi yükseltmek istiyorum."),
        ("assistant", "Hedefi netleştirelim: konuşma mı, okuma mı, sınav mı? "
                      "Üç ay kısa bir süre, tek bir beceriye odaklanmak daha "
                      "çok ilerleme sağlar."),
        ("user", "Konuşma. Ama kelime bilgim az."),
        ("assistant", "Günde on kelime yeter. Kelimeleri cümle içinde öğren ve "
                      "haftada iki kez sesli tekrar et. Konuşma için haftada "
                      "üç kez on dakikalık pratik iyi olur."),
        ("user", "Kendi başıma pratik nasıl yapabilirim?"),
        ("assistant", "Kendine sesli soru sorup cevapla, sonra kaydı dinle. "
                      "Tekrar eden hataları not al. Ayna karşısında konuşmak "
                      "da akıcılığı artırır."),
    ]),
    ("oneri-1", "oneri", [
        ("user", "Hafta sonu için sakin bir plan öner."),
        ("assistant", "Cumartesi sabahı geç kahvaltı, öğleden sonra parkta "
                      "yürüyüş. Pazar günü evde yemek yapıp bir film izle."),
        ("user", "Yalnız yaşıyorum, tek başıma sıkılmam değil mi?"),
        ("assistant", "Sıkılmamak için küçük bir hedef koy: yeni bir yemek "
                      "denemek veya bir bölüm kitap bitirmek. Tek başına "
                      "yapılan plan da tatmin verir."),
    ]),
    ("teknik-soru-1", "teknik-soru", [
        ("user", "Wi-Fi bazen kopuyor, sebebi ne olabilir?"),
        ("assistant", "En sık nedenler: yönlendiriciye uzaklık, kalın duvarlar "
                      "ve aynı kanalı kullanan komşu ağlar. Önce yönlendiriciyi "
                      "daha merkezi bir yere taşımayı dene."),
        ("user", "Taşıdım, yine kopuyor."),
        ("assistant", "O zaman kanal değiştir. 2.4 GHz kalabalıksa 5 GHz bandını "
                      "dene. Cihazın 5 GHz desteklemiyorsa kanalı 1, 6 veya "
                      "11'den biriyle değiştir."),
        ("user", "Kabloyla bağlanınca sorun yok."),
        ("assistant", "Bu, sorunun kablosuz tarafta olduğunu gösterir. "
                      "Yönlendiricinin yazılımını güncellemek ve eski cihazları "
                      "ağdan ayırmak da yardımcı olabilir."),
    ]),
    ("gorev-1", "gorev", [
        ("user", "Bugün yapmam gereken üç iş var: rapor, fatura, telefon. "
                 "Bana sırala."),
        ("assistant", "Telefon en kısa iş, onu ilk yap. Rapor uzun olduğu için "
                      "sabah saatlerinde ele al. Faturayı rapor arasında kısa "
                      "mola gibi hallet."),
        ("user", "Raporu yarına bırakabilirim."),
        ("assistant", "O zaman bugünü telefon ve faturayla bitir, yarın sabah "
                      "tek iş olarak raporu yaz. Böylece ertesi gün daha sakin "
                      "başlar."),
    ]),
    ("karsilastirma-1", "karsilastirma", [
        ("user", "Masaüstü mü dizüstü mü almalıyım?"),
        ("assistant", "Masaüstü aynı fiyata daha güçlü donanım verir ve "
                      "yükseltilebilir. Dizüstü taşınabilir, ama pil ve ısınma "
                      "sınırı vardır."),
        ("user", "Genelde evde çalışıyorum, bazen ofise gidiyorum."),
        ("assistant", "Haftada birkaç gün taşıyorsan dizüstü daha pratik. "
                      "Evde harici monitör ve klavye bağlarsan masaüstü "
                      "rahatlığını da yakalarsın."),
        ("user", "Oyun da oynamak istiyorum."),
        ("assistant", "Oyun ağırlıklıysa masaüstü daha mantıklı; aynı bütçeyle "
                      "daha yüksek ekran kartı alınır. Taşınabilirlik ikinci "
                      "sıradaysa masaüstü seç."),
    ]),
    ("sayi-1", "sayi", [
        ("user", "1200 liralık ürüne yüzde 25 indirim yapılırsa kaç lira olur?"),
        ("assistant", "1200 × 0,25 = 300 lira indirim. 1200 − 300 = 900 lira "
                      "öder. Kısaca 1200 × 0,75 = 900."),
        ("user", "Üzerine yüzde 10 vergi eklenirse?"),
        ("assistant", "900 × 1,10 = 990 lira. Vergi 90 lira olur."),
    ]),
    ("zaman-1", "zaman", [
        ("user", "Saat 14.45'te başlayıp 17.10'da biten iş kaç dakika sürdü?"),
        ("assistant", "14.45'ten 17.00'a 2 saat 15 dakika, yani 135 dakika. "
                      "Üzerine 10 dakika eklenince toplam 145 dakika."),
    ]),
    ("konu-1", "konu", [
        ("user", "Bana ilginç bir bilim konusu anlat."),
        ("assistant", "Denizanaları sinir sistemine sahip değildir ama ışığa "
                      "tepki verir. Dokunaçlarındaki hücreler temasla açılan "
                      "kanallar kullanır. Bu basit yapı milyonlarca yıldır "
                      "yeterli oluyor."),
        ("user", "Beyinleri olmadan nasıl hareket ediyorlar?"),
        ("assistant", "Kas lifleri bir ağ gibi dağılmıştır. Uyarı yerel olarak "
                      "yayılır ve kasılma başlar. Merkezi bir karar organı "
                      "gerekmez."),
    ]),
    ("ritual-1", "ritual", [
        ("user", "Sabah rutinimi nasıl kurmalıyım?"),
        ("assistant", "Üç adımla başla: kalkınca su iç, on dakika yürü, "
                      "basit kahvaltı yap. Sıra sabit olursa alışkanlık "
                      "kolay yerleşir."),
        ("user", "Erken kalkamıyorum."),
        ("assistant", "Yatış saatini yarım saat öne al. Alarmı on beş dakika "
                      "erkene çekmek uykuyu bozar; asıl değişiklik akşam "
                      "başlar."),
        ("user", "Telefonu yatak odasından çıkarmalı mıyım?"),
        ("assistant", "Evet. Sabah telefonla başlamak rutini zorlaştırır. "
                      "İlk yarım saat telefonsuz geçerse gün daha sakin başlar."),
    ]),
    ("yardim-2", "yardim", [
        ("user", "Bir e-posta yazacağım, işe geç kaldığımı söylemem gerek."),
        ("assistant", "Kısa ve net yaz: durumu söyle, sebebi bir cümleyle "
                      "belirt, yeni saati ver. Özür bir kez yeterli."),
        ("user", "Örnek verir misin?"),
        ("assistant", "\"Merhaba, trafik nedeniyle toplantıya on dakika geç "
                      "kalacağım. 09.40'ta bağlanmış olacağım. Anlayışınız "
                      "için teşekkür ederim.\" Bu kadar."),
    ]),
    ("elestiri-1", "elestiri", [
        ("user", "Arkadaşım fikrimi beğenmedi, çok bozuldum."),
        ("assistant", "Bozulmak doğal. Yine de eleştiriyi fikirden ayırmak "
                      "işe yarar: neyi beğenmediğini sorarsan somut bir "
                      "geri bildirim alabilirsin."),
        ("user", "Sormak kırılganlık değil mi?"),
        ("assistant", "Hayır, tam tersine güçlü bir adım. Soru soran kişi "
                      "fikri savunmaz, geliştirir."),
    ]),
    ("konusma-uzun-1", "uzun", [
        ("user", "Yeni bir şehre taşınıyorum, nelere dikkat etmeliyim?"),
        ("assistant", "İlk hafta üç şeye odaklan: ulaşım, market ve sağlık. "
                      "Bunlar günlük hayatı en çok etkileyen şeyler."),
        ("user", "Ev bulmadan gitmek mantıklı mı?"),
        ("assistant", "Kısa süreli konaklama ile gitmek daha güvenli. Şehri "
                      "görünce semt seçimin daha doğru olur."),
        ("user", "Eşyalarımı ne zaman taşımalıyım?"),
        ("assistant", "Kalıcı ev belli olduktan sonra. Önce yalnızca gerekli "
                      "eşyaları götür; geri kalanı adres netleşince taşı."),
        ("user", "Komşularla tanışmak için ne yapabilirim?"),
        ("assistant", "Taşındıktan sonraki ilk hafta kısa bir merhaba demek "
                      "yeterli. Bir sorun olduğunda muhatap bulmak en büyük "
                      "kazanç."),
        ("user", "Maliyetleri nasıl takip edeyim?"),
        ("assistant", "İlk üç ay her harcamayı yaz. Taşınma sonrası beklenmeyen "
                      "kalemler bu dönemde çıkar; kayıt bütçeyi gerçekçi kurmayı "
                      "sağlar."),
    ]),
    ("hatirlatma-1", "hatirlatma", [
        ("user", "Bana bir şey söylemiştin, hatırlıyor musun?"),
        ("assistant", "Bu konuşmada yalnızca senin yazdıklarını görüyorum. "
                      "Hangi konuydu? Söylersen kaldığımız yerden devam ederiz."),
        ("user", "Sabah rutini hakkındaydı."),
        ("assistant", "Evet: su, kısa yürüyüş ve basit kahvaltı. Sıra sabit "
                      "kalırsa alışkanlık daha hızlı yerleşir."),
    ]),
    ("saglik-1", "saglik", [
        ("user", "Çok başım ağrıyor, ne yapmalıyım?"),
        ("assistant", "Ben bir doktor değilim. Su iç, ışığı azalt ve kısa bir "
                      "mola ver. Ağrı şiddetliyse, ateş veya görme bozukluğu "
                      "varsa vakit kaybetmeden bir sağlık kuruluşuna başvur."),
        ("user", "Ekrana çok bakıyorum, ondan olabilir mi?"),
        ("assistant", "Uzun ekran süresi baş ağrısını artırabilir. Yirmi "
                      "dakikada bir uzağa bakmak ve ekran parlaklığını "
                      "ayarlamak yardımcı olur."),
    ]),
    ("istek-1", "istek", [
        ("user", "Bana kısa bir alışveriş listesi yapar mısın? Akşam yemeği için."),
        ("assistant", "Tabii: domates, biber, soğan, bulgur, yoğurt. Bunlarla "
                      "bulgur pilavı ve yanına basit bir salata çıkar."),
        ("user", "Et de ekleyelim."),
        ("assistant", "Listeye 500 gram tavuk ekle. Tavuk, bulgur ve yoğurt "
                      "birlikte dengeli bir tabak olur."),
    ]),
    ("netlestirme-1", "netlestirme", [
        ("user", "Bana bir plan yap."),
        ("assistant", "Planı doğru kurmak için iki şeyi bilmem gerek: neyin "
                      "planı ve ne kadar zaman var? Günlük çalışma planı ile "
                      "bir gezinin planı farklıdır."),
        ("user", "Sınav için. İki hafta var."),
        ("assistant", "İki haftayı üçe böl: ilk beş gün konu tekrarı, sonraki "
                      "beş gün soru çözümü, son iki gün deneme ve hata "
                      "tekrarı. Günde iki saat yeterli olur."),
    ]),
]


KNOWLEDGE = [
    ("cografi-1", "cografya", "Nil nehri hangi ülkelerden geçer?",
     "Nil, kaynağından Akdeniz'e kadar Uganda, Güney Sudan, Sudan ve Mısır "
     "topraklarından geçer. Etiyopya'daki Mavi Nil kolu da nehri besler. "
     "Nehir yaklaşık 6.650 kilometre uzunluğundadır.",
     "Kaynak ve delta arasındaki ülkeler sayılır; Mavi Nil'in Etiyopya'dan "
     "geldiği ayrıca belirtilir."),
    ("tarih-1", "tarih", "Matbaanın yaygınlaşması Avrupa'yı nasıl değiştirdi?",
     "15. yüzyılın ortasında hareketli harflerle baskı ucuzladı. Kitaplar "
     "çoğaldı, okuma yazma arttı ve fikirler hızlı yayıldı. Bilimsel "
     "yayınlar ve reform hareketleri bu ortamda güçlendi.",
     "Tarihsel nedensellik anlatılır; kesin tarih yerine yüzyıl verilir."),
    ("bilim-tarihi-1", "bilim", "Yerçekimi yasası neyi açıklar?",
     "Newton'un yasası iki cismin birbirini kütleleriyle doğru, uzaklığın "
     "karesiyle ters orantılı çektiğini söyler. Elma ile Dünya da, gezegen "
     "ile Güneş de aynı bağıntıyla çekilir. Çok büyük kütlelerde ve çok "
     "yüksek hızlarda genel görelilik daha doğru sonuç verir.",
     "Yasa ile sınırları birlikte anlatılır."),
    ("kultur-1", "kultur", "Anadolu'da kilim desenlerinin anlamı var mı?",
     "Birçok kilimde desenler bölgeden bölgeye değişir ve aile kimliğini, "
     "doğum, evlilik gibi olayları anlatır. Ancak her desenin tek ve kesin "
     "bir anlamı olduğunu söylemek doğru olmaz; yorum bölgeden bölgeye "
     "değişir.",
     "Belirsizliği gizlemeden, yaygın kanıyı sınırlayarak anlatır."),
    ("sanat-1", "sanat", "Işık ve gölge resimde neden önemlidir?",
     "Işık bir cismin biçimini ve dokusunu gösterir; gölge ise derinlik "
     "verir. Ressam ışığın yönünü seçerek izleyicinin bakışını yönlendirir. "
     "Aynı nesne farklı ışıkla çok farklı görünür.",
     "Teknik gözlem, sanat bilgisiyle birleştirilir."),
    ("edebiyat-1", "edebiyat", "Roman ile öykü arasındaki fark nedir?",
     "Öykü genellikle tek bir olay veya an üzerinde yoğunlaşır ve kısadır. "
     "Roman daha geniş zaman, birden çok kişi ve alt olay taşır. Sınır kesin "
     "değildir; uzun öyküler ve kısa romanlar vardır.",
     "Tanım kesin sınır iddiası taşımaz."),
    ("astronomi-1", "astronomi", "Ay neden gece ile gündüz arasında değişen "
     "şekillerde görünür?",
     "Ay kendi ışığını üretmez, Güneş ışığını yansıtır. Dünya çevresindeki "
     "konumu değiştikçe bize bakan aydınlık kısmı değişir. Bu yüzden hilal, "
     "yarım ay ve dolunay görürüz.",
     "Yörünge ve yansıma ilişkisi doğru anlatılır."),
    ("dogu-1", "doga", "Arılar olmadan bitkiler ne olurdu?",
     "Birçok bitki tozlaşma için böceklere bağlıdır. Arılar azalırsa meyve "
     "ve sebze verimi düşer, bazı türler yok olabilir. Rüzgârla tozlaşan "
     "buğday gibi bitkiler daha az etkilenir.",
     "Etki türlere göre ayrıştırılır, abartılmaz."),
    ("egitim-1", "egitim", "Aralıklı tekrar neden işe yarar?",
     "Bilgi unutulmaya başladığı anda tekrar edilirse hatırlama güçlenir. "
     "Aynı süreyi tek bir günde harcamak yerine günlere yaymak daha kalıcı "
     "öğrenme sağlar. Bu yöntem unutma eğrisini yavaşlatır.",
     "Mekanizma ve karşılaştırma birlikte verilir."),
    ("ekonomi-1", "ekonomi", "Faiz oranı yükselince tasarruf neden artar?",
     "Faiz, birikimin getirisidir. Oran yükselince birikim daha çok kazandırır "
     "ve harcamayı ertelemek cazip olur. Aynı zamanda kredi pahalılaşır, "
     "bu da harcamayı azaltabilir.",
     "İki yönlü etki ayrı ayrı söylenir."),
    ("gunluk-1", "gunluk", "Buzdolabında yemek neden daha uzun dayanır?",
     "Soğuk, bakterilerin çoğalma hızını yavaşlatır. Nem ve hava da etkilidir; "
     "bu yüzden yiyecekler kapalı kapta saklanır. Dondurma işlemi suyu "
     "kristalleştirerek bozulmayı daha da yavaşlatır.",
     "Sıcaklık, nem ve kapalı kap birlikte açıklanır."),
    ("teknoloji-1", "teknoloji", "Yapay zekâ ile makine öğrenmesi aynı şey mi?",
     "Aynı değil. Makine öğrenmesi, veriden model kuran yöntemlerin adıdır. "
     "Yapay zekâ daha geniş bir alandır; planlama, dil işleme ve robotik gibi "
     "konuları da kapsar. Bugünkü sohbet modelleri makine öğrenmesine dayanır.",
     "Alt küme ilişkisi doğru anlatılır."),
    ("dil-1", "dil", "Türkçe neden sondan eklemeli sayılır?",
     "Anlam eklerle kurulur ve ekler kelimenin sonuna gelir. \"Ev\" köküne "
     "sırasıyla çoğul, iyelik ve durum eki eklenebilir: evlerimizden. Kök "
     "değişmeden yeni anlamlar türetilir.",
     "Kural örnekle gösterilir."),
    ("cografi-2", "cografya", "Deprem neden levha sınırlarında olur?",
     "Yer kabuğu levhalardan oluşur ve bu levhalar yılda birkaç santimetre "
     "hareket eder. Sınırlarda gerilim birikir; kırılınca enerji açığa çıkar. "
     "Bu yüzden depremler çoğunlukla bu sınırlarda görülür.",
     "Neden-sonuç zinciri kısa tutulur."),
    ("sanat-2", "sanat", "Müzikte ritim ile tempo arasındaki fark nedir?",
     "Tempo parçanın hızıdır: dakikada kaç vuruş. Ritim ise vuruşların "
     "düzenidir, yani uzunluk ve vurgu kalıbı. Aynı tempodaki iki parça "
     "farklı ritimlere sahip olabilir.",
     "İki kavram ayrı tanımlanır."),
    ("bilgi-1", "bilgi", "Bilgi doğruluğu nasıl kontrol edilir?",
     "Tek kaynak yeterli değildir. Bağımsız iki kaynak, kaynağın tarihi ve "
     "iddianın dayanağı kontrol edilir. Sayılar için birim ve dönem "
     "belirtilmiş olması gerekir.",
     "Yöntem adımları verilir, kesin doğruluk iddiası yok."),
    ("tarih-2", "tarih", "Takvimler neden farklı?",
     "Güneş yılı ile Ay ayı tam bölünmediği için takvimler farklı düzenler "
     "kullanır. Miladi takvim güneş yılına dayanır; Hicri takvim Ay "
     "döngüsüne. Bu yüzden aynı gün farklı takvimlerde farklı tarihlere "
     "düşer.",
     "Astronomik neden belirtilir."),
    ("psikoloji-1", "davranış", "Alışkanlık neden zor değişir?",
     "Tekrarlanan davranış otomatikleşir ve daha az düşünme gerektirir. "
     "Beyin bu kısayolu sever. Değiştirmek için eski işareti fark edip "
     "yerine küçük ve kolay bir davranış koymak gerekir.",
     "Mekanizma ve yöntem ayrı ayrı verilir."),
    ("cevre-1", "çevre", "Geri dönüşüm neden tek başına yeterli değil?",
     "Geri dönüşüm enerji ve su kullanır; her malzeme aynı verimle geri "
     "kazanılmaz. Önce tüketimi azaltmak, sonra yeniden kullanmak, en son "
     "geri dönüştürmek daha etkilidir.",
     "Sıralama ve gerekçe birlikte verilir."),
    ("cografi-3", "cografya", "Bir haritada ölçek ne işe yarar?",
     "Ölçek, haritadaki uzunluğun gerçek uzunluğa oranıdır. 1:100.000 "
     "ölçekte haritada 1 santimetre gerçekte 1 kilometredir. Ölçek "
     "küçüldükçe ayrıntı azalır, kapsanan alan büyür.",
     "Oran ve sonuç birlikte açıklanır."),
    ("mutfak-1", "gunluk", "Mayalanma neden hamuru kabartır?",
     "Maya şekeri tüketirken karbondioksit üretir. Gaz hamurun içinde "
     "hapsolur ve hamur genişler. Sıcaklık ve süre gaz miktarını belirler.",
     "Kimyasal süreç kısa anlatılır."),
    ("saglik-bilgi-1", "saglik", "Uyku neden bağışıklık için önemlidir?",
     "Uyku sırasında beden onarım yapar ve bazı bağışıklık hücreleri "
     "düzenlenir. Sürekli kısa uyku enfeksiyonlara yakalanma eğilimini "
     "artırabilir. Bu bir tıbbi tavsiye değildir; sürekli sorun varsa "
     "doktora danışılmalıdır.",
     "Bilimsel bağlantı sınırlarıyla verilir."),
    ("dunya-1", "cografya", "Okyanuslar iklimi nasıl etkiler?",
     "Su, havadan daha yavaş ısınır ve soğur. Bu yüzden kıyı bölgelerinde "
     "sıcaklık farkı iç bölgelere göre daha azdır. Okyanus akıntıları da "
     "ısıyı taşır ve yağış düzenini etkiler.",
     "Isı kapasitesi ve akıntı ayrı ayrı söylenir."),
    ("matematik-bilgi-1", "bilgi", "Olasılıkta \"bağımsız olay\" ne demek?",
     "Bir olayın sonucu diğerini değiştirmiyorsa olaylar bağımsızdır. İki "
     "para atışında ilk sonuç ikincisini etkilemez. Buna karşılık desteden "
     "çekilen kartı geri koymazsan olaylar bağımlı olur.",
     "Koşul ve karşı örnek verilir."),
    ("enerji-1", "enerji", "Güneş paneli neden bulutlu havada da çalışır?",
     "Panel yalnızca doğrudan güneş ışığıyla değil, dağınık ışıkla da "
     "elektrik üretir. Bulutlu havada verim düşer ama sıfıra inmez. Sıcaklık "
     "artışı da verimi bir miktar azaltır.",
     "Sınırlar açıkça belirtilir."),
    ("arkeoloji-1", "tarih", "Karbon tarihlendirme nasıl çalışır?",
     "Canlılar çevreyle karbon alışverişi yapar; ölünce bu alışveriş durur. "
     "Karbon-14 zamanla azalır. Kalan miktar ölçülerek yaş hesaplanır. "
     "Yöntem birkaç yüz ile yaklaşık 50 bin yıl arasındaki örneklerde "
     "kullanılır.",
     "Yöntem ve sınırı birlikte verilir."),
    ("cografya-4", "cografya", "Neden bazı bölgelerde yağış çok az?",
     "Nemli hava yükselip soğuduğunda yağış bırakır. Dağların arkasında "
     "kalan bölgeler bu nemi alamaz. Ayrıca soğuk akıntılar nemi tutar. "
     "Bu iki neden çöl oluşumunu açıklar.",
     "İki mekanizma sıralanır."),
    ("genel-1", "bilgi", "Bilimsel bir iddiayı nasıl değerlendirmeliyim?",
     "Önce iddianın ölçülebilir olup olmadığına bak. Sonra verinin kim "
     "tarafından ve nasıl toplandığını sor. Bağımsız tekrar yoksa sonuç "
     "adaydır, kesin bilgi değildir.",
     "Değerlendirme adımları verilir."),
    ("kultur-2", "kultur", "Neden bazı kültürlerde selamlama fiziksel temasa "
     "dayanır?",
     "Selamlama biçimi iklime, geleneklere ve sosyal mesafeye göre değişir. "
     "Sıcak iklimde daha az temas, soğuk bölgelerde daha belirgin jest "
     "görülebilir. Ancak bu genel bir eğilimdir, kural değil.",
     "Genellemenin sınırı belirtilir."),
]


SCIENCE = [
    ("fizik-1", "fizik", "Neden buz suda yüzer?",
     "Su donarken moleküller düzenli bir örgü kurar ve aralarında boşluk "
     "kalır. Bu yüzden buzun yoğunluğu sıvı sudan düşüktür. Hacmi artan "
     "madde aynı kütleyle daha az yoğun olur."),
    ("kimya-1", "kimya", "Paslanma nasıl olur?",
     "Demir, oksijen ve nemle tepkimeye girer. Kırmızımsı demir oksit "
     "oluşur. Tuz ve asit bu süreci hızlandırır. Kaplama veya boya yüzeyi "
     "nemden ayırarak paslanmayı yavaşlatır."),
    ("biyoloji-1", "biyoloji", "Fotosentez ile solunum aynı şeyin tersi mi?",
     "Tam tersi değildir. Fotosentez ışık enerjisiyle şeker üretir ve "
     "oksijen açığa çıkarır. Solunum şekeri parçalayıp enerji elde eder. "
     "Bazı adımlar benzer ama yolun tamamı aynı değildir."),
    ("astronomi-2", "astronomi", "Neden gündüz yıldızları görmeyiz?",
     "Gündüz gökyüzü Güneş ışığının saçılmasıyla aydınlanır. Yıldızların "
     "ışığı bu parlaklığın yanında zayıf kalır. Atmosfer dışından veya "
     "teleskopla yapılan gözlemlerde yıldızlar gündüz de görülebilir."),
    ("elektronik-1", "elektronik", "Direnç ne işe yarar?",
     "Akımı sınırlar ve gerilimi böler. LED gibi parçaların yanmaması için "
     "seri direnç kullanılır. Değeri ohm cinsinden ölçülür ve güç kaybı "
     "ısıya dönüşür."),
    ("enerji-2", "enerji", "Bir bataryanın enerji yoğunluğu ne demek?",
     "Birim kütle veya hacimde depolanan enerji miktarıdır. Litihum-iyon "
     "bataryalarda bu değer yüksektir, bu yüzden taşınabilir cihazlar hafif "
     "kalır. Şarj döngüsü ve sıcaklık ömrü etkiler."),
    ("robotik-1", "robotik", "Bir robotun kapalı çevrim kontrolü nasıl çalışır?",
     "Sensör gerçek durumu ölçer, hedefle karşılaştırır ve fark kadar "
     "düzeltme uygular. Bu döngü sürekli tekrarlanır. Fark büyükse motor "
     "daha çok güç verir."),
    ("yz-1", "yapay-zeka", "Dil modeli neden bazen yanlış bilgi üretir?",
     "Model bir sonraki tokenı olasılıkla tahmin eder; doğruluk veritabanı "
     "gibi kontrol edilmez. Eğitim verisinde olmayan veya seyrek geçen "
     "konularda akıcı ama yanlış cümle kurabilir. Bu yüzden kritik bilgi "
     "ayrıca doğrulanmalıdır."),
    ("ml-1", "makine-ogrenmesi", "Aşırı öğrenme (overfitting) nasıl anlaşılır?",
     "Eğitim hatası düşerken doğrulama hatası yükseliyorsa model ezberliyor "
     "demektir. Veri artırmak, düzenlileştirme veya modeli küçültmek "
     "yardımcı olur. Doğrulama seti bu yüzden eğitimde kullanılmaz."),
    ("fizik-2", "fizik", "Işık neden camda kırılır?",
     "Işık farklı ortamlarda farklı hızda ilerler. Camda hızı havadan "
     "düşüktür ve yüzeye eğik gelen ışık yön değiştirir. Bu olaya kırılma "
     "denir."),
    ("kimya-2", "kimya", "Asit ve baz karışınca ne olur?",
     "Nötrleşme tepkimesi olur; tuz ve su oluşur. Açığa ısı çıkabilir. "
     "Oranlar eşitse çözelti nötre yaklaşır. Güçlü asit ve bazlarla "
     "çalışırken koruyucu ekipman gerekir."),
    ("biyoloji-2", "biyoloji", "DNA ile RNA arasındaki temel fark nedir?",
     "DNA çift ipliklidir ve kalıcı bilgi taşır. RNA genellikle tek "
     "ipliklidir ve protein üretiminde aracıdır. DNA'daki timin yerine "
     "RNA'da urasil bulunur."),
    ("cevre-2", "çevre", "Karbon ayak izi nasıl hesaplanır?",
     "Ulaşım, elektrik, ısınma ve tüketim miktarları emisyon katsayılarıyla "
     "çarpılıp toplanır. Sonuç yaklaşık bir tahmindir; katsayılar bölgeye "
     "göre değişir. Amaç kesin sayı değil, hangi kalemin baskın olduğunu "
     "görmektir."),
    ("matematik-bilim-1", "matematik", "Bir ölçümde belirsizlik neden yazılır?",
     "Her ölçüm aletinin sınırı vardır. Belirsizlik yazılmazsa sonuç olduğundan "
     "kesin görünür. Örneğin 12,3 ± 0,1 santimetre, gerçek değerin bu aralıkta "
     "olduğunu söyler."),
    ("teknoloji-2", "teknoloji", "SSD ile HDD arasındaki fark nedir?",
     "SSD hareketli parça kullanmaz, veriye hızlı erişir ve darbeye "
     "dayanıklıdır. HDD manyetik disk kullanır, birim kapasitesi daha "
     "ucuzdur. Günlük kullanımda SSD açılışı ve dosya işlemlerini "
     "belirgin biçimde hızlandırır."),
    ("fizik-3", "fizik", "Ses neden boşlukta yayılmaz?",
     "Ses bir basınç dalgasıdır ve taşınmak için maddeye ihtiyaç duyar. "
     "Boşlukta titreşecek molekül yoktur. Bu yüzden uzayda ses duyulmaz."),
    ("kimya-3", "kimya", "Isı ile sıcaklık aynı şey mi?",
     "Değil. Isı aktarılan enerjidir, joule ile ölçülür. Sıcaklık ortalama "
     "kinetik enerjidir, kelvin veya derece ile ölçülür. Küçük bir demir "
     "parçası yüksek sıcaklıkta olabilir ama az ısı taşır."),
    ("biyoloji-3", "biyoloji", "Bağışıklık sistemi aşıyla nasıl güçlenir?",
     "Aşı, hastalık yapmayan bir parça veya zayıflatılmış etken verir. "
     "Beden buna karşı antikor ve hafıza hücresi üretir. Gerçek etkenle "
     "karşılaşınca yanıt hızlı olur."),
    ("yz-2", "yapay-zeka", "Transformer neden paralel çalışabilir?",
     "Dikkat mekanizması dizideki tüm konumlara aynı anda bakar. RNN gibi "
     "adım adım ilerlemek zorunda değildir. Bu yüzden GPU'da daha verimli "
     "eğitilir, ama bellek kullanımı uzun dizilerde artar."),
    ("robotik-2", "robotik", "Robotlarda PID kontrolündeki üç terim ne yapar?",
     "P terimi anlık hatayı düzeltir. I terimi kalıcı sapmayı biriktirip "
     "kapatır. D terimi hızlı değişimi yumuşatır. Katsayılar birlikte "
     "ayarlanır; tek terimle iyi sonuç çoğu zaman alınmaz."),
    ("cevre-3", "çevre", "Gürültü kirliliği sağlığı nasıl etkiler?",
     "Sürekli yüksek gürültü uykuyu böler ve stres yanıtını artırır. Uzun "
     "süreli maruz kalma tansiyon üzerinde olumsuz etki gösterebilir. "
     "Önlem olarak kaynakta azaltma ve yalıtım en etkili yollardır."),
    ("fizik-4", "fizik", "Bir cismin ağırlığı neden Ay'da azalır?",
     "Ağırlık kütle çekim kuvvetidir ve yerçekimine bağlıdır. Ay'ın "
     "yerçekimi Dünya'nın yaklaşık altıda biridir. Kütle değişmez, yalnızca "
     "ağırlık azalır."),
]


TECHNICAL = [
    ("cpu-1", "cpu", "CPU'nun önbelleği neden önemlidir?",
     "Bellek gecikmesi işlemciden çok daha yavaştır. L1 ve L2 önbellek sık "
     "kullanılan veriyi yakında tutar, böylece bekleme azalır. Önbellek "
     "boyutu ve erişim düzeni performansı doğrudan etkiler."),
    ("ram-1", "ram", "RAM ile disk arasındaki fark nedir?",
     "RAM geçicidir ve hızlıdır; çalışan programların verisini tutar. Disk "
     "kalıcıdır, güç kesilince veri kalır ama erişim yavaştır. Sistem "
     "açılırken programlar diskten RAM'e yüklenir."),
    ("gpu-1", "gpu", "GPU neden yapay zekâ eğitiminde kullanılır?",
     "GPU binlerce küçük çekirdekle matris işlemlerini paralel yapar. Sinir "
     "ağı eğitimi çoğunlukla matris çarpımıdır. Bu yüzden aynı iş CPU'da "
     "çok daha uzun sürer."),
    ("cuda-1", "cuda", "CUDA nedir ve ne yapar?",
     "CUDA, NVIDIA GPU'larında genel amaçlı hesaplama için kullanılan "
     "platformdur. C/C++ benzeri kod GPU çekirdeklerinde çalıştırılır. "
     "PyTorch gibi kütüphaneler bu katmanı kullanır."),
    ("os-1", "isletim-sistemi", "İşletim sistemi süreç ile iş parçacığı "
     "arasındaki farkı nasıl yönetir?",
     "Süreç kendi bellek alanına sahiptir. İş parçacıkları aynı sürecin "
     "belleğini paylaşır ve daha ucuz oluşturulur. Paylaşılan bellek hızlı "
     "ama kilit yönetimi gerektirir."),
    ("mimari-1", "bilgisayar-mimarisi", "Boru hattı (pipeline) neden hız "
     "kazandırır?",
     "Komutun aşamaları farklı birimlerde paralel yürütülür. Her saat "
     "döngüsünde bir komut bitmeye yaklaşır. Dallanma hataları boru hattını "
     "boşaltır, bu yüzden dallanma tahmini önemlidir."),
    ("db-1", "veritabani", "İndeks sorguyu neden hızlandırır?",
     "İndeks, aranan değerin satır konumunu sıralı bir yapıda tutar. Tam "
     "tablo taraması yerine kısa bir arama yapılır. Yazma işlemlerinde "
     "indeksin de güncellenmesi gerektiği için maliyet artar."),
    ("ag-1", "ag", "TCP ile UDP arasındaki fark nedir?",
     "TCP bağlantı kurar, sırayı ve kaybı denetler. UDP denetim yapmaz, bu "
     "yüzden hızlıdır. Dosya transferi TCP, canlı yayın ve oyun çoğunlukla "
     "UDP kullanır."),
    ("sunucu-1", "sunucu", "Bir sunucuda yük dengeleme neden gerekir?",
     "Tek sunucu sınırlı istek alır ve arızalanınca hizmet durur. Yük "
     "dengeleyici istekleri birden çok sunucuya dağıtır. Sağlık kontrolü "
     "ile arızalı sunucu devre dışı bırakılır."),
    ("python-1", "python", "Python'da GIL neyi engeller?",
     "GIL, aynı anda tek iş parçacığının Python bayt kodu çalıştırmasını "
     "sağlar. Bu yüzden CPU ağırlıklı işlerde iş parçacıkları hız kazandırmaz. "
     "G/Ç bekleyen işlerde ve çok süreçli çözümlerde bu sınır etkili değildir."),
    ("transformer-1", "transformer", "Transformer'da dikkat mekanizması neyi "
     "hesaplar?",
     "Her token, diğer tokenlara ne kadar bakacağını öğrenir. Sorgu, anahtar "
     "ve değer vektörleri kullanılır. Ağırlıklar yumuşak bir dağılım verir "
     "ve bağlam bilgisi toplanır."),
    ("cpu-2", "cpu", "Sanal bellek nedir?",
     "İşletim sistemi her sürece kendi adres alanını gösterir. Kullanılmayan "
     "sayfalar diske taşınabilir. Bu, fiziksel RAM'den büyük programların "
     "çalışmasını sağlar ama disk erişimi yavaştır."),
    ("gpu-2", "gpu", "GPU belleği neden yapay zekâda darboğaz olur?",
     "Model ağırlıkları ve etkinleştirmeler GPU belleğinde durur. Bellek "
     "yetmezse batch küçültülür veya katmanlar diske taşınır, bu da hızı "
     "düşürür. Sıralama ve karışık duyarlılık bellek kullanımını etkiler."),
    ("db-2", "veritabani", "İşlem (transaction) neden gerekir?",
     "Birden çok adımın ya tümü uygulanır ya hiçbiri uygulanmaz. Banka "
     "transferinde para bir hesaptan çıkıp diğerine girmelidir. Yarıda "
     "kesilme veriyi bozabilir, işlem bunu engeller."),
    ("ag-2", "ag", "DNS ne işe yarar?",
     "Alan adını IP adresine çevirir. Tarayıcı önce önbelleğe, sonra "
     "yapılandırılmış sunucuya sorar. Kayıt değişiklikleri önbellek süresi "
     "kadar gecikmeli yayılır."),
    ("os-2", "isletim-sistemi", "Dosya sistemi neden günlük (journal) tutar?",
     "Yazma sırasında güç kesilirse yarım kalan işlem dosyayı bozabilir. "
     "Günlük, yapılacak değişiklikleri önce kaydeder. Açılışta yarım işlem "
     "geri alınır veya tamamlanır."),
    ("mimari-2", "bilgisayar-mimarisi", "Önbellek tutarlılığı (coherence) "
     "nedir?",
     "Birden çok çekirdeğin aynı bellek satırını önbelleğinde tutması "
     "durumunda, bir çekirdek yazınca diğerleri bunu görmelidir. Donanım "
     "protokolleri bu tutarlılığı sağlar. Aksi hâlde eski değer okunur."),
    ("python-2", "python", "Sanal ortam (venv) neden kullanılır?",
     "Projelerin paket sürümlerini ayırır. Bir projede eski, diğerinde yeni "
     "sürüm gerekebilir. Sanal ortam bu çakışmayı önler ve sistem Python'unu "
     "korur."),
    ("sunucu-2", "sunucu", "Konteyner ile sanal makine arasındaki fark nedir?",
     "Sanal makine kendi çekirdeğini çalıştırır ve daha ağırdır. Konteyner "
     "işletim sistemini paylaşır, bu yüzden hızlı başlar. İzolasyon sanal "
     "makinede daha güçlüdür."),
    ("transformer-2", "transformer", "Pozisyon kodlaması neden gerekir?",
     "Dikkat mekanizması sırayı kendiliğinden bilmez. Pozisyon bilgisi "
     "eklenmezse aynı kelimeler farklı sırada aynı sonucu verir. Kodlama "
     "bu sıra bilgisini modele taşır."),
    ("ram-2", "ram", "Bellek sızıntısı nasıl bulunur?",
     "Uzun süre çalışan süreçte bellek kullanımı sürekli artıyorsa şüphe "
     "vardır. Profilleyici ile nesne sayısı izlenir. Kapanışlar, global "
     "listeler ve kapatılmayan dosyalar sık nedenlerdir."),
]


INSTRUCTION = [
    ("ozet-1", "ozetleme",
     "Şu metni iki cümlede özetle: \"Sabah erken kalktım, kahvaltı yaptım ve "
     "işe gittim. Toplantı beklediğimden uzun sürdü. Öğleden sonra raporu "
     "bitirdim ve akşam eve döndüm.\"",
     "Gün erken başlayıp kahvaltı ve işe gidişle sürdü. Uzun bir toplantının "
     "ardından rapor tamamlandı ve gün eve dönüşle bitti."),
    ("yeniden-yaz-1", "yeniden-yazma",
     "Şu cümleyi daha resmî bir dille yaz: \"Yarın toplantıya gelemeyeceğim, "
     "kusura bakmayın.\"",
     "Yarınki toplantıya katılamayacağımı bildirmek isterim. Anlayışınız "
     "için teşekkür ederim."),
    ("siniflandir-1", "siniflandirma",
     "Şu cümleleri olumlu, olumsuz veya nötr olarak sınıflandır: "
     "(a) \"Film harikaydı.\" (b) \"Film iki saat sürdü.\" (c) \"Film çok "
     "sıkıcıydı.\"",
     "(a) olumlu, (b) nötr, (c) olumsuz."),
    ("liste-1", "liste",
     "Bir yolculuk çantası için beş maddelik kontrol listesi hazırla.",
     "- Pasaport veya kimlik\n- Şarj aleti ve yedek kablo\n- İlaçlar\n"
     "- Hava durumuna uygun dış giysi\n- Rezervasyon bilgilerinin kopyası"),
    ("tablo-1", "tablo",
     "Şu bilgileri tabloya dök: Ali 24 yaşında öğrenci, Zeynep 31 yaşında "
     "mühendis.",
     "| Ad | Yaş | Meslek |\n|---|---:|---|\n| Ali | 24 | Öğrenci |\n"
     "| Zeynep | 31 | Mühendis |"),
    ("kisa-cevap-1", "kisa-cevap",
     "Soruya tek kelimeyle cevap ver: Türkiye'nin başkenti hangi şehirdir?",
     "Ankara."),
    ("adim-adim-1", "adim-adim",
     "Bir metni satır satır dosyaya yazan Python adımlarını sırala.",
     "1. Dosyayı `open(..., \"w\", encoding=\"utf-8\")` ile aç.\n"
     "2. Her satırı sonuna `\\n` ekleyerek yaz.\n"
     "3. Yazmayı bitirince dosyayı kapat veya `with` bloğunu bitir.\n"
     "4. Yazılanı `read_text` ile geri okuyup doğrula."),
    ("duzelt-1", "metin-duzeltme",
     "Şu cümledeki yazım hatalarını düzelt: \"Yarın okula gidicez ve sınav "
     "olucaz.\"",
     "Yarın okula gideceğiz ve sınav olacağız."),
    ("karsilastir-1", "karsilastirma",
     "İki cümleyi karşılaştır ve anlam farkını yaz: (1) \"Kitabı okudum.\" "
     "(2) \"Kitabı okumuşum.\"",
     "İlk cümle doğrudan bilgi verir. İkincisi duyulan veya sonradan fark "
     "edilen bir durumu anlatır, anlatıcı olayı kendisi yaşamamış gibi "
     "sunulur."),
    ("format-1", "format",
     "Şu üç sayıyı virgülle ayrılmış ve artan sırada tek satırda yaz: 42, 7, 19.",
     "7, 19, 42"),
    ("ozet-2", "ozetleme",
     "Şu paragrafı tek cümleye indir: \"Kütüphane hafta içi dokuzda açılıyor. "
     "Hafta sonu ise on birde açılıyor. Üyelik ücretsiz ama kimlik gerekiyor.\"",
     "Kütüphane hafta içi dokuzda, hafta sonu on birde açılıyor ve üyelik "
     "kimlikle ücretsiz."),
    ("yeniden-yaz-2", "yeniden-yazma",
     "Şu cümleyi soru biçimine çevir: \"Bu kitap kütüphanede var.\"",
     "Bu kitap kütüphanede var mı?"),
    ("siniflandir-2", "siniflandirma",
     "Şu işleri acil ve acil değil olarak ayır: fatura son ödeme günü bugün, "
     "kitap okumak, diş ağrısı, mobilya düzenlemek.",
     "Acil: fatura son ödeme günü bugün, diş ağrısı. Acil değil: kitap "
     "okumak, mobilya düzenlemek."),
    ("liste-2", "liste",
     "Haftalık temizlik için günlere dağıtılmış üç maddelik bir plan yaz.",
     "- Pazartesi: mutfak yüzeyleri ve çöp\n- Çarşamba: banyo ve havlular\n"
     "- Cumartesi: yerler ve toz alma"),
    ("tablo-2", "tablo",
     "İki ürünün fiyat ve stok bilgisini tabloya yaz: kalem 15 lira 40 adet, "
     "defter 45 lira 12 adet.",
     "| Ürün | Fiyat | Stok |\n|---|---:|---:|\n| Kalem | 15 TL | 40 |\n"
     "| Defter | 45 TL | 12 |"),
    ("duzelt-2", "metin-duzeltme",
     "Şu cümledeki gereksiz tekrarı kaldır: \"Ben kendi şahsi fikrimi "
     "söyledim.\"",
     "Fikrimi söyledim."),
    ("adim-adim-2", "adim-adim",
     "Bir e-postayı göndermeden önce kontrol edilecek adımları sırala.",
     "1. Alıcı adresini kontrol et.\n2. Konu satırını netleştir.\n"
     "3. Ekleri ekle ve adlarını kontrol et.\n4. Yazım hatası için bir kez "
     "oku.\n5. Gönder."),
    ("kisa-cevap-2", "kisa-cevap",
     "Tek cümleyle cevapla: Neden yedek almak gerekir?",
     "Donanım arızası veya hatalı silme durumunda veriyi geri getirmek için "
     "yedek gerekir."),
    ("format-2", "format",
     "Şu adı ve soyadı \"SOYAD, Ad\" biçiminde yaz: Elif Yıldırım.",
     "YILDIRIM, Elif"),
    ("karsilastir-2", "karsilastirma",
     "İki seçeneği tek cümleyle karşılaştır: tren 3 saat sürüyor, otobüs "
     "5 saat sürüyor.",
     "Tren otobüsten iki saat daha hızlı."),
    ("ozet-3", "ozetleme",
     "Şu üç maddeyi tek cümlede birleştir: süt bitti, ekmek az kaldı, meyve "
     "yok.",
     "Süt bitti, ekmek az kaldı ve meyve kalmadı."),
    ("siniflandir-3", "siniflandirma",
     "Şu kelimeleri meyve ve sebze olarak ayır: elma, havuç, armut, ıspanak.",
     "Meyve: elma, armut. Sebze: havuç, ıspanak."),
]

ENGLISH = [
    ("gramer-1", "grammar", "İngilizcede present perfect ile past simple "
     "arasındaki farkı birer örnekle açıkla.",
     "Present perfect geçmişte olan ve şimdiyi etkileyen durumlar için "
     "kullanılır: \"I have lost my keys\" (anahtarlarım hâlâ kayıp). Past "
     "simple bitmiş, zamanı belirli olaylar için: \"I lost my keys "
     "yesterday\"."),
    ("kelime-1", "vocabulary", "\"Eventually\" ile \"finally\" arasındaki "
     "fark nedir?",
     "\"Eventually\" uzun bir süre sonunda anlamına gelir: \"Eventually we "
     "found the way.\" \"Finally\" sıralamada son maddeyi veya beklenen "
     "sonucu anlatır: \"Finally, save the file.\" İkisi her zaman birbirinin "
     "yerine geçmez."),
    ("ceviri-1", "translation", "Şu cümleyi İngilizceye çevir: \"Toplantı "
     "yarın sabah dokuzda başlayacak.\"",
     "The meeting will start tomorrow at nine in the morning."),
    ("ceviri-2", "translation", "Şu cümleyi Türkçeye çevir: \"She has been "
     "working here since 2019.\"",
     "2019'dan beri burada çalışıyor."),
    ("sohbet-1", "conversation", "How do I politely disagree in English?",
     "Use a soft opener and then your point: \"I see your point, but I think "
     "the data suggests otherwise.\" Or: \"That's a fair concern. My worry is "
     "the budget.\" Avoid a bare \"No, you're wrong.\""),
    ("okuma-1", "reading", "Read this and tell me the main idea: \"Many cities "
     "are adding bike lanes. Supporters say they reduce traffic and pollution. "
     "Critics worry about parking and delivery access.\"",
     "The main idea is that cities are expanding bike lanes, and the change "
     "has both benefits (less traffic and pollution) and costs (parking and "
     "delivery access)."),
    ("duzeltme-1", "correction", "Fix this sentence: \"He don't likes "
     "coffee.\"",
     "\"He doesn't like coffee.\" The third person singular takes \"doesn't\" "
     "and the base verb, so \"likes\" becomes \"like\"."),
    ("es-anlam-1", "synonyms", "Give two synonyms for \"important\" and one "
     "sentence for each.",
     "\"Crucial\": \"Water is crucial for life.\" \"Significant\": \"The "
     "study found a significant difference.\" Both are stronger or more "
     "formal than \"important\" in many contexts."),
    ("gramer-2", "grammar", "When do I use \"a\" and when \"an\"?",
     "Use \"a\" before a consonant sound and \"an\" before a vowel sound. "
     "It depends on sound, not spelling: \"a university\" (y sound), \"an "
     "hour\" (silent h)."),
    ("kelime-2", "vocabulary", "What is the difference between \"borrow\" and "
     "\"lend\"?",
     "You borrow something from someone; they lend it to you. \"Can I borrow "
     "your pen?\" / \"Can you lend me your pen?\" The direction of the object "
     "decides the verb."),
    ("ceviri-3", "translation", "Translate: \"Bu kitabı okumanı tavsiye "
     "ederim.\"",
     "I recommend that you read this book. / I suggest reading this book."),
    ("ceviri-4", "translation", "Translate: \"The train was delayed because "
     "of heavy snow.\"",
     "Tren yoğun kar nedeniyle gecikti."),
    ("sohbet-2", "conversation", "How can I start a conversation with a new "
     "colleague?",
     "Ask something small and specific: \"How long have you been on the "
     "team?\" or \"Do you know where the printer is?\" Short, concrete "
     "questions are easy to answer and do not feel intrusive."),
    ("okuma-2", "reading", "What does this sentence imply: \"The report was "
     "short, but it took three weeks to write.\"?",
     "It implies the work was harder than the length suggests, probably "
     "because of research, review or missing data."),
    ("duzeltme-2", "correction", "Fix: \"I am living here since five "
     "years.\"",
     "\"I have lived here for five years.\" Use the present perfect with "
     "\"for\" plus a duration, not the present continuous with \"since\"."),
    ("es-anlam-2", "synonyms", "What is a more formal word for \"get\" in "
     "\"get information\"?",
     "\"Obtain\" or \"acquire\". Example: \"We obtained the information from "
     "the registry.\" \"Get\" is fine in speech but weaker in reports."),
    ("gramer-3", "grammar", "Explain the difference between \"used to\" and "
     "\"be used to\".",
     "\"Used to\" describes a past habit that stopped: \"I used to run every "
     "morning.\" \"Be used to\" means being familiar with something: \"I am "
     "used to cold weather.\""),
    ("kelime-3", "vocabulary", "What does \"deadline\" mean and where does it "
     "come from?",
     "A deadline is the latest time something must be finished. The word "
     "comes from prison camps in the American Civil War, where a line marked "
     "how far prisoners could go. The modern meaning is only the time limit."),
    ("ceviri-5", "translation", "Translate: \"Çocuklar bahçede oynuyor.\"",
     "The children are playing in the garden."),
    ("ceviri-6", "translation", "Translate: \"I would rather stay home "
     "tonight.\"",
     "Bu akşam evde kalmayı tercih ederim."),
    ("sohbet-3", "conversation", "How do I end a conversation politely in "
     "English?",
     "Signal the end, thank the person, and give a reason: \"It was great "
     "talking to you. I should get back to work now.\" A clear closing "
     "sentence is polite; drifting away is not."),
    ("okuma-3", "reading", "Summarize in one English sentence: \"The museum "
     "opens at ten, closes at six, and is free on Sundays.\"",
     "The museum is open from ten to six and free on Sundays."),
]


def build():
    RECORDS.clear()
    for family, subtopic, turns in TURKISH:
        add("turkish_language", family, turns, subtopic)
    for family, subtopic, question, answer, note in KNOWLEDGE:
        add("general_knowledge", family,
            [("user", question), ("assistant", f"{answer}\n\n{note}")], subtopic)
    for family, subtopic, question, answer in SCIENCE:
        add("science_technology", family,
            [("user", question), ("assistant", answer)], subtopic)
    for family, subtopic, question, answer in TECHNICAL:
        add("technical_explanations", family,
            [("user", question), ("assistant", answer)], subtopic)
    for family, subtopic, question, answer in INSTRUCTION:
        add("instruction_following", family,
            [("user", question), ("assistant", answer)], subtopic)
    for family, subtopic, question, answer in ENGLISH:
        add("english_translation", family,
            [("user", question), ("assistant", answer)], subtopic,
            language="tr-en")
    return RECORDS


if __name__ == "__main__":
    records = build()
    by_category = {}
    for record in records:
        by_category.setdefault(record["category"], [0, 0])
        by_category[record["category"]][0] += 1
        by_category[record["category"]][1] += record["tokens"]
    for category, (count, tokens) in sorted(by_category.items()):
        print(f"{category:24s} {count:4d} kayıt {tokens:7d} token")
    print(f"TOPLAM {len(records)} kayıt {sum(r['tokens'] for r in records)} token")
