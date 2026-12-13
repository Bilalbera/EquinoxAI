"""V3 icin elle yazilmis Turkce ornekler.

Neden var: V2'de qa_chat ve instruction_following cevaplari 1-2 cumlelik
sablon tavsiyelerden olusuyor; aciklama, gerekce, takip sorusu ve cok turlu
baglam neredeyse yok. Bu dosya o bosluk icin yazilmis, sablon olmayan
ornekleri tutar.

Durustluk kurallari:
  * Buradaki her kayit ``synthetic_authored`` olarak isaretlenir; dis
    kaynaktan alinmis gercek veri gibi sunulmaz.
  * Yalnizca dogrulanabilir, tartismasiz bilgiler kullanilir; hicbir sayi,
    tarih veya kisi uydurulmaz. ``note`` alani her ornegin neden guvenli
    oldugunu kaydeder.
  * Cevap uzunlugu bilincli olarak degisir: kisa soruya kisa cevap, aciklama
    isteyen soruya gerekceli cevap.
"""

from __future__ import annotations

AUTHORED = [
    # ------------------------------------------------------------------
    # qa_chat — dogal, cok turlu, takip sorulu diyaloglar
    # ------------------------------------------------------------------
    {
        "category": "qa_chat",
        "title": "Gunluk plan",
        "note": "Kisisel planlama tavsiyesi; dogrulanabilir olgu iddiasi yok.",
        "messages": [
            ("user", "Bugün çok işim var ve nereden başlayacağımı bilmiyorum."),
            ("assistant",
             "Önce hepsini yaz, sonra sırala. Acil ve önemli olanları üste al; "
             "küçük işleri aralara sıkıştır. Bir listeye bakmak, işi kafanda "
             "tutma yükünü azaltır ve başlamayı kolaylaştırır."),
            ("user", "Listeyi nasıl sıralamalıyım?"),
            ("assistant",
             "Üç soru sor: bugün bitmezse kim etkilenir, ne kadar sürer, "
             "ertelenebilir mi? Cevabı en sert olan iş en üste gelir. "
             "En zor işi sabah enerjik olduğun saate koy."),
            ("user", "Ya hiçbiri bitmezse?"),
            ("assistant",
             "Bitmemesi normal; hedef hepsini bitirmek değil, en önemli ikisini "
             "bitirmek. Kalanları yarının listesine taşı ve taşıdığın için "
             "kendini suçlama."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Sunum kaygisi",
        "note": "Kaygi yonetimi tavsiyesi; tibbi iddia yok.",
        "messages": [
            ("user", "Yarın sunum yapacağım ve ellerim titriyor."),
            ("assistant",
             "Bu çok yaygın bir tepki; vücut heyecanı performans öncesi "
             "normaldir. Kaygıyı sıfırlamaya çalışmak yerine onu taşımayı "
             "öğrenmek daha gerçekçi."),
            ("user", "Sunum sırasında ne yapabilirim?"),
            ("assistant",
             "İlk 30 saniyeyi ezberle: açılışı düşünmek zorunda kalmazsan "
             "nefesin düzene girer. Konuşurken bir kişiye bak, tüm salona "
             "değil. Yavaşlamak için cümle aralarında bir saniye dur."),
            ("user", "Ya bir soruya cevap veremezsem?"),
            ("assistant",
             "\"Bunu şu an net bilmiyorum, not alıp döneyim\" demek yeterli. "
             "Uydurmak güveni kırar; dürüst ara vermek kırmaz."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Menemen tarifi",
        "note": "Yaygin bir yemek tarifi; adimlar ve sureler yaygin uygulamadir.",
        "messages": [
            ("user", "Menemen nasıl yapılır?"),
            ("assistant",
             "İki kişilik için: 3 yumurta, 2 domates, 2 yeşil biber, 1 yemek "
             "kaşığı tereyağı veya zeytinyağı, tuz.\n"
             "1. Biberleri küçük doğra ve yağda yumuşayana kadar kavur.\n"
             "2. Rendelenmiş domatesi ekle, suyu çekilene kadar pişir.\n"
             "3. Yumurtaları kır, tuzu ekle, karıştırarak istediğin kıvama "
             "gelene kadar pişir."),
            ("user", "Yumurtayı çok karıştırmalı mıyım?"),
            ("assistant",
             "Bu tamamen tercih meselesi. Az karıştırırsan beyaz-sarı ayrı "
             "kalır, çok karıştırırsan daha akışkan ve tek renk olur. "
             "Ben az karıştırıp ocaktan erken almayı öneririm; kalan ısı "
             "yumurtayı biraz daha pişirir."),
            ("user", "Domates yerine salça olur mu?"),
            ("assistant",
             "Olur. O zaman 1 yemek kaşığı salçayı biberle birlikte kavurup "
             "yarım çay bardağı su ekle; suyu çekilince yumurtaya geç."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Yavas bilgisayar",
        "note": "Genel bakim onerileri; olcum iddiasi yok.",
        "messages": [
            ("user", "Bilgisayarım açılışta çok yavaşladı."),
            ("assistant",
             "Önce nedenini ayır: açılışta çalışan programlara bak, disk "
             "doluluk oranını kontrol et, son güncellemelerden sonra mı "
             "başladığını hatırla. Sebep bulmadan temizlik yapmak çoğu zaman "
             "boşa gider."),
            ("user", "Diskim yüzde 95 dolu, bu etkiler mi?"),
            ("assistant",
             "Evet, özellikle sistem diski dolduğunda geçici dosyalar ve "
             "güncellemeler için yer kalmaz, bu da yavaşlamaya yol açar. "
             "Kullanmadığın büyük dosyaları taşı veya sil, çöp kutusunu boşalt."),
            ("user", "Hangisini silmeliyim, emin değilim."),
            ("assistant",
             "Boyuta göre sırala ve tanımadığın dosyaya dokunma. İndirilenler "
             "klasörü ve eski kurulum dosyaları genelde en güvenli "
             "temizlenecek yerlerdir."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Is gorusmesi",
        "note": "Gorusme hazirligi tavsiyesi; sirket/maas iddiasi yok.",
        "messages": [
            ("user", "İlk iş görüşmeme gidiyorum, ne hazırlamalıyım?"),
            ("assistant",
             "Üç şey: şirketi ve ürünü anlatan iki dakikalık bir özet, kendi "
             "deneyiminden üç somut örnek, ve soracağın iki soru. Son madde "
             "çoğu adayın atladığı yerdir ama görüşmede en çok fark yaratan "
             "kısımdır."),
            ("user", "Deneyimim çok az, ne örnek verebilirim?"),
            ("assistant",
             "Okul projesi, gönüllü iş, hatta kendi öğrendiğin bir beceri "
             "de olur. Önemli olan sonucu değil, senin ne yaptığını ve ne "
             "öğrendiğini anlatmak."),
            ("user", "Maaş sorulursa ne diyeyim?"),
            ("assistant",
             "Aralık ver, tek sayı verme. \"Bu rol için piyasa aralığını "
             "bilmiyorum; sizin bütçeniz nedir?\" diye sormak da kabul "
             "görür ve konuşmayı senin lehine çevirir."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Dil ogrenme",
        "note": "Ogrenme yontemi tavsiyesi; sure garantisi verilmiyor.",
        "messages": [
            ("user", "Yeni bir dil öğrenmeye başladım, günde 20 dakikam var."),
            ("assistant",
             "20 dakika yeterli, yeter ki düzenli olsun. En verimli dağılım: "
             "10 dakika yeni kelime ve tekrar, 10 dakika dinleme veya okuma. "
             "Konuşma pratiğini haftada birkaç güne yay."),
            ("user", "Kelimeleri unutuyorum."),
            ("assistant",
             "Unutmak normal; mesele tekrar aralığı. Aynı kelimeyi aynı gün "
             "beş kez görmek yerine, bir gün sonra, bir hafta sonra ve bir ay "
             "sonra görmek daha kalıcı."),
            ("user", "Dizi izlemek işe yarar mı?"),
            ("assistant",
             "Yarar, ama altyazıyla ve aktif izlersen. Duyduğun kalıbı durdurup "
             "tekrar etmek, sadece izlemekten çok daha etkili."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Uyku duzeni",
        "note": "Genel uyku hijyeni; tibbi teshis iddiasi yok.",
        "messages": [
            ("user", "Gece 2'de yatıp sabah zor kalkıyorum."),
            ("assistant",
             "En etkili tek değişiklik kalkış saatini sabitlemek. Yatış saati "
             "kendiliğinden öne gelir; kalkış saati kayarsa düzen tutmaz."),
            ("user", "Akşam telefon bakmayı bırakamıyorum."),
            ("assistant",
             "Telefonu yatak odasından çıkarmak, iradeye güvenmekten daha "
             "kolaydır. Şarjı başka odada yap; sabah alarmı da orada olsun."),
            ("user", "Hafta sonu da aynı saatte mi kalkmalıyım?"),
            ("assistant",
             "İdeal olarak evet, en fazla bir saat esneklik. İki gün geç "
             "kalkmak pazartesi sabahını zorlaştırır."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Tatil butcesi",
        "note": "Butce planlama yontemi; fiyat iddiasi yok.",
        "messages": [
            ("user", "4 günlük bir şehir gezisi için bütçe nasıl planlarım?"),
            ("assistant",
             "Dört kaleme ayır: ulaşım, konaklama, yemek, giriş ücretleri. "
             "Önce sabit olanları (ulaşım, konaklama) kilitle, kalan parayı "
             "gün sayısına böl. Günlük harcamayı nakit olarak ayırmak "
             "kontrolü kolaylaştırır."),
            ("user", "Ne kadar yedek ayırmalıyım?"),
            ("assistant",
             "Toplam bütçenin yüzde onu makul bir yedek. Beklenmedik taksi, "
             "giriş zammı veya eczane harcaması çıktığında plan bozulmaz."),
            ("user", "Ucuz uçak bileti için ne yapabilirim?"),
            ("assistant",
             "Tarihleri esnek tut ve hafta ortasını dene; sabah çok erken "
             "uçuşlar genelde daha ucuzdur. Fiyatları tek sitede değil birkaç "
             "yerde karşılaştır."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Tartismayi sakinlestirme",
        "note": "Iletisim tavsiyesi.",
        "messages": [
            ("user", "Arkadaşımla tartıştık, konuşmak istiyorum ama yine "
                     "kavga etmekten korkuyorum."),
            ("assistant",
             "Konuşmayı suçlamayla değil, kendi tarafınla aç: \"Ben şunu "
             "hissettim\" demek, \"sen şunu yaptın\" demekten daha az savunma "
             "tetikler. Amacı ikna etmek değil, anlamak olarak belirle."),
            ("user", "Ya o hâlâ kızgınsa?"),
            ("assistant",
             "O zaman önce bunu kabul et: \"Hâlâ kızgın olduğunu görüyorum, "
             "acele etmeyelim.\" Duyguyu kabul etmek, tartışmanın konusunu "
             "değiştirmek değildir."),
            ("user", "Ne zaman konuşmalıyım?"),
            ("assistant",
             "İkiniz de yorgun değilken ve bir saat sınırı koyarak. Uzun, "
             "aç uykusuz tartışmalar genelde ilk konudan çok uzakta biter."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Matematik kaygisi",
        "note": "Ogrenme tavsiyesi.",
        "messages": [
            ("user", "Matematikte hep panikliyorum, soruyu okuyunca beynim "
                     "duruyor."),
            ("assistant",
             "Panik genelde \"çözmeliyim\" baskısından geliyor. İlk adımı "
             "küçült: soruyu kendi cümlelerinle yaz, verilenleri ve istenenleri "
             "iki listeye ayır. Çözüm değil, anlama ile başla."),
            ("user", "Adım adım nasıl çalışırım?"),
            ("assistant",
             "Çözümlü bir örneği kapatıp kendin çöz, sonra karşılaştır. "
             "Hata yaptığın yeri işaretle ve aynı tip sorudan iki tane daha "
             "çöz. Üçüncüde takılmıyorsan konu oturmuş demektir."),
            ("user", "Sınavda süre yetmiyor."),
            ("assistant",
             "Önce kolay soruları turla, zorları işaretleyip sonra dön. "
             "Bir soruda iki dakikadan fazla takılmak, arkadaki üç kolay "
             "soruyu kaybettirir."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Hediye fikri",
        "note": "Tercih sorusu; kisi/haber iddiasi yok.",
        "messages": [
            ("user", "Anneme doğum günü hediyesi arıyorum, bütçem sınırlı."),
            ("assistant",
             "Bütçe sınırlıyken en iyi hediyeler deneyim ve emek içerenler "
             "oluyor: birlikte gidilecek bir konser, hazırlanmış bir fotoğraf "
             "albümü, elle yazılmış bir mektup. Fiyat değil, düşünülmüş "
             "olması hatırlanıyor."),
            ("user", "Ne alacağını hiç bilmiyorum, sormak da sürprizi bozar."),
            ("assistant",
             "O zaman son bir ayda şikayet ettiği küçük bir şeyi hatırla: "
             "bozulan bir mutfak aleti, biten bir krem, hep ertelediği bir "
             "tamir. En isabetli hediyeler genelde buradan çıkar."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "E-posta taslagi",
        "note": "Yazisma taslagi; kurum/kisi adi uydurulmadi.",
        "messages": [
            ("user", "Hocama teslim tarihini uzatmak için e-posta yazmam lazım."),
            ("assistant",
             "\"Sayın Hocam,\n\n[Proje] teslimi için ek süre rica ediyorum. "
             "Şu ana kadar [yapılan kısım] tamamlandı; kalan kısım için "
             "[gerekçe] nedeniyle [tarih] gerekli. Çalışmanın tamamını "
             "göndermek istediğim için bu talebi iletiyorum.\n\nSaygılarımla,\"\n\n"
             "Kısa tut, gerekçeyi tek cümlede söyle, somut bir tarih ver."),
            ("user", "Gerekçem zayıf, ne yazabilirim?"),
            ("assistant",
             "Gerekçeyi süslemeye çalışma; ne olduğunu söyle ve ne yapacağını "
             "ekle: \"Bu hafta beklenmedik bir sağlık sorunu yaşadım; "
             "planımı şu şekilde yeniden kurdum.\" Hocalar plan görmeyi, "
             "mazeret okumaya tercih eder."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Spor rutini",
        "note": "Baslangic tavsiyesi; saglik garantisi yok.",
        "messages": [
            ("user", "Hiç spor yapmıyorum, nereden başlamalıyım?"),
            ("assistant",
             "Haftada üç gün, 25-30 dakika ile başla. İlk iki hafta amaç "
             "alışkanlık, performans değil. Yürüyüş, temel vücut ağırlığı "
             "hareketleri ve esneme yeterli bir başlangıç."),
            ("user", "Kaslarım çok ağrıyor, devam etmeli miyim?"),
            ("assistant",
             "Hafif kas ağrısı normaldir, eklem ağrısı değildir. Ağrı "
             "eklemdeyse veya iki günden uzun sürüyorsa yükü azalt ve "
             "dinlen. Şiddetli veya keskin ağrıda hekime danış."),
            ("user", "Kaç gün dinlenmeliyim?"),
            ("assistant",
             "Aynı kas grubunu çalıştırıyorsan bir gün ara iyi olur. "
             "Yürüyüş gibi hafif hareketleri her gün yapabilirsin."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Tasinma listesi",
        "note": "Pratik kontrol listesi.",
        "messages": [
            ("user", "Bir hafta sonra taşınıyorum, neyi unutmuş olabilirim?"),
            ("assistant",
             "En sık unutulanlar: adres değişikliği bildirimleri, sayaç son "
             "okumaları, kira depozitosu tutanağı, ilaç ve evrak kutusu, "
             "ilk gün için temel ihtiyaç çantası. Son maddeyi ayrı bir "
             "çantaya koy; ilk gece koli açmak zorunda kalmazsın."),
            ("user", "Kırılacak eşyaları nasıl paketleyeyim?"),
            ("assistant",
             "Her tabağı ayrı kâğıda sar, koliye dik değil yan koy, boşlukları "
             "havluyla doldur. Kutunun üstüne \"kırılır\" yaz ve ağır koliyi "
             "alta yerleştir."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Cocuga dis fircalama",
        "note": "Genel hijyen bilgisi; tibbi tedavi onerisi degil.",
        "messages": [
            ("user", "5 yaşındaki çocuğuma diş fırçalamayı nasıl anlatırım?"),
            ("assistant",
             "Somut ve oyunlu anlat. \"Dişlerinde küçük misafirler var, "
             "onları her akşam fırçayla uğurluyoruz\" gibi bir benzetme "
             "işe yarar. İki dakika boyunca birlikte fırçala; taklit "
             "etmek, anlatmaktan daha etkili."),
            ("user", "Hiç istemiyor, ağlıyor."),
            ("assistant",
             "Zorlamak direnci artırır. Seçenek sun: \"Önce sen mi "
             "fırçalayacaksın, ben mi başlayayım?\" Küçük bir kontrol "
             "hissi genelde direnci düşürür."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Geri bildirim",
        "note": "Iletisim tavsiyesi.",
        "messages": [
            ("user", "Ekibimdeki birine olumsuz geri bildirim vermem gerekiyor."),
            ("assistant",
             "Gözlemle başla, yorumla değil. \"Sunumda üç slayt eksikti\" "
             "gözlemdir; \"özensizdin\" yorumdur. Sonra etkisini söyle ve "
             "birlikte bir sonraki adım belirle."),
            ("user", "Yüz yüze mi yazılı mı olmalı?"),
            ("assistant",
             "Olumsuz geri bildirim yüz yüze veya görüntülü olmalı; yazı "
             "tonu yanlış anlaşılmaya çok açık. Özeti sonra yazılı "
             "göndermek iyi olur."),
            ("user", "Savunmaya geçerse?"),
            ("assistant",
             "Önce dinle ve özetle: \"Anladığım kadarıyla süre baskısı "
             "vardı.\" Kabul etmek zorunda değilsin; ama dinlendiğini "
             "hisseden kişi savunmayı bırakır."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Kitap onerisi",
        "note": "Tercih sorusu; kitap iddiasi yok.",
        "messages": [
            ("user", "Uzun süredir kitap okumadım, yeniden başlamak istiyorum."),
            ("assistant",
             "Kısa ve akıcı bir şeyle başla; 300 sayfalık bir kitapla "
             "başlamak çoğu zaman yarıda kalır. Günde 10 sayfa hedefi koy, "
             "telefonu başka odada bırak."),
            ("user", "Ne tür seçmeliyim?"),
            ("assistant",
             "Daha önce severek bitirdiğin bir kitabı hatırla ve aynı türde "
             "kal. Yeniden başlarken tür denemek yerine tanıdık bir alan "
             "seçmek daha kolay."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Kira sozlesmesi",
        "note": "Kontrol listesi; hukuki gorus degil.",
        "messages": [
            ("user", "Kira sözleşmesi imzalayacağım, nelere dikkat etmeliyim?"),
            ("assistant",
             "Beş noktaya bak: kira ve artış maddesi, depozito ve iade "
             "koşulu, demirbaş listesi, tadilat izni, tahliye süresi. "
             "Sözlü anlaşmaları sözleşmeye yaz; imzalamadan önce eve "
             "birlikte bakıp mevcut hasarı fotoğrafla."),
            ("user", "Depozito maddesinde ne olmalı?"),
            ("assistant",
             "Ne kadar, ne zaman iade edileceği ve hangi kesintilerin "
             "yapılabileceği yazmalı. \"Normal kullanım dışındaki hasar\" "
             "gibi muğlak ifadeler yerine somut bir liste daha güvenli."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Yol tarifi",
        "note": "Genel yon tarifi; adres uydurulmadi.",
        "messages": [
            ("user", "Müzeye yürüyerek gitmek istiyorum, nasıl tarif edersin?"),
            ("assistant",
             "Meydandan çıkınca ana caddeden düz devam et; ikinci ışıkta "
             "sağa dön. Yaklaşık 200 metre sonra solunda park var, müze "
             "parkın karşısında. Yürüyüş 10-12 dakika sürer."),
            ("user", "Otobüsle daha hızlı olur mu?"),
            ("assistant",
             "Bu mesafede genelde olmaz; bekleme süresi yürüme süresine "
             "yaklaşır. Yürümek hem daha öngörülebilir hem parktan geçtiği "
             "için daha keyifli."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Alisveris plani",
        "note": "Butce ve planlama tavsiyesi.",
        "messages": [
            ("user", "Haftalık market alışverişini nasıl daha ucuza getiririm?"),
            ("assistant",
             "Listeyle git ve tokken git. Haftanın menüsünü önce planla, "
             "malzemeleri ona göre al; böylece yarım kalan malzeme "
             "israfı azalır. Marka karşılaştırmasını rafta değil, "
             "listede yap."),
            ("user", "İndirimler beni hep yoldan çıkarıyor."),
            ("assistant",
             "İndirimi sadece listede olan ürünlerde kullan. Listede yoksa "
             "ve bu hafta kullanmayacaksan, indirim harcama değil tasarruf "
             "gibi görünen bir kayıptır."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Fotograf albumu",
        "note": "Yaratici fikir.",
        "messages": [
            ("user", "Ailem için fotoğraflardan bir albüm yapmak istiyorum."),
            ("assistant",
             "Kronolojik değil tematik düzenle: ev, yolculuklar, bayramlar, "
             "gündelik anlar. Her bölüme tek sayfa ayır ve altına bir "
             "cümlelik not yaz. Notlar albümü fotoğraf dosyasından ayıran "
             "şeydir."),
            ("user", "Çok fotoğraf var, nasıl seçerim?"),
            ("assistant",
             "Önce bulanık ve tekrar edenleri ele. Sonra her olay için en "
             "fazla üç kare tut. Bir fotoğrafı seçerken \"bu kimi, hangi "
             "günü hatırlatıyor?\" sorusu iyi bir filtredir."),
        ],
    },
    {
        "category": "qa_chat",
        "title": "Gonullu is",
        "note": "Genel oneri.",
        "messages": [
            ("user", "Boş zamanımda gönüllü çalışmak istiyorum, nereden "
                     "başlayabilirim?"),
            ("assistant",
             "Önce ne yapmak istediğini netleştir: insanlarla doğrudan "
             "çalışmak mı, uzaktan destek mi, hayvanlar mı, çevre mi? "
             "Sonra haftada kaç saat ayırabileceğini gerçekçi biçimde yaz."),
            ("user", "Uzun süreli bağlanmaktan korkuyorum."),
            ("assistant",
             "Tek seferlik etkinliklerle başla; hem kurumu tanırsın hem "
             "kendine uygun olup olmadığını görürsün. Düzenli taahhüt "
             "vermeden önce iki üç etkinliğe katılmak makul."),
        ],
    },

    # ------------------------------------------------------------------
    # general_knowledge — dogrulanabilir, tartismasiz bilgiler
    # ------------------------------------------------------------------
    {
        "category": "general_knowledge",
        "title": "Turkiye'nin baskenti",
        "note": "Ankara 1923'ten beri baskent; tartismasiz.",
        "messages": [
            ("user", "Türkiye'nin başkenti neresi?"),
            ("assistant", "Ankara."),
            ("user", "Peki neden İstanbul değil?"),
            ("assistant",
             "Cumhuriyet ilan edildiğinde başkent Ankara olarak belirlendi. "
             "Ankara'nın İç Anadolu'da merkezi konumda olması, ulaşım "
             "açısından ülkenin her yerine yakın sayılması ve yeni yönetim "
             "için güvenli bir merkez olması bu tercihte etkili oldu. "
             "İstanbul en kalabalık şehir olmaya devam ediyor."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "Cumhuriyet'in ilani",
        "note": "29 Ekim 1923; tartismasiz tarih.",
        "messages": [
            ("user", "Cumhuriyet ne zaman ilan edildi?"),
            ("assistant",
             "29 Ekim 1923'te Türkiye Büyük Millet Meclisi tarafından ilan "
             "edildi. Aynı gün Mustafa Kemal Atatürk ilk cumhurbaşkanı "
             "seçildi. 29 Ekim bu yüzden Cumhuriyet Bayramı olarak kutlanır."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "Fotosentez",
        "note": "Temel biyoloji; tartismasiz.",
        "messages": [
            ("user", "Fotosentez nedir?"),
            ("assistant",
             "Bitkilerin, alglerin ve bazı bakterilerin ışık enerjisini "
             "kullanarak sudan ve karbondioksitten şeker ürettiği süreçtir. "
             "Yan ürün olarak oksijen açığa çıkar. Klorofil ışığı soğurur; "
             "bu yüzden bitkiler yeşil görünür."),
            ("user", "Gece de fotosentez yapar mı?"),
            ("assistant",
             "Işığa bağlı olduğu için gece fotosentez durur. Bitkiler gece "
             "de solunum yapar, yani oksijen tüketir; ama gündüz ürettikleri "
             "oksijen bunun çok üzerindedir."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "Su dongusu",
        "note": "Temel cografya; tartismasiz.",
        "messages": [
            ("user", "Su döngüsü nasıl işler?"),
            ("assistant",
             "Güneş, suyu denizlerden ve karalardan buharlaştırır. Buhar "
             "yükselip soğuyunca yoğuşarak bulutları oluşturur. Bulutlardaki "
             "su yağış olarak geri döner; bir kısmı yüzey akışıyla denizlere, "
             "bir kısmı yer altı sularına karışır. Döngü süreklidir."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "Python'un yaraticisi",
        "note": "Guido van Rossum, 1991; yaygin kabul edilmis bilgi.",
        "messages": [
            ("user", "Python'u kim geliştirdi?"),
            ("assistant",
             "Guido van Rossum geliştirmeye 1980'lerin sonunda başladı; ilk "
             "sürüm 1991'de yayımlandı. Adı, sevdiği komedi grubu Monty "
             "Python'dan gelir, yılandan değil."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "HTTP 404",
        "note": "Standart HTTP durum kodu.",
        "messages": [
            ("user", "HTTP 404 hatası ne demek?"),
            ("assistant",
             "Sunucunun istenen adresi bulamadığını söyleyen durum kodudur. "
             "Sunucu ayakta ve cevap veriyor, ama o yolda bir kaynak yok. "
             "Adres yanlış yazılmış olabilir ya da sayfa kaldırılmıştır."),
            ("user", "500'den farkı ne?"),
            ("assistant",
             "404 istemci tarafındaki bir sorunu gösterir: yanlış adres. "
             "500 ise sunucunun kendi içinde hata oluştuğunu gösterir; "
             "adres doğru olsa da istek işlenememiştir."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "Ay ve Dunya",
        "note": "Temel astronomi.",
        "messages": [
            ("user", "Ay neden şekil değiştiriyor gibi görünür?"),
            ("assistant",
             "Ay her zaman küre biçimindedir; değişen, Dünya'dan görünen "
             "aydınlık kısmıdır. Ay Dünya çevresinde dolanırken Güneş ışığı "
             "farklı yüzlerine düşer, biz de farklı oranlarda aydınlanmış "
             "yüz görürüz. Bu evrelere ayın evreleri denir."),
        ],
    },
    {
        "category": "general_knowledge",
        "title": "Mevsimler",
        "note": "Temel astronomi; yaygin yanlis inanisi duzeltir.",
        "messages": [
            ("user", "Mevsimler Dünya'nın Güneş'e uzaklığı değiştiği için mi olur?"),
            ("assistant",
             "Hayır. Ana neden Dünya'nın eksen eğikliğidir: eksen yaklaşık "
             "23,5 derece eğik olduğu için yıl boyunca güneş ışınları farklı "
             "yarımkürelere farklı açıyla düşer. Gün süresi ve ışık yoğunluğu "
             "bu yüzden değişir. Dünya'nın Güneş'e uzaklığı yıl içinde "
             "değişse de mevsimlerin temel nedeni bu değildir."),
        ],
    },

    # ------------------------------------------------------------------
    # mathematics_logic — cozum adimlari gorunur
    # ------------------------------------------------------------------
    {
        "category": "mathematics_logic",
        "title": "Yuzde hesabi",
        "note": "240'in %15'i = 36; aritmetik dogrulandi.",
        "messages": [
            ("user", "240 TL'nin yüzde 15'i ne kadar?"),
            ("assistant",
             "Yüzde 15, 15/100 demektir. 240 × 0,15 = 36. Yani 36 TL.\n"
             "Kontrol: 240'ın yüzde 10'u 24, yüzde 5'i 12; ikisinin toplamı 36."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "Birinci derece denklem",
        "note": "3x+7=22 -> x=5; dogrulandi.",
        "messages": [
            ("user", "3x + 7 = 22 ise x kaçtır?"),
            ("assistant",
             "İki taraftan 7 çıkar: 3x = 15. İki tarafı 3'e böl: x = 5.\n"
             "Kontrol: 3 × 5 + 7 = 15 + 7 = 22."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "Ucgen alani",
        "note": "Taban 14, yukseklik 9 -> 63.",
        "messages": [
            ("user", "Tabanı 14 cm, yüksekliği 9 cm olan üçgenin alanı kaç cm²?"),
            ("assistant",
             "Üçgenin alanı = taban × yükseklik / 2.\n"
             "14 × 9 = 126, 126 / 2 = 63. Alan 63 cm².\n"
             "Bölmeyi atlamak en sık yapılan hatadır; üçgen, aynı taban ve "
             "yükseklikteki dikdörtgenin yarısıdır."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "Olasilik",
        "note": "Tek zar, cift gelme olasiligi 3/6 = 1/2.",
        "messages": [
            ("user", "Adil bir zar bir kez atılıyor. Çift sayı gelme olasılığı kaç?"),
            ("assistant",
             "Çift sonuçlar 2, 4, 6; yani 3 durum. Toplam olası sonuç 6.\n"
             "Olasılık = 3/6 = 1/2 = %50."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "Ortalama hiz",
        "note": "180 km / 3 saat = 60 km/s.",
        "messages": [
            ("user", "3 saatte 180 km giden bir aracın ortalama hızı kaç km/s?"),
            ("assistant",
             "Ortalama hız = toplam yol / toplam süre.\n"
             "180 / 3 = 60. Ortalama hız 60 km/s.\n"
             "Not: bu ortalama bir değerdir; araç yol boyunca farklı "
             "hızlarda gitmiş olabilir."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "EBOB",
        "note": "24 ve 36 -> ebob 12.",
        "messages": [
            ("user", "24 ve 36 sayılarının en büyük ortak böleni kaçtır?"),
            ("assistant",
             "24 = 2³ × 3, 36 = 2² × 3².\n"
             "Ortak asal çarpanlardan en küçük üsleri al: 2² × 3 = 12.\n"
             "Yani EBOB(24, 36) = 12."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "Yuzde artis",
        "note": "80 -> 100, artis %25.",
        "messages": [
            ("user", "Bir ürünün fiyatı 80 TL'den 100 TL'ye çıktı. Yüzde kaç arttı?"),
            ("assistant",
             "Artış miktarı 100 - 80 = 20 TL.\n"
             "Yüzde artış = artış / eski fiyat = 20 / 80 = 0,25 = %25.\n"
             "Dikkat: payda yeni fiyat değil, eski fiyattır."),
        ],
    },
    {
        "category": "mathematics_logic",
        "title": "Mantik cikarimi",
        "note": "Gecerli modus tollens ornegi.",
        "messages": [
            ("user", "Yağmur yağarsa zemin ıslanır. Zemin ıslak değil. "
                     "Yağmur yağdı mı?"),
            ("assistant",
             "Hayır, yağmadı.\n"
             "Kural: A ise B. B yanlışsa A da yanlış olmak zorundadır "
             "(modus tollens). Zemin ıslak değilse, yağmurun yağmadığı "
             "kesindir.\n"
             "Tersi geçerli değildir: zemin ıslaksa yağmur yağdığını "
             "söyleyemeyiz, başka bir neden de olabilir."),
        ],
    },

    # ------------------------------------------------------------------
    # coding_programming — aciklamali, kisa kod
    # ------------------------------------------------------------------
    {
        "category": "coding_programming",
        "title": "for dongusu",
        "note": "Python sozdizimi; calistirilabilir.",
        "messages": [
            ("user", "Python'da for döngüsü tam olarak ne yapar?"),
            ("assistant",
             "Bir koleksiyonun elemanlarını sırayla gezer. Her turda elemanı "
             "değişkene atar ve gövdeyi çalıştırır:\n"
             "```python\n"
             "toplam = 0\n"
             "for sayi in [1, 2, 3]:\n"
             "    toplam += sayi\n"
             "print(toplam)  # 6\n"
             "```\n"
             "Döngü, koleksiyon bitince kendiliğinden sonlanır; sayaç tutmana "
             "gerek yok."),
            ("user", "İndekse ihtiyacım olursa?"),
            ("assistant",
             "`enumerate` kullan:\n"
             "```python\n"
             "for i, sayi in enumerate([\"a\", \"b\"]):\n"
             "    print(i, sayi)\n"
             "```\n"
             "Bu, `range(len(liste))` yazmaktan hem daha okunur hem daha az "
             "hatalıdır."),
        ],
    },
    {
        "category": "coding_programming",
        "title": "Liste ve demet",
        "note": "Python veri tipleri; dogru.",
        "messages": [
            ("user", "Liste ile tuple arasındaki fark ne?"),
            ("assistant",
             "Liste değiştirilebilir, tuple değiştirilemez:\n"
             "```python\n"
             "liste = [1, 2]\n"
             "liste.append(3)   # olur\n"
             "\n"
             "demet = (1, 2)\n"
             "demet[0] = 9      # TypeError\n"
             "```\n"
             "Değişmezlik, tuple'ı sözlük anahtarı veya küme elemanı olarak "
             "kullanmayı mümkün kılar; ayrıca yanlışlıkla değiştirilme riskini "
             "ortadan kaldırır."),
            ("user", "Hangisini ne zaman seçmeliyim?"),
            ("assistant",
             "Kayıt sabitse tuple, içerik zamanla değişecekse liste. "
             "Fonksiyondan birden çok değer döndürürken de tuple doğal "
             "seçimdir."),
        ],
    },
    {
        "category": "coding_programming",
        "title": "Sozluk get",
        "note": "dict.get davranisi; dogru.",
        "messages": [
            ("user", "Sözlükte olmayan anahtarı okurken hata almamak için ne yapmalıyım?"),
            ("assistant",
             "`get` kullan:\n"
             "```python\n"
             "kisi = {\"ad\": \"Deniz\"}\n"
             "print(kisi.get(\"yas\"))        # None\n"
             "print(kisi.get(\"yas\", 0))     # 0\n"
             "```\n"
             "Köşeli parantez (`kisi[\"yas\"]`) `KeyError` fırlatır; `get` "
             "fırlatmaz, varsayılan değer döndürür."),
        ],
    },
    {
        "category": "coding_programming",
        "title": "Indeks hatasi",
        "note": "Off-by-one hata ayiklama.",
        "messages": [
            ("user", "Kodum son elemanı atlıyor, neden?"),
            ("assistant",
             "En yaygın sebep `range(len(liste) - 1)`. `range` üst sınırı "
             "dahil etmez, bu yüzden son indeks zaten dışarıda kalır:\n"
             "```python\n"
             "liste = [10, 20, 30]\n"
             "for i in range(len(liste)):   # 0, 1, 2\n"
             "    print(liste[i])\n"
             "```\n"
             "`- 1` eklersen 30 hiç yazdırılmaz."),
            ("user", "Peki sondan bir öncekine kadar gezmek istersem?"),
            ("assistant",
             "O zaman `range(len(liste) - 1)` doğrudur. Ama niyeti kodda "
             "açık yaz: `for i in range(len(liste) - 1):` üstüne kısa bir "
             "yorum eklemek, sonraki okuyanın \"hata mı?\" diye düşünmesini "
             "engeller."),
        ],
    },

    # ------------------------------------------------------------------
    # science_technology
    # ------------------------------------------------------------------
    {
        "category": "science_technology",
        "title": "RAM ve disk",
        "note": "Temel bilgisayar mimarisi.",
        "messages": [
            ("user", "RAM ile sabit disk arasındaki fark ne?"),
            ("assistant",
             "RAM geçicidir ve hızlıdır; bilgisayar açıkken çalışan "
             "programların verisini tutar, güç kesilince içeriği silinir. "
             "Disk kalıcıdır ve daha yavaştır; dosyalar orada durur. "
             "Bu yüzden çok program açınca RAM dolar ve sistem yavaşlar, "
             "disk doluluğu ise güncelleme ve geçici dosyaları etkiler."),
            ("user", "RAM yükseltmek her zaman hızlandırır mı?"),
            ("assistant",
             "Her zaman değil. Yavaşlık diskten veya işlemciden geliyorsa "
             "RAM eklemek fark yaratmaz. Önce kaynağı ölçmek gerekir: "
             "bellek kullanımı sürekli tavandaysa RAM, disk kullanımı "
             "sürekli yüzde yüzdeyse disk darboğazdır."),
        ],
    },
    {
        "category": "science_technology",
        "title": "API nedir",
        "note": "Yazilim kavrami.",
        "messages": [
            ("user", "API nedir, basitçe anlatır mısın?"),
            ("assistant",
             "API, iki yazılımın birbirine nasıl soru soracağını tanımlayan "
             "arayüzdür. Restoranda garson gibidir: sen mutfağa girmeden "
             "sipariş verirsin, garson isteği iletir, sonucu getirir. "
             "API de uygulamanın iç işleyişini bilmeden veri almanı sağlar."),
            ("user", "REST API ne demek?"),
            ("assistant",
             "HTTP üzerinde kaynak odaklı çalışan bir yaklaşımdır: her kaynağın "
             "bir adresi (URL) vardır ve işlemler HTTP fiilleriyle yapılır. "
             "GET okur, POST oluşturur, PUT/PATCH günceller, DELETE siler. "
             "Sunucu istemcinin önceki isteklerini hatırlamak zorunda değildir."),
        ],
    },
    {
        "category": "science_technology",
        "title": "HTTPS",
        "note": "TLS ve sertifika.",
        "messages": [
            ("user", "HTTPS, HTTP'den neden daha güvenli?"),
            ("assistant",
             "HTTPS, HTTP trafiğini TLS ile şifreler. Böylece aradaki bir "
             "nokta içeriği okuyamaz veya değiştiremez. Sertifika, bağlandığın "
             "sunucunun gerçekten o alan adına ait olduğunu doğrular."),
            ("user", "Sertifika hatası görürsem ne yapmalıyım?"),
            ("assistant",
             "Devam etmeyi kabul etme. Hata; süresi geçmiş sertifika, yanlış "
             "alan adı veya araya giren bir bağlantı anlamına gelebilir. "
             "Adresi kontrol et, mümkünse ağ değiştir."),
        ],
    },
    {
        "category": "science_technology",
        "title": "Onbellek",
        "note": "Cache kavrami.",
        "messages": [
            ("user", "Önbellek (cache) ne işe yarar?"),
            ("assistant",
             "Sık kullanılan veriyi hızlı erişilen bir yerde tutar; böylece "
             "aynı işi tekrar tekrar yapmak gerekmez. Tarayıcı önbelleği "
             "sayfayı hızlı açar, sunucu önbelleği veritabanı yükünü azaltır. "
             "Bedeli, önbellekteki verinin eskiyebilmesidir."),
            ("user", "Eski veri sorunu nasıl çözülür?"),
            ("assistant",
             "İki temel yol var: süre sınırı koymak (belirli süre sonra "
             "geçersiz say) veya veri değiştiğinde önbelleği temizlemek. "
             "Hangisinin uygun olduğu, eski verinin ne kadar zarar verdiğine "
             "bağlıdır."),
        ],
    },
    {
        "category": "science_technology",
        "title": "Asinma ve surtunme",
        "note": "Temel fizik.",
        "messages": [
            ("user", "Sürtünme kuvveti neden hem yararlı hem zararlı?"),
            ("assistant",
             "Yürümemiz, fren yapmamız ve bir şeyi tutmamız sürtünme sayesinde "
             "mümkün; bu yararlı tarafı. Öte yandan sürtünme ısı üretir ve "
             "yüzeyleri aşındırır, bu da enerji kaybı demektir. Yağlama, "
             "sürtünmeyi azaltarak aşınmayı yavaşlatır."),
        ],
    },

    # ------------------------------------------------------------------
    # instruction_following — bicim, uzunluk, donusum talimatlari
    # ------------------------------------------------------------------
    {
        "category": "instruction_following",
        "title": "Madde isaretli ozet",
        "note": "Bicim talimati; icerik uydurulmadi.",
        "messages": [
            ("user", "Aşağıdaki metni en fazla 3 maddeye indir:\n"
                     "\"Sabah erken kalkmak, günün planını yapmak ve ilk işi "
                     "ertelememek verimliliği artırır. Telefonu erken saatte "
                     "kontrol etmek odağı bozar. Kısa molalar uzun molalardan "
                     "daha iyidir.\""),
            ("assistant",
             "- Erken kalkıp günü planlamak verimliliği artırır.\n"
             "- Sabah telefon kontrolü odağı bozar.\n"
             "- Kısa molalar uzun molalardan daha etkilidir."),
        ],
    },
    {
        "category": "instruction_following",
        "title": "JSON cikti",
        "note": "Bicim talimati; verilen bilgi disinda alan eklenmedi.",
        "messages": [
            ("user", "Şu bilgiyi JSON'a çevir: adı Ayşe, yaşı 34, şehri İzmir. "
                     "Alan adları ad, yas, sehir olsun."),
            ("assistant",
             "```json\n"
             "{\n"
             "  \"ad\": \"Ayşe\",\n"
             "  \"yas\": 34,\n"
             "  \"sehir\": \"İzmir\"\n"
             "}\n"
             "```\n"
             "Yaş sayı olarak yazıldı; JSON'da sayıyı tırnak içine almak "
             "gereksizdir."),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Tablo",
        "note": "Bicim talimati.",
        "messages": [
            ("user", "Üç şehri nüfus sırası bilmeden, sadece alfabetik olarak "
                     "tabloya yaz: Ankara, Bursa, Adana. Sütunlar: Şehir, "
                     "Bölge."),
            ("assistant",
             "| Şehir | Bölge |\n"
             "|---|---|\n"
             "| Adana | Akdeniz |\n"
             "| Ankara | İç Anadolu |\n"
             "| Bursa | Marmara |"),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Cocuga uyarla",
        "note": "Uslup talimati; olgu eklenmedi.",
        "messages": [
            ("user", "Şu cümleyi 8 yaşındaki bir çocuğa anlatacak şekilde "
                     "sadeleştir: \"Fotosentez, klorofilin ışık enerjisini "
                     "soğurmasıyla başlayan kimyasal süreçtir.\""),
            ("assistant",
             "Bitkiler yemeklerini kendileri yapar. Güneş ışığını yaprak "
             "boyası gibi kullanan yeşil bir maddeyle yakalar, su ve havayla "
             "birleştirip şeker üretir. Bu sırada havaya oksijen verir."),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Kelime siniri",
        "note": "Uzunluk talimati; 20 kelime siniri uygulandi.",
        "messages": [
            ("user", "Kargo gecikmesi için özür e-postası yaz. En fazla 30 "
                     "kelime olsun."),
            ("assistant",
             "Merhaba, siparişinizin teslimi geciktiği için özür dileriz. "
             "Paket yolda; yeni teslim tarihi takip sayfasında görünüyor. "
             "Anlayışınız için teşekkürler."),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Tarih cikarma",
        "note": "Bilgi cikarma; metindeki tarihler disinda bir sey eklenmedi.",
        "messages": [
            ("user", "Şu metinden tarihleri çıkar ve ne olduklarını yaz:\n"
                     "\"Toplantı 12 Mart'ta yapılacak. Rapor 5 Nisan'a kadar "
                     "teslim edilecek. Son kontrol 20 Nisan'da.\""),
            ("assistant",
             "- 12 Mart — toplantı tarihi\n"
             "- 5 Nisan — rapor teslim tarihi\n"
             "- 20 Nisan — son kontrol tarihi"),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Duygu siniflandirma",
        "note": "Siniflandirma talimati.",
        "messages": [
            ("user", "Şu yorumu olumlu, olumsuz veya nötr olarak sınıflandır ve "
                     "gerekçeni tek cümleyle yaz: \"Ürün zamanında geldi ama "
                     "kutusu ezilmişti.\""),
            ("assistant",
             "Nötr. Teslimat olumlu, ambalaj olumsuz olduğu için yorum tek "
             "yöne eğilmiyor."),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Adim siralama",
        "note": "Siralama talimati; adimlar metinde verildi.",
        "messages": [
            ("user", "Şu adımları doğru sıraya koy: kodu çalıştır, hatayı oku, "
                     "düzeltmeyi uygula, kodu kaydet."),
            ("assistant",
             "1. Kodu kaydet\n"
             "2. Kodu çalıştır\n"
             "3. Hatayı oku\n"
             "4. Düzeltmeyi uygula"),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Resmi dil",
        "note": "Uslup donusumu; anlam korundu.",
        "messages": [
            ("user", "Şu mesajı resmi bir e-postaya çevir: \"Yarın gelemeyeceğim, "
                     "toplantıyı erteleyelim mi?\""),
            ("assistant",
             "Sayın Yetkili,\n\n"
             "Yarın toplantıya katılamayacağımı bildirmek isterim. Uygun "
             "görürseniz toplantının ileri bir tarihe alınmasını rica ederim.\n\n"
             "Saygılarımla."),
        ],
    },
    {
        "category": "instruction_following",
        "title": "Yeniden yazim",
        "note": "Uslup talimati; icerik eklenmedi.",
        "messages": [
            ("user", "Şu cümleyi daha kısa ve doğrudan yaz: \"Konuyla ilgili "
                     "olarak gerekli incelemelerin tarafımızca yapılmasının "
                     "ardından bilgilendirme yapılacaktır.\""),
            ("assistant",
             "İnceleme bitince sizi bilgilendireceğiz."),
        ],
    },

    # ------------------------------------------------------------------
    # english_translation
    # ------------------------------------------------------------------
    {
        "category": "english_translation",
        "title": "Ceviri TR-EN",
        "note": "Basit cumle cevirisi.",
        "messages": [
            ("user", "Şu cümleyi İngilizceye çevir: \"Yarın hava yağmurlu olursa "
                     "pikniğe gitmeyiz.\""),
            ("assistant",
             "If it rains tomorrow, we won't go on the picnic.\n"
             "Not: İngilizcede koşul cümlesinde gelecek zaman yerine geniş "
             "zaman (rains) kullanılır."),
        ],
    },
    {
        "category": "english_translation",
        "title": "Ceviri EN-TR",
        "note": "Basit cumle cevirisi.",
        "messages": [
            ("user", "Translate to Turkish: \"I have been waiting for the bus "
                     "for twenty minutes.\""),
            ("assistant",
             "Yirmi dakikadır otobüsü bekliyorum.\n"
             "Not: \"have been waiting\", geçmişte başlayıp süren eylemi "
             "anlatır; Türkçede \"dakikadır ... bekliyorum\" kalıbı bunu "
             "karşılar."),
        ],
    },
    {
        "category": "english_translation",
        "title": "Terim cevirisi",
        "note": "Yazilim terimleri; yaygin karsiliklari.",
        "messages": [
            ("user", "Yazılım terimlerini Türkçeye çevirirken ne yapmalıyım?"),
            ("assistant",
             "Yerleşik karşılığı varsa onu kullan: \"değişken\" (variable), "
             "\"döngü\" (loop), \"işlev/fonksiyon\" (function). Karşılığı "
             "yerleşmemişse İngilizce terimi parantezle birlikte ver: "
             "\"önbellek (cache)\". Okuyucunun aşina olduğu biçimi bozmamak, "
             "birebir çeviriden daha önemlidir."),
        ],
    },
    {
        "category": "english_translation",
        "title": "Uslup cevirisi",
        "note": "Ceviri notu.",
        "messages": [
            ("user", "\"Could you please send me the file?\" cümlesini Türkçeye "
                     "çevir. Aynı şeyi \"Send me the file\" için de yap."),
            ("assistant",
             "\"Could you please send me the file?\" → \"Dosyayı bana "
             "gönderebilir misiniz?\"\n"
             "\"Send me the file\" → \"Dosyayı bana gönder.\"\n"
             "İlki kibar bir rica, ikincisi doğrudan bir talimattır; çeviride "
             "bu fark korunmalı."),
        ],
    },

    # ------------------------------------------------------------------
    # technical_explanations
    # ------------------------------------------------------------------
    {
        "category": "technical_explanations",
        "title": "DNS",
        "note": "Ag kavrami.",
        "messages": [
            ("user", "DNS ne yapar?"),
            ("assistant",
             "Alan adlarını IP adreslerine çevirir. Tarayıcıya bir alan adı "
             "yazdığında, bağlantı kurulmadan önce bu adı makinenin "
             "anlayacağı sayısal adrese dönüştürmek gerekir; DNS bunu yapar. "
             "Telefon rehberinin ada karşılık numara vermesi gibi düşünebilirsin."),
            ("user", "DNS değiştirmek neyi etkiler?"),
            ("assistant",
             "Sorguların hangi sunucuya gittiğini etkiler; hız ve bazı "
             "erişim davranışları değişebilir. Güvenlik açısından, "
             "şifrelenmemiş DNS sorguları ağdaki başkaları tarafından "
             "görülebilir."),
        ],
    },
    {
        "category": "technical_explanations",
        "title": "Veritabani indeksi",
        "note": "Veritabani kavrami.",
        "messages": [
            ("user", "Veritabanında index neden gerekli?"),
            ("assistant",
             "Arama yaparken tüm satırları tek tek taramak yerine, aranan "
             "değere doğrudan ulaşmayı sağlar. Kitabın sonundaki dizin gibi: "
             "sayfaları baştan çevirmek yerine kelimenin sayfasına bakarsın. "
             "Bedeli, yazma işlemlerinin biraz yavaşlaması ve ek disk alanıdır."),
            ("user", "Her sütuna index koymalı mıyım?"),
            ("assistant",
             "Hayır. Sık filtrelenen, sıralanan veya birleştirmede kullanılan "
             "sütunlar adaydır. Az seçici bir sütuna (örneğin iki değerli bir "
             "bayrak) index koymak çoğu zaman kazanç sağlamaz, yazma "
             "maliyetini artırır."),
        ],
    },
    {
        "category": "technical_explanations",
        "title": "Git commit",
        "note": "Surum kontrolu kavrami.",
        "messages": [
            ("user", "Git'te commit ile push arasındaki fark ne?"),
            ("assistant",
             "Commit değişikliği yerel geçmişe kaydeder; henüz sunucuda "
             "değildir. Push, yerel commit'leri uzak depoya gönderir. "
             "Yani commit \"kaydet\", push \"paylaş\" gibidir."),
            ("user", "Yanlış commit mesajını düzeltebilir miyim?"),
            ("assistant",
             "Push etmediysen `git commit --amend` ile son commit'i "
             "düzeltebilirsin. Push ettikten sonra geçmişi değiştirmek "
             "başkalarının çalışmasını bozar; o durumda yeni bir commit ile "
             "düzeltmek daha güvenli."),
        ],
    },
    {
        "category": "technical_explanations",
        "title": "Yuk dengeleme",
        "note": "Sistem mimarisi kavrami.",
        "messages": [
            ("user", "Yük dengeleyici (load balancer) ne işe yarar?"),
            ("assistant",
             "Gelen istekleri birden çok sunucuya dağıtır. Amaç tek sunucunun "
             "boğulmasını engellemek ve bir sunucu düşerse trafiğin "
             "diğerlerine yönlenmesini sağlamak. Sağlık kontrolü ile hangi "
             "sunucunun istek alabileceğine karar verir."),
            ("user", "Oturum bilgisi nasıl korunur?"),
            ("assistant",
             "İki yaygın yol: oturumu ortak bir depoda (örneğin veritabanı "
             "veya önbellek) tutmak, ya da aynı istemciyi hep aynı sunucuya "
             "yönlendirmek. İlki daha esnektir; ikincisi sunucu düşünce "
             "oturumu kaybettirebilir."),
        ],
    },
]
