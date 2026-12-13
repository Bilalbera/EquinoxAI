# -*- coding: utf-8 -*-
"""K3 staging — Matematik problemleri ve çözümleri (15 belge)."""

DOCS = [
    {"title": "Kârlı satış", "check": ("750 * 1.10", 825), "messages": [
        ("user", "Bir ürün 750 TL'ye alınıp yüzde 10 kârla satılıyor. Satış fiyatı kaç TL olur?"),
        ("assistant", "Kâr oranı alış fiyatı üzerinden hesaplanır: kâr = alış × oran. Burada oran %10 = 0,10'dur. Kâr = 750 × 0,10 = 75 TL. Satış fiyatı = 750 + 75 = 825 TL. Kısa yol olarak 750 × 1,10 = 825 TL de yazılabilir. Kontrol: 825 − 750 = 75 ve 75 ÷ 750 = 0,10. Kâr oranını ondalığa çevirmek işlem sırasını netleştirir. Cevap 825 TL."),
    ]},
    {"title": "Sabit hız", "check": ("180 / 3 * 5", 300), "messages": [
        ("user", "Bir araç 3 saatte 180 km gidiyor. Aynı hızla 5 saatte kaç kilometre gider?"),
        ("assistant", "Hız, alınan yolun süreye bölümüdür: 180 ÷ 3 = 60 km/sa. Aynı hızla 5 saatte alınan yol 60 × 5 = 300 km olur. Orantı kurarak da çözülebilir: 3 saatte 180 km ise 1 saatte 60 km, 5 saatte 300 km. Birimleri kontrol edelim: km/sa × sa = km. Hız değişseydi ortalama hız kullanmak gerekirdi. Cevap 300 km."),
    ]},
    {"title": "İşçi problemi", "check": ("4 * 12 / 6", 8), "messages": [
        ("user", "Bir işi 4 işçi 12 günde bitiriyor. Aynı hızla çalışan 6 işçi bu işi kaç günde bitirir?"),
        ("assistant", "Toplam iş, işçi sayısı ile gün sayısının çarpımıdır: 4 × 12 = 48 işçi-gün. İş miktarı değişmediğine göre 6 işçi için 48 ÷ 6 = 8 gün gerekir. Burada ters orantı vardır: işçi sayısı artınca süre azalır. Kontrol: 6 × 8 = 48 işçi-gün. İşçilerin eşit hızda çalıştığı varsayılmıştır. Cevap 8 gün."),
    ]},
    {"title": "Yüzde hesabı", "check": ("120 * 0.35", 42), "messages": [
        ("user", "120'nin yüzde 35'i kaçtır?"),
        ("assistant", "Yüzde 35, 35/100 = 0,35 demektir. 120 × 0,35 = 42. Parçalı düşünürsek 120'nin %10'u 12, %30'u 36, %5'i 6'dır; 36 + 6 = 42. Sonuç, 120'nin yaklaşık üçte biri kadar olduğu için mantıklıdır. Yüzde hesaplarında oranı ondalık sayıya çevirmek işlemi kolaylaştırır ve hata payını azaltır. 120'nin %35 fazlası 162, eksiği 78 olurdu. Cevap 42."),
    ]},
    {"title": "Sınıfta oran", "check": ("(30 - 18) / 30 * 100", 40), "messages": [
        ("user", "30 öğrencili bir sınıfta 18 kız var. Erkek öğrencilerin sınıfa oranı yüzde kaçtır?"),
        ("assistant", "Erkek sayısı 30 − 18 = 12'dir. Erkeklerin sınıfa oranı 12/30 = 0,40'tır. Yüzdeye çevirmek için 0,40 × 100 = %40 bulunur. Kız oranı ise 18/30 = 0,60, yani %60'tır; iki oranın toplamı %100 eder. Oran, iki çokluğun birbirine bölünmesiyle elde edilir; payda her zaman toplam öğrenci sayısıdır. Kontrol: 30 öğrencinin %40'ı 12 kişidir. Cevap %40."),
    ]},
    {"title": "İndirimli fiyat", "check": ("200 * 0.75", 150), "messages": [
        ("user", "200 TL'lik bir ürüne yüzde 25 indirim yapılıyor. İndirimli fiyat kaç TL olur?"),
        ("assistant", "İndirim tutarı 200 × 25/100 = 50 TL'dir. İndirimli fiyat 200 − 50 = 150 TL olur. Kısa yol olarak kalan oran %75 olduğundan 200 × 0,75 = 150 TL hesaplanabilir. Kontrol: 150 + 50 = 200 TL. İndirim oranı satış fiyatına değil etiket fiyatına uygulanır; bu ayrım özellikle ardışık indirimlerde önemlidir. Ardışık indirimlerde oranlar toplanmaz, sırayla uygulanır. Cevap 150 TL."),
    ]},
    {"title": "Dikdörtgen", "check": ("8 * 12", 96), "messages": [
        ("user", "Kısa kenarı 8 cm, uzun kenarı 12 cm olan bir dikdörtgenin alanı ve çevresi nedir?"),
        ("assistant", "Alan, kısa ve uzun kenarın çarpımıdır: 8 × 12 = 96 cm². Çevre, dört kenarın toplamıdır: 8 + 12 + 8 + 12 = 40 cm. Kısa yol olarak çevre = 2 × (8 + 12) = 40 cm yazılabilir. Birimler farklıdır: alan santimetrekare, çevre santimetredir. Kontrol: 96 ÷ 8 = 12 ve 40 ÷ 2 = 20 = 8 + 12. Aynı çevre farklı alanlarla mümkündür. Cevap alan 96 cm², çevre 40 cm."),
    ]},
    {"title": "Zar olasılığı", "check": ("3 / 6", 0.5), "messages": [
        ("user", "Adil bir zar bir kez atılıyor. Çift sayı gelme olasılığı nedir?"),
        ("assistant", "Zarın altı yüzü vardır ve her yüz eşit olasılıklıdır. Çift sayılar 2, 4 ve 6 olmak üzere üç tanedir. Olasılık, istenen sonuç sayısının toplam sonuç sayısına bölümüdür: 3/6 = 1/2. Yüzde olarak %50'dir. Tek sayı gelme olasılığı da aynıdır; iki olasılığın toplamı 1 eder. Sonuçların eşit olasılıklı olduğu varsayımı yalnızca adil zar için geçerlidir. Aynı mantıkla 3'ten büyük gelme olasılığı da 3/6 olur. Tüm olasılıkların toplamı 1'dir. Cevap 1/2."),
    ]},
    {"title": "Bilinmeyen sayı", "check": ("(26 - 5) / 3", 7), "messages": [
        ("user", "Bir sayının 3 katının 5 fazlası 26 ise bu sayı kaçtır?"),
        ("assistant", "Denklem 3x + 5 = 26'dır. İki taraftan 5 çıkarınca 3x = 21 kalır. Her iki tarafı 3'e bölünce x = 7 bulunur. Kontrol: 3 × 7 + 5 = 21 + 5 = 26. Ters işlem sırası da kullanılabilir: 26'dan 5 çıkar, 3'e böl. Denklem kurarken “3 katının 5 fazlası” ifadesinin önce çarpma sonra toplama anlamına geldiğine dikkat edilir. Benzer bir ifade “5 fazlasının 3 katı” olsaydı denklem 3(x + 5) = 26 olurdu. Cevap 7."),
    ]},
    {"title": "Aritmetik dizi", "check": ("2 + 9 * 3", 29), "messages": [
        ("user", "2, 5, 8, 11, ... dizisinin 10. terimi kaçtır?"),
        ("assistant", "Dizi 2'den başlıyor ve her adımda 3 artıyor; ortak fark d = 3'tür. Aritmetik dizide n. terim aₙ = a₁ + (n − 1)d formülüyle bulunur. 10. terim için 2 + 9 × 3 = 2 + 27 = 29 olur. Terimleri sayarak da kontrol edebiliriz: 2, 5, 8, 11, 14, 17, 20, 23, 26, 29. Onuncu terim gerçekten 29'dur. Formüldeki n − 1 çarpanı, ilk terimin kendisinin de sayıldığını gösterir. Ortak fark negatif olsaydı dizi azalan olurdu. Ortak fark her adımda aynıdır. Cevap 29."),
    ]},
    {"title": "Basit faiz", "check": ("600 * 0.20", 120), "messages": [
        ("user", "600 TL, yıllık yüzde 20 basit faizle 1 yıl vadeli yatırılıyor. Faiz getirisi ne olur?"),
        ("assistant", "Basit faiz formülü Faiz = Anapara × oran × süre'dir. Faiz = 600 × 0,20 × 1 = 120 TL. Vade sonundaki toplam 600 + 120 = 720 TL olur. Basit faizde her dönem aynı anapara üzerinden faiz işler; bileşik faizde ise faiz anaparaya eklenir. Bu soruda süre bir yıl olduğu için iki yöntem aynı sonucu verir. Oran %20 yerine %2 yazılsaydı sonuç on kat küçük olurdu; yüzdeyi ondalığa çevirmek önemlidir. Bir yıllık sürede basit ve bileşik faiz aynı sonucu verir. Cevap 120 TL faiz, toplam 720 TL."),
    ]},
    {"title": "Mavi top olasılığı", "check": ("6 / (4 + 6)", 0.6), "messages": [
        ("user", "Bir torbada 4 kırmızı, 6 mavi top var. Rastgele çekilen bir topun mavi olma olasılığı nedir?"),
        ("assistant", "Toplam top 4 + 6 = 10'dur. Mavi top 6 tanedir. Olasılık 6/10 = 0,6'dır; yüzde olarak %60. Sadeleştirince 3/5 elde edilir. Kırmızı çekme olasılığı 4/10 = 0,4 olduğundan iki olasılığın toplamı 1 eder. Çekilen top geri konursa olasılıklar değişmez; geri konmazsa ikinci çekimde payda azalır. Bu soruda tek çekim olduğu için doğrudan oran hesaplanır. Cevap 3/5 ya da %60."),
    ]},
    {"title": "Üçgen açıları", "check": ("180 * 4 / 9", 80), "messages": [
        ("user", "Bir üçgenin iç açıları 2:3:4 oranındadır. En büyük açı kaç derecedir?"),
        ("assistant", "Oranlar 2:3:4 olduğundan toplam 9 parça vardır. Üçgenin iç açıları toplamı 180° olduğundan bir parça 180 ÷ 9 = 20° olur. Açılar sırasıyla 2 × 20 = 40°, 3 × 20 = 60° ve 4 × 20 = 80°'dir. En büyük açı 80°'dir. Kontrol: 40 + 60 + 80 = 180. En büyük açı 90°'den küçük olduğu için üçgen dardır. Oran sorularında önce toplam parça sayısını bulmak denklem kurmayı kolaylaştırır. Üçgenin iç açıları toplamı her zaman 180°'dir. Cevap 80°."),
    ]},
    {"title": "Yol süresi", "check": ("240 / 80", 3), "messages": [
        ("user", "80 km/sa sabit hızla giden bir araç 240 km yolu kaç saatte alır?"),
        ("assistant", "Süre = yol ÷ hız formülü kullanılır. 240 ÷ 80 = 3 saat. Kontrol: 80 km/sa × 3 sa = 240 km. Dakikaya çevirmek istersek 3 × 60 = 180 dakika olur. Hız 60 km/sa olsaydı süre 4 saat, 120 km/sa olsaydı 2 saat olurdu; süre hızla ters orantılıdır. Yol ve hız birimlerinin uyumlu olması gerekir; burada km ve km/sa kullanıldığı için dönüşüm gerekmez. Trafik ve mola süreleri hesaba dahil değildir. Yol ve süre birimleri uyumludur. Cevap 3 saat."),
    ]},
    {"title": "Elma problemi", "check": ("24 - 24/3 - (24 - 24/3)/2", 8), "messages": [
        ("user", "24 elmanın önce üçte biri, sonra kalanın yarısı yeniyor. Kaç elma kalır?"),
        ("assistant", "İlk olarak 24'ün üçte biri yenir: 24 ÷ 3 = 8 elma. Kalan 24 − 8 = 16 elmadır. Sonra kalanın yarısı yenir: 16 ÷ 2 = 8 elma. Son durumda 16 − 8 = 8 elma kalır. Kontrol: 8 + 8 + 8 = 24. Dikkat edilmesi gereken nokta, ikinci kesrin ilk kalan üzerinden hesaplanmasıdır; doğrudan 24'ün yarısı alınırsa sonuç yanlış çıkar. Kesir problemlerinde “kalanın” ifadesi yeni bütünü gösterir. İşlem sırasını yazmak, hangi sayının bütün olduğunu karıştırmayı önler. Kesirler sırayla uygulanır. Cevap 8 elma."),
    ]},
]
