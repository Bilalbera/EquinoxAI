# -*- coding: utf-8 -*-
"""K3 staging — hedef assistant token dağılımını tutturmak için ek cümleler.

Her ek, ilgili belgenin son assistant mesajının sonuna ayrı paragraf olarak
eklenir. Metinler belgeye özgüdür; şablon tekrarı yoktur.
"""

EXTRA = {
    "bilgi_sorulari": {
        "Türkiye'nin boğazları": "Bu su yolu, Karadeniz'e kıyısı olan ülkelerin deniz ticaretini ve bölgesel güvenlik dengesini doğrudan etkiler.",
        "DNA": "İnsan genomunda yaklaşık 20 bin protein kodlayan gen bulunur; geri kalan bölgeler düzenleyici işlevler üstlenir.",
        "Göbeklitepe": "Kazılar, alanın yalnızca bir tapınak değil, aynı zamanda geniş çevreden insanların toplandığı bir merkez olabileceğini düşündürür.",
        "Bağışıklık sistemi": "Aşılama, toplumda yeterli sayıda kişiye uygulandığında salgınların yayılmasını da yavaşlatır.",
        "Sera etkisi": "Salım azaltımı ve uyum politikaları, bu etkilerin hızını sınırlamayı ve riskleri yönetmeyi amaçlar.",
        "Türkçede eklemeli yapı": "Bu yapı, Türkçede yeni kavramların var olan köklerden türetilmesini kolaylaştırır ve söz varlığını genişletir.",
        "Okyanus akıntıları": "Akıntılar aynı zamanda besin maddelerini taşıyarak deniz canlılarının dağılımını ve balıkçılığı belirler.",
        "Bakteri ve virüs": "Bu nedenle gereksiz antibiyotik kullanımı, dirençli bakterilerin artmasına ve tedavilerin zorlaşmasına yol açar.",
        "Depremler": "Deprem yönetmeliğine uygun yapılar, zemin etüdü ve hazırlık planları can kaybını önemli ölçüde azaltır.",
        "Matbaanın etkisi": "Bu dönüşüm, bilimsel devrimin ve ulusal dillerde yayıncılığın önünü açtı.",
        "Tanzimat Fermanı": "Ferman, sonraki anayasal hareketler ve hukuk reformları için de bir başlangıç noktası sayılır.",
        "Jeotermal enerji": "Türkiye, jeotermal potansiyeli yüksek ülkeler arasında yer alır ve bu kaynağı ısıtma ile elektrik üretiminde kullanır.",
        "Anadolu Selçuklu": "Kervansaraylar, ticaret yollarında güvenli konaklama sağlayarak hem ekonomiyi hem de kültürel etkileşimi canlandırdı.",
        "Yunan mitolojisi": "Bu anlatılar, dönemin toplumsal değerlerini ve insan doğasına bakışını yansıtan kültürel belgeler olarak da okunur.",
        "Karadeniz iklimi": "Bu iklim, kıyı yerleşmelerinde nem ve yağışa dayanıklı yapı malzemelerinin seçimini de etkiler.",
        "Elektrik üretimi": "Üretimdeki kaynak dağılımı, maliyet ve çevresel etki açısından ülkeden ülkeye belirgin biçimde değişir.",
        "Bütçe açığı": "Açığın GSYH'ye oranı, ekonominin büyüklüğüne göre değerlendirildiğinde daha anlamlı bir ölçü verir.",
    },
    "mantik_akil_yurutme": {
        "Dürüstler ve yalancılar": "Bu tür sorularda her varsayımı sırayla denemek, çelişkiyi en kısa yoldan ortaya çıkarır.",
        "Kıyas geçerliliği": "Geçerlilik, öncüllerin doğruluğundan bağımsızdır; önemli olan sonucun öncüllerden zorunlu olarak çıkmasıdır.",
        "Yan yana oturma": "Kısıtları tek tek uygulamak ve çelişen seçenekleri elemek, tek çözüme ulaşmayı sağlar.",
        "Nehir geçişi": "Her adımda kıyıda kalan varlıkların güvenli olup olmadığını kontrol etmek, çözümün doğruluğunu gösterir.",
        "İki kapı": "Sorunun, her iki bekçinin de aynı kapıyı işaret etmesini sağlayacak biçimde kurulması çözümün özüdür.",
        "Görev planlama": "Kısmi sıralamalarda tek bir çözüm beklenmemeli; koşulları sağlayan tüm planlar geçerlidir.",
        "Küme çıkarımı": "Kesişim bilgisi verilmedikçe iki kümenin ortak elemanı olduğu sonucuna varılamaz.",
        "Ağır madeni para": "Her tartının üç sonuç üretmesi, üçlü gruplamayla dokuz olasılığın iki tartıda ayrılmasını sağlar.",
        "Doğru ve yalan sayı": "Birden çok çözümün bulunduğu sorularda “ne olabilir” ifadesi, tüm geçerli seçeneklerin sayılmasını gerektirir.",
        "Tavuk ve koyun": "Denklem kurmak, deneme yanılmadan daha güvenilirdir; iki bilinmeyen için iki denklem yeterlidir.",
        "Olasılıkta varsayım": "Bilginin nasıl elde edildiği olasılığı değiştirebilir; bu yüzden sorunun ifadesi dikkatle okunmalıdır.",
    },
    "cok_turlu_konusma": {
        "Şehir gezisi planı": "Yedek bir yağmurlu gün planı da bırakırsan programın bozulması seni zorlamaz. Ulaşım kartını ilk gün almak ve mesafeleri önceden kontrol etmek, programı daha verimli kullanmanı sağlar.",
        "Akşam yemeği tarifi": "Kalan yemeği ertesi gün ısıtırken biraz su eklemek tavuğun kurumasını önler.",
        "Aylık bütçe": "Ay sonunda gerçekleşen harcamayı planla karşılaştırmak, bir sonraki bütçeyi daha gerçekçi yapar. Nakit harcamaları da kaydetmek, kart dışı ödemelerin bütçede görünmesini sağlar.",
        "Sınav çalışma programı": "Deneme sonrası yanlışları konuya göre gruplamak, hangi başlığa dönmen gerektiğini gösterir.",
        "Kitap kulübü": "Tartışma sorularını önceden paylaşmak, herkesin aynı noktalara hazırlanmasını sağlar.",
        "Ev taşıma": "Taşınmadan sonra ilk gece için bir çarşaf ve havlu çantası hazırlamak büyük kolaylık olur.",
        "Sunum hazırlığı": "Slaytları yazdırdıktan sonra kâğıt üzerinde okumak, ekranda gözden kaçan fazlalıkları gösterir.",
        "Balkon bahçesi": "Saksıları haftada bir çevirmek, bitkilerin güneşe eşit yönelmesini sağlar.",
        "Dizüstü bilgisayar seçimi": "Şarj adaptörünün ağırlığı ve garanti süresi de günlük kullanımda belirleyici olur.",
        "Dil öğrenme planı": "Öğrendiğin kelimeleri haftada bir tekrar etmek, unutma eğrisini belirgin biçimde yavaşlatır.",
        "Mülakat hazırlığı": "Görüşmeden önce şirketin son projelerine göz atmak, sorularına daha somut cevap vermeni sağlar.",
        "Köpek bakımı": "İlk günlerde tasma ve gezinti süresini kısa tutmak, yeni ortama alışmasını kolaylaştırır.",
        "Etkinlik organizasyonu": "Bir saatlik zaman çizelgesi hazırlamak, programın dağılmasını ve boşluk oluşmasını önler.",
        "Evde spor programı": "Her seansta nefesini tutmadan çalışmak ve hareketleri yavaş yapmak sakatlanma riskini azaltır.",
        "Haftalık alışveriş": "Alışveriş sonrası fişi kontrol etmek, liste dışı alınan ürünleri fark etmeyi kolaylaştırır.",
        "Küçük tamir projesi": "Delik açmadan önce duvarın arkasını kontrol etmek, elektrik ve su hattına zarar vermeyi önler.",
        "Seyahat bütçesi": "Yerel para kullanımı ve kart komisyonlarını önceden araştırmak, gizli maliyetleri azaltır.",
        "Yeni çalışan eğitimi": "İlk haftanın sonunda kısa bir geri bildirim görüşmesi yapmak, eksikleri erken düzeltmeyi sağlar.",
        "Hediye planlama": "Hediyele birlikte verilecek kısa bir not, hatıra değerini maddi değerinden bağımsız olarak artırır.",
        "Sağlıklı beslenme": "Değişiklikleri bir anda değil haftada bir eklemek, alışkanlığın kalıcı olmasını kolaylaştırır. Haftada bir alışveriş planı yapmak ve porsiyonları önceden hazırlamak düzeni sürdürmeyi kolaylaştırır.",
    },
    "ingilizce_ceviri": {
        "Present perfect ve past simple": "Türkçede bu ayrım her zaman açıkça görünmediği için çeviride zaman ifadelerini dikkate almak gerekir.",
        "Articles kullanımı": "Türkçede tanımlıkçı bulunmadığından bu kural, çeviri yaparken en sık atlanan noktalardan biridir.",
    },
}
