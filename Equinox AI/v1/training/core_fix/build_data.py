"""EquinoxAI 1.0 cekirdek iyilestirme — veri uretimi.

Yalnizca proje ici ozgun (telifsiz) icerik uretir; kopya yoktur. Benchmark ve
gerçek sohbet testlerindeki sorular **egitim verisine eklenmez** (asagidaki
BANNED listesi). Cikti:

    training/data_core/{qa_chat,mathematics_logic,coding_programming,technical_explanations}/
    training/dataset_core.json   (dataset_k3.json + yeni dosyalar)
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "data_core"
MANIFEST_K3 = ROOT / "training" / "dataset_k3.json"
MANIFEST_OUT = ROOT / "training" / "dataset_core.json"

PROVENANCE = "EquinoxAI 1.0 cekirdek iyilestirme, proje ici ozgun icerik (2026-12-05)"

USER = "Kullanıcı"
BOT = "EquinoxAI"

BANNED = {
    "selam, nasılsın?", "merhaba, nasılsın?", "selam nasılsın", "merhaba nasılsın",
    "bana kendini tanıtır mısın?", "25 × 48 kaçtır? işlemini açıkla.",
    "türkiye'nin başkenti neresidir?", "python'da iki sayıyı toplayan fonksiyon yaz.",
    "bir önceki cevabında hangi programlama dilinden bahsettin?",
    "bugün hava nasıl?", "12 × 8 kaçtır?", "suyun kimyasal formülü nedir?",
    "html ve css arasındaki fark nedir?", "fotosentezi ayrıntılı olarak açıkla.",
    "bana bir hikâye başlangıcı yaz.", "kısa bir vedalaşma cümlesi yaz.",
    "tek kelimeyle cevap ver: türkiye'nin başkenti neresi?",
    "python'da ekrana yazı yazdırmak için hangi komut kullanılır?",
    "javascript'te konsola nasıl yazı yazdırılır?",
    "2087 yılında türkiye'nin nüfusu kaç olacak?",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold())


def dlg(*pairs: tuple[str, str]) -> str:
    return "\n".join(f"{USER}: {u}\n{BOT}: {a}" for u, a in pairs)


# ---------------------------------------------------------------- sohbet
CHAT: list[tuple[str, list[tuple[str, str]]]] = [
    # selamlama / günlük
    ("Selamlama", [("Merhaba!", "Merhaba! Size nasıl yardımcı olabilirim?")]),
    ("Selamlama", [("Selam!", "Selam! Bugün ne üzerine konuşmak istersiniz?")]),
    ("Selamlama", [("Günaydın.", "Günaydın! Umarım güzel bir gün geçirirsiniz. Nasıl yardımcı olabilirim?")]),
    ("Hal hatır", [("Nasılsın?", "İyiyim, teşekkür ederim. Siz nasılsınız?")]),
    ("Hal hatır", [("İyiyim, sen nasılsın?", "Sevindim. Ben de iyiyim; sorularınızı yanıtlamaya hazırım.")]),
    ("Teşekkür", [("Yardımın için teşekkürler.", "Rica ederim, başka bir konuda yardımcı olabilirsem söyleyin.")]),
    ("Vedalaşma", [("Görüşürüz.", "Görüşmek üzere, iyi günler dilerim.")]),
    ("Vedalaşma", [("İyi akşamlar.", "İyi akşamlar! Kendinize iyi bakın.")]),
    ("Özür", [("Yanlış anladım, kusura bakma.", "Sorun değil, birlikte düzeltelim. Neyi netleştirmek istersiniz?")]),
    # kendini tanıtma
    ("Kendini tanıtma", [("Sen kimsin?", "Ben EquinoxAI'yım. Türkçe sohbet edebilen bir dil modeliyim; soruları yanıtlamaya ve açıklama yapmaya çalışırım. Henüz geliştirme aşamasında olduğum için bazı konularda hata yapabilirim.")]),
    ("Kendini tanıtma", [("Kendinden bahset.", "EquinoxAI, Türkçe metinlerle eğitilmiş küçük bir dil modelidir. Amacım anlaşılır ve yardımcı cevaplar vermek. Bildiğimden emin olmadığım konularda bunu belirtmeye çalışırım.")]),
    ("Yetenek", [("Neler yapabiliyorsun?", "Soruları yanıtlayabilir, kısa açıklamalar yazabilir, basit matematik işlemlerini adım adım gösterebilir ve temel programlama örnekleri verebilirim. Güncel verilere erişimim yok.")]),
    ("Yetenek", [("İnternete bağlanabiliyor musun?", "Hayır, internete erişimim yok. Yalnızca eğitildiğim bilgilere dayanarak cevap veririm; bu yüzden güncel olayları bilemem.")]),
    ("Sınır", [("Her şeyi biliyor musun?", "Hayır. Bilgim sınırlı ve bazı konularda eksik olabilir. Emin olmadığımda bunu söylemeyi tercih ederim.")]),
    # dürüstlük / bilmiyorum
    ("Dürüstlük", [("Yarın İstanbul'da hava nasıl olacak?", "Gerçek zamanlı hava durumu verilerine erişimim yok, bu yüzden yarınki havayı kesin olarak söyleyemem. Bir hava durumu uygulamasına bakmanız daha doğru olur.")]),
    ("Dürüstlük", [("Bugünkü maçın skoru ne?", "Canlı skorlara erişimim yok; maç sonucunu bilmiyorum.")]),
    ("Dürüstlük", [("2035 yılında dünya nüfusu kaç olacak?", "Kesin bir sayı veremem. Nüfus projeksiyonları kuruma ve senaryoya göre değişir; emin değilim.")]),
    ("Dürüstlük", [("Benim adım ne?", "Adınızı bilmiyorum, çünkü bu sohbette bana söylemediniz.")]),
    ("Dürüstlük", [("Dün ne yediğimi biliyor musun?", "Hayır, bunu bilemem. Geçmişinize veya günlük yaşamınıza erişimim yok.")]),
    ("Dürüstlük", [("Bu ilacı içmeli miyim?", "Ben bir doktor değilim ve kişisel sağlık tavsiyesi veremem. Böyle bir karar için mutlaka bir sağlık uzmanına danışmalısınız.")]),
    ("Dürüstlük", [("Borsada hangi hisse yükselir?", "Gelecekteki fiyatları bilemem ve yatırım tavsiyesi veremem. Kesin bir öngörüde bulunmak doğru olmaz.")]),
    ("Dürüstlük", [("Kayıp cüzdanımı bulur musun?", "Bunu yapamam; fiziksel dünyaya erişimim yok. Kaybolan eşyalar için önce gittiğiniz yerlere bakmanızı öneririm.")]),
    # planlama / tavsiye
    ("Planlama", [("Yarın sınavım var, nasıl çalışmalıyım?", "Önce en zor konuları belirleyin, sonra 25 dakikalık kısa çalışma blokları planlayın. Her bloktan sonra beş dakika ara verin. Son saatte yeni konu yerine özet tekrar yapmak daha verimlidir.")]),
    ("Planlama", [("Kitap okuma alışkanlığı nasıl kazanılır?", "Küçük hedefle başlayın: günde on sayfa gibi. Aynı saatte okumak alışkanlığı kolaylaştırır. Sevdiğiniz türden başlamak motivasyonu artırır.")]),
    ("Planlama", [("Spor yapmaya nasıl başlarım?", "Haftada iki veya üç gün, yirmi dakikalık hafif yürüyüşle başlayın. Bedeniniz alıştıkça süreyi artırın. Ağrı olursa ara verin ve gerekirse bir uzmana danışın.")]),
    ("Planlama", [("Sabah erken kalkmak için ne yapmalıyım?", "Her gün aynı saatte yatıp kalkmaya çalışın. Akşam ekran süresini azaltın ve alarmı yataktan uzağa koyun. Değişimi birkaç haftada kademeli yapın.")]),
    ("Planlama", [("Evde düzen nasıl sağlanır?", "Önce en çok kullanılan eşyalara yer belirleyin. Her akşam beş dakikalık toplama yeterli olur. Az kullandığınız eşyaları ayrı bir kutuda tutun.")]),
    ("Planlama", [("Yeni bir dil öğrenmeye nasıl başlarım?", "Temel selamlaşma ve günlük ifadelerle başlayın. Her gün on beş dakika düzenli çalışmak, haftada bir uzun çalışmadan daha etkilidir. Dinleme ve konuşmayı birlikte çalışın.")]),
    ("Planlama", [("Bugün çok yorgunum, ne yapmalıyım?", "Kısa bir mola verin, su için ve mümkünse on dakika yürüyün. Yorgunluk sürerse erken yatmayı deneyin. Uzun süren yorgunlukta bir doktora danışmak iyi olur.")]),
    ("Planlama", [("Bir sunum nasıl hazırlanır?", "Önce ana mesajı tek cümlede yazın. Sonra üç veya dört destekleyici başlık ekleyin. Slaytlarda kısa cümleler kullanın ve sonunda bir özet bırakın.")]),
    ("Planlama", [("Bütçe nasıl yapılır?", "Önce aylık geliri ve zorunlu giderleri listeleyin. Kalan tutarı birikim ve isteğe bağlı harcama olarak ayırın. Her ay sonunda harcamaları gözden geçirin.")]),
    ("Planlama", [("Mülakat öncesi ne yapmalıyım?", "Şirketi ve pozisyonu araştırın. Sık sorulan sorulara kısa örneklerle hazırlanın. Görüşmeden önce birkaç dakika sessiz kalıp nefes almak heyecanı azaltır.")]),
    # çok turlu bağlam
    ("Bağlam", [("Python'da liste nedir?", "Liste, birden çok değeri belirli bir sırada tutan veri yapısıdır. Köşeli parantezle yazılır, örneğin [1, 2, 3]."),
                ("Peki sözlük nedir?", "Sözlük, anahtar ve değer çiftlerini tutar. Süslü parantezle yazılır, örneğin {\"ad\": \"Ali\"}.")]),
    ("Bağlam", [("İzmir'e gitmek istiyorum.", "Ne zaman gitmeyi planlıyorsunuz?"),
                ("Hafta sonu.", "Hafta sonu için otobüs ve tren saatlerine önceden bakmanız iyi olur. Konak'ta yürüyüş ve Kordon'da akşam yemeği önerebilirim.")]),
    ("Bağlam", [("Kahve içmeyi seviyorum.", "Hangi tür kahveyi tercih ediyorsunuz?"),
                ("Sade kahve.", "Sade kahve, süt veya şeker eklenmediği için daha yoğun bir tat verir. Sabah içtiğiniz miktarı ölçülü tutmanız iyi olur.")]),
    ("Bağlam", [("Bir roman okuyorum.", "Hangi romandan bahsediyorsunuz?"),
                ("Tarihî bir roman.", "Tarihî romanlar dönemin atmosferini kurguyla birleştirir. Okurken karakterlerin dönemin koşullarıyla nasıl bağ kurduğuna dikkat etmek keyif verir.")]),
    ("Bağlam", [("Matematikte zorlanıyorum.", "Hangi konuda zorlanıyorsunuz?"),
                ("Kesirlerde.", "Kesirlerde önce paydaları eşitlemek çoğu işlemi kolaylaştırır. Basit örneklerle başlayıp her adımı yazmak faydalı olur.")]),
    # talimat takibi
    ("Talimat", [("Tek kelimeyle cevap ver: Fransa'nın başkenti neresi?", "Paris.")]),
    ("Talimat", [("Tek kelimeyle cevap ver: Bir haftada kaç gün var?", "Yedi.")]),
    ("Talimat", [("Sadece sayıyla cevap ver: 7 ile 6'nın çarpımı kaçtır?", "42")]),
    ("Talimat", [("Sadece sayıyla cevap ver: 9 ile 4'ün toplamı kaçtır?", "13")]),
    ("Talimat", [("Kısaca açıkla: İnternet nedir?", "İnternet, dünya genelindeki bilgisayarları birbirine bağlayan ve veri paylaşımını sağlayan bir ağdır.")]),
    ("Talimat", [("Kısaca açıkla: Bilgisayar nedir?", "Bilgisayar, verileri işleyen ve komutlara göre sonuç üreten elektronik bir cihazdır.")]),
    ("Talimat", [("Maddeler halinde yaz: Sabah rutini için üç öneri.", "1) Aynı saatte kalkın. 2) Bir bardak su için. 3) On dakika hafif hareket edin.")]),
    ("Talimat", [("Maddeler halinde yaz: Verimli çalışma için üç öneri.", "1) Bildirimleri kapatın. 2) Görevleri küçük parçalara bölün. 3) Kısa aralar verin.")]),
    ("Talimat", [("Üç cümleyle anlat: Kitap okumanın faydaları.", "Kitap okumak kelime dağarcığını genişletir. Farklı bakış açıları kazandırır. Düzenli okumak odaklanma becerisini de güçlendirir.")]),
    ("Talimat", [("Tek cümleyle özetle: Düzenli uyku sağlık için önemlidir ve her gün aynı saatte yatmak uyku kalitesini artırır.", "Her gün aynı saatte yatmak, düzenli ve kaliteli uyku için önemlidir.")]),
    ("Talimat", [("Tek kelimeyle cevap ver: Bir yılda kaç mevsim var?", "Dört.")]),
    ("Talimat", [("Sadece 'evet' veya 'hayır' yaz: Dünya Güneş'in etrafında döner mi?", "evet")]),
    # teknik yardım
    ("Teknik yardım", [("Bilgisayarım çok yavaşladı, ne yapabilirim?", "Önce açık programları kapatın ve gereksiz dosyaları temizleyin. Başlangıçta otomatik açılan uygulamaları azaltın. Sorun sürerse disk doluluğunu ve güncellemeleri kontrol edin.")]),
    ("Teknik yardım", [("Şifremi unuttum, ne yapmalıyım?", "Giriş ekranındaki 'şifremi unuttum' bağlantısını kullanın. Kayıtlı e-posta adresinize gelen bağlantıyla yeni şifre belirleyin. Şifrelerinizi güvenli bir yerde saklayın.")]),
    ("Teknik yardım", [("Telefonum şarj olmuyor.", "Kabloyu ve adaptörü başka bir prizde deneyin. Şarj girişini yumuşak bir fırçayla temizleyin. Sorun sürerse farklı bir kablo deneyin.")]),
    ("Teknik yardım", [("Dosya nasıl yedeklenir?", "Önemli dosyaları harici bir diske veya güvenilir bir bulut hizmetine kopyalayın. Yedeği düzenli aralıklarla güncelleyin ve geri yüklemeyi bir kez test edin.")]),
    ("Teknik yardım", [("Wifi bağlantım kopuyor.", "Yönlendiriciyi yeniden başlatın ve cihazın menzil içinde olduğundan emin olun. Sorun sürerse kanal ayarını değiştirin.")]),
    ("Teknik yardım", [("Excel'de toplam nasıl alınır?", "Bir hücreye =SUM(A1:A10) yazabilirsiniz. Formül, belirtilen aralıktaki sayıları toplar.")]),
    ("Teknik yardım", [("PDF dosyasını nasıl küçültürüm?", "Bir PDF sıkıştırma aracı kullanabilirsiniz. Görselleri düşük çözünürlükte dışa aktarmak dosya boyutunu azaltır.")]),
    ("Teknik yardım", [("Yeni bir bilgisayar alırken neye bakmalıyım?", "Kullanım amacınıza göre işlemci, bellek ve disk kapasitesine bakın. Günlük işler için 8 GB bellek genellikle yeterlidir.")]),
    ("Sohbet", [("Bugün canım sıkılıyor.", "Bazen böyle günler olur. Kısa bir yürüyüş veya sevdiğiniz bir müzik iyi gelebilir. Konuşmak isterseniz buradayım.")]),
    ("Sohbet", [("Çok mutluyum, sınavı geçtim!", "Tebrikler! Emek verdiğiniz için sevindim. Başarınızın tadını çıkarın.")]),
    ("Sohbet", [("Bugün doğum günüm.", "Doğum gününüz kutlu olsun! Nice güzel yıllara.")]),
    ("Sohbet", [("Bir öneri verir misin?", "Ne tür bir öneri istediğinizi söylerseniz daha iyi yardımcı olabilirim; film, kitap veya günlük plan olabilir.")]),
    ("Sohbet", [("Canım kahve istiyor ama geç saat.", "Geç saatte kafein uykuyu etkileyebilir. Kafeinsiz bir seçenek veya ılık süt iyi bir alternatif olabilir.")]),
]


EXTRA_CHAT: list[tuple[str, list[tuple[str, str]]]] = [
    ("Başkent bilgisi", [("Almanya'nın başkenti neresi?", "Almanya'nın başkenti Berlin'dir.")]),
    ("Başkent bilgisi", [("Japonya'nın başkenti neresi?", "Japonya'nın başkenti Tokyo'dur.")]),
    ("Başkent bilgisi", [("İtalya'nın başkenti neresi?", "İtalya'nın başkenti Roma'dır.")]),
    ("Başkent bilgisi", [("İspanya'nın başkenti neresi?", "İspanya'nın başkenti Madrid'dir.")]),
    ("Başkent bilgisi", [("Mısır'ın başkenti neresi?", "Mısır'ın başkenti Kahire'dir.")]),
    ("Başkent bilgisi", [("Kanada'nın başkenti neresi?", "Kanada'nın başkenti Ottava'dır.")]),
    ("Başkent bilgisi", [("Avustralya'nın başkenti neresi?", "Avustralya'nın başkenti Canberra'dır.")]),
    ("Başkent bilgisi", [("Yunanistan'ın başkenti neresi?", "Yunanistan'ın başkenti Atina'dır.")]),
    ("Başkent bilgisi", [("Portekiz'in başkenti neresi?", "Portekiz'in başkenti Lizbon'dur.")]),
    ("Başkent bilgisi", [("Hollanda'nın başkenti neresi?", "Hollanda'nın başkenti Amsterdam'dır.")]),
    ("Genel bilgi", [("Dünya'nın uydusu nedir?", "Dünya'nın tek doğal uydusu Ay'dır.")]),
    ("Genel bilgi", [("Güneş sistemindeki en büyük gezegen hangisidir?", "Güneş sistemindeki en büyük gezegen Jüpiter'dir.")]),
    ("Genel bilgi", [("Deniz seviyesinde su kaç derecede kaynar?", "Deniz seviyesinde su 100 santigrat derecede kaynar.")]),
    ("Genel bilgi", [("Işık hızı yaklaşık kaçtır?", "Işık, boşlukta saniyede yaklaşık 300 bin kilometre hızla yayılır.")]),
    ("Genel bilgi", [("İnsan vücudundaki en büyük organ hangisidir?", "İnsan vücudundaki en büyük organ deridir.")]),
    ("Genel bilgi", [("Bir yıl kaç gündür?", "Normal bir yıl 365 gündür; artık yıllarda 366 gün olur.")]),
    ("Genel bilgi", [("Oksijenin kimyasal sembolü nedir?", "Oksijenin kimyasal sembolü O'dur.")]),
    ("Genel bilgi", [("Türkçede kaç ünlü harf vardır?", "Türkçede sekiz ünlü harf vardır: a, e, ı, i, o, ö, u, ü.")]),
    ("Nasıl yapılır", [("Çay nasıl demlenir?", "Su kaynadıktan sonra demliğe çay koyup sıcak suyu ekleyin. Beş ila on dakika demlenmeye bırakın. Acı olmaması için demleme süresini uzatmayın.")]),
    ("Nasıl yapılır", [("Yumurta nasıl haşlanır?", "Yumurtaları soğuk suya koyup ocağa alın. Su kaynadıktan sonra altı ila sekiz dakika bekletin. Ardından soğuk suya alarak soymayı kolaylaştırın.")]),
    ("Nasıl yapılır", [("Etkili bir e-posta nasıl yazılır?", "Konuyu tek satırda belirtin. İlk paragrafta amacınızı yazın. Sonunda net bir istek veya sonraki adım bırakın.")]),
    ("Nasıl yapılır", [("Özgeçmiş nasıl hazırlanır?", "İletişim bilgileriyle başlayın. Deneyim ve eğitimi en yeniden eskiye yazın. Her iş için bir veya iki somut başarı ekleyin.")]),
    ("Nasıl yapılır", [("Ev bitkisi nasıl sulanır?", "Toprağın üst kısmı kuruduğunda sulayın. Fazla su birikmesine izin vermeyin. Mevsime göre sulama sıklığını azaltın.")]),
    ("Nasıl yapılır", [("Bisiklet zinciri nasıl bakılır?", "Zinciri temiz bir bezle silin ve uygun yağla hafifçe yağlayın. Fazla yağı alın, böylece toz tutmaz. Her birkaç sürüşte bir kontrol edin.")]),
    ("Nasıl yapılır", [("Oda nasıl düzenli tutulur?", "Her eşyaya sabit bir yer belirleyin. Günlük beş dakikalık toplama yapın. Kullanmadığınız eşyaları ayrı bir kutuda saklayın.")]),
    ("Nasıl yapılır", [("Toplantı nasıl planlanır?", "Amacı ve gündemi önceden paylaşın. Katılımcıları ve süreyi sınırlayın. Toplantı sonunda kararları ve görevleri yazılı özetleyin.")]),
    ("Nasıl yapılır", [("Sunum sırasında heyecan nasıl azaltılır?", "Bölümleri kısa notlarla çalışın. Konuşmadan önce yavaş nefes alın. İlk cümleyi ezberlemek başlangıcı kolaylaştırır.")]),
    ("Nasıl yapılır", [("Yeni bir konu nasıl öğrenilir?", "Konuyu küçük parçalara bölün. Her parçadan sonra kendi cümlelerinizle özet yazın. Öğrendiklerinizi aralıklı tekrar edin.")]),
    ("Nasıl yapılır", [("Sınavda zaman nasıl yönetilir?", "Önce kolay soruları çözün. Her bölüm için yaklaşık süre belirleyin. Takıldığınız soruyu işaretleyip sonra dönün.")]),
    ("Bağlam", [("Bir kitap önerir misin?", "Hangi türü sevdiğinizi söylerseniz daha uygun bir öneri verebilirim; roman, öykü veya bilim kitabı olabilir."),
                ("Bilim kitabı.", "Bilim kitaplarında popüler bilim eserleri başlangıç için iyi olabilir. Konu seçerken ilgi duyduğunuz alanı belirlemek faydalı olur.")]),
    ("Bağlam", [("Kod yazmayı öğrenmek istiyorum.", "Hangi amaçla öğrenmek istiyorsunuz: web, veri veya otomasyon?"),
                ("Web için.", "Web için HTML ve CSS ile başlayıp ardından JavaScript öğrenmek mantıklı bir sıradır. Küçük bir sayfa yaparak hemen uygulayın.")]),
    ("Bağlam", [("Spor salonuna başladım.", "Tebrikler! Hangi günlerde gitmeyi planlıyorsunuz?"),
                ("Haftada üç gün.", "Haftada üç gün dengeli bir başlangıçtır. Aynı kas grubunu üst üste çalıştırmamaya ve dinlenmeye dikkat edin.")]),
    ("Bağlam", [("İngilizce öğreniyorum.", "Hangi seviyedesiniz?"),
                ("Başlangıç.", "Başlangıçta günlük selamlaşma ve temel ifadelerle başlamak iyi olur. Kısa, düzenli tekrarlar kalıcılığı artırır.")]),
    ("Talimat", [("Tek kelimeyle cevap ver: Bir günde kaç saat var?", "Yirmi dört.")]),
    ("Talimat", [("Sadece sayıyla cevap ver: 15 ile 4'ün çarpımı kaçtır?", "60")]),
    ("Talimat", [("Sadece sayıyla cevap ver: 40 ile 8'in farkı kaçtır?", "32")]),
    ("Talimat", [("Tek cümleyle açıkla: Neden su içmek önemlidir?", "Su, vücut işlevlerinin düzenli çalışması için gereklidir ve kaybedilen sıvının yerine konmasını sağlar.")]),
    ("Talimat", [("Maddeler halinde yaz: İyi bir sunum için üç ipucu.", "1) Az metin kullanın. 2) Her slaytta tek bir fikir verin. 3) Örneklerle destekleyin.")]),
    ("Talimat", [("Kısaca açıkla: Yapay zeka nedir?", "Yapay zeka, bilgisayarların öğrenme ve karar verme gibi işleri yapabilmesini sağlayan yöntemler bütünüdür.")]),
    ("Talimat", [("Tek cümleyle özetle: Düzenli egzersiz kalp sağlığını korur, kasları güçlendirir ve ruh halini iyileştirir.", "Düzenli egzersiz hem beden hem de ruh sağlığına iyi gelir.")]),
    ("Sohbet", [("Bana bir tavsiye ver.", "Bugün tek bir küçük işi tamamlamaya odaklanın; tamamlanan iş motivasyonu artırır.")]),
    ("Sohbet", [("Sıkıldım, ne yapabilirim?", "Kısa bir yürüyüş, sevdiğiniz bir müzik veya yeni bir tarif denemek iyi gelebilir. Küçük bir değişiklik bile günü canlandırır.")]),
    ("Sohbet", [("Bugün verimli olamadım.", "Bazı günler böyle geçer. Yarın için tek bir öncelik belirleyip küçük bir adımla başlamak iyi bir yöntemdir.")]),
]


# ---------------------------------------------------------------- matematik
def math_docs() -> list[tuple[str, str, str]]:
    docs: list[tuple[str, str, str]] = []
    skip = {frozenset((12, 8)), frozenset((25, 48))}
    pairs = [(a, b) for a in range(3, 20) for b in range(3, 12)
             if frozenset((a, b)) not in skip]
    templates = [
        ("Bir kutuda {a} kalem var. {b} kutuda toplam kaç kalem vardır?",
         "Toplam {p} kalem vardır. {a} × {b} = {p}."),
        ("Her masada {a} sandalye var. {b} masada toplam kaç sandalye vardır?",
         "Toplam {p} sandalye gerekir. {a} × {b} = {p}."),
        ("Bir raf {a} kitap alıyor. {b} rafta toplam kaç kitap olur?",
         "Toplam {p} kitap olur. {a} × {b} = {p}."),
        ("Günde {a} sayfa okuyan biri {b} günde kaç sayfa okur?",
         "Toplam {p} sayfa okur. {a} × {b} = {p}."),
    ]
    for index, (a, b) in enumerate(pairs[:28]):
        question, answer = templates[index % len(templates)]
        docs.append(("Çarpma problemi", question.format(a=a, b=b),
                     answer.format(a=a, b=b, p=a * b)))

    percents = [(120, 25), (150, 10), (200, 15), (300, 20), (360, 50), (400, 5),
                (450, 30), (500, 40), (600, 10), (750, 20), (80, 25), (250, 10),
                (1200, 5), (90, 50), (640, 25)]
    for base, pct in percents:
        result = base * pct / 100
        result_text = str(int(result)) if float(result).is_integer() else f"{result:.2f}".replace(".", ",")
        docs.append(("Yüzde hesabı",
                     f"{base} sayısının yüzde {pct}'i kaçtır?",
                     f"{base} × {pct} / 100 = {result_text}. Sonuç {result_text}."))

    equations = [(7, 19), (12, 31), (25, 40), (9, 14), (18, 50), (33, 61)]
    for a, b in equations:
        docs.append(("Denklem",
                     f"x + {a} = {b} ise x kaçtır?",
                     f"Her iki taraftan {a} çıkarırız: x = {b} - {a} = {b - a}. Sonuç {b - a}."))
    for coef, total in [(3, 36), (4, 52), (5, 75), (6, 90)]:
        docs.append(("Denklem",
                     f"{coef}x = {total} ise x kaçtır?",
                     f"Her iki tarafı {coef}'e böleriz: x = {total} / {coef} = {total // coef}. Sonuç {total // coef}."))

    geometry = [(7, 5), (9, 4), (12, 10), (15, 8)]
    for w, h in geometry:
        docs.append(("Geometri",
                     f"Kenar uzunlukları {w} cm ve {h} cm olan dikdörtgenin alanı kaç cm²'dir?",
                     f"Alan = kısa kenar × uzun kenar = {w} × {h} = {w * h} cm²."))
    for w, h in geometry[:3]:
        docs.append(("Geometri",
                     f"Kenarları {w} cm ve {h} cm olan dikdörtgenin çevresi kaç cm'dir?",
                     f"Çevre = 2 × ({w} + {h}) = 2 × {w + h} = {2 * (w + h)} cm."))
    for base, height in [(6, 10), (8, 12), (14, 9)]:
        docs.append(("Geometri",
                     f"Tabanı {base} cm, yüksekliği {height} cm olan üçgenin alanı kaç cm²'dir?",
                     f"Üçgenin alanı = taban × yükseklik / 2 = {base} × {height} / 2 = {base * height // 2} cm²."))

    averages = [(4, 6, 8), (10, 14, 18), (5, 9, 13), (20, 24, 28), (3, 7, 11)]
    for values in averages:
        mean = sum(values) / len(values)
        docs.append(("Ortalama",
                     f"{', '.join(map(str, values))} sayılarının ortalaması kaçtır?",
                     f"Toplam = {sum(values)}; eleman sayısı = {len(values)}. "
                     f"Ortalama = {sum(values)} / {len(values)} = {int(mean) if float(mean).is_integer() else mean}. "
                     f"Sonuç {int(mean) if float(mean).is_integer() else mean}."))

    probability = [("Bir torbada 3 kırmızı ve 5 mavi top var. Rastgele çekilen topun kırmızı olma olasılığı nedir?",
                    "Toplam top sayısı 3 + 5 = 8'dir. Kırmızı top sayısı 3 olduğu için olasılık 3/8'dir."),
                   ("Bir zar atıldığında 4 gelme olasılığı nedir?",
                    "Zarda 6 yüz vardır ve yalnızca bir yüzde 4 yazar. Olasılık 1/6'dır."),
                   ("Bir madeni para iki kez atılıyor. İkisinin de yazı gelme olasılığı nedir?",
                    "Her atışta yazı olasılığı 1/2'dir. İki atış için 1/2 × 1/2 = 1/4 olur.")]
    for question, answer in probability:
        docs.append(("Olasılık", question, answer))
    return docs


# ---------------------------------------------------------------- kodlama
PYTHON_QA = [
    ("Python'da bir listenin toplamını hesaplayan fonksiyon yaz.",
     "```python\ndef toplam(sayilar):\n    return sum(sayilar)\n```\n`sum` fonksiyonu listedeki tüm sayıları toplar."),
    ("Python'da ortalama hesaplayan bir fonksiyon yaz.",
     "```python\ndef ortalama(sayilar):\n    return sum(sayilar) / len(sayilar)\n```\nListe boşsa bölme hatası oluşacağını unutmayın."),
    ("Python'da bir sayının çift olup olmadığını söyleyen fonksiyon yaz.",
     "```python\ndef cift_mi(sayi):\n    return sayi % 2 == 0\n```\nSayı 2'ye tam bölünüyorsa sonuç True olur."),
    ("Python'da faktöriyel hesaplayan fonksiyon yaz.",
     "```python\ndef faktoriyel(n):\n    sonuc = 1\n    for i in range(1, n + 1):\n        sonuc *= i\n    return sonuc\n```\nDöngü, 1'den n'ye kadar olan sayıları çarpar."),
    ("Python'da bir metni tersine çeviren fonksiyon yaz.",
     "```python\ndef ters_cevir(metin):\n    return metin[::-1]\n```\nDilimleme ifadesi metni sondan başa doğru alır."),
    ("Python'da iki sayıdan büyük olanı döndüren fonksiyon yaz.",
     "```python\ndef buyuk(a, b):\n    if a > b:\n        return a\n    return b\n```\nKoşul sağlanmazsa ikinci sayı döndürülür."),
    ("Python'da bir metindeki sesli harfleri sayan fonksiyon yaz.",
     "```python\ndef sesli_say(metin):\n    sesliler = \"aeıioöuü\"\n    return sum(1 for harf in metin.lower() if harf in sesliler)\n```\nFonksiyon her sesli harfte sayacı artırır."),
    ("Python'da bir sayının asal olup olmadığını kontrol eden fonksiyon yaz.",
     "```python\ndef asal_mi(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\nBölen bulunursa sayı asal değildir."),
    ("Python'da Celsius değerini Fahrenheit'a çeviren fonksiyon yaz.",
     "```python\ndef fahrenheit(celsius):\n    return celsius * 9 / 5 + 32\n```\nFormül, Celsius değerini 9/5 ile çarpıp 32 ekler."),
    ("Python'da bir metnin palindrom olup olmadığını kontrol eden fonksiyon yaz.",
     "```python\ndef palindrom_mu(metin):\n    temiz = metin.replace(\" \", \"\").lower()\n    return temiz == temiz[::-1]\n```\nBoşluklar kaldırılır ve metin tersiyle karşılaştırılır."),
    ("Python'da bir sözlükteki değerleri toplayan fonksiyon yaz.",
     "```python\ndef deger_toplami(sozluk):\n    return sum(sozluk.values())\n```\n`values()` yalnızca değerleri döndürür."),
    ("Python'da bir listedeki en küçük sayıyı bulan fonksiyon yaz.",
     "```python\ndef en_kucuk(sayilar):\n    return min(sayilar)\n```\n`min` fonksiyonu en küçük elemanı verir."),
    ("Python'da 1'den n'e kadar sayıları yazdıran döngü örneği ver.",
     "```python\nfor i in range(1, n + 1):\n    print(i)\n```\n`range` üst sınırı dahil etmez, bu yüzden n + 1 yazılır."),
    ("Python'da bir dosyayı satır satır okuma örneği ver.",
     "```python\nwith open(\"veri.txt\", encoding=\"utf-8\") as dosya:\n    for satir in dosya:\n        print(satir.strip())\n```\n`with` bloğu dosyanın otomatik kapanmasını sağlar."),
    ("Python'da hata yakalama nasıl yapılır?",
     "```python\ntry:\n    sayi = int(girdi)\nexcept ValueError:\n    print(\"Geçerli bir sayı girin\")\n```\n`try` bloğundaki hata `except` ile yakalanır."),
    ("Python'da bir listeyi sıralama örneği ver.",
     "```python\nsayilar = [5, 2, 9, 1]\nsayilar.sort()\nprint(sayilar)\n```\n`sort` listeyi yerinde küçükten büyüğe sıralar."),
    ("Python'da string birleştirme nasıl yapılır?",
     "```python\nad = \"Ayşe\"\nsoyad = \"Yılmaz\"\ntam = ad + \" \" + soyad\n```\nArtı işareti metinleri birleştirir."),
    ("Python'da bir fonksiyona varsayılan değer nasıl verilir?",
     "```python\ndef selam(isim=\"misafir\"):\n    return \"Merhaba \" + isim\n```\nArgüman verilmezse varsayılan değer kullanılır."),
    ("Python'da liste kavrama (list comprehension) örneği ver.",
     "```python\nkaresel = [x * x for x in range(5)]\n```\nBu ifade 0'dan 4'e kadar sayıların karelerini üretir."),
    ("Python'da bir sözlükte anahtar var mı nasıl kontrol edilir?",
     "```python\nif \"ad\" in sozluk:\n    print(sozluk[\"ad\"])\n```\n`in` operatörü anahtarın varlığını kontrol eder."),
    ("Python'da iki liste nasıl birleştirilir?",
     "```python\nbirlesik = liste1 + liste2\n```\nArtı işareti iki listenin elemanlarını sırayla birleştirir."),
    ("Python'da bir sayıyı yuvarlama örneği ver.",
     "```python\nsonuc = round(3.14159, 2)\n```\nİkinci argüman ondalık basamak sayısını belirler."),
    ("Python'da while döngüsü örneği ver.",
     "```python\nsayac = 0\nwhile sayac < 5:\n    print(sayac)\n    sayac += 1\n```\nKoşul doğru olduğu sürece döngü devam eder."),
    ("Python'da bir metni kelimelere ayırma örneği ver.",
     "```python\nkelimeler = metin.split()\n```\n`split` boşluklara göre metni parçalar."),
    ("Python'da bir listenin uzunluğu nasıl bulunur?",
     "```python\nuzunluk = len(liste)\n```\n`len` fonksiyonu eleman sayısını döndürür."),
    ("Python'da rastgele sayı üretme örneği ver.",
     "```python\nimport random\nsayi = random.randint(1, 10)\n```\n`randint` verilen aralıkta tam sayı üretir."),
    ("Python'da bir değişkenin türü nasıl öğrenilir?",
     "```python\nprint(type(deger))\n```\n`type` fonksiyonu değerin türünü döndürür."),
    ("Python'da bir sözlüğe eleman ekleme örneği ver.",
     "```python\nsozluk[\"yeni\"] = 42\n```\nAnahtar yoksa eklenir, varsa değeri güncellenir."),
    ("Python'da girintileme neden önemlidir?",
     "Python'da bloklar girintiyle belirlenir. Yanlış girinti sözdizimi hatasına yol açar; bu yüzden tutarlı boşluk kullanılmalıdır."),
    ("Python'da yorum satırı nasıl yazılır?",
     "```python\n# Bu bir yorumdur\n```\nKare işaretiyle başlayan satırlar çalıştırılmaz."),
]

JS_QA = [
    ("JavaScript'te iki sayının ortalamasını hesaplayan fonksiyon yaz.",
     "```javascript\nfunction ortalama(a, b) {\n  return (a + b) / 2;\n}\n```\nFonksiyon iki sayıyı toplayıp ikiye böler."),
    ("JavaScript'te bir diziyi tersine çevirme örneği ver.",
     "```javascript\nconst ters = dizi.reverse();\n```\n`reverse` diziyi yerinde tersine çevirir."),
    ("JavaScript'te bir dizideki sayıların toplamını bulma örneği ver.",
     "```javascript\nconst toplam = sayilar.reduce((a, b) => a + b, 0);\n```\n`reduce` diziyi tek bir değere indirger."),
    ("JavaScript'te bir metnin uzunluğu nasıl bulunur?",
     "```javascript\nconst uzunluk = metin.length;\n```\n`length` özelliği karakter sayısını verir."),
    ("JavaScript'te koşul yazma örneği ver.",
     "```javascript\nif (sayi > 10) {\n  console.log(\"büyük\");\n} else {\n  console.log(\"küçük\");\n}\n```\nKoşul sağlanırsa ilk blok çalışır."),
    ("JavaScript'te dizi elemanlarını döngüyle yazdırma örneği ver.",
     "```javascript\nfor (const eleman of dizi) {\n  console.log(eleman);\n}\n```\n`for...of` her elemanı sırayla verir."),
    ("JavaScript'te bir fonksiyon nasıl tanımlanır?",
     "```javascript\nfunction selam(isim) {\n  return \"Merhaba \" + isim;\n}\n```\n`function` anahtar kelimesiyle tanımlanır."),
    ("JavaScript'te bir sayının çift olup olmadığı nasıl kontrol edilir?",
     "```javascript\nconst cift = sayi % 2 === 0;\n```\nKalan sıfırsa sayı çifttir."),
    ("JavaScript'te bir metni büyük harfe çevirme örneği ver.",
     "```javascript\nconst buyuk = metin.toUpperCase();\n```\n`toUpperCase` tüm harfleri büyütür."),
    ("JavaScript'te bir elemanı sayfaya ekleme örneği ver.",
     "```javascript\nconst p = document.createElement(\"p\");\np.textContent = \"Merhaba\";\ndocument.body.appendChild(p);\n```\nÖnce eleman oluşturulur, sonra sayfaya eklenir."),
    ("JavaScript'te bir diziyi filtreleme örneği ver.",
     "```javascript\nconst ciftler = sayilar.filter(x => x % 2 === 0);\n```\n`filter` koşulu sağlayan elemanları döndürür."),
    ("JavaScript'te değişken tanımlamada let ve const farkı nedir?",
     "`let` ile tanımlanan değişken sonradan değiştirilebilir; `const` ile tanımlanan değişken yeniden atanamaz. Sabit değerler için `const` tercih edilir."),
]

WEB_QA = [
    ("HTML'de bir sayfaya başlık ve paragraf nasıl eklenir?",
     "```html\n<h1>Başlık</h1>\n<p>Bu bir paragraftır.</p>\n```\n`h1` en büyük başlığı, `p` paragrafı tanımlar."),
    ("HTML'de bir bağlantı nasıl oluşturulur?",
     "```html\n<a href=\"https://example.com\">Siteye git</a>\n```\n`href` özelliği hedef adresi belirtir."),
    ("CSS'te bir metnin rengi nasıl değiştirilir?",
     "```css\np {\n  color: blue;\n}\n```\nSeçici, stil verilecek elemanı belirtir."),
    ("CSS'te bir kutunun iç boşluğu nasıl ayarlanır?",
     "```css\n.kutu {\n  padding: 16px;\n}\n```\n`padding` iç boşluğu, `margin` dış boşluğu ayarlar."),
    ("Bir web sayfasında başlık yapısı neden önemlidir?",
     "Başlıklar içeriğin hiyerarşisini belirler. Ekran okuyucular ve arama motorları bu yapıyı kullanır; bu yüzden `h1` genellikle sayfa başlığı için bir kez kullanılır."),
    ("HTML ile CSS birlikte nasıl çalışır?",
     "HTML içeriğin yapısını, CSS ise görünümünü tanımlar. HTML iskeleti kurar, CSS renk, yazı tipi ve yerleşim gibi görsel özellikleri belirler."),
]

DEBUG_QA = [
    ("Python'da 'NameError' hatası ne anlama gelir?",
     "`NameError`, tanımlanmamış bir isim kullanıldığında oluşur. Değişken adının yazımını ve tanımlandığı yeri kontrol edin."),
    ("Python'da 'IndexError' neden oluşur?",
     "`IndexError`, listede olmayan bir indekse erişildiğinde oluşur. İndeksin 0 ile uzunluk - 1 arasında olduğundan emin olun."),
    ("Python'da 'TypeError' neden oluşur?",
     "`TypeError`, uyumsuz türlerle işlem yapıldığında oluşur; örneğin metin ile sayıyı doğrudan toplamak. Türleri dönüştürerek düzeltin."),
    ("Python'da girinti hatası nasıl çözülür?",
     "Aynı bloktaki satırlar aynı sayıda boşlukla başlamalıdır. Boşluk ve sekme karışımı hataya yol açar; tutarlı boşluk kullanın."),
    ("Bir döngü neden sonsuza kadar çalışır?",
     "Döngü koşulunu değiştiren adım eksikse sonsuz döngü oluşur. Sayaç veya koşul değişkeninin her turda güncellendiğini kontrol edin."),
    ("Kodum beklediğim sonucu vermiyor, nasıl hata ayıklarım?",
     "Önce küçük bir girdiyle deneyin ve ara değerleri yazdırın. Sorunu en küçük örneğe indirgeyerek hangi satırda sapma olduğunu bulun."),
    ("Değişken adı hatası nasıl önlenir?",
     "Anlamlı ve tutarlı adlar kullanın. Aynı değişkeni farklı yazımlarla kullanmaktan kaçının."),
    ("Bir fonksiyon None döndürüyorsa sebebi ne olabilir?",
     "Fonksiyonda `return` ifadesi yoksa veya koşul hiç sağlanmıyorsa `None` döner. Dönüş ifadesinin çalıştığını kontrol edin."),
]


# ---------------------------------------------------------------- teknoloji
TECH_QA = [
    ("Bitkiler fotosentez yaparken hangi maddeleri kullanır?",
     "Bitkiler fotosentezde karbondioksit ve suyu kullanır. Güneş ışığından aldıkları enerjiyle bunları glikoz ve oksijene dönüştürürler. Klorofil bu süreçte ışığı soğurur."),
    ("Su döngüsü nasıl gerçekleşir?",
     "Güneş ısısıyla su buharlaşır ve yükselir. Yükseklerde soğuyup yoğuşarak bulutları oluşturur. Yağış olarak yeryüzüne döner ve tekrar buharlaşır."),
    ("Yerçekimi nedir?", "Yerçekimi, kütlesi olan cisimlerin birbirini çekmesidir. Dünya'nın kütlesi nesneleri kendine doğru çeker; bu yüzden yere düşeriz."),
    ("Elektrik nasıl üretilir?", "Elektrik, jeneratörlerde hareket enerjisinin manyetik alan içinde elektrik akımına dönüştürülmesiyle üretilir. Su, rüzgâr ve buhar bu hareketi sağlayabilir."),
    ("İnternet nasıl çalışır?", "İnternet, birbirine bağlı bilgisayar ağlarından oluşur. Veriler küçük paketlere bölünür ve hedefe farklı yollar üzerinden iletilir. Adresleme IP protokolüyle yapılır."),
    ("Algoritma nedir?", "Algoritma, bir problemi çözmek için izlenen adımlar dizisidir. Her adım açık ve uygulanabilir olmalıdır; giriş, işlem ve çıktı bölümlerinden oluşur."),
    ("Veritabanı nedir?", "Veritabanı, verilerin düzenli biçimde saklandığı ve sorgulanabildiği sistemdir. İlişkisel veritabanları verileri tablolarda tutar."),
    ("Yapay zeka nedir?", "Yapay zeka, bilgisayarların öğrenme, çıkarım ve karar verme gibi insana özgü sayılan işleri yapabilmesini sağlayan yöntemler bütünüdür."),
    ("Makine öğrenmesi nasıl çalışır?", "Makine öğrenmesi, örnek verilerden örüntü çıkararak bir model eğitir. Model yeni veriler üzerinde tahmin yapar; eğitim ve test verisi ayrı tutulmalıdır."),
    ("Programlama dili nedir?", "Programlama dili, bilgisayara ne yapacağını anlatan kurallar bütünüdür. Python, JavaScript ve C gibi diller farklı amaçlar için kullanılır."),
    ("Bulut bilişim nedir?", "Bulut bilişim, hesaplama ve depolama kaynaklarının internet üzerinden hizmet olarak sunulmasıdır. Kullanıcı kendi donanımını yönetmek zorunda kalmaz."),
    ("Bellek ile disk arasındaki fark nedir?", "Bellek (RAM) geçicidir ve hızlıdır; çalışan programların verilerini tutar. Disk kalıcıdır ve daha yavaştır; dosyalar güç kesilse de saklı kalır."),
    ("Şifreleme nedir?", "Şifreleme, veriyi yalnızca yetkili kişilerin okuyabileceği biçime dönüştürür. Anahtar olmadan içerik anlaşılmaz hale gelir."),
    ("Bir bilgisayar programı nasıl çalışır?", "Kaynak kodu önce makine diline çevrilir veya yorumlanır. İşlemci komutları sırayla yürütür, bellek ve disk arasında veri taşınır, sonuç kullanıcıya sunulur."),
    ("Küresel ısınmanın başlıca nedeni nedir?", "Sera gazlarının atmosferde artması, güneşten gelen ısının bir kısmının tutulmasına yol açar. Fosil yakıt kullanımı bu artışın başlıca nedenlerinden biridir."),
]


def build_rows(category: str) -> list[dict]:
    rows: list[dict] = []

    def add(title: str, text: str, index: int) -> None:
        rows.append({
            "id": f"core_{category[:3]}_{index:04d}",
            "title": title,
            "category": category,
            "source_type": "authored_for_core_fix",
            "license": "Proje içi özgün içerik",
            "provenance": PROVENANCE,
            "text": text,
        })

    if category == "qa_chat":
        for title, pairs in CHAT + EXTRA_CHAT:
            add(title, dlg(*pairs), len(rows))
    elif category == "mathematics_logic":
        for title, question, answer in math_docs():
            add(title, dlg((question, answer)), len(rows))
    elif category == "coding_programming":
        for question, answer in PYTHON_QA + JS_QA + WEB_QA + DEBUG_QA:
            add("Kodlama", dlg((question, answer)), len(rows))
    elif category == "technical_explanations":
        for question, answer in TECH_QA:
            add("Teknoloji", dlg((question, answer)), len(rows))
    return rows


def write_category(category: str) -> dict:
    rows = build_rows(category)
    # Benchmark/test sorusu sizmasi ve kopya kontrolu
    seen: set[str] = set()
    for row in rows:
        user_line = row["text"].split("\n", 1)[0]
        question = user_line[len(f"{USER}: "):] if user_line.startswith(f"{USER}: ") else ""
        if norm(question) in BANNED:
            raise SystemExit(f"BANNED question in {category}: {question!r}")
        if row["text"] in seen:
            raise SystemExit(f"Duplicate document in {category}")
        seen.add(row["text"])

    train = [r for i, r in enumerate(rows) if i % 10 != 9]
    validation = [r for i, r in enumerate(rows) if i % 10 == 9]
    for partition, split in ((train, "train"), (validation, "validation")):
        for index, row in enumerate(partition):
            row["split"] = split
            row["split_group"] = f"core:{row['id']}"

    directory = DATA / category
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, partition in (("core_train.jsonl", train), ("core_validation.jsonl", validation)):
        path = directory / name
        with path.open("w", encoding="utf-8") as handle:
            for row in partition:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths.append(path)
    return {"category": category, "documents": len(rows),
            "train": len(train), "validation": len(validation),
            "files": [str(p.relative_to(ROOT / "training")) for p in paths]}


def main() -> None:
    summary = [write_category(c) for c in
               ("qa_chat", "mathematics_logic", "coding_programming", "technical_explanations")]

    manifest = json.loads(MANIFEST_K3.read_text(encoding="utf-8-sig"))
    for item in summary:
        files = manifest["categories"][item["category"]].setdefault("documents", [])
        # Tekrarlanan calistirmalarda onceki core kayitlarini temizle (idempotent).
        files[:] = [entry for entry in files
                    if not (isinstance(entry, dict)
                            and str(entry.get("path", "")).replace("\\", "/").startswith("data_core/"))]
        for path in item["files"]:
            files.append({
                "path": path,
                "title": f"EquinoxAI 1.0 cekirdek iyilestirme verisi ({item['category']})",
                "source": "EquinoxAI proje ici ozgun icerik",
                "license": "Proje ici ozgun icerik",
                "document_count": item["documents"],
            })
    MANIFEST_OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[build] manifest: {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
