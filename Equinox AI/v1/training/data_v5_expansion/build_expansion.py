#!/usr/bin/env python3
"""Build V5 expansion candidate dataset in training/data_v5_expansion/
Family-based train/val split: whole family -> train OR val.
No training, no changes to existing files.
"""
import json, hashlib, math, random, re, statistics, unicodedata, sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "data_v5_expansion"
SEED = 20261209
rng = random.Random(SEED)
COLLECTED = "2026-12-09"

sys.path.insert(0, str(ROOT))
from tokenizer.tokenizer import EquinoxaiTokenizer
TOK = EquinoxaiTokenizer()

def ntok(t): return len(TOK.encode(t))
def norm(t):
    t = unicodedata.normalize("NFC", t).replace("\ufeff","")
    return re.sub(r"\s+"," ",t).strip().casefold()
def sha(s): return hashlib.sha256(s.encode()).hexdigest()[:16]

def rec(cat, fam, user, ans, sub="", ver="authored", lang=None, call=None, exp=None, origin="authored_expansion"):
    text = f"Kullanıcı: {user}\nEquinoxAI: {ans}"
    r = {"id":"v5e_"+sha(f"{cat}|{fam}|{user}|{ans}"),
         "text":text, "category":cat, "split":"", "split_group":f"{cat}:{fam}",
         "tokens":ntok(text), "source":"EquinoxAI V5 expansion (proje içi özgün içerik)",
         "license":"project-authored", "origin":origin, "verification":ver,
         "collected_at":COLLECTED, "source_url":"", "subtopic":sub}
    if lang: r["language"]=lang
    if call is not None: r["check_call"]=call; r["check_expected"]=exp
    return r

# ---------------- QA_CHAT ----------------
qa=[]
for u,a in [
("Uzun bir günün ardından dinlenmek için ne yapabilirim?","Kısa bir yürüyüş, sakin bir duş ve ekransız yarım saat birçok kişide işe yarar."),
("Kahve içmek benim için neden bazen uykumu kaçırıyor?","Kafein birkaç saat etkili olabilir. Öğleden sonra içilen kahve gece uykuya dalmayı zorlaştırabilir."),
("Kitap okuma alışkanlığı kazanmak istiyorum, nereden başlamalıyım?","Günde on sayfa gibi küçük bir hedef koy. Sevdiğin bir türü seç ve aynı saatte okumaya çalış."),
("Sabahları erken kalkmak neden bana zor geliyor?","Gece geç yatmak ve telefon ışığına uzun bakmak bedenin uyku saatini kaydırır."),
("Arkadaşıma onu önemsediğimi nasıl gösterebilirim?","Düzenli aramak, küçük bir mesaj veya zor gününde yanında olmak büyük jestlerden etkili olur."),
("Yeni bir şehirde yalnızlık hissiyle nasıl başa çıkılır?","Bir kursa katılmak veya gönüllü işe girmek yeni insanlarla tanışmanı kolaylaştırır."),
("Egzersize başlamak istiyorum ama tembelim. Ne önerirsin?","Beş dakikalık yürüyüşle başla. Kısa olunca zihnin itirazı azalır."),
("Hafta sonumu daha verimli geçirmek için ne yapmalıyım?","Cumartesi için tek net plan yap. Bir işi bitirip gerisini dinlenmeye ayırmak dengeyi korur."),
("Yemek yapmayı sevmiyorum, yine de sağlıklı beslenebilir miyim?","Haşlanmış yumurta, yoğurt, sebze ve tam tahıllı ekmekle basit tabaklar kurabilirsin."),
("Günlük tutmak ruh halime iyi gelir mi?","Birçok kişi için evet. Akşam birkaç satır yazmak günün yükünü zihinden uzaklaştırır."),
("Bir hedefe ulaşamadığımda kendime nasıl davranmalıyım?","Kendini suçlamak yerine neyin engel olduğunu ara. Hedefi parçalara bölmek yolu açar."),
("Akşamları sakinleşmek için hangi alışkanlıklar işe yarar?","Işıkları kısmak, bitki çayı içmek ve günü gözden geçirmek sakinleştirir."),
("Bir arkadaşım bana dert anlatıyor, nasıl destek olabilirim?","Önce dinle ve duygusunu yansıt. Yanında olduğunu hissettirmek en güçlü destektir."),
("Yeni bir hobiye başlarken nelere dikkat ederim?","Pahalı ekipman almadan önce küçük deneme yap. Hoşuna giderse yavaş yavaş derinleş."),
("Bir işi erteleme alışkanlığımdan nasıl kurtulurum?","İşi iki dakikalık parçaya böl ve hemen başla. Başlamak en zor kısımdır."),
("Sevdiklerimle daha fazla vakit geçirmek istiyorum. Nasıl plan yapayım?","Takvimde haftalık buluşma ayarlamak işe yarar. Kısa ama düzenli görüşmeler bağlayıcı olur."),
("Çalışırken dikkatim çok dağılıyor. Ne yapabilirim?","Masayı sadeleştir ve telefonunu başka odaya koy. Yirmi beş dakikalık odaklar verimli olur."),
("Güzel bir gün geçirdiğimi nasıl anlarım?","Zihnin berraksa ve bedenin yorgun ama huzurluysa iyi bir gün geçirmişsindir."),
("Bir yolculuk planlarken ilk neye karar vermeliyim?","Önce bütçeni ve kaç gün ayıracağını belirle. Sonra rota ve konaklama kolaylaşır."),
("Evde bitki bakmaya başlamak istiyorum. Kolay öneri var mı?","Dayanıklı bir bitki seç. Düzenli sulama ve aydınlık pencere çoğu bitki için yeterlidir."),
("Birine özür dilemek neden bazen zor gelir?","Hata yaptığını kabul etmek rahatsız edicidir ama içten özür ilişkiyi onarır."),
("Kış aylarında enerjim neden düşüyor?","Gün ışığının azalması iç saati etkiler. Gündüz yürüyüşleri ve düzenli uyku hafifletir."),
("Bir toplantıda fikrimi söylemekten çekiniyorum. Ne yapmalıyım?","Önce bir cümleyle hazır yorum dene. Küçük katkılar özgüveni artırır."),
("Mutfağımda sürekli aynı yemeklerden sıkıldım. Ne önerirsin?","Tek malzemeyi değiştirerek başla. Farklı baharat bile tadı yeniler."),
("Bana günün nasıl geçtiğini anlat.","Sabah sakin kahvaltıyla başladım, öğleden sonra yürüyüş yaptım. Akşam dostla sohbet ettim."),
("Bugün kendimi biraz yorgun hissediyorum, ne yapsam?","Biraz dinlen, bol su iç ve ağır işleri yarına bırak. Kısa şekerleme zihni açabilir."),
("Hafta sonu için bana dinlendirici bir plan öner.","Cumartesi geç kalk, uzun kahvaltı yap. Öğleden sonra parkta yürüyün, akşam film izle."),
("Bir arkadaş bulmak için nereden başlamalıyım?","İlgilendiğin kursa veya topluluğa katıl. Ortak ilgi alanı tanışmayı doğal yapar."),
("Bir karar verirken sezgime mi mantığıma mı güvenmeliyim?","İkisi de yarar. Mantık riskleri gösterir, sezgi deneyimi özetler. İkisini tart."),
("Yeni bir dil öğrenmeye başlamak için en kolay yol nedir?","Günde birkaç kelimeyle başla ve sevdiğin dizileri o dilde izle."),
("Bana ilham verici bir sabah rutini anlat.","Erken kalk, yüzünü yıka, kısa yürüyüş yap ve basit kahvaltıyla başla."),
("Birine hediye seçerken nelere dikkat ederim?","Zevkini ve son zamanlarda bahsettiği şeyleri düşün. Küçük hediye daha çok sevilir."),
("Kendi değerimi başkalarının sözleriyle belirlememek için ne yaparım?","Başarılarını not al. Dış sesler geçici olur, kendi kaydın dayanak sağlar."),
("Yalnız kaldığımda sıkılmamak için ne yapabilirim?","Müzik aç, yürüyüşe çık veya kitaba dön. Yalnızlık doğru kullanıldığında yaratıcı olur."),
("İş sonrası zihnimi boşaltmak için ne yapabilirim?","Eve dönerken uzun yolu seç ve telefona bakma. Beden harekete geçince zihin bırakır."),
("Birine hayır demek neden bu kadar zordur?","Karşı tarafı kırmak istemeyiz ama her şeye evet büyük yük olur. Nazik hayır sınır korur."),
("Küçük bir iyilik yapmak günümü nasıl güzelleştirir?","Karşı tarafın gülümsemesi sana bulaşır. İyilik kendini iyi hissetmenin kısa yoludur."),
("Bir hedef belirlerken gerçekçi olmak neden önemlidir?","Ulaşılabilir hedefler motivasyonu korur. Büyük hedefler ilk başarısızlıkta vazgeçtirir."),
("Hava güzelken dışarıda olmak bana ne kazandırır?","Güneş ruh halini yükseltir, temiz hava zihni açar. Kısa yürüyüş günü güzelleştirir."),
("Bir hobiyi sürdürmek için motivasyonumu nasıl korurum?","Küçük hedefler koy ve ilerlemeni görünür yap. Takvim işaretlemek motivasyonu canlı tutar."),
("Ebeveynlerimle daha iyi anlaşmak için ne yapabilirim?","Onları dinlemek ve fikirlere değer vermek ilişkiyi güçlendirir."),
]: qa.append(rec("qa_chat","qa-dialogue",u,a,sub="duygudusunce"))

for u,a in [
("Evde ekmek yapmanın püf noktası nedir?","Unu eleyerek başlamak ve hamuru dinlendirmek ekmeği yumuşatır. Fırın sıcaklığını önceden ayarlamak kabarmayı destekler."),
("Çay demlemenin en iyi yolu nedir?","Çaydanlığın üstüne dem, altına taze su koy. Kısık ateşte bekletmek acı tat bırakmadan aromayı çıkarır."),
("Kahvaltıda ne yersem günüm enerjik geçer?","Yumurta, peynir, zeytin ve tam tahıllı ekmek dengeli kahvaltı uzun tok tutar."),
("Ev temizliği için pratik sıralama öner.","Önce çöpleri topla, sonra yüzeyleri sil, en son süpür. Bu sıra işi kısaltır."),
("Kıyafetlerimi nasıl daha düzenli tutabilirim?","Kategoriye göre ayırmak ve her eşyaya sabit yer vermek düzeni korur."),
("Spor ayakkabımı yıkamanın doğru yolu nedir?","Bağcıkları çıkar, ılık suyla nazikçe yıka ve gölgede kurut. Direkt güneş yapıştırıcıyı zayıflatır."),
("Bir düğüne giderken ne giymeliyim?","Mekâna ve mevsime uygun rahat kıyafet seç. Abartıdan uzak şık görünüm güvenlidir."),
("Kitabımı kaybetmemek için ne yapabilirim?","Okuduğun kitapları hep aynı rafta tut ve çantanda sabit göz kullan."),
("Hava soğukken evi ısıtmanın tasarruflu yolu nedir?","Kalorifer vanalarını kıs, perdeleri gece ört. Kapı altı boşluklarını kapatmak faydalıdır."),
("Yemekten sonra şişkinlik yaşamamak için ne önerirsin?","Yavaş yemek ve iyi çiğnemek sindirimi kolaylaştırır. Sonra kısa yürüyüş rahatlatır."),
("Bilgisayar başında uzun süre çalışınca gözlerim yanıyor.","Her yirmi dakikada ekrandan uzaklaşıp uzağa bakmak gözleri dinlendirir."),
("Evde sineklerden kurtulmanın doğal yolu nedir?","Lavanta ve fesleğen kokusu sinekleri uzak tutar. Pencereye tül takmak pratiktir."),
("Yazın serinlemek için klima olmadan ne yapabilirim?","Gölgede oturmak, bol su içmek ve hafif kıyafetler giymek serinletir."),
("Sabah kahvaltımı hazırlarken zamandan nasıl tasarruf ederim?","Akşamdan yulafı kavanoza hazırlamak sabah işini kısaltır."),
("Diş fırçalamayı çocuklara nasıl sevdiririm?","Kendi fırçalarını seçtirmek ve birlikte şarkı söylemek süreci eğlenceli yapar."),
("Yaşlı bir komşuma nasıl yardımcı olabilirim?","Alışverişini yapmak, merdivende eşya taşımak değerli yardımlardır."),
("Şehirde bisiklet sürmek güvenli midir?","Bisiklet yollarını kullanmak ve kask takmak güvenliği artırır."),
("Evcil hayvan beslemek insana ne kazandırır?","Sorumluluk duygusunu geliştirir ve eve neşe katar."),
("Balık tutmayı öğrenmek istiyorum, nereden başlayayım?","Basit olta ve sakin göl kenarı iyi başlangıçtır. Sabır ve sessizlik yarısıdır."),
]: qa.append(rec("qa_chat","qa-daily-life",u,a,sub="gunlukyasam"))

# ---------------- GENERAL KNOWLEDGE ----------------
gk=[]
fact_pairs=[
("Türkiye'nin başkenti neresidir?","Türkiye'nin başkenti Ankara'dır."),
("Fransa'nın başkenti neresidir?","Fransa'nın başkenti Paris'tir."),
("Japonya'nın başkenti neresidir?","Japonya'nın başkenti Tokyo'dur."),
("Avustralya'nın başkenti neresidir?","Avustralya'nın başkenti Canberra'dır."),
("Kanada'nın başkenti neresidir?","Kanada'nın başkenti Ottawa'dır."),
("İtalya'nın başkenti neresidir?","İtalya'nın başkenti Roma'dır."),
("İspanya'nın başkenti neresidir?","İspanya'nın başkenti Madrid'tir."),
("Almanya'nın başkenti neresidir?","Almanya'nın başkenti Berlin'dir."),
("Mısır'ın başkenti neresidir?","Mısır'ın başkenti Kahire'dir."),
("Hindistan'ın başkenti neresidir?","Hindistan'ın başkenti Yeni Delhi'dir."),
("Çin'in başkenti neresidir?","Çin'in başkenti Pekin'dir."),
("Rusya'nın başkenti neresidir?","Rusya'nın başkenti Moskova'dır."),
("Brezilya'nın başkenti neresidir?","Brezilya'nın başkenti Brasília'dır."),
("Arjantin'in başkenti neresidir?","Arjantin'in başkenti Buenos Aires'tir."),
("Süveyş Kanalı hangi iki denizi birbirine bağlar?","Süveyş Kanalı Akdeniz ile Kızıldeniz'i birbirine bağlar."),
("Dünyanın en uzun nehri hangisidir?","Dünyanın en uzun nehri Nil Nehri'dir."),
("Dünyanın en geniş okyanusu hangisidir?","Dünyanın en geniş okyanusu Büyük Okyanus'tur (Pasifik)."),
("Türkiye'nin en yüksek dağı hangisidir?","Türkiye'nin en yüksek dağı Ağrı Dağı'dır."),
("Türkiye'nin en büyük gölü hangisidir?","Türkiye'nin en büyük gölü Van Gölü'dür."),
("Dünyanın en yüksek dağı hangisidir?","Dünyanın en yüksek dağı Everest'tir."),
("Amazon yağmur ormanı hangi kıtadadır?","Amazon yağmur ormanı Güney Amerika kıtasındadır."),
("Sahra Çölü hangi kıtada yer alır?","Sahra Çölü Afrika kıtasının kuzeyinde yer alır."),
("Nil Nehri hangi denize dökülür?","Nil Nehri Akdeniz'e dökülür."),
("Tuna Nehri hangi denize dökülür?","Tuna Nehri Karadeniz'e dökülür."),
("Hidrojen elementinin kimyasal sembolü nedir?","Hidrojen elementinin kimyasal sembolü H'dir."),
("Oksijen elementinin kimyasal sembolü nedir?","Oksijen elementinin kimyasal sembolü O'dur."),
("Karbon elementinin kimyasal sembolü nedir?","Karbon elementinin kimyasal sembolü C'dir."),
("Altın elementinin kimyasal sembolü nedir?","Altın elementinin kimyasal sembolü Au'dur."),
("Demir elementinin kimyasal sembolü nedir?","Demir elementinin kimyasal sembolü Fe'dir."),
("Gümüş elementinin kimyasal sembolü nedir?","Gümüş elementinin kimyasal sembolü Ag'dir."),
("Bakır elementinin kimyasal sembolü nedir?","Bakır elementinin kimyasal sembolü Cu'dur."),
("Azot elementinin kimyasal sembolü nedir?","Azot elementinin kimyasal sembolü N'dir."),
("Kalsiyum elementinin kimyasal sembolü nedir?","Kalsiyum elementinin kimyasal sembolü Ca'dır."),
("Sodyum elementinin kimyasal sembolü nedir?","Sodyum elementinin kimyasal sembolü Na'dır."),
("Potasyum elementinin kimyasal sembolü nedir?","Potasyum elementinin kimyasal sembolü K'dir."),
("Su hangi elementlerden oluşur?","Su, hidrojen ve oksijen elementlerinden oluşur. Formülü H2O'dur."),
("Tuzun kimyasal formülü nedir?","Sofra tuzunun kimyasal formülü NaCl'dir."),
("Bir kilometre kaç metredir?","Bir kilometre 1000 metredir."),
("Bir saat kaç dakikadır?","Bir saat 60 dakikadır."),
("Bir yıl yaklaşık kaç gündür?","Bir yıl yaklaşık 365 gündür."),
("Bir litre kaç mililitredir?","Bir litre 1000 mililitredir."),
("Bir kilogram kaç gramdır?","Bir kilogram 1000 gramdır."),
("Bir ton kaç kilogramdır?","Bir ton 1000 kilogramdır."),
("Mutlak sıfır sıcaklığı kaç Kelvin'dir?","Mutlak sıfır sıcaklığı 0 Kelvin'dir."),
("Işık hızı yaklaşık saniyede kaç kilometredir?","Işık hızı saniyede yaklaşık 300 bin kilometredir."),
("Dünya Güneş'in etrafında bir turunu kaç günde tamamlar?","Dünya Güneş'in etrafındaki turunu yaklaşık 365 günde tamamlar."),
("Ay, Dünya'nın etrafındaki turunu yaklaşık kaç günde tamamlar?","Ay, Dünya'nın etrafındaki turunu yaklaşık 27 günde tamamlar."),
("Türkiye Cumhuriyeti hangi yıl kuruldu?","Türkiye Cumhuriyeti 1923 yılında kuruldu."),
("Kurtuluş Savaşı hangi yıllarda gerçekleşti?","Kurtuluş Savaşı 1919–1922 yılları arasında gerçekleşti."),
("Çanakkale Zaferi hangi yıl kazanıldı?","Çanakkale Zaferi 1915 yılında kazanıldı."),
("Rönesans hangi dönemde İtalya'da başladı?","Rönesans 14. yüzyılda İtalya'da başladı ve Avrupa'ya yayıldı."),
("Fransız Devrimi hangi yıl gerçekleşti?","Fransız Devrimi 1789 yılında başladı."),
("İkinci Dünya Savaşı hangi yıllar arasında oldu?","İkinci Dünya Savaşı 1939–1945 yılları arasında gerçekleşti."),
("Birinci Dünya Savaşı hangi yıllarda gerçekleşti?","Birinci Dünya Savaşı 1914–1918 yılları arasında gerçekleşti."),
("İstanbul'un fethi hangi yıl gerçekleşmiştir?","İstanbul'un fethi 1453 yılında gerçekleşmiştir."),
("Malazgirt Zaferi hangi yıl kazanılmıştır?","Malazgirt Zaferi 1071 yılında kazanılmıştır."),
("Osmanlı Devleti hangi yüzyılda kurulmuştur?","Osmanlı Devleti 13. yüzyılın sonlarında kurulmuştur."),
("Selçuklu Devleti hangi yüzyılda Anadolu'ya gelmiştir?","Selçuklu Devleti 11. yüzyılda Anadolu'ya gelmiştir."),
("Anadolu Selçuklu Devleti'nin başkenti neresidir?","Anadolu Selçuklu Devleti'nin başkenti Konya'dır."),
("Kapadokya hangi il sınırları içinde yer alır?","Kapadokya Nevşehir, Kayseri, Aksaray ve Niğde illerini kapsayan bölgedir."),
("Efes Antik Kenti hangi ilimizdedir?","Efes Antik Kenti İzmir'in Selçuk ilçesindedir."),
("Truva Antik Kenti hangi ilimizdedir?","Truva Antik Kenti Çanakkale ilindedir."),
("Göbeklitepe hangi ilimizde bulunur?","Göbeklitepe Şanlıurfa ilinde bulunur."),
("Nemrut Dağı hangi ilimizdedir?","Nemrut Dağı Adıyaman ilindedir."),
("Pamukkale hangi ilimizdedir?","Pamukkale Denizli ilindedir."),
("Türkiye'nin en kalabalık ili hangisidir?","Türkiye'nin en kalabalık ili İstanbul'dur."),
("Türkiye'nin en büyük adası hangisidir?","Türkiye'nin en büyük adası Gökçeada'dır."),
("Çanakkale Boğazı hangi iki denizi bağlar?","Çanakkale Boğazı Ege Denizi ile Marmara Denizi'ni bağlar."),
("İstanbul Boğazı hangi iki denizi bağlar?","İstanbul Boğazı Karadeniz ile Marmara Denizi'ni bağlar."),
("Panama Kanalı hangi iki okyanusu bağlar?","Panama Kanalı Atlas Okyanusu ile Büyük Okyanus'u bağlar."),
("Dünyanın en büyük çölü hangisidir?","Buzullar hesaba katılmazsa dünyanın en büyük sıcak çölü Sahra'dır."),
("En küçük kıta hangisidir?","En küçük kıta Avustralya'dır."),
("En büyük kıta hangisidir?","En büyük kıta Asya'dır."),
("Kaç kıta vardır?","Genel kabule göre yedi kıta vardır: Asya, Afrika, Kuzey Amerika, Güney Amerika, Avrupa, Okyanusya ve Antarktika."),
("Kuzey Kutbu hangi okyanustadır?","Kuzey Kutbu Arktik Okyanusu'ndadır."),
("Güney Kutbu hangi kıtadadır?","Güney Kutbu Antarktika kıtasındadır."),
("Türkiye hangi kıtaların kesişiminde yer alır?","Türkiye Asya ve Avrupa kıtalarının kesişiminde yer alır."),
("Safranbolu hangi ilimize bağlıdır?","Safranbolu Karabük iline bağlıdır."),
("Amasya hangi nehir kıyısındadır?","Amasya Yeşilırmak kıyısındadır."),
("Konya hangi ova üzerindedir?","Konya, Konya Ovası üzerindedir."),
("Çukurova hangi nehirlerin oluşturduğu ovadır?","Çukurova Seyhan ve Ceyhan nehirlerinin oluşturduğu ovadır."),
("Büyük Menderes hangi denize dökülür?","Büyük Menderes Ege Denizi'ne dökülür."),
("Sakarya Nehri hangi denize dökülür?","Sakarya Nehri Karadeniz'e dökülür."),
("Kızılırmak hangi denize dökülür?","Kızılırmak Karadeniz'e dökülür."),
("Yeşilırmak hangi denize dökülür?","Yeşilırmak Karadeniz'e dökülür."),
("Fırat Nehri nereye dökülür?","Fırat Nehri Basra Körfezi'ne dökülür."),
("Dicle Nehri nereye dökülür?","Dicle Nehri Basra Körfezi'ne dökülür."),
("Van Gölü'nün suyu nasıldır?","Van Gölü'nün suyu sodalıdır ve tuzludur."),
("Tuz Gölü hangi bölgededir?","Tuz Gölü İç Anadolu Bölgesi'ndedir."),
("Beyşehir Gölü hangi ilimizdedir?","Beyşehir Gölü Konya ilindedir."),
("Eğirdir Gölü hangi ilimizdedir?","Eğirdir Gölü Isparta ilindedir."),
("Uludağ hangi ilimizdedir?","Uludağ Bursa ilindedir."),
("Mona Lisa tablosu kime aittir?","Mona Lisa tablosu Leonardo da Vinci'ye aittir."),
("Sistine Şapeli'nin tavan resmini kim yapmıştır?","Sistine Şapeli'nin tavan resmini Michelangelo yapmıştır."),
("Nevruz bayramı hangi mevsimde kutlanır?","Nevruz, baharın başlangıcı olan 21 Mart'ta kutlanır."),
("23 Nisan neden önemlidir?","23 Nisan 1920'de TBMM'nin açılışı anısına ve çocuklara armağan edilmiştir."),
("19 Mayıs hangi olayla ilgilidir?","19 Mayıs 1919'da Atatürk'ün Samsun'a çıkışının anısına kutlanır."),
("29 Ekim Cumhuriyet Bayramı neyi kutlar?","29 Ekim 1923'te Cumhuriyet'in ilanını kutlar."),
("30 Ağustos Zafer Bayramı neyin anısıdır?","30 Ağustos 1922'deki Büyük Taarruz zaferinin anısına kutlanır."),
("İstiklâl Marşı kimin eseridir?","İstiklâl Marşı Mehmet Âkif Ersoy'un eseridir."),
("Matbaa Türkiye'ye ne zaman geldi?","Matbaa Türkiye'ye 1727 yılında İbrahim Müteferrika ile geldi."),
("İlk Türkçe gazete hangisidir?","İlk Türkçe gazete 1831'de yayımlanan Takvim-i Vekayi'dir."),
("Osmanlı'nın son padişahı kimdir?","Osmanlı'nın son padişahı VI. Mehmed (Vahdettin)dir."),
]
for u,a in fact_pairs: gk.append(rec("general_knowledge","gk-facts",u,a,sub="genel-bilgi"))

for u,a in [
("Dünyanın en kalabalık ülkesi hangisidir?","Hindistan, Çin'i geçerek dünyanın en kalabalık ülkesi olmuştur."),
("Türkiye'nin yüzölçümü kaç kilometrekaredir?","Türkiye'nin yüzölçümü yaklaşık 783.562 kilometrekaredir."),
("Avrupa kıtasının en büyük ülkesi hangisidir?","Yüzölçümüyle Avrupa'nın en büyük ülkesi Rusya'dır."),
("Afrika kıtasının en büyük ülkesi hangisidir?","Afrika'nın en büyük ülkesi Cezayir'dir."),
("Dünyanın en küçük ülkesi hangisidir?","Dünyanın en küçük ülkesi Vatikan'dır."),
("Denize kıyısı olmayan ülke örneği veriniz.","Çad, Nepal ve Bolivya denize kıyısı olmayan ülkelere örnektir."),
("Akdeniz'e kıyısı olan ülkelerden üçünü sayınız.","Türkiye, Yunanistan, İtalya, İspanya ve Fransa Akdeniz'e kıyısı olan ülkelerdendir."),
]: gk.append(rec("general_knowledge","gk-geography",u,a,sub="cografya"))

for u,a in [
("Tanzimat Fermanı hangi yıl ilan edildi?","Tanzimat Fermanı 1839 yılında ilan edilmiştir."),
("Islahat Fermanı hangi yıl ilan edildi?","Islahat Fermanı 1856 yılında ilan edilmiştir."),
("Saltanat ne zaman kaldırıldı?","Saltanat 1 Kasım 1922'de kaldırıldı."),
("Halifelik ne zaman kaldırıldı?","Halifelik 3 Mart 1924'te kaldırıldı."),
("Latin alfabesine ne zaman geçildi?","Latin alfabesine 1928 yılında geçildi."),
("Türk Medeni Kanunu ne zaman kabul edildi?","Türk Medeni Kanunu 17 Şubat 1926'da kabul edilmiştir."),
("Soyadı Kanunu ne zaman kabul edildi?","Soyadı Kanunu 21 Haziran 1934'te kabul edilmiştir."),
("İlk nüfus sayımı Türkiye'de ne zaman yapıldı?","Cumhuriyet döneminin ilk nüfus sayımı 28 Ekim 1927'de yapılmıştır."),
("Türkiye'nin ilk kadın pilotu kimdir?","Türkiye'nin ilk kadın pilotu Sabiha Gökçen'dir."),
]: gk.append(rec("general_knowledge","gk-history",u,a,sub="tarih"))

for u,a in [
("Türk kahvesi UNESCO listesine ne zaman girdi?","Türk kahvesi ve geleneği 2013 yılında UNESCO Somut Olmayan Kültürel Miras listesine girdi."),
("İğne oyası hangi bölgemizle özdeşleşmiştir?","İğne oyası özellikle Ege ve Akdeniz bölgelerinde yaygındır."),
("Çini sanatı hangi şehrimizle özdeşleşir?","Çini sanatı İznik ve Kütahya ile özdeşleşir."),
("Minyatür sanatı nedir?","Minyatür, küçük boyutlu detaylı resim sanatıdır. Osmanlı döneminde kitap süslemede kullanılmıştır."),
("Hat sanatı hangi aletlerle yapılır?","Hat sanatı kamış kalem ve is mürekkebiyle yapılır."),
("Tezhip sanatı nedir?","Tezhip, kitap kenar ve başlıklarını altın varakla süsleme sanatıdır."),
("Geleneksel Türk tiyatrosunda Karagöz ve Hacivat hangi türdür?","Karagöz ve Hacivat gölge oyunudur."),
("Meddah anlatımı nasıl bir gelenektir?","Meddah, tek başına hikâye anlatan geleneksel anlatıcıdır."),
("Kırkpınar yağlı güreşleri hangi ilimizdedir?","Kırkpınar yağlı güreşleri Edirne'de Sarayiçi er meydanında yapılır."),
]: gk.append(rec("general_knowledge","gk-culture",u,a,sub="kultur-sanat"))

# ---------------- SCIENCE ----------------
sci=[]
for u,a in [
("Fotosentez nedir?","Fotosentez, bitkilerin güneş ışığını kullanarak su ve karbondioksitten şeker ve oksijen üretmesidir."),
("Suyun kimyasal formülü nedir?","Suyun kimyasal formülü H2O'dur."),
("Yerçekimi nedir?","Yerçekimi, kütleli cisimlerin birbirini çekme kuvvetidir. Dünya'da serbest düşme ivmesi yaklaşık 9,8 m/s²'dir."),
("Newton'un ikinci yasası nedir?","Newton'un ikinci yasası F = ma'dır. Net kuvvet, kütle ile ivmenin çarpımına eşittir."),
("Elektrik akımı nedir?","Elektrik akımı, elektrik yüklerinin bir iletkende düzenli hareketidir. Birimi amperdir."),
("Direnç nedir?","Direnç, bir iletkenin akıma karşı gösterdiği zorluktur. Birimi ohm'dur."),
("Voltaj nedir?","Voltaj, iki nokta arasındaki elektrik potansiyel farkıdır. Birimi volt'tur."),
("Ohm yasası nedir?","Ohm yasası V = I × R'dir."),
("Mıknatısların kutupları nelerdir?","Her mıknatısın kuzey ve güney kutbu vardır. Aynı kutuplar iter, zıt kutuplar çeker."),
("Ses dalgaları nasıl oluşur?","Ses, titreşen cisimlerin havada oluşturduğu basınç dalgalarıdır. Boşlukta yayılmaz."),
("Işık hızı yaklaşık kaçtır?","Işık hızı saniyede yaklaşık 300 bin kilometredir."),
("Güneş Sistemi'nde kaç gezegen vardır?","Güneş Sistemi'nde sekiz gezegen vardır."),
("En büyük gezegen hangisidir?","En büyük gezegen Jüpiter'dir."),
("En küçük gezegen hangisidir?","En küçük gezegen Merkür'dür."),
("Güneş'e en yakın gezegen hangisidir?","Güneş'e en yakın gezegen Merkür'dür."),
("Kırmızı gezegen olarak bilinen gezegen hangisidir?","Mars, Kırmızı Gezegen olarak bilinir."),
("Dünya'nın tek uydusu nedir?","Dünya'nın tek doğal uydusu Ay'dır."),
("Ay tutulması nasıl oluşur?","Ay tutulması, Dünya'nın Güneş ile Ay arasına girip Ay'ı gölgelemesiyle oluşur."),
("Güneş tutulması nasıl oluşur?","Güneş tutulması, Ay'ın Dünya ile Güneş arasına girip Güneş'i kapatmasıyla oluşur."),
("Yıldızlar neden parlar?","Yıldızlar çekirdeklerindeki nükleer tepkimeler sayesinde ışık ve ısı yayar."),
("Samanyolu nedir?","Samanyolu, Güneş Sistemi'nin de içinde yer aldığı galaksidir."),
("Kara delik nedir?","Kara delik, kütleçekimi ışık bile kaçamayacak kadar güçlü bölgedir."),
("Evrenin genişlediği nasıl anlaşılmıştır?","Uzak galaksilerin ışığının kırmızıya kayması evrenin genişlediğini gösterir."),
("Kimyasal tepkime nedir?","Kimyasal tepkime, maddelerin yeni maddelere dönüşmesidir."),
("pH ölçeği nedir?","pH ölçeği 0-14 arasında asitlik veya bazlık derecesini gösterir."),
("Periyodik tablo nedir?","Periyodik tablo, elementlerin atom numaralarına göre düzenlenmiş tablosudur."),
("Atom nedir?","Atom, maddenin en küçük yapı taşıdır; çekirdek ve elektronlardan oluşur."),
("Molekül nedir?","Molekül, kimyasal bağlarla birleşmiş atomlardan oluşan en küçük birimdir."),
("Hücre nedir?","Hücre, canlıların en küçük yapı ve işlev birimidir."),
("Hücrenin enerji merkezi hangi organeldir?","Mitokondri hücrenin enerji merkezi olarak bilinir."),
("DNA nedir?","DNA, canlıların genetik bilgisini taşıyan moleküldür."),
("Gen nedir?","Gen, DNA üzerinde belirli özelliği kodlayan bölümdür."),
("Proteinler ne işe yarar?","Proteinler hücre yapısı, enzim ve savunma için gereklidir."),
("Enzimler nasıl çalışır?","Enzimler kimyasal tepkimelerin hızını artıran biyolojik katalizörlerdir."),
("Bağışıklık sistemi nedir?","Bağışıklık sistemi vücudu hastalıklara karşı koruyan savunma sistemidir."),
("Aşılar nasıl çalışır?","Aşılar bağışıklık sistemine zayıflatılmış mikrop sunarak antikor üretmesini sağlar."),
("Mikroplar nasıl hastalık yapar?","Bakteri ve virüsler vücuda girip çoğalır, toksin veya hasar oluşturur."),
("Evrim nedir?","Evrim, canlı türlerinin zaman içinde farklılaşmasıdır."),
("Doğal seçilim nedir?","Doğal seçilim, ortama uyum sağlayan bireylerin hayatta kalma ihtimalidir."),
("İklim değişikliği nedir?","İklim değişikliği, sera gazlarının artmasıyla Dünya'nın ısınmasıdır."),
("Sera etkisi nedir?","Sera etkisi, gazların güneş ısısını tutarak Dünya'yı sıcak tutmasıdır."),
("Ozon tabakası ne işe yarar?","Ozon tabakası zararlı morötesi ışınların Dünya'ya ulaşmasını engeller."),
("Yenilenebilir enerji kaynakları nelerdir?","Güneş, rüzgâr, su ve jeotermal enerji yenilenebilir kaynaklardır."),
("Fosil yakıtlar nelerdir?","Kömür, petrol ve doğal gaz fosil yakıtlardır."),
("Su döngüsü nasıl işler?","Su buharlaşır, yoğunlaşır, yağış olur ve tekrar buharlaşır."),
("Depremler neden oluşur?","Depremler, fay hatlarında biriken gerilimin aniden boşalmasıyla oluşur."),
("Volkanlar nasıl oluşur?","Volkanlar, yer altındaki magmanın yeryüzüne çıkmasıyla oluşur."),
("Besin zinciri nedir?","Besin zinciri, canlıların enerji aktardığı ilişkiler ağıdır."),
("Üretici ve tüketici farkı nedir?","Üreticiler besinini üretir, tüketiciler hazır besinle beslenir."),
("Bitkiler oksijeni nasıl üretir?","Bitkiler fotosentez sırasında oksijen açığa çıkarır."),
("Solunum nedir?","Solunum, canlıların oksijen alıp karbondioksit vermesidir."),
("Kalp nasıl çalışır?","Kalp kasları kasılıp gevşeyerek kanı vücuda pompalar."),
("Kan basıncı nedir?","Kan basıncı, kanın damar duvarlarına yaptığı basınçtır."),
("Sindirim sistemi nasıl çalışır?","Sindirim sistemi besinleri ağızda başlayıp barsaklarda emilen parçalara ayırır."),
("Karaciğer ne işe yarar?","Karaciğer toksinleri temizler, safra üretir ve kan şekerini düzenler."),
("Böbrekler ne işe yarar?","Böbrekler kanı süzerek atıkları idrar yoluyla atar."),
("Beyin ne iş yapar?","Beyin düşünme, öğrenme, hareket ve duyuları yöneten merkezi organdır."),
("Sinir sistemi nasıl çalışır?","Sinir sistemi beyin ile vücut arasında elektrik sinyalleri taşır."),
("Kemikler nasıl büyür?","Kemikler çocuklukta kıkırdak büyümesiyle uzar, erişkinlikte kalınlaşır."),
]: sci.append(rec("science_technology","sci-fizik-kimya-biyo",u,a,sub="temel-bilim"))

for u,a in [
("Suyun donma noktası kaç derecedir?","Suyun donma noktası 0 derece Celsius'tur."),
("Suyun kaynama noktası kaç derecedir?","Suyun kaynama noktası basınca bağlı yaklaşık 100 derece Celsius'tur."),
("Hava hangi gazlardan oluşur?","Hava çoğunlukla azot (%78) ve oksijenden (%21) oluşur."),
("Güneş hangi tür bir yıldızdır?","Güneş, orta büyüklükte bir sarı cüce yıldızdır."),
("Yıldızların ömrü neye bağlıdır?","Yıldızların ömrü kütlelerine bağlıdır; büyük kütleli yıldızlar kısa yaşar."),
("Karbonatlı su asidik midir?","Karbonatlı su hafif asidiktir çünkü içinde karbonik asit oluşur."),
("Limon suyu asit midir baz mıdır?","Limon suyu asidiktir, pH'ı yaklaşık 2'dir."),
("Sabun bazik midir?","Sabun hafif baziktir, cildi kurutabilecek kadar alkali olabilir."),
]: sci.append(rec("science_technology","sci-gunluk-bilim",u,a,sub="gunluk-bilim"))

# ---------------- TECHNICAL ----------------
tech=[]
for u,a in [
("RAM nedir?","RAM, bilgisayarın geçici çalışma belleğidir. Çalışan programlar burada tutulur; güç kesilince içerik silinir."),
("SSD ile HDD farkı nedir?","SSD elektronik bellek kullanır, hareketli parçası yoktur; HDD plaka kullanır. SSD daha hızlıdır."),
("CPU nedir?","CPU, bilgisayarın beyni olarak hesaplamaları yapar. Hızı GHz cinsinden ölçülür."),
("GPU nedir?","GPU, görüntü işleme ve paralel hesaplamalar için tasarlanmış işlemcidir."),
("İşletim sistemi nedir?","İşletim sistemi donanım ile kullanıcı arasındaki katmandır. Dosya ve bellek yönetimi yapar."),
("Linux nedir?","Linux açık kaynaklı bir işletim sistemi çekirdeğidir. Sunucularda yaygın kullanılır."),
("Windows nedir?","Windows Microsoft'un yaygın masaüstü işletim sistemidir."),
("Ağ nedir?","Ağ, iki veya daha fazla cihazın veri alışverişi için bağlanmasıdır."),
("IP adresi nedir?","IP adresi bir cihazın ağdaki kimliğidir. IPv4 32 bit, IPv6 128 bit kullanır."),
("DNS nedir?","DNS, alan adlarını IP adreslerine çeviren sistemdir."),
("HTTP ile HTTPS farkı nedir?","HTTPS, HTTP'nin TLS ile şifrelenmiş sürümüdür. Veriler okunamaz."),
("Router ne işe yarar?","Router yerel ağları bağlar ve paketleri doğru hedefe iletir."),
("Modem nedir?","Modem dijital sinyali hat üzerinden iletilebilir sinyale çevirir."),
("VPN ne sağlar?","VPN trafiği şifreli tünel üzerinden taşır ve güvenli bağlantı kurar."),
("Firewall nedir?","Firewall ağ trafiğini kurallara göre filtreler; zararlı bağlantıları engeller."),
("Veri yedeği neden önemlidir?","Donanım arızasında yedek bilgilerin geri yüklenmesini sağlar."),
("Bulut bilişim nedir?","Bulut bilişim, kaynakların internet üzerinden sunulmasıdır."),
("Sanal makine nedir?","Sanal makine, fiziksel makine üzerinde yazılım ile çalışan öykünülmüş bilgisayardır."),
("Container nedir?","Container uygulamayı bağımlılıklarıyla izole ortamda çalıştırır. Docker örnektir."),
("Yapay zekâ nedir?","Yapay zekâ makinelerin insan benzeri görevleri öğrenerek yapabilmesidir."),
("Makine öğrenmesi nedir?","Makine öğrenmesi bilgisayarların veriden öğrenerek tahmin yapabilmesidir."),
("Derin öğrenme nedir?","Derin öğrenme çok katmanlı yapay sinir ağlarıyla çalışan öğrenme türüdür."),
("Veri yapıları nelerdir?","Dizi, yığın, kuyruk, bağlı liste, ağaç ve hash tablosu temel yapılardır."),
("Algoritma nedir?","Algoritma, problemi çözmek için izlenen adım adım kurallar bütünüdür."),
("Yazılım mimarisi nedir?","Yazılım mimarisi sistem bileşenleri ve ilişkilerini tanımlayan tasarımdır."),
("Mikroservis nedir?","Mikroservis uygulamanın küçük bağımsız hizmetlere bölünmesidir."),
("Monolitik mimari nedir?","Monolitik mimari uygulamanın tek bütün çalışmasıdır. Basit projede hızlıdır."),
("API nedir?","API yazılımların birbirleriyle konuşmasını sağlayan arayüzdür."),
("REST API nedir?","REST HTTP üzerinde çalışan durumsuz API tasarımıdır."),
("JSON nedir?","JSON verileri anahtar-değer çiftleriyle temsil eden hafif biçimdir."),
("XML nedir?","XML etiket tabanlı veri temsil biçimidir."),
("SQL nedir?","SQL ilişkisel veritabanlarında veri sorgulama dilidir."),
("NoSQL nedir?","NoSQL tablosuz veritabanı türüdür. Belge veya anahtar-değer modeli kullanır."),
("HTTPS sertifikası ne işe yarar?","Sertifika sunucu kimliğini doğrular ve bağlantıyı şifreler."),
("Şifreleme nedir?","Şifreleme bilgiyi anahtarla okunamaz hale getirme işlemidir."),
("Hash (özet) nedir?","Hash veriden sabit uzunlukta özet üretir. Parolalar hash'lenir."),
("İki faktörlü doğrulama nedir?","Giriş için parola yanında ikinci faktör gerekir."),
("Antivirüs ne yapar?","Antivirüs zararlı yazılımları tarar, tespit eder ve kaldırır."),
("Güncelleme neden önemlidir?","Güncellemeler güvenlik açıklarını kapatır ve özellik ekler."),
("Bilgisayar yavaşladığında ilk ne kontrol edilir?","Arka plan programları, yetersiz bellek ve dolu disk ilk bakılacak yerlerdir."),
("Ekran kartı sürücüsü nedir?","Sürücü işletim sisteminin donanımla konuşmasını sağlar."),
("BIOS/UEFI nedir?","BIOS/UEFI açılışta donanımı başlatan ilk yazılımdır."),
("Bootloader nedir?","Bootloader işletim sistemini belleğe yükleyen ilk programdır."),
("Terminal nedir?","Terminal metin tabanlı komut satırı arayüzüdür."),
("SSH nedir?","SSH uzak bilgisayara güvenli bağlanmayı sağlar."),
("Web sunucusu nedir?","Web sunucusu HTTP isteklerini karşılar. Apache ve Nginx yaygın sunuculardır."),
("Veritabanı indeksi nedir?","İndeks sorguları hızlandırmak için oluşturulan yapıdır."),
("Git nedir?","Git dağıtık sürüm kontrol sistemidir. Kod geçmişini takip eder."),
("Git commit nedir?","Commit değişikliklerin kalıcı kaydıdır. Her commit anlık görüntüdür."),
("Git branch nedir?","Branch ayrı geliştirme hattıdır. Ana koda dokunmadan denenebilir."),
]: tech.append(rec("technical_explanations","tech-kavramlar",u,a,sub="kavram-aciklama"))

for u,a in [
("Bilgisayarım neden ısınıyor?","Yoğun işlem, toz birikimi veya macun eskimesi ısınmaya yol açar."),
("İnternetim yavaşladı, ne yapmalıyım?","Önce modemi yeniden başlat. Hâlâ yavaşsa hız testi yap ve sağlayıcıyla görüş."),
("Yazıcı neden kâğıt sıkıştırıyor?","Kâğıt tepsisinin yerleşmemesi sıkışmaya yol açar. Tepsiyi yeniden yerleştirmek gerekir."),
("Mavi ekran hatası nedir?","Mavi ekran ciddi sistem hatasında kendini durdurma ekranıdır."),
("Disk doldu uyarısı aldım, ne yapmalıyım?","Büyük dosyaları taşı, geçici dosyaları temizle ve kullanılmayan uygulamaları sil."),
("Bilgisayar açılışta takılıyor, ne kontrol ederim?","Başlangıç programlarını azaltmak ve diski kontrol etmek ilk adımlardır."),
("Wi-Fi sinyalim zayıf, nasıl güçlendiririm?","Router'ı evin merkezine yerleştir, duvarlardan uzak tut. Antenleri dikey yap."),
("Telefonum çok hızlı şarj bitiriyor, ne yapayım?","Ekran parlaklığını kıs, arka plan uygulamalarını kapat."),
]: tech.append(rec("technical_explanations","tech-sorun-giderme",u,a,sub="sorun-giderme"))

# ---------------- INSTRUCTION ----------------
inst=[]
for u,a in [
("Şu metni özetle: Denizler, yer kabuğunun çökük kısımlarında biriken geniş su kütleleridir. Deniz suyu tuzludur ve dalgalarla hareket eder. Denizler iklimi etkiler.","Metin denizlerin tanımı, tuzlu oluşu ve iklim üzerindeki etkisini anlatıyor."),
("Şu metni özetle: Fotosentez, bitkilerin güneş ışığıyla besin üretmesidir. Karbondioksit ve su şeker ve oksijene dönüşür.","Metin fotosentezin bitkilerde besin ürettiğini, karbondioksit ve suyun şeker ve oksijene dönüştüğünü anlatıyor."),
("Aşağıdaki kelimeleri alfabetik sıraya diz: elma, armut, kiraz, şeftali","armut, elma, kiraz, şeftali."),
("Şu cümleyi büyük harfle başlat: bugün hava çok güzel","Bugün hava çok güzel."),
("Şu kelimelerin eş anlamlılarını yaz: hızlı, güzel, büyük","hızlı: süratli; güzel: hoş, alımlı; büyük: iri, kocaman."),
("Şu metindeki kişi adlarını çıkar: Ahmet okula gitti, Mehmet parka çıktı, Ayşe kitap okuyor.","Ahmet, Mehmet, Ayşe."),
("Şu listeyi numaralandır: süt, ekmek, yumurta, peynir","1. süt\n2. ekmek\n3. yumurta\n4. peynir"),
("Şu soruyu evet ya da hayır ile cevapla: Dünya düzdür.","Hayır."),
("Şu soruyu evet ya da hayır ile cevapla: Su H2O'dur.","Evet."),
("Şu metni tek cümleyle özetle: Kediler çok sevimli hayvanlardır. Uyumayı ve oynamayı severler.","Kediler sevimli hayvanlardır; uyumayı ve oynamayı severler."),
("Şu sayıları küçükten büyüğe sırala: 45, 12, 89, 3, 67","3, 12, 45, 67, 89."),
("Şu sayıları büyükten küçüğe sırala: 23, 100, 7, 58, 91","100, 91, 58, 23, 7."),
("Şu metni JSON biçiminde yaz: Adı Ali, yaşı 25, şehri Ankara.","{\"ad\": \"Ali\", \"yas\": 25, \"sehir\": \"Ankara\"}"),
("Şu metni JSON biçiminde yaz: Adı Zeynep, yaşı 30, şehri İzmir.","{\"ad\": \"Zeynep\", \"yas\": 30, \"sehir\": \"İzmir\"}"),
("Şu kelimenin zıt anlamlısını yaz: sıcak","soğuk."),
("Şu kelimenin zıt anlamlısını yaz: uzun","kısa."),
("Şu kelimenin zıt anlamlısını yaz: açık","kapalı."),
("Aşağıdaki cümleyi soru cümlesine çevir: Yarın okula geleceksin.","Yarın okula gelecek misin?"),
("Aşağıdaki cümleyi olumsuz yap: Bugün ödevimi yaptım.","Bugün ödevimi yapmadım."),
("Şu metindeki renkleri say: Kırmızı araba, mavi gökyüzü, yeşil ağaç, kırmızı elma.","Kırmızı iki kez, mavi bir kez, yeşil bir kez geçer."),
("Şu listeden sadece meyveleri yaz: elma, patates, armut, havuç, kiraz, soğan","elma, armut, kiraz."),
]: inst.append(rec("instruction_following","inst-transform",u,a,sub="donusturme"))

for u,a in [
("Bana beş araba markası say, her birini ayrı satıra yaz.","Toyota\nFord\nVolkswagen\nHyundai\nRenault"),
("Bana üç renk say, virgülle ayırarak yaz.","kırmızı, mavi, yeşil."),
("Şu cümleyi sadece büyük harflerle yaz: merhaba dünya","MERHABA DÜNYA"),
("Şu cümleyi sadece küçük harflerle yaz: MERHABA DÜNYA","merhaba dünya"),
("Şu sayıyı yazıyla yaz: 42","kırk iki."),
("Şu sayıyı yazıyla yaz: 100","yüz."),
("Şu kelimeleri birleştirerek cümle kur: kedi, uyuyor, halıda","Kedi halıda uyuyor."),
("Şu listeyi tersten yaz: bir, iki, üç, dört, beş","beş, dört, üç, iki, bir."),
("Şu cümlede kaç harf var? Cümle: Merhaba","Cümlede 7 harf var."),
("Şu metinde kaç cümle var? Metin: Bugün hava güzel. Yarın yağmur yağacak.","Metinde iki cümle vardır."),
("Şu metinde kaç kelime var? Metin: Kedi uyuyor","Metinde iki kelime vardır."),
("Şu sözcüğün türünü yaz: koşmak fiil mi isim mi?","koşmak bir fiildir."),
("Şu kelimeyi çoğul yap: kitap","kitaplar."),
("Şu kelimeyi çoğul yap: kalem","kalemler."),
("Şu cümleyi geçmiş zaman yap: Yarın okula gidiyorum.","Dün okula gittim."),
("Şu cümleyi geniş zaman yap: Dün parka gittim.","Her gün parka giderim."),
("Şu soruya tek kelimeyle cevap ver: Başkenti Ankara olan ülke hangisidir?","Türkiye."),
("Şu soruya tek kelimeyle cevap ver: Suyun kimyasal sembolü nedir?","H2O."),
]: inst.append(rec("instruction_following","inst-format",u,a,sub="bicim"))

for u,a in [
("Şu paragrafı madde madde özetle: Deprem yer kabuğu kırılmasıyla oluşur. Can kaybına yol açabilir. Dayanıklı binalar kaybı azaltır.","- Deprem yer kabuğu kırılmasıyla oluşur.\n- Can kaybına yol açabilir.\n- Dayanıklı binalar kaybı azaltır."),
("Şu iki cümleyi birleştir: Ali okula gitti. Ali kitap aldı.","Ali okula gitti ve kitap aldı."),
("Şu uzun cümleyi iki kısa cümleye böl: Sabah erken kalkıp kahvaltımı yaptım ve okula gittim.","Sabah erken kalktım ve kahvaltımı yaptım. Sonra okula gittim."),
("Şu metinden ana fikri çıkar: Kitap okumak zihni geliştirir. Kelime dağarcığını artırır ve hayal gücünü zenginleştirir.","Ana fikir: Kitap okumak zihni geliştirir ve hayal gücünü zenginleştirir."),
("Şu cümleyi daha kibar üslupla yeniden yaz: Bana hemen cevap ver!","Lütfen bana en kısa sürede cevap verebilir misin?"),
("Şu mesajı daha resmi üslupla yeniden yaz: Selam, yarın buluşalım mı?","Merhaba, yarın buluşmaya ne dersin?"),
]: inst.append(rec("instruction_following","inst-meeting",u,a,sub="ozetleme"))

# ---------------- MATHEMATICS ----------------
math_recs=[]
def mrec(fam,u,a): math_recs.append(rec("mathematics_logic",fam,u,a,sub=fam,ver="computed",origin="generated_expansion"))
for a in [2,3,4,5,6,7,8,9,12,15]:
    for x in [3,4,5,6,7,8,9,10,11,12]:
        b=rng.randint(1,20); c=a*x+b
        mrec("math-algebra-denken",f"{a}x + {b} = {c} denklemini çöz, x kaçtır?",f"{a}x = {c} - {b} = {c-b}. x = {c-b} / {a} = {x}.")
        mrec("math-algebra-denken2",f"{a}x - {b} = {c-b-b} ise x kaçtır?",f"{a}x = {c-b-b} + {b} = {c-b}. x = {c-b} / {a} = {x}.")
for _ in range(120):
    n1,d1=rng.randint(1,9),rng.randint(2,12); n2,d2=rng.randint(1,9),rng.randint(2,12)
    op=rng.choice(["+","-","*"]); f1=Fraction(n1,d1); f2=Fraction(n2,d2)
    if op=="+": r=f1+f2
    elif op=="-": r=f1-f2
    else: r=f1*f2
    rn,rd=r.numerator,r.denominator
    fam={"+":"math-fraction-add","-":"math-fraction-sub","*":"math-fraction-mul"}[op]
    steps=f"Ortak payda {d1*d2}: {n1*d2}/{d1*d2} {op} {n2*d1}/{d1*d2} = {rn}/{rd}" if op in "+-" else f"{n1}/{d1} x {n2}/{d2} = {n1*n2}/{d1*d2} = {rn}/{rd}"
    mrec(fam,f"{n1}/{d1} {op} {n2}/{d2} kaçtır?",f"{steps}. Sonuç: {rn}/{rd}.")
for base in [100,150,200,250,300,400,500,600,800,1000]:
    for pct in [10,20,25,30,40,50,60,75,80,90]:
        v=base*pct//100
        mrec("math-percent",f"{base} sayısının yüzde {pct}'si kaçtır?",f"{base} × {pct} / 100 = {v}. Sonuç: {v}.")
for a in [3,4,5,6,7,8,9,10,12,15]:
    for b in [3,4,5,6,7,8,9,10,12]:
        mrec("math-geometri-cevre",f"Kenarları {a} cm ve {b} cm olan dikdörtgenin çevresi kaç cm'dir?",f"Çevre = 2 × ({a} + {b}) = 2 × {a+b} = {2*(a+b)} cm.")
        mrec("math-geometri-alan",f"Kenarları {a} cm ve {b} cm olan dikdörtgenin alanı kaç cm²'dir?",f"Alan = {a} × {b} = {a*b} cm².")
for r_ in [2,3,4,5,6,7,8,9,10,12]:
    mrec("math-geometri-cevre-daire",f"Yarıçapı {r_} cm olan dairenin çevresi kaç cm'dir? (π = 3 alın)",f"Çevre = 2πr = 2 × 3 × {r_} = {6*r_} cm.")
# word problems simple
word_t=[("{n} elmanın {k} tanesi çürüdü. Kaç elma kaldı?","{n} - {k} = {res} elma kaldı."),
        ("Günde {n} sayfa kitap okuyan biri {d} günde kaç sayfa okur?","{n} × {d} = {res} sayfa okur."),
        ("Bir kutuda {n} yumurta var. {k} kutuda toplam kaç yumurta olur?","{n} × {k} = {res} yumurta olur."),
        ("{a} yaşında olan biri {b} yıl sonra kaç yaşında olur?","{a} + {b} = {res} yaşında olur."),
        ("Ahmet {n} kalem aldı, her biri {p} lira. Toplam kaç lira ödedi?","Toplam {n} × {p} = {res} lira öder.")]
for tmpl,atmpl in word_t:
    for _ in range(25):
        if "{p}" in tmpl:
            n=rng.randint(2,20); p=rng.randint(2,50); res=n*p
            u=tmpl.format(n=n,p=p); a=atmpl.format(n=n,p=p,res=res)
        elif "{d}" in tmpl:
            n=rng.randint(3,40); d=rng.randint(2,30); res=n*d
            u=tmpl.format(n=n,d=d); a=atmpl.format(n=n,d=d,res=res)
        elif "{a}" in tmpl:
            av=rng.randint(5,60); bv=rng.randint(1,30); res=av+bv
            u=tmpl.format(a=av,b=bv); a=atmpl.format(a=av,b=bv,res=res)
        elif "elma" in tmpl:
            n=rng.randint(5,30); k=rng.randint(1,n-1); res=n-k
            u=tmpl.format(n=n,k=k); a=atmpl.format(n=n,k=k,res=res)
        else:
            n=rng.randint(2,30); k=rng.randint(2,10); res=n*k
            u=tmpl.format(n=n,k=k); a=atmpl.format(n=n,k=k,res=res)
        mrec("math-sozel-problem",u,a)
for _ in range(150):
    a=rng.randint(3,50); b=rng.randint(2,40); c=rng.randint(2,30); op=rng.choice(["+","-","*"])
    if op=="+": mid=a+b; expr=f"{a} + {b} = {mid}"; result=mid*c; step2=f"{mid} × {c} = {result}"; u=f"({a} + {b}) × {c} işlemini adım adım yap."
    elif op=="-": mid=a-b; expr=f"{a} - {b} = {mid}"; result=mid+c; step2=f"{mid} + {c} = {result}"; u=f"({a} - {b}) + {c} işlemini adım adım yap."
    else: mid=a*b; expr=f"{a} × {b} = {mid}"; result=mid+c; step2=f"{mid} + {c} = {result}"; u=f"({a} × {b}) + {c} işlemini adım adım yap."
    mrec("math-cokadimli",u,f"Önce parantez içi: {expr}. Sonra: {step2}. Sonuç: {result}.")
for base in [2,3,4,5,6,7,8,9,10]:
    for exp in [2,3,4]:
        v=base**exp
        mrec("math-uslu",f"{base}'in {exp}. kuvveti kaçtır?",f"{base}^{exp} = {' × '.join([str(base)]*exp)} = {v}.")
for n in [4,9,16,25,36,49,64,81,100,121,144,169,196,225]:
    rr=int(math.isqrt(n))
    mrec("math-karekok",f"Karekök {n} kaçtır?",f"Karekök {n} = {rr} (çünkü {rr} × {rr} = {n}).")
for total in [6,10,12,20,52]:
    for fav in [1,2,3,5]:
        if fav<total: mrec("math-olasilik",f"Bir torbada {total} bilye var, {fav} tanesi kırmızı. Rastgele bir bilyenin kırmızı olma olasılığı nedir?",f"Olasılık = {fav}/{total} = {Fraction(fav,total)}.")
for die in [2,3,4,5,6]:
    mrec("math-olasilik-zar",f"Bir zar atıldığında {die} gelme olasılığı nedir?",f"Zarda 6 yüz vardır, yalnızca birinde {die} yazar. Olasılık 1/6'dır.")
for _ in range(60):
    nums=[rng.randint(1,20) for _ in range(rng.choice([3,4,5,6]))]
    s=sum(nums); mm=s/len(nums); ms=f"{mm:g}" if mm==int(mm) else f"{mm:.2f}".rstrip('0').rstrip('.')
    mrec("math-istatistik-ortalama",f"Sayıların aritmetik ortalamasını bul: {', '.join(map(str,nums))}.",f"Toplam = {s}. Eleman sayısı = {len(nums)}. Ortalama = {s} / {len(nums)} = {ms}.")
for _ in range(60):
    start=rng.randint(1,20); diff=rng.randint(2,9); seq=[start+i*diff for i in range(5)]; nxt=seq[-1]+diff
    mrec("math-ritmik-dizi",f"Ritmik dizi: {', '.join(map(str,seq))}, ... Sıradaki sayı kaçtır? (Fark sabit)",f"Fark = {diff}. Sıradaki terim = {seq[-1]} + {diff} = {nxt}.")

# ---------------- CODING ----------------
coding=[]
def py_ok(code,call,exp):
    ns={}
    try:
        exec(code,{},ns); return eval(call,{},ns)==exp
    except Exception: return False
def crec(fam,u,a,lang="python",call=None,exp=None,sub=""):
    coding.append(rec("coding_programming",fam,u,a,sub=sub or fam,ver="computed" if call else "authored",lang=lang,call=call,exp=exp,origin="generated_expansion" if call else "authored_expansion"))

for name,code,call,exp,user in [
("birlestir","def birlestir(a, b):\n    return a + b","birlestir([1,2],[3,4])",[1,2,3,4],"İki listeyi birleştiren fonksiyonu yaz (Python)."),
("en_buyuk","def en_buyuk(lst):\n    return max(lst) if lst else None","en_buyuk([3,9,4,7])",9,"Bir listedeki en büyük elemanı bulan fonksiyonu yaz (Python)."),
("en_kucuk","def en_kucuk(lst):\n    return min(lst) if lst else None","en_kucuk([3,9,4,7])",3,"Bir listedeki en küçük elemanı bulan fonksiyonu yaz (Python)."),
("ortalama","def ortalama(lst):\n    return sum(lst) / len(lst) if lst else 0","ortalama([10,20,30])",20.0,"Bir listedeki sayıların ortalamasını bulan fonksiyonu yaz (Python)."),
("ciftler","def ciftler(lst):\n    return [x for x in lst if x % 2 == 0]","ciftler([1,2,3,4,5,6])",[2,4,6],"Bir listeden çift sayıları ayıran Python fonksiyonu yaz."),
("tekler","def tekler(lst):\n    return [x for x in lst if x % 2 == 1]","tekler([1,2,3,4,5])",[1,3,5],"Bir listeden tek sayıları ayıran Python fonksiyonu yaz."),
("harf_say","def harf_say(metin, harf):\n    return metin.count(harf)","harf_say('merhaba', 'a')",2,"Bir metinde harf sayısını bulan Python fonksiyonu yaz."),
("buyuk","def buyuk(metin):\n    return metin.upper()","buyuk('merhaba')","MERHABA","Bir metni büyük harfe çeviren Python fonksiyonu yaz."),
("ters","def ters(metin):\n    return metin[::-1]","ters('abc')","cba","Bir metni ters çeviren Python fonksiyonu yaz."),
("kelime_say","def kelime_say(metin):\n    return len(metin.split())","kelime_say('bir iki üç')",3,"Bir metindeki kelime sayısını bulan Python fonksiyonu yaz."),
("faktoriyel","def faktoriyel(n):\n    sonuc = 1\n    for i in range(1, n + 1):\n        sonuc *= i\n    return sonuc","faktoriyel(5)",120,"Faktöriyel hesaplayan Python fonksiyonu yaz."),
("fibonacci","def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a","fibonacci(7)",13,"n'inci Fibonacci sayısını bulan Python fonksiyonu yaz."),
("asal_mi","def asal_mi(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True","asal_mi(7)",True,"Sayının asal olup olmadığını kontrol eden Python fonksiyonu yaz."),
("birles","def birles(metinler):\n    return ' '.join(metinler)","birles(['a','b','c'])","a b c","Liste elemanlarını boşlukla birleştiren Python fonksiyonu yaz."),
("anahtarlar","def anahtarlar(d):\n    return list(d.keys())","anahtarlar({'a':1,'b':2})",["a","b"],"Bir sözlüğün anahtarlarını liste döndüren Python fonksiyonu yaz."),
("kareler_toplami","def kareler_toplami(lst):\n    return sum(x*x for x in lst)","kareler_toplami([1,2,3])",14,"Listedeki sayıların karelerinin toplamını bulan Python fonksiyonu yaz."),
("yetiskin","def yetiskin_mi(yas):\n    return yas >= 18","yetiskin_mi(20)",True,"Yaşın 18 veya üzeri olup olmadığını kontrol eden Python fonksiyonu yaz."),
("uzunluk","def uzunluk(metin):\n    return len(metin)","uzunluk('merhaba')",7,"Bir metnin karakter uzunluğunu döndüren Python fonksiyonu yaz."),
]:
    if py_ok(code,call,exp):
        crec("code-python-fonksiyon",user,code,lang="python",call=call,exp=exp,sub="python-fonksiyon")
    else:
        print("SKIP",name)

for a,b in [(3,4),(5,7),(10,20),(8,9)]:
    code=f"def carp():\n    return {a} * {b}"
    if py_ok(code,"carp()",a*b):
        crec("code-python-carpma",f"Python'da {a} ile {b} sayılarının çarpımını döndüren fonksiyonu yaz.",code,lang="python",call="carp()",exp=a*b,sub="python-carpma")

for code,user in [
("function topla(a, b) {\n  return a + b;\n}","JavaScript'te iki sayının toplamını döndüren fonksiyonu yaz."),
("function carp(a, b) {\n  return a * b;\n}","JavaScript'te iki sayının çarpımını döndüren fonksiyonu yaz."),
("function enBuyuk(dizi) {\n  return Math.max(...dizi);\n}","JavaScript'te dizideki en büyük elemanı bulan fonksiyonu yaz."),
("function selam(isim) {\n  return 'Merhaba ' + isim;\n}","JavaScript'te ismi karşılayan selam fonksiyonu yaz."),
("function tersi(metin) {\n  return metin.split('').reverse().join('');\n}","JavaScript'te metni ters çeviren fonksiyonu yaz."),
]: crec("code-js-fonksiyon",user,code,lang="javascript",sub="js-fonksiyon")

for u,a,lang,sub in [
("Döngü nedir? Python'da bir örnek ver.","Döngü aynı işlemi tekrarlamak için kullanılır.\nfor i in range(3):\n    print(i)\nBu kod 0, 1, 2 yazar.","python","temel-kavram"),
("Koşul ifadesi nedir? Python örneği ver.","Koşul, ifadenin doğruluğuna göre karar verir.\nif yas >= 18:\n    print('Yetişkinsiniz')","python","temel-kavram"),
("Listeye eleman nasıl eklenir? Örnek ver.","append metodu sonuna ekler:\nliste = [1, 2]\nliste.append(3)","python","veri-yapisi"),
("Sözlükten değer nasıl alınır? Örnek ver.","Anahtarı köşeli parantezle kullan:\nsozluk = {'ad': 'Ali'}\nprint(sozluk['ad'])","python","veri-yapisi"),
("Fonksiyon nasıl tanımlanır? Örnek ver.","def ile tanımlanır:\ndef selam():\n    print('Merhaba')","python","fonksiyon"),
("İkili arama nasıl çalışır?","İkili arama sıralı listede ortayı kontrol eder. Karmaşıklığı O(log n)'dir.","python","algoritma"),
("Bubble sort nasıl çalışır?","Bubble sort komşu elemanları karşılaştırıp yer değiştirerek sıralar. Karmaşıklığı O(n²)'dir.","python","algoritma"),
("Yığın ve kuyruk farkı nedir?","Yığın LIFO çalışır: son giren ilk çıkar. Kuyruk FIFO: ilk giren ilk çıkar.","python","veri-yapisi"),
("Rekürsiyon nedir?","Rekürsiyon fonksiyonun kendini çağırmasıdır. Her çağrıda problem küçülür.","python","algoritma"),
("Big-O notasyonu ne anlatır?","Big-O algoritmanın girdi büyüdükçe nasıl ölçeklendiğini gösterir.","python","algoritma"),
("HTML nedir? Basit örnek ver.","HTML web sayfalarının iskeletidir.\n<html><body><h1>Merhaba</h1></body></html>","web","html-css"),
("CSS ne işe yarar? Örnek ver.","CSS görünümü düzenler.\nh1 { color: blue; font-size: 20px; }","web","html-css"),
("SQL'de SELECT ne yapar?","SELECT tablodan veri çeker.\nSELECT ad FROM kullanicilar WHERE yas > 18;","sql","sql"),
("API çağrısı Python'da nasıl yapılır?","requests kullanılır:\nimport requests\nr = requests.get('https://ornek.com/api')","python","api"),
]: crec(f"code-explain-{sub}",u,a,lang=lang,sub=sub)

# ---------------- GROUP SPLIT & WRITE ----------------
all_recs=[]
for lst in [qa,gk,sci,tech,inst,math_recs,coding]: all_recs.extend(lst)
seen=set(); uniq=[]
for r in all_recs:
    n=norm(r["text"])
    if n in seen: continue
    seen.add(n); uniq.append(r)
all_recs=uniq

families=defaultdict(list)
for r in all_recs: families[r["split_group"]].append(r)

fams_sorted=sorted(families.items(), key=lambda kv: (-len(kv[1]), hashlib.sha256(kv[0].encode()).hexdigest()))
total=len(all_recs); val_target=total*0.10
fam_split={}; val_count=0
for fam,recs in fams_sorted:
    if val_count < val_target and val_count+len(recs) <= val_target*1.15:
        fam_split[fam]="validation"; val_count+=len(recs)
    else:
        fam_split[fam]="train"
for r in all_recs: r["split"]=fam_split[r["split_group"]]

all_recs.sort(key=lambda r:(r["category"],r["split_group"],r["id"]))
OUT.mkdir(parents=True, exist_ok=True)
cat_order=["qa_chat","general_knowledge","mathematics_logic","coding_programming","science_technology","instruction_following","english_translation","technical_explanations"]
by_cat=defaultdict(list)
for r in all_recs: by_cat[r["category"]].append(r)
for cat in cat_order:
    with (OUT/f"{cat}.jsonl").open("w",encoding="utf-8") as f:
        for r in by_cat.get(cat,[]): f.write(json.dumps(r,ensure_ascii=False)+"\n")

train_recs=sorted([r for r in all_recs if r["split"]=="train"], key=lambda r:(r["category"],r["id"]))
val_recs=sorted([r for r in all_recs if r["split"]=="validation"], key=lambda r:(r["category"],r["id"]))
for name,recs in [("train.jsonl",train_recs),("val.jsonl",val_recs)]:
    with (OUT/name).open("w",encoding="utf-8") as f:
        for r in recs: f.write(json.dumps(r,ensure_ascii=False)+"\n")

total_tokens=sum(r["tokens"] for r in all_recs)
manifest={"schema_version":2,"dataset_version":"5.0-expansion-candidate",
 "description":"EquinoxAI V5 expansion candidate dataset (separate from data_v5_clean; not yet merged; no training started)",
 "total_target_documents":len(all_recs),"seed":SEED,"collected_at":COLLECTED,"categories":{},
 "total_actual_documents":len(all_recs),"total_train_documents":len(train_recs),
 "total_validation_documents":len(val_recs),"total_tokens":total_tokens}
for cat in cat_order:
    manifest["categories"][cat]={"documents":[{"path":f"data_v5_expansion/{cat}.jsonl","title":f"V5 expansion {cat}","document_count":len(by_cat.get(cat,[])),"source":"EquinoxAI V5 expansion (proje içi özgün içerik)","license":"project-authored","source_type":"authored+generated_expansion"}],"files":[]}
(ROOT/"training"/"dataset_v5_expansion.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

print(f"TOTAL docs={len(all_recs)} tokens={total_tokens}")
for cat in cat_order:
    recs=by_cat.get(cat,[]); print(f"{cat}: docs={len(recs)} tokens={sum(r['tokens'] for r in recs)} train={sum(1 for r in recs if r['split']=='train')} val={sum(1 for r in recs if r['split']=='validation')}")
print(f"train={len(train_recs)} val={len(val_recs)} families={len(families)}")
print("family overlap:", len({r['split_group'] for r in train_recs} & {r['split_group'] for r in val_recs}))
