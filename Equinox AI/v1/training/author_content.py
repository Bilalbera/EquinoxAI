"""EquinoxAI 1.0 için özgün Türkçe eğitim belgeleri üretir.

Bu dosyadaki metinler proje ekibi tarafından yazılmış özgün içeriktir; dış
kaynaklardan alınmamıştır. Her belge "Kaynak: EquinoxAI özgün içerik" ve
"Lisans: Proje içi özgün içerik" başlığıyla kaydedilir. Belge başına gerçek
token sayısı doğrulanır; 512 token sınırının altında kalan belge yazılmaz.

Kullanım:
    python training/author_content.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer import EquinoxaiTokenizer

DATA_DIR = ROOT / "training" / "data"
HEADER = ("Kaynak: EquinoxAI özgün içerik. "
          "Lisans: Proje içi özgün içerik.\n\n")

DOCS: list[dict] = []


def doc(filename: str, title: str, text: str) -> None:
    DOCS.append({"file": filename, "title": title, "topic": title,
                 "text": HEADER + text.strip()})


# ==========================================================================
# MATEMATİK — math_original_04
# ==========================================================================

doc("math_original_04.jsonl", "Olasılık temelleri", """
Olasılık, bir olayın gerçekleşme şansını 0 ile 1 arasında bir sayıyla ifade eder.
Bir deneyde eşit olasılıklı n sonuç varsa ve istenen olay bu sonuçların k tanesinde
gerçekleşiyorsa olasılık k/n olur. Olasılıkların toplamı her zaman 1'dir; bir olayın
gerçekleşmeme olasılığı 1 eksi gerçekleşme olasılığıdır.

Problem 1: Düzgün bir zar atılıyor. Çift sayı gelme olasılığı nedir?
Çözüm: Zarın yüzleri 1, 2, 3, 4, 5, 6'dır; altı eşit olasılıklı sonuç vardır.
Çift sayılar 2, 4 ve 6 olmak üzere üç tanedir. Olasılık 3/6 = 1/2 olur.
Kontrol: Tek sayı gelme olasılığı da 3/6'dır; 1/2 + 1/2 = 1.

Problem 2: İçinde 4 kırmızı ve 6 mavi top bulunan bir torbadan rastgele bir top
çekiliyor. Topun kırmızı olma olasılığı nedir?
Çözüm: Toplam top sayısı 4 + 6 = 10'dur. Kırmızı top sayısı 4 olduğundan
olasılık 4/10 = 2/5 = 0,4'tür. Yüzde olarak yüzde 40 denebilir.

Problem 3: Aynı torbadan çekilen top geri konmadan art arda iki top çekiliyor.
İkisinin de kırmızı olma olasılığı nedir?
Çözüm: İlk çekilişte kırmızı olasılığı 4/10'dur. Top geri konmadığı için ikinci
çekilişte 3 kırmızı ve toplam 9 top kalır; olasılık 3/9 = 1/3 olur. Bağımsız
olmayan bu iki olayın birlikte gerçekleşme olasılığı çarpımla bulunur:
(4/10) × (1/3) = 4/30 = 2/15. Yaklaşık 0,133'tür.

Problem 4: Bir sınıfta 12 kız ve 18 erkek öğrenci vardır. Rastgele seçilen bir
öğrencinin kız veya gözlüklü olma olasılığı için hangi bilgiye ihtiyaç duyulur?
Çözüm: Kız sayısı bilinmektedir; ancak gözlüklü öğrenci sayısı ve gözlüklü kız
sayısı verilmemiştir. "Veya" olasılığı P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
bağıntısıyla hesaplanır. Kesişim bilinmeden sonuç kesinleşmez. Bu örnek, eksik
veriyle olasılık hesaplanamayacağını gösterir; varsayım yapmak yerine veri
toplamak gerekir.

Özet: Olasılık hesaplarında önce örnek uzayı ve eşit olasılıklı sonuçları
belirlemek, sonra istenen olayı saymak gerekir. Geri konmadan yapılan çekilişlerde
payda ve pay azalır; bu yüzden olaylar bağımsız değildir.
""")

doc("math_original_04.jsonl", "Üslü ve köklü sayılar", """
Üslü sayılar, aynı sayının kendisiyle tekrarlı çarpımını kısaca yazmanın yoludur.
a^n ifadesinde a taban, n üs veya kuvvettir; n tane a'nın çarpımını anlatır.
Sıfırdan farklı her sayının sıfırıncı kuvveti 1'dir. Negatif üs, sayının tersini
alır: a^(-n) = 1/a^n.

Problem 1: 2^5 × 2^3 işleminin sonucu nedir?
Çözüm: Tabanlar aynı olduğunda üsler toplanır: 2^5 × 2^3 = 2^(5+3) = 2^8.
2^8 = 256'dır. Kontrol: 2^5 = 32, 2^3 = 8 ve 32 × 8 = 256.

Problem 2: (3^4)^2 ifadesini sadeleştirin.
Çözüm: Üs kuvveti alınırken üsler çarpılır: (3^4)^2 = 3^(4×2) = 3^8.
3^8 = 6561'dir. Bu kural yalnızca parantez içindeki tüm ifade kuvvete
yükseltildiğinde geçerlidir.

Problem 3: 50 sayısını asal çarpanlarına ayırıp karekökünü sadeleştirin.
Çözüm: 50 = 2 × 25 = 2 × 5^2'dir. Karekök, kare çarpanı dışarı çıkarır:
kök(50) = kök(25 × 2) = 5 × kök(2). Kök(2) yaklaşık 1,414 olduğundan sonuç
yaklaşık 7,07'dir. Kontrol: 7,07^2 yaklaşık 49,98'dir; yuvarlama farkıdır.

Problem 4: (kök(3) + 1)(kök(3) - 1) çarpımını hesaplayın.
Çözüm: İki kare farkı özdeşliği kullanılır: (a + b)(a - b) = a^2 - b^2.
Burada a = kök(3), b = 1'dir. Sonuç 3 - 1 = 2 olur. Ara çarpımları açmak
gerekmez; özdeşlik işlemi kısaltır.

Problem 5: 5^(-2) + (1/5)^2 işleminin sonucu nedir?
Çözüm: 5^(-2) = 1/25'tir. (1/5)^2 = 1/25'tir. İki eşit terimin toplamı
2/25 = 0,08 olur. Negatif üssün sonucu negatif sayı yapmadığını unutmamak
gerekir; yalnızca çarpmaya göre tersi alır.

Özet: Aynı tabanlı çarpma üsleri toplar, bölme üsleri çıkarır, kuvvetin kuvveti
üsleri çarpar. Köklü ifadelerde tam kare çarpanları dışarı almak ve iki kare
farkı gibi özdeşlikleri tanımak işlemleri kısaltır.
""")

doc("math_original_04.jsonl", "Denklem çözme uygulamaları", """
Bir denklem, iki ifadenin eşitliğini bildiren matematiksel cümledir. Denklemi
çözmek, eşitliği sağlayan bilinmeyen değerini bulmaktır. Temel kural, eşitliğin
iki tarafına aynı işlemi uygulamaktır; böylece eşitlik bozulmaz.

Problem 1: 3x + 7 = 22 denklemini çözün.
Çözüm: İki taraftan 7 çıkarılır: 3x = 15. İki taraf 3'e bölünür: x = 5.
Kontrol: 3 × 5 + 7 = 15 + 7 = 22 olduğundan çözüm doğrudur.

Problem 2: 5(x - 2) = 2x + 11 denklemini çözün.
Çözüm: Sol taraf dağıtılır: 5x - 10 = 2x + 11. İki taraftan 2x çıkarılır:
3x - 10 = 11. İki tarafa 10 eklenir: 3x = 21. Böylece x = 7 olur.
Kontrol: 5 × (7 - 2) = 25 ve 2 × 7 + 11 = 25; eşitlik sağlanır.

Problem 3: x^2 - 5x + 6 = 0 denkleminin köklerini bulun.
Çözüm: Çarpımları 6, toplamları -5 olan iki sayı -2 ve -3'tür. Bu nedenle
ifade (x - 2)(x - 3) = 0 biçiminde çarpanlara ayrılır. Çarpımın sıfır olması
için çarpanlardan biri sıfır olmalıdır: x = 2 veya x = 3. Kontrol:
2^2 - 5×2 + 6 = 4 - 10 + 6 = 0; 3^2 - 5×3 + 6 = 9 - 15 + 6 = 0.

Problem 4: Bir dikdörtgenin çevresi 34 cm, kısa kenarı uzun kenarından 5 cm
kısadır. Kenar uzunlukları nedir?
Çözüm: Uzun kenara x denirse kısa kenar x - 5 olur. Çevre formülü
2(x + x - 5) = 34'tür. Parantez açılır: 4x - 10 = 34. Böylece 4x = 44 ve x = 11.
Uzun kenar 11 cm, kısa kenar 6 cm'dir. Kontrol: 2 × (11 + 6) = 34.

Problem 5: 2/x = 5/15 oranında x kaçtır? (x sıfırdan farklıdır.)
Çözüm: 5/15 = 1/3'tür. İçler dışlar çarpımıyla 2/x = 1/3 ise 2 × 3 = 1 × x,
yani x = 6 bulunur. Kontrol: 2/6 = 1/3 ve 5/15 = 1/3.

Özet: Denklemlerde önce parantezler açılır, benzer terimler bir araya getirilir,
bilinmeyen bir tarafta toplanır. Bulunan değer her zaman asıl denklemde yerine
konarak kontrol edilmelidir; bu, işlem hatasını erken yakalar.
""")

doc("math_original_04.jsonl", "Geometri: alan ve hacim", """
Geometride alan iki boyutlu yüzeyin büyüklüğünü, hacim üç boyutlu cismin
kapladığı yeri anlatır. Formülleri kullanırken tüm uzunlukların aynı birimde
olması gerekir; birim dönüşümü yapılmadan hesaplanan sonuç yanlış olur.

Problem 1: Tabanı 12 cm, yüksekliği 8 cm olan üçgenin alanı nedir?
Çözüm: Üçgen alanı taban × yükseklik / 2'dir. 12 × 8 / 2 = 48 cm^2 bulunur.
Yükseklik, seçilen tabana dik olmalıdır; eğik kenar yükseklik değildir.

Problem 2: Yarıçapı 5 cm olan dairenin alanı ve çevresi nedir? (π = 3,14)
Çözüm: Alan πr^2 = 3,14 × 25 = 78,5 cm^2'dir. Çevre 2πr = 2 × 3,14 × 5 =
31,4 cm'dir. Yarıçap iki katına çıkarsa alan dört katına çıkar; çünkü alan
yarıçapın karesiyle orantılıdır.

Problem 3: Kenar uzunlukları 4 cm, 5 cm ve 6 cm olan dikdörtgenler prizmasının
hacmi nedir?
Çözüm: Hacim = uzunluk × genişlik × yükseklik = 4 × 5 × 6 = 120 cm^3'tür.
Yüzey alanı ise 2(4×5 + 4×6 + 5×6) = 2(20 + 24 + 30) = 148 cm^2'dir.

Problem 4: Taban yarıçapı 3 cm, yüksekliği 10 cm olan silindirin hacmi nedir?
Çözüm: Silindir hacmi πr^2h'dir. 3,14 × 9 × 10 = 282,6 cm^3 bulunur. Aynı
taban ve yükseklikteki koninin hacmi bunun üçte biri, yani 94,2 cm^3 olur.

Problem 5: Bir bahçenin çevresi 60 m olan kare biçimindeki bir bölümüne çim
ekilecektir. Metrekare başına 15 TL maliyetle toplam maliyet nedir?
Çözüm: Karenin çevresi 4a = 60 ise kenar a = 15 m'dir. Alan 15^2 = 225 m^2'dir.
Maliyet 225 × 15 = 3375 TL olur. Çevre ile alanın karıştırılmaması gerekir.

Özet: Alan formülleri iki uzunluğun çarpımını, hacim formülleri üç uzunluğun
çarpımını içerir. Birimleri metreye çevirmek, dik yüksekliği doğru seçmek ve
çevre ile alanı ayırmak temel hata kaynaklarını önler.
""")

# ==========================================================================
# MATEMATİK — math_original_05
# ==========================================================================

doc("math_original_05.jsonl", "İstatistik: merkezi eğilim ve yayılım", """
İstatistik, bir veri kümesini birkaç sayıyla özetlemeyi sağlar. Ortalama,
medyan ve mod merkezi eğilimi; açıklık ve standart sapma yayılımı anlatır.
Tek bir özet sayı verinin tamamını temsil etmeyebilir; bu yüzden birden fazla
ölçü birlikte yorumlanmalıdır.

Problem 1: 4, 7, 9, 12, 18 verisinin aritmetik ortalaması nedir?
Çözüm: Toplam 4 + 7 + 9 + 12 + 18 = 50'dir. Beş veri olduğu için ortalama
50 / 5 = 10 olur. Ortalama, veri kümesindeki her değerin toplam payını eşit
dağıtır; veride 10 değeri bulunmak zorunda değildir.

Problem 2: Aynı verinin medyanı ve açıklığı nedir?
Çözüm: Veriler küçükten büyüğe sıralıdır. Beş değerin ortancası üçüncü
değerdir: medyan 9'dur. Açıklık en büyük ve en küçük değer arasındaki farktır:
18 - 4 = 14. Medyan, uç değerlerden ortalamaya göre daha az etkilenir.

Problem 3: 3, 4, 4, 5, 9 verisinde ortalama ve medyanı karşılaştırın.
Çözüm: Toplam 25, ortalama 25 / 5 = 5'tir. Sıralı veride ortanca 4'tür.
9 gibi büyük bir uç değer ortalamayı yukarı çekmiştir; medyan 4'te kalmıştır.
Bu nedenle gelir gibi çarpık dağılımlarda medyan daha temsili olabilir.

Problem 4: Bir sınıfta 6 öğrencinin puanları 60, 70, 70, 80, 90, 100'dür.
Mod nedir?
Çözüm: En sık tekrar eden değer 70'tir; iki kez geçmektedir. Diğer değerler
birer kez geçer. Mod, kategorik verilerde de kullanılabilir; örneğin en çok
tercih edilen renk bir moddur.

Problem 5: Bir veri kümesine çok büyük bir değer eklenirse ortalama, medyan ve
açıklık nasıl değişir?
Çözüm: Ortalama toplamdan etkilendiği için artar. Medyan, sıralamadaki orta
konum kaydığı için az ya da çok değişebilir; tek uç değer eklenmesi medyanı
genellikle ortalamadan daha az etkiler. Açıklık yeni en büyük değerle birlikte
kesin olarak artar. Bu karşılaştırma, özet istatistik seçiminin önemini gösterir.

Özet: Ortalama tüm değerleri kullanır, medyan sıralamadaki ortayı, mod en sık
tekrarı verir. Açıklık basit ama uç değerlere duyarlı bir yayılım ölçüsüdür.
Veriyi yorumlarken hangi ölçünün neden seçildiği açıklanmalıdır.
""")

doc("math_original_05.jsonl", "Oran, orantı ve karışım problemleri", """
Oran iki büyüklüğün bölme yoluyla karşılaştırılmasıdır. İki oranın eşitliğine
orantı denir. Doğru orantıda bir büyüklük artarken diğeri de aynı çarpanla
artar; ters orantıda biri artarken diğeri azalır.

Problem 1: 3 kg elma 45 TL ise 7 kg elma kaç TL'dir?
Çözüm: Birim fiyat 45 / 3 = 15 TL/kg'dır. 7 kg için 7 × 15 = 105 TL ödenir.
Doğru orantıda çapraz çarpım da kullanılabilir: 3/45 = 7/x ise 3x = 315,
x = 105.

Problem 2: Bir işi 6 işçi 10 günde bitiriyor. Aynı hızda çalışan 4 işçi aynı
işi kaç günde bitirir?
Çözüm: İşçi sayısı azaldıkça süre artar; ters orantı vardır. İş miktarı sabit
olduğundan 6 × 10 = 4 × x yazılır. 60 = 4x ise x = 15 gündür. Doğru orantı
gibi düşünüp 6,67 gün bulmak yaygın bir hatadır.

Problem 3: 2:3 oranında şeker ve su karıştırılarak 500 gram şerbet yapılacaktır.
Kaç gram şeker gerekir?
Çözüm: Toplam oran parçası 2 + 3 = 5'tir. Bir parça 500 / 5 = 100 gramdır.
Şeker 2 parça olduğundan 200 gram, su 3 parça olduğundan 300 gramdır.
Kontrol: 200 + 300 = 500 ve 200/300 = 2/3.

Problem 4: Yüzde 20 tuz içeren 400 gram çözeltiye 100 gram saf su eklenirse
yeni tuz yüzdesi ne olur?
Çözüm: Başlangıçta tuz miktarı 400 × 0,20 = 80 gramdır. Su eklenince toplam
kütle 500 gram olur; tuz miktarı değişmez. Yeni yüzde 80 / 500 = 0,16, yani
yüzde 16'dır. Tuz eklenmediği için pay sabit kalır, payda büyür.

Problem 5: Bir haritada 2 cm, gerçekte 5 km'ye karşılık geliyorsa 7 cm kaç km'dir?
Çözüm: Ölçek 2 cm = 5 km'dir. 7 cm, 2 cm'nin 3,5 katıdır; bu nedenle gerçek
uzunluk 3,5 × 5 = 17,5 km olur. Oran kurulurken aynı birimler kullanılmalıdır;
cm ile km doğrudan toplanmaz.

Özet: Oran problemlerinde önce iki büyüklüğün doğru mu ters mi orantılı olduğu
belirlenir. Karışım problemlerinde korunan büyüklük (tuz, şeker, iş miktarı)
bulunur; denklem bu değişmez üzerine kurulur.
""")

doc("math_original_05.jsonl", "Fonksiyonlar ve bileşke", """
Fonksiyon, her girdi değerine tek bir çıktı değeri atayan kuraldır. Tanım
kümesindeki her elemanın kullanılması gerekir; ancak görüntü kümesindeki her
elemanın kullanılması zorunlu değildir. Bire bir fonksiyonda farklı girdiler
farklı çıktılar üretir; örten fonksiyonda her hedef değere ulaşılır.

Problem 1: f(x) = 3x - 4 ise f(5) ve f(-2) değerlerini bulun.
Çözüm: f(5) = 3×5 - 4 = 11'dir. f(-2) = 3×(-2) - 4 = -6 - 4 = -10'dur.
İşlem sırasında çarpma önce yapılır; negatif sayıyla çarpımda işaret kuralı
uygulanır.

Problem 2: f(x) = 2x + 1 ve g(x) = x^2 ise (f ∘ g)(3) nedir?
Çözüm: Bileşke fonksiyonda önce içteki fonksiyon çalışır: g(3) = 9'dur. Sonra
f(9) = 2×9 + 1 = 19 bulunur. (g ∘ f)(3) ise f(3) = 7, g(7) = 49 olur.
Bileşke işlemi değişmeli değildir; sıra sonucu değiştirir.

Problem 3: f(x) = 5x - 10 fonksiyonunun tersini bulun.
Çözüm: y = 5x - 10 yazılır ve x yalnız bırakılır: y + 10 = 5x, x = (y + 10)/5.
x ile y yer değiştirilirse f^(-1)(x) = (x + 10)/5 olur. Kontrol:
f(2) = 0 ve f^(-1)(0) = 2; ters fonksiyon girişi çıkışa çevirir.

Problem 4: f(x) = x^2 fonksiyonu gerçek sayılarda bire bir midir?
Çözüm: Hayır. f(2) = 4 ve f(-2) = 4'tür; farklı iki girdi aynı çıktıyı verir.
Tanım kümesi yalnızca negatif olmayan sayılarla sınırlandırılırsa fonksiyon
bire bir olur ve tersi karekök olur. Tanım kümesi, fonksiyonun temel parçasıdır.

Problem 5: Bir taksinin açılış ücreti 20 TL, her kilometre 12 TL'dir. 8 km'lik
yolculuğun ücretini fonksiyonla ifade edin.
Çözüm: Kilometre sayısı x olmak üzere ücret f(x) = 20 + 12x'tir. 8 km için
f(8) = 20 + 96 = 116 TL olur. Sabit terim açılış ücretini, katsayı birim
ücreti temsil eder.

Özet: Fonksiyonlarda tanım kümesi, görüntü kümesi ve kural birlikte düşünülür.
Bileşkede içten dışa ilerlenir, ters fonksiyonda giriş ve çıkış yer değiştirir.
Günlük hayat problemleri doğrusal fonksiyonlarla modellenebilir.
""")

doc("math_original_05.jsonl", "Bölünebilme, asal çarpanlar ve EBOB-EKOK", """
Bir sayının başka bir sayıya kalansız bölünmesine bölünebilme denir. Asal sayı,
1 ve kendisinden başka pozitif böleni olmayan 1'den büyük sayıdır. Her pozitif
tam sayı, asal çarpanlarının çarpımı olarak tek biçimde yazılabilir.

Problem 1: 252 sayısının asal çarpanlarını bulun.
Çözüm: 252 çift olduğu için 2'ye bölünür: 252 = 2 × 126. 126 = 2 × 63.
63 = 3 × 21 = 3 × 3 × 7. Böylece 252 = 2^2 × 3^2 × 7 olur. Çarpım kontrolü:
4 × 9 × 7 = 252.

Problem 2: 84 ve 120 sayılarının EBOB ve EKOK değerlerini bulun.
Çözüm: 84 = 2^2 × 3 × 7, 120 = 2^3 × 3 × 5'tir. EBOB için ortak asal
çarpanların en küçük kuvvetleri alınır: 2^2 × 3 = 12. EKOK için tüm asal
çarpanların en büyük kuvvetleri alınır: 2^3 × 3 × 5 × 7 = 840. Kontrol:
EBOB × EKOK = 12 × 840 = 10080 ve 84 × 120 = 10080.

Problem 3: 3'e ve 4'e tam bölünebilen en küçük pozitif sayı nedir?
Çözüm: 3 ve 4 aralarında asal olduğundan EKOK(3, 4) = 12'dir. 12 sayısı
hem 3'e hem 4'e kalansız bölünür. 3 ve 4'ün çarpımı olan 12, burada EKOK'a
eşittir; aralarında asal sayılarda bu her zaman geçerlidir.

Problem 4: 7'ye bölündüğünde 3 kalanını veren iki basamaklı en büyük sayı
nedir?
Çözüm: Sayı 7k + 3 biçimindedir. İki basamaklı en büyük sayı 99'dur. 99 = 7×14 + 1
olduğundan 7×13 + 3 = 94 adayıdır. 94 = 7×13 + 3 olduğu için kalan 3'tür ve
94 iki basamaklıdır. 7×14 + 3 = 101 üç basamaklı olduğundan uygun değildir.

Problem 5: 1'den 100'e kadar olan sayılarda 6'ya tam bölünen kaç sayı vardır?
Çözüm: 6, 12, 18, ..., 96 sayıları 6'nın katlarıdır. En büyük kat 6 × 16 = 96
olduğundan 16 sayı vardır. Genel kural: 1'den n'e kadar k'nın katlarının sayısı
n'nin k'ya bölümünün tam kısmıdır: 100 // 6 = 16.

Özet: Asal çarpanlara ayırma EBOB, EKOK ve sadeleştirme problemlerinin temelidir.
EBOB ortak çarpanların en küçük kuvvetini, EKOK tüm çarpanların en büyük
kuvvetini alır. Bölünebilme kuralları işlemi hızlandırır ama asal çarpanlara
ayırma her durumda geçerlidir.
""")

# ==========================================================================
# QA — qa_chat_07
# ==========================================================================

doc("qa_chat_07.jsonl", "Uyku düzeni ve dinlenme", """
Deniz: Son zamanlarda sabahları çok yorgun uyanıyorum. Gece yeterince uyumama rağmen bu his geçmiyor.
Ece: Kaç saat uyuyorsun ve yatma saatin düzenli mi?
Deniz: Yaklaşık yedi saat uyuyorum ama bazen gece bir, bazen on birde yatıyorum.
Ece: Uyku süresi kadar düzen de önemli. Her gün aynı saatte yatıp aynı saatte kalkmak biyolojik saati güçlendirir.
Deniz: Hafta sonu daha geç kalkmak sorun olur mu?
Ece: Bir iki saatlik fark genelde tolere edilir; ama hafta sonu çok geç kalkmak pazartesi uyku düzenini bozabilir.
Deniz: Yatmadan önce telefon kullanıyorum. Bunun etkisi var mı?
Ece: Ekran ışığı ve içerik uyarımı uykuya dalmayı geciktirebilir. Yatmadan önce yarım saat ekransız bir geçiş iyi olur.
Deniz: Bunun yerine ne yapabilirim?
Ece: Kısa bir yürüyüş, hafif esneme, kitap okumak veya sakin bir müzik işe yarar. Ağır egzersizi yatmaya çok yakın yapmamak gerekir.
Deniz: Kafein ne kadar süre etkili olur?
Ece: Kafein birkaç saat boyunca kanda kalabilir. Öğleden sonra içilen kahve akşam uykuya dalmayı zorlaştırabilir.
Deniz: Akşam yemeğini geç yemek de sorun yaratır mı?
Ece: Çok ağır ve geç yemek reflü veya rahatsızlık yapabilir. Yatmadan iki üç saat önce yemeyi bitirmek daha rahat bir uyku sağlar.
Deniz: Gündüz uykusu faydalı mı?
Ece: Kısa bir şekerleme dinlendirici olabilir; ancak uzun ve geç saatte yapılan uyku gece uykusunu zorlaştırabilir.
Deniz: Uyandığımda hâlâ yorgunsam ne yapmalıyım?
Ece: Birkaç hafta düzenli uyku deneyebilirsin. Yorgunluk devam ederse, horlama veya nefes durması gibi belirtiler varsa bir sağlık uzmanına danışmak gerekir.
Deniz: Anladım. Önce yatma saatini sabitleyip ekran süresini azaltarak başlayacağım.
Ece: Bu iyi bir başlangıç. Değişikliği bir hafta boyunca gözlemlemek, neyin işe yaradığını görmeni sağlar.
""")

doc("qa_chat_07.jsonl", "Spora başlama planı", """
Burak: Uzun süredir hareketsizim. Spora nasıl başlamalıyım?
Selin: Önce hedefini netleştir. Güç mü kazanmak, dayanıklılık mı artırmak, yoksa düzenli hareket alışkanlığı mı edinmek istiyorsun?
Burak: Öncelikle kendimi daha enerjik hissetmek istiyorum.
Selin: O zaman haftada üç gün, otuz dakikalık tempolu yürüyüş iyi bir başlangıç olur. Birden ağır programla başlamak sakatlanma riskini artırır.
Burak: Yürüyüşten sonra ne eklemeliyim?
Selin: İki hafta sonra yürüyüşe kısa güç hareketleri ekleyebilirsin. Sandalyeden kalkma, duvara yaslanarak şınav ve squat gibi temel hareketler yeterli olur.
Burak: Her gün çalışsam daha hızlı sonuç alır mıyım?
Selin: Kasların dinlenmeye ihtiyacı vardır. Aynı kas grubunu art arda zorlamak yerine günler arasında dinlenme bırakmak daha verimlidir.
Burak: Isınma ve soğuma gerçekten gerekli mi?
Selin: Evet. Beş dakikalık hafif ısınma eklemleri hazırlar; soğuma ise nabzın yavaşça düşmesine yardımcı olur.
Burak: Ağrı ile sakatlanmayı nasıl ayırt ederim?
Selin: Kas yorgunluğu genelde ertesi gün hafif bir ağrı olarak hissedilir. Keskin, eklemde yoğunlaşan veya hareketi engelleyen ağrıda durmak ve gerekirse uzmana danışmak gerekir.
Burak: Beslenme tarafında neye dikkat etmeliyim?
Selin: Düzenli su içmek, öğün atlamamak ve hareketten sonra protein ile karbonhidrat içeren dengeli bir öğün yemek yeterli bir başlangıçtır.
Burak: Ekipman almam şart mı?
Selin: Hayır. Rahat ayakkabı ve hareketi kısıtlamayan kıyafet başlangıç için yeterli. İhtiyaç ortaya çıktıkça ekipman almak daha mantıklı.
Burak: Motivasyonum düşerse ne yapabilirim?
Selin: Küçük ve ölçülebilir hedefler koy. Örneğin haftada üç yürüyüşü tamamlamak gibi. İlerlemeyi not etmek de motivasyonu artırır.
Burak: Peki bir sağlık sorunum varsa?
Selin: Kronik bir rahatsızlığın, kalp veya tansiyon problemin varsa yeni bir programa başlamadan önce doktoruna danışmalısın.
Burak: Teşekkürler, küçük adımlarla başlayacağım.
Selin: Doğru yaklaşım. Düzenlilik, yoğunluktan daha önemlidir.
""")

doc("qa_chat_07.jsonl", "Besin etiketi okuma", """
Ayşe: Market rafında iki yoğurt gördüm, biri light diğeri normal. Etikete nasıl bakmalıyım?
Kerem: Önce porsiyon miktarına bak. Değerler genelde 100 gram veya bir porsiyon için verilir; iki ürünü karşılaştırırken aynı miktara göre okumak gerekir.
Ayşe: Şeker miktarı önemli mi?
Kerem: Evet. Sade yoğurtta doğal laktoz bulunur; meyveli ürünlerde ek şeker de olabilir. İçindekiler listesinde şeker, glikoz şurubu veya meyve konsantresi varsa ek şeker olasılığı artar.
Ayşe: Light ürün her zaman daha sağlıklı mı?
Kerem: Hayır. Yağ azaltılırken tatlandırıcı veya nişasta eklenmiş olabilir. Ürünü bütün olarak değerlendirmek gerekir.
Ayşe: Protein değerine bakmalı mıyım?
Kerem: Protein, tokluk ve kas sağlığı için önemlidir. Sade yoğurt genelde iyi bir protein kaynağıdır; meyveli ürünlerde protein miktarı daha düşük olabilir.
Ayşe: Tuz miktarını nasıl anlarım?
Kerem: Etikette "tuz" veya "sodyum" yazar. Sodyum değerini 2,5 ile çarparak yaklaşık tuz miktarını bulabilirsin. Hazır çorba ve soslarda tuz yüksek olabilir.
Ayşe: Katkı maddeleri korkutucu mu?
Kerem: Katkı maddeleri belirli kurallara göre izin verilir. Önemli olan tek bir maddeyi damgalamak değil, ürünün genel besin profilini ve ne sıklıkla tüketildiğini düşünmektir.
Ayşe: Son kullanma tarihi ile tavsiye edilen tüketim tarihi aynı mı?
Kerem: Hayır. Son kullanma tarihi güvenlikle ilgilidir; tavsiye edilen tüketim tarihi kaliteyle ilgilidir. Tarih geçmişse ürünü koklayıp görünümüne bakmak gerekir, ancak şüphe varsa tüketmemek en güvenlisidir.
Ayşe: Alerjen bilgisi nerede yazar?
Kerem: Genelde içindekilerin hemen altında kalın harflerle belirtilir. Laktoz, gluten, fıstık gibi maddeler açıkça yazılmalıdır.
Ayşe: Kısacası neye bakmalıyım?
Kerem: Porsiyon, enerji, şeker, tuz, yağ türü, protein ve içindekiler listesine birlikte bak. Tek bir sayıya göre karar vermek yanıltıcı olur.
Ayşe: Bu kadarını bilmiyordum, artık etiketleri karşılaştıracağım.
Kerem: İyi olur. Alışveriş listesiyle gitmek de dürtüsel ve gereksiz alımı azaltır.
""")

doc("qa_chat_07.jsonl", "Su tüketimi ve günlük alışkanlıklar", """
Emre: Günde ne kadar su içmem gerektiğini nasıl belirleyebilirim?
Derya: Kesin tek bir sayı yok. Vücut ağırlığı, hava sıcaklığı, fiziksel aktivite ve beslenme miktarı ihtiyacı değiştirir. Genel bir başlangıç olarak gün boyunca susuzluk hissini takip etmek iyi bir yöntemdir.
Emre: İdrar rengi bir gösterge olabilir mi?
Derya: Açık sarı renk genelde yeterli sıvı alındığını gösterir. Koyu sarı renk daha fazla su içmeye işaret edebilir. Ancak bazı vitaminler ve ilaçlar rengi değiştirebilir.
Emre: Kahve su yerine geçer mi?
Derya: Kahve ve çay sıvı sağlar; ancak aşırı kafein uyku ve nabız üzerinde olumsuz etki yapabilir. Suyu temel içecek olarak korumak en sağlıklısıdır.
Emre: Spor yaparken ne değişir?
Derya: Terle kaybedilen sıvı artar. Uzun ve yoğun egzersizlerde suya ek olarak elektrolit almak gerekebilir. Egzersiz öncesi, sırası ve sonrasında küçük yudumlarla içmek daha iyidir.
Emre: Çok su içmek zararlı olabilir mi?
Derya: Kısa sürede aşırı miktarda su içmek kandaki sodyumu seyreltebilir. Bu nadir ama ciddi bir durumdur. Yeterli miktar, aşırı miktardan daha önemlidir.
Emre: Masada çalışırken su içmeyi unutuyorum.
Derya: Görünür bir şişe bulundurmak, telefon hatırlatıcısı kurmak veya her öğünde bir bardak su içmek alışkanlık oluşturur.
Emre: Meyve ve sebze de katkı sağlar mı?
Derya: Evet, özellikle karpuz, salatalık ve domates gibi ürünler su içeriği yüksektir. Ancak bunlar tek başına sıvı ihtiyacını karşılamaz.
Emre: Yaşlılarda susuzluk hissi azalabilir mi?
Derya: Evet, yaşla birlikte susuzluk algısı zayıflayabilir. Bu nedenle düzenli aralıklarla su içmek ve sıcak havalarda daha dikkatli olmak gerekir.
Emre: Peki çocuklar için?
Derya: Çocukların ihtiyacı yaşa ve kiloya göre değişir. Oyun sırasında sık sık su verilmesi ve idrar renginin izlenmesi faydalıdır.
Emre: Kendime bir düzen kuracağım.
Derya: Sabah bir bardakla başlayıp her öğünde su içmek sürdürülebilir bir alışkanlık olur. Bardak veya şişe ölçüsünü bilmek takibi kolaylaştırır.
""")

# ==========================================================================
# QA — qa_chat_08
# ==========================================================================

doc("qa_chat_08.jsonl", "Telefon depolama alanı yönetimi", """
Zeynep: Telefonum depolama dolu uyarısı veriyor. Nereden başlamalıyım?
Mert: Önce hangi uygulamanın ne kadar yer kapladığına bak. Ayarlar bölümündeki depolama ekranı bunu gösterir.
Zeynep: Fotoğraflar en büyük kalem gibi görünüyor.
Mert: Fotoğraf ve videolar genelde en çok yer kaplar. Önce çok büyük videolara, sonra art arda çekilmiş benzer fotoğraflara bak.
Zeynep: Hepsini silmek istemiyorum.
Mert: Silmek yerine yedekleyebilirsin. Bulut yedeği veya bilgisayara aktarma seçenekleri var. Yedek aldıktan sonra cihazdan silmek güvenli olur.
Zeynep: WhatsApp medyası da yer kaplıyor.
Mert: Uygulama içindeki medya yönetiminden büyük dosyaları ve tekrar edenleri temizleyebilirsin. Otomatik indirmeyi sınırlamak da gelecekteki birikimi azaltır.
Zeynep: Uygulama önbelleğini silmek zarar verir mi?
Mert: Önbellek geçici dosyalardır; silinmesi genelde zarar vermez, uygulama yeniden oluşturur. Ancak sohbet geçmişi gibi verileri silmemeye dikkat et.
Zeynep: Kullanmadığım uygulamaları sileyim mi?
Mert: Evet. Uzun süre açmadığın uygulamaları kaldırmak hem yer açar hem de arka plan tüketimini azaltır.
Zeynep: İndirilen dosyalar klasörü var.
Mert: Orayı da kontrol et. PDF, ses kaydı ve kurulum dosyaları birikebilir. İşi biten dosyaları yedekleyip silebilirsin.
Zeynep: Oyunlar çok yer kaplıyor.
Mert: Oyunların ek veri paketleri büyük olabilir. Oynamadığın oyunları kaldırmak en hızlı çözüm olur.
Zeynep: SD kart kullanabilir miyim?
Mert: Cihaz destekliyorsa fotoğraf ve medya için kullanılabilir. Ancak bazı uygulamalar SD karta taşınamaz.
Zeynep: Gelecekte dolmaması için ne yapmalıyım?
Mert: Otomatik bulut yedeği aç, düzenli olarak indirilenleri temizle ve büyük dosyaları ayda bir gözden geçir. Küçük düzenli temizlik, büyük krizleri önler.
Zeynep: Teşekkürler, önce yedek alıp sonra temizleyeceğim.
Mert: Doğru sıra bu. Silmeden önce yedek almak geri dönüşü olmayan kaybı önler.
""")

doc("qa_chat_08.jsonl", "Güçlü şifre ve hesap güvenliği", """
Can: Aynı şifreyi birçok sitede kullanıyorum. Bu gerçekten riskli mi?
Ece: Evet. Bir site veri sızıntısı yaşarsa saldırganlar aynı e-posta ve şifreyi diğer sitelerde deneyebilir. Buna kimlik bilgisi doldurma saldırısı denir.
Can: Her site için farklı şifre hatırlamak zor.
Ece: Şifre yöneticisi kullanmak bu sorunu çözer. Tek bir ana şifre öğrenirsin, geri kalanını uygulama üretir ve saklar.
Can: Ana şifre nasıl olmalı?
Ece: Uzun ve tahmin edilmesi zor olmalı. Birkaç kelimeden oluşan uzun bir cümle, kısa ve karmaşık bir şifreden daha güvenli olabilir. Ancak bu cümleyi başka yerde kullanmamak gerekir.
Can: İki adımlı doğrulama gerekli mi?
Ece: Mümkünse her hesapta aç. Şifre çalınsa bile ikinci adım saldırganın girişini engeller. Uygulama tabanlı kod üretmek SMS'ten genellikle daha güvenlidir.
Can: Şifrelerimi tarayıcıya kaydetmek uygun mu?
Ece: Güvenilir ve güncel bir tarayıcı şifre yöneticisi makul bir seçenektir. Ancak cihazın ekran kilidi açık olmalı ve hesap iki adımlı doğrulamayla korunmalıdır.
Can: Şüpheli e-posta geldiğinde ne yapmalıyım?
Ece: Bağlantıya tıklamadan önce adres alanını kontrol et. Acele ettiren, ödeme isteyen veya şifre soran mesajlara şüpheyle yaklaş. Kurumun resmî sitesinden doğrula.
Can: Genel ağlarda (kafe, havalimanı) giriş yapmak riskli mi?
Ece: Ağın sahibine güvenmiyorsan hassas işlemleri ertelemek veya mobil veri kullanmak daha güvenlidir. HTTPS bağlantı içeriği korur ama sahte ağ riskini tamamen kaldırmaz.
Can: Şifremi ne sıklıkla değiştirmeliyim?
Ece: Sızıntı şüphesi yoksa çok sık değiştirmek zorunlu değildir; ama sızıntı olursa hemen değiştir. Kullanılan her hesabın farklı şifresi olması daha önemlidir.
Can: Hangi bilgileri paylaşmamalıyım?
Ece: Şifre, doğrulama kodu, kart bilgisi ve kimlik numarası hiçbir mesajlaşma veya telefon görüşmesinde paylaşılmamalıdır. Resmî kurumlar bu bilgileri telefonla istemez.
Can: Peki cihazımı kaybedersem?
Ece: Cihaz bulma özelliğini açık tut ve uzaktan kilitleme seçeneğini öğren. Şifre yöneticisi ve iki adımlı doğrulama bu durumda da koruma sağlar.
Can: Kısaca önceliklerim ne olmalı?
Ece: Farklı şifreler, güvenilir bir şifre yöneticisi, iki adımlı doğrulama ve şüpheli bağlantılara tıklamamak. Bu dört adım riski büyük ölçüde azaltır.
""")

doc("qa_chat_08.jsonl", "Veri yedekleme alışkanlığı", """
Selin: Bilgisayarım bozulursa tüm dosyalarımı kaybetmekten korkuyorum. Yedekleme nasıl yapılır?
Murat: Önce neyin kritik olduğunu belirle. Belgeler, fotoğraflar, projeler ve şifre yöneticisi verisi önceliklidir. İşletim sistemi ve uygulamalar yeniden kurulabilir.
Selin: Tek bir harici diske kopyalamak yeterli mi?
Murat: Tek kopya yedek sayılmaz. Harici disk bozulabilir veya kaybolabilir. En az iki farklı yerde kopya bulundurmak gerekir; biri bulut, biri fiziksel disk olabilir.
Selin: Bulut yedeği güvenli mi?
Murat: Güvenilir bir sağlayıcı ve güçlü hesap korumasıyla makul bir seçenektir. Uçtan uca şifreleme sunan çözümlerde gizlilik daha yüksek olur.
Selin: Ne sıklıkla yedek almalıyım?
Murat: Değişiklik sıklığına bağlı. Her gün yeni belge üretiyorsan günlük otomatik yedek mantıklıdır. Az değişen arşivler için haftalık yeterli olabilir.
Selin: Otomatik yedek ile manuel kopyalama arasındaki fark ne?
Murat: Otomatik yedek unutma riskini azaltır. Manuel kopyalama ise daha kontrollü ama düzenli disiplin gerektirir. İkisini birleştirmek en sağlam yöntemdir.
Selin: Yedeğin gerçekten çalıştığını nasıl anlarım?
Murat: Belirli aralıklarla yedekten bir dosya açmayı dene. Yedeğin varlığı değil, geri yüklenebilirliği önemlidir. Bozuk bir yedek fark edilmezse felaket olur.
Selin: Eski sürümleri saklamalı mıyım?
Murat: Evet. Bir dosya yanlışlıkla bozulursa yalnızca son kopya işe yaramaz. Birkaç eski sürümü tutmak "3-2-1" kuralına uygun bir koruma sağlar: üç kopya, iki farklı ortam, bir uzak konum.
Selin: Fidye yazılımına karşı yedek korur mu?
Murat: Yedekler bağlı diskteyse şifrelenebilir. Bu yüzden yedek diski işin bitince ayırmak veya yalnızca yazma anında bağlamak iyi bir önlemdir.
Selin: Telefon ve fotoğraflar için ne önerirsin?
Murat: Otomatik bulut yedeği açık olsun, ayrıca yılda bir fiziksel kopya al. Önemli anıların tek bir hizmete bağlı kalmaması gerekir.
Selin: Yedek planımı nasıl kurayım?
Murat: Kritik klasörleri listele, otomatik bulut yedeğini aç, ayda bir harici diske kopyala ve üç ayda bir geri yükleme testi yap. Planı yazmak uygulamayı kolaylaştırır.
Selin: Bunu bu hafta kuracağım.
Murat: İyi olur. Yedek, sorun çıktıktan sonra değil, önce kurulması gereken bir alışkanlıktır.
""")

doc("qa_chat_08.jsonl", "Yavaş internet sorununu teşhis etme", """
Okan: Evde internet son günlerde çok yavaşladı. Nereden başlamalıyım?
Merve: Önce sorunun tek bir cihazda mı yoksa tüm evde mi olduğunu belirle. Telefon ve bilgisayarda ayrı ayrı hız testi yap.
Okan: Telefonda hızlı, bilgisayarda yavaş görünüyor.
Merve: O zaman sorun büyük olasılıkla cihazda veya kablosuz bağlantıda. Bilgisayarı kabloyla denemek aradaki farkı gösterir.
Okan: Kabloyla da yavaşsa ne olur?
Merve: Modem ve hat tarafına bakılır. Modemi yeniden başlatmak geçici takılmaları çözer. Sorun sürerse sağlayıcıyla hat değerlerini kontrol etmek gerekir.
Okan: Wi-Fi sinyali zayıf olabilir mi?
Merve: Evet. Modem ile cihaz arasındaki duvar sayısı, mesafe ve metal eşyalar sinyali etkiler. Modemi merkezi ve yüksek bir yere koymak yardımcı olur.
Okan: Komşuların ağları da etkiler mi?
Merve: Kalabalık binalarda aynı kanalı kullanan çok sayıda ağ olabilir. Modem arayüzünden daha az yoğun bir kanal seçmek iyileşme sağlayabilir.
Okan: Kaç cihaz bağlı olduğu önemli mi?
Merve: Evet. Aynı anda video izleyen, oyun oynayan ve indirme yapan cihazlar bant genişliğini paylaşır. Hangi cihazın yoğun kullandığını görmek için modem trafik bilgisine bakılabilir.
Okan: Hız testinde hangi değerlere bakmalıyım?
Merve: İndirme, yükleme ve gecikme (ping) değerlerine bak. Video görüşmeleri için gecikmenin düşük olması, büyük dosya indirmek için indirme hızının yüksek olması önemlidir.
Okan: Sonuçlar paket hızımla uyuşmuyorsa?
Merve: Testi kabloyla ve yoğun saat dışında tekrarla. Sürekli düşük çıkıyorsa sağlayıcıya kayıt aç. Hız testi sonuçlarını tarih ve saatle birlikte saklamak süreci hızlandırır.
Okan: Modem eskiyse değiştirmeli miyim?
Merve: Sağlayıcının verdiği modem yetersiz kalıyorsa ve hat destekliyorsa daha güncel bir yönlendirici düşünülebilir. Ancak önce hat ve iç tesisat sorunlarını elemek gerekir.
Okan: Güvenlik tarafında neye dikkat etmeliyim?
Merve: Wi-Fi şifresinin güçlü olması, eski güvenlik protokollerinin kapatılması ve modem yazılımının güncel tutulması gerekir. Bilinmeyen cihazları modem listesinden kontrol et.
Okan: Kısaca planım ne olmalı?
Merve: Cihaz ayrımı yap, kabloyla test et, modemi yeniden başlat, yerleşimi düzelt, kanalı değiştir ve sorun sürerse sağlayıcıya kayıt aç. Bu sıra gereksiz değişiklik yapmadan nedeni bulmayı sağlar.
""")

# ==========================================================================
# Yazma
# ==========================================================================

def main() -> int:
    tokenizer = EquinoxaiTokenizer()
    grouped: dict[str, list[dict]] = {}
    failures = []
    for item in DOCS:
        ids = tokenizer.encode(item["text"])
        if len(ids) <= 512:
            failures.append((item["title"], len(ids)))
            continue
        entry = {
            "title": item["title"],
            "topic": item["topic"],
            "text": item["text"],
            "source": "EquinoxAI özgün içerik",
            "license": "Proje içi özgün içerik",
            "url": "",
        }
        grouped.setdefault(item["file"], []).append(entry)
        print(f"{item['file']:<28} {item['title']:<45} {len(ids):>5} token")
    if failures:
        print("\nHATA: 512 token sınırının altında belgeler:", failures)
        return 1
    for filename, entries in grouped.items():
        path = DATA_DIR / _category_for(filename) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in entries:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"yazıldı: {path.relative_to(ROOT)} ({len(entries)} belge)")
    return 0


def _category_for(filename: str) -> str:
    if filename.startswith("math_"):
        return "mathematics_logic"
    if filename.startswith("qa_chat_"):
        return "qa_chat"
    if filename.startswith("coding_"):
        return "coding_programming"
    if filename.startswith("technical_"):
        return "technical_explanations"
    raise ValueError(f"Kategori belirlenemedi: {filename}")


if __name__ == "__main__":
    raise SystemExit(main())
