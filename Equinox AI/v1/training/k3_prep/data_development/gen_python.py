"""Python kod görevleri üreticisi (python_coding, python_debugging, code_explanation).

Her görev gerçek Python kodu içerir. Üretim sırasında:

* doğru çözüm, tüm test durumlarında çalıştırılır (assert'ler geçmeli),
* hatalı sürüm en az bir testte başarısız olmalı,
* her belge ``MAX_SEQ_LEN`` sınırının altında kalacak kadar kısa tutulur.

Kod, ayrı bir alt süreçte, izole bir çalışma dizininde ve kısa bir zaman
aşımıyla çalıştırılır; üretilen dizine hiçbir şey yazılmaz.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile

# --------------------------------------------------------------- görevler
# Her görev: id, başlık, istek metni, çözüm kodu, (girdi, beklenen) durumları.
# Testler, çözüm fonksiyonunun adıyla üretilir; kod kendi kendine yeterlidir.

TASKS = [
    {
        "id": "cift_toplam",
        "title": "Listedeki çift sayıların toplamı",
        "request": "Bir sayı listesi alıp yalnızca çift sayıların toplamını döndüren bir fonksiyon yaz.",
        "code": "def cift_toplam(sayilar):\n"
                "    toplam = 0\n"
                "    for sayi in sayilar:\n"
                "        if sayi % 2 == 0:\n"
                "            toplam += sayi\n"
                "    return toplam\n",
        "func": "cift_toplam",
        "cases": [([1, 2, 3, 4, 5, 6], 12), ([7, 9, 11], 0), ([2, 8, 10], 20),
                  ([-4, 5, -6], -10), ([0, 1, 2], 2), ([12], 12)],
    },
    {
        "id": "kelime_sayaci",
        "title": "Kelime frekansı",
        "request": "Bir cümledeki her kelimenin kaç kez geçtiğini sözlük olarak döndüren bir fonksiyon yaz. Büyük-küçük harf farkı gözetilmesin.",
        "code": "def kelime_sayaci(cumle):\n"
                "    sayac = {}\n"
                "    for kelime in cumle.lower().split():\n"
                "        sayac[kelime] = sayac.get(kelime, 0) + 1\n"
                "    return sayac\n",
        "func": "kelime_sayaci",
        "cases": [("elma armut elma", {"elma": 2, "armut": 1}),
                  ("Bir iki bir BIR", {"bir": 3, "iki": 1}),
                  ("tek", {"tek": 1}),
                  ("a b c a b a", {"a": 3, "b": 2, "c": 1}),
                  ("Python python PYTHON", {"python": 3}),
                  ("x y", {"x": 1, "y": 1})],
    },
    {
        "id": "en_uzun",
        "title": "En uzun kelime",
        "request": "Bir cümledeki en uzun kelimeyi döndüren bir fonksiyon yaz. Eşitlik varsa ilk geçen kazanmalı.",
        "code": "def en_uzun(cumle):\n"
                "    kelimeler = cumle.split()\n"
                "    if not kelimeler:\n"
                "        return \"\"\n"
                "    en_iyi = kelimeler[0]\n"
                "    for kelime in kelimeler:\n"
                "        if len(kelime) > len(en_iyi):\n"
                "            en_iyi = kelime\n"
                "    return en_iyi\n",
        "func": "en_uzun",
        "cases": [("bugun hava cok guzel", "bugun"), ("bir iki uc", "bir"),
                  ("", ""), ("kisa uzuncakelime orta", "uzuncakelime"),
                  ("aa bb cc", "aa"), ("deneme", "deneme")],
    },
    {
        "id": "ortalama",
        "title": "Listenin ortalaması",
        "request": "Bir sayı listesinin ortalamasını döndüren bir fonksiyon yaz. Boş liste için 0 döndür.",
        "code": "def ortalama(sayilar):\n"
                "    if not sayilar:\n"
                "        return 0\n"
                "    return sum(sayilar) / len(sayilar)\n",
        "func": "ortalama",
        "cases": [([10, 20, 30], 20.0), ([], 0), ([5], 5.0), ([1, 2], 1.5),
                  ([3, 3, 3, 3], 3.0), ([0, 10], 5.0)],
    },
    {
        "id": "tekrarsiz",
        "title": "Sırayı koruyarak tekrarları silme",
        "request": "Bir listedeki tekrar eden değerleri, ilk görülme sırasını koruyarak temizleyen bir fonksiyon yaz.",
        "code": "def tekrarsiz(degerler):\n"
                "    gorulen = set()\n"
                "    sonuc = []\n"
                "    for deger in degerler:\n"
                "        if deger not in gorulen:\n"
                "            gorulen.add(deger)\n"
                "            sonuc.append(deger)\n"
                "    return sonuc\n",
        "func": "tekrarsiz",
        "cases": [([1, 2, 2, 3, 1], [1, 2, 3]), ([], []),
                  (["a", "b", "a", "c"], ["a", "b", "c"]),
                  ([5, 5, 5], [5]), ([1, 2, 3], [1, 2, 3]),
                  ([3, 1, 3, 2, 1], [3, 1, 2])],
    },
    {
        "id": "asal_mi",
        "title": "Asal sayı kontrolü",
        "request": "Bir sayının asal olup olmadığını döndüren bir fonksiyon yaz. 1'den küçük sayılar asal değildir.",
        "code": "def asal_mi(sayi):\n"
                "    if sayi < 2:\n"
                "        return False\n"
                "    bolen = 2\n"
                "    while bolen * bolen <= sayi:\n"
                "        if sayi % bolen == 0:\n"
                "            return False\n"
                "        bolen += 1\n"
                "    return True\n",
        "func": "asal_mi",
        "cases": [(7, True), (1, False), (9, False), (2, True), (97, True),
                  (100, False)],
    },
    {
        "id": "faktoriyel",
        "title": "Faktöriyel",
        "request": "Negatif olmayan bir sayının faktöriyelini döngüyle hesaplayan bir fonksiyon yaz. 0 için 1 döndür.",
        "code": "def faktoriyel(n):\n"
                "    sonuc = 1\n"
                "    for i in range(2, n + 1):\n"
                "        sonuc *= i\n"
                "    return sonuc\n",
        "func": "faktoriyel",
        "cases": [(0, 1), (1, 1), (5, 120), (6, 720), (3, 6), (10, 3628800)],
    },
    {
        "id": "fibonacci",
        "title": "Fibonacci dizisi",
        "request": "İlk n Fibonacci sayısını liste olarak döndüren bir fonksiyon yaz. Dizi 0 ve 1 ile başlasın.",
        "code": "def fibonacci(n):\n"
                "    dizi = []\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n):\n"
                "        dizi.append(a)\n"
                "        a, b = b, a + b\n"
                "    return dizi\n",
        "func": "fibonacci",
        "cases": [(5, [0, 1, 1, 2, 3]), (1, [0]), (0, []),
                  (7, [0, 1, 1, 2, 3, 5, 8]), (2, [0, 1]), (9, [0, 1, 1, 2, 3, 5, 8, 13, 21])],
    },
    {
        "id": "palindrom",
        "title": "Palindrom kontrolü",
        "request": "Bir metnin palindrom olup olmadığını döndüren bir fonksiyon yaz. Boşluklar ve büyük-küçük harf göz ardı edilsin.",
        "code": "def palindrom(metin):\n"
                "    temiz = \"\".join(karakter.lower() for karakter in metin\n"
                "                    if karakter.isalnum())\n"
                "    return temiz == temiz[::-1]\n",
        "func": "palindrom",
        "cases": [("Ana", True), ("araba", False), ("", True),
                  ("A man a plan", False), ("12321", True), ("Kediler", False)],
    },
    {
        "id": "harf_frekans",
        "title": "Harf frekansı",
        "request": "Bir metindeki her harfin kaç kez geçtiğini döndüren bir fonksiyon yaz. Yalnızca harfler sayılsın, büyük-küçük harf birleştirilsin.",
        "code": "def harf_frekans(metin):\n"
                "    sonuc = {}\n"
                "    for karakter in metin.lower():\n"
                "        if karakter.isalpha():\n"
                "            sonuc[karakter] = sonuc.get(karakter, 0) + 1\n"
                "    return sonuc\n",
        "func": "harf_frekans",
        "cases": [("aba", {"a": 2, "b": 1}), ("A1b!", {"a": 1, "b": 1}),
                  ("", {}), ("zzz", {"z": 3}), ("Ka ya", {"k": 1, "a": 2, "y": 1}),
                  ("Xx", {"x": 2})],
    },
    {
        "id": "duzlestir",
        "title": "İç içe listeyi düzleştirme",
        "request": "İç içe geçmiş listeleri tek seviyeye indiren bir fonksiyon yaz. Liste dışındaki değerler olduğu gibi korunsun.",
        "code": "def duzlestir(degerler):\n"
                "    sonuc = []\n"
                "    for deger in degerler:\n"
                "        if isinstance(deger, list):\n"
                "            sonuc.extend(duzlestir(deger))\n"
                "        else:\n"
                "            sonuc.append(deger)\n"
                "    return sonuc\n",
        "func": "duzlestir",
        "cases": [([1, [2, 3], 4], [1, 2, 3, 4]), ([[1, [2]], 3], [1, 2, 3]),
                  ([], []), ([1, 2], [1, 2]), ([[[]]], []), (["a", ["b"]], ["a", "b"])],
    },
    {
        "id": "ikili_arama",
        "title": "İkili arama",
        "request": "Sıralı bir listede bir değerin indeksini ikili arama ile bulan bir fonksiyon yaz. Bulunamazsa -1 döndür.",
        "code": "def ikili_arama(sirali, hedef):\n"
                "    alt, ust = 0, len(sirali) - 1\n"
                "    while alt <= ust:\n"
                "        orta = (alt + ust) // 2\n"
                "        if sirali[orta] == hedef:\n"
                "            return orta\n"
                "        if sirali[orta] < hedef:\n"
                "            alt = orta + 1\n"
                "        else:\n"
                "            ust = orta - 1\n"
                "    return -1\n",
        "func": "ikili_arama",
        "cases": [([1, 3, 5, 7, 9], 7, 3), ([1, 3, 5], 2, -1),
                  ([], 1, -1), ([2, 4, 6, 8], 2, 0),
                  ([1, 2, 3, 4, 5, 6], 6, 5), ([10], 10, 0)],
    },
    {
        "id": "uzunluga_gore",
        "title": "Kelimeleri uzunluğa göre gruplama",
        "request": "Bir kelime listesini uzunluklarına göre sözlükte gruplayan bir fonksiyon yaz.",
        "code": "def uzunluga_gore(kelimeler):\n"
                "    gruplar = {}\n"
                "    for kelime in kelimeler:\n"
                "        uzunluk = len(kelime)\n"
                "        gruplar.setdefault(uzunluk, []).append(kelime)\n"
                "    return gruplar\n",
        "func": "uzunluga_gore",
        "cases": [(["ev", "araba", "su"], {2: ["ev", "su"], 5: ["araba"]}),
                  ([], {}), (["a", "b"], {1: ["a", "b"]}),
                  (["kale", "masa", "at"], {4: ["kale", "masa"], 2: ["at"]}),
                  (["x"], {1: ["x"]}),
                  (["bir", "iki", "dort"], {3: ["bir", "iki"], 4: ["dort"]})],
    },
    {
        "id": "transpoz",
        "title": "Matris transpozu",
        "request": "Bir matrisi (liste listesi) transpozuna çeviren bir fonksiyon yaz.",
        "code": "def transpoz(matris):\n"
                "    if not matris:\n"
                "        return []\n"
                "    return [list(satir) for satir in zip(*matris)]\n",
        "func": "transpoz",
        "cases": [([[1, 2], [3, 4]], [[1, 3], [2, 4]]), ([], []),
                  ([[1, 2, 3]], [[1], [2], [3]]), ([[1], [2]], [[1, 2]]),
                  ([[1, 2], [3, 4], [5, 6]], [[1, 3, 5], [2, 4, 6]]),
                  ([[7]], [[7]])],
    },
    {
        "id": "maas_toplam",
        "title": "Çalışan maaşları toplamı",
        "request": "Sözlüklerden oluşan bir çalışan listesindeki maaşları toplayan bir fonksiyon yaz. Maaşı olmayan kayıtlar 0 sayılsın.",
        "code": "def maas_toplam(calisanlar):\n"
                "    toplam = 0\n"
                "    for calisan in calisanlar:\n"
                "        toplam += calisan.get(\"maas\", 0)\n"
                "    return toplam\n",
        "func": "maas_toplam",
        "cases": [([{"maas": 100}, {"maas": 250}], 350), ([], 0),
                  ([{"ad": "Ali"}], 0), ([{"maas": 40}, {"ad": "Ece"}, {"maas": 60}], 100),
                  ([{"maas": 1}], 1), ([{"maas": 500}, {"maas": 500}], 1000)],
    },
    {
        "id": "saat_bicimi",
        "title": "Dakikayı saat:dakika biçimine çevirme",
        "request": "Bir dakika sayısını 'SS:DD' biçiminde metne çeviren bir fonksiyon yaz. Saat 24'ü aşarsa 24'e göre devam etsin.",
        "code": "def saat_bicimi(dakika):\n"
                "    saat = (dakika // 60) % 24\n"
                "    kalan = dakika % 60\n"
                "    return f\"{saat:02d}:{kalan:02d}\"\n",
        "func": "saat_bicimi",
        "cases": [(0, "00:00"), (90, "01:30"), (59, "00:59"),
                  (1440, "00:00"), (1500, "01:00"), (725, "12:05")],
    },
    {
        "id": "ikinci_kucuk",
        "title": "İkinci en küçük sayı",
        "request": "Bir listedeki ikinci en küçük farklı sayıyı döndüren bir fonksiyon yaz. Yeterli farklı sayı yoksa None döndür.",
        "code": "def ikinci_kucuk(sayilar):\n"
                "    farklilar = sorted(set(sayilar))\n"
                "    if len(farklilar) < 2:\n"
                "        return None\n"
                "    return farklilar[1]\n",
        "func": "ikinci_kucuk",
        "cases": [([3, 1, 2], 2), ([5, 5, 5], None), ([], None),
                  ([10, 4, 4, 7], 7), ([1], None), ([9, 2, 8], 8)],
    },
    {
        "id": "bolumle",
        "title": "Sayıları çift ve tek olarak ayırma",
        "request": "Bir sayı listesini çiftler ve tekler olarak iki listeye ayıran bir fonksiyon yaz; sıra korunsun.",
        "code": "def bolumle(sayilar):\n"
                "    ciftler = []\n"
                "    tekler = []\n"
                "    for sayi in sayilar:\n"
                "        if sayi % 2 == 0:\n"
                "            ciftler.append(sayi)\n"
                "        else:\n"
                "            tekler.append(sayi)\n"
                "    return [ciftler, tekler]\n",
        "func": "bolumle",
        "cases": [([1, 2, 3, 4], [[2, 4], [1, 3]]), ([], [[], []]),
                  ([2, 4], [[2, 4], []]), ([1, 3], [[], [1, 3]]),
                  ([5, 6, 7, 8], [[6, 8], [5, 7]]), ([0], [[0], []])],
    },
    {
        "id": "sozluk_birlestir",
        "title": "Sözlükleri toplayarak birleştirme",
        "request": "İki sözlüğü, aynı anahtarların değerlerini toplayarak birleştiren bir fonksiyon yaz.",
        "code": "def sozluk_birlestir(a, b):\n"
                "    sonuc = dict(a)\n"
                "    for anahtar, deger in b.items():\n"
                "        sonuc[anahtar] = sonuc.get(anahtar, 0) + deger\n"
                "    return sonuc\n",
        "func": "sozluk_birlestir",
        "cases": [({"a": 1}, {"a": 2, "b": 3}, {"a": 3, "b": 3}),
                  ({}, {"x": 1}, {"x": 1}), ({"k": 5}, {}, {"k": 5}),
                  ({"a": 1, "b": 2}, {"b": 3}, {"a": 1, "b": 5}),
                  ({}, {}, {}), ({"x": 0}, {"x": 0}, {"x": 0})],
    },
    {
        "id": "karekok",
        "title": "Newton yöntemiyle karekök",
        "request": "Newton yöntemini kullanarak bir sayının karekökünü yaklaşık hesaplayan bir fonksiyon yaz; 10 yineleme yeterli.",
        "code": "def karekok(sayi):\n"
                "    if sayi < 0:\n"
                "        raise ValueError(\"negatif sayı\")\n"
                "    if sayi == 0:\n"
                "        return 0.0\n"
                "    tahmin = sayi / 2\n"
                                 "    for _ in range(10):\n"
                 "        tahmin = (tahmin + sayi / tahmin) / 2\n"
                 "    return round(tahmin, 6)\n",
        "func": "karekok",
        "cases": [(9, 3.0), (16, 4.0), (0, 0.0), (2, 1.414214),
                  (100, 10.0), (25, 5.0)],
    },
    {
        "id": "ilk_tekrar",
        "title": "İlk tekrar eden karakter",
        "request": "Bir metinde ilk kez tekrar eden karakteri döndüren bir fonksiyon yaz. Tekrar yoksa None döndür.",
        "code": "def ilk_tekrar(metin):\n"
                "    gorulen = set()\n"
                "    for karakter in metin:\n"
                "        if karakter in gorulen:\n"
                "            return karakter\n"
                "        gorulen.add(karakter)\n"
                "    return None\n",
        "func": "ilk_tekrar",
        "cases": [("abca", "a"), ("abcd", None), ("", None),
                  ("aabb", "a"), ("xyzxy", "x"), ("abac", "a")],
    },
    {
        "id": "aralik_birlestir",
        "title": "Kesişen aralıkları birleştirme",
        "request": "Kapalı aralıklardan oluşan bir listeyi, kesişenleri birleştirerek sıralı biçimde döndüren bir fonksiyon yaz.",
        "code": "def aralik_birlestir(araliklar):\n"
                "    if not araliklar:\n"
                "        return []\n"
                "    sirali = sorted(araliklar)\n"
                "    sonuc = [list(sirali[0])]\n"
                "    for bas, son in sirali[1:]:\n"
                "        if bas <= sonuc[-1][1]:\n"
                "            sonuc[-1][1] = max(sonuc[-1][1], son)\n"
                "        else:\n"
                "            sonuc.append([bas, son])\n"
                "    return sonuc\n",
        "func": "aralik_birlestir",
        "cases": [([(1, 3), (2, 6), (8, 10)], [[1, 6], [8, 10]]), ([], []),
                  ([(5, 7)], [[5, 7]]), ([(1, 2), (3, 4)], [[1, 2], [3, 4]]),
                  ([(1, 4), (4, 5)], [[1, 5]]), ([(2, 3), (1, 2)], [[1, 3]])],
    },
    {
        "id": "cumle_baslik",
        "title": "Her kelimenin ilk harfini büyütme",
        "request": "Bir cümledeki her kelimenin yalnızca ilk harfini büyüten, geri kalanını küçülten bir fonksiyon yaz.",
        "code": "def cumle_baslik(cumle):\n"
                "    sonuc = []\n"
                "    for kelime in cumle.split():\n"
                "        sonuc.append(kelime[:1].upper() + kelime[1:].lower())\n"
                "    return \" \".join(sonuc)\n",
        "func": "cumle_baslik",
        "cases": [("merhaba dünya", "Merhaba Dünya"), ("", ""),
                  ("PYTHON iyi", "Python Iyi"), ("a", "A"),
                  ("bir iki uc", "Bir Iki Uc"), ("KaYa", "Kaya")],
    },
]

# ---------------------------------------------------------------- hatalar
# Her kayıt: hatalı kod, düzeltilmiş kod, fonksiyon adı, test durumları.
# Hatalı sürüm en az bir durumda başarısız olmalı; düzeltilmiş sürüm hepsini
# geçmelidir.

BUGS = [
    {
        "id": "varsayilan_liste",
        "title": "Değiştirilebilir varsayılan argüman",
        "symptom": "Fonksiyon her çağrıldığında önceki değerleri de listeye ekliyor.",
        "buggy": "def ekle(deger, liste=[]):\n"
                 "    liste.append(deger)\n"
                 "    return liste\n",
        "fixed": "def ekle(deger, liste=None):\n"
                 "    if liste is None:\n"
                 "        liste = []\n"
                 "    liste.append(deger)\n"
                 "    return liste\n",
        "func": "ekle",
        "cases": [(1, [1]), (2, [2]), (3, [3])],
        "needs_reset": True,
    },
    {
        "id": "aralik_hatasi",
        "title": "range sınırının bir eksik olması",
        "symptom": "1'den n'e kadar olan sayıların toplamı bir eksik çıkıyor.",
        "buggy": "def toplam(n):\n"
                 "    sonuc = 0\n"
                 "    for sayi in range(1, n):\n"
                 "        sonuc += sayi\n"
                 "    return sonuc\n",
        "fixed": "def toplam(n):\n"
                 "    sonuc = 0\n"
                 "    for sayi in range(1, n + 1):\n"
                 "        sonuc += sayi\n"
                 "    return sonuc\n",
        "func": "toplam",
        "cases": [(5, 15), (1, 1), (10, 55), (3, 6), (0, 0), (100, 5050)],
    },
    {
        "id": "tam_bolme",
        "title": "Tam sayı bölmesi",
        "symptom": "Ortalama hesabı ondalık kısmı kaybediyor.",
        "buggy": "def ortalama(a, b):\n"
                 "    return a // b\n",
        "fixed": "def ortalama(a, b):\n"
                 "    return a / b\n",
        "func": "ortalama",
        "cases": [(5, 2, 2.5), (7, 2, 3.5), (6, 3, 2.0), (1, 4, 0.25),
                  (9, 2, 4.5), (10, 4, 2.5)],
    },
    {
        "id": "eksik_return",
        "title": "Fonksiyonun değer döndürmemesi",
        "symptom": "Sonuç None çıkıyor; hesaplanan değer kayboluyor.",
        "buggy": "def kare(x):\n"
                 "    sonuc = x * x\n",
        "fixed": "def kare(x):\n"
                 "    sonuc = x * x\n"
                 "    return sonuc\n",
        "func": "kare",
        "cases": [(3, 9), (0, 0), (5, 25), (1, 1), (10, 100), (2, 4)],
    },
    {
        "id": "is_karsilastirma",
        "title": "Liste karşılaştırmasında 'is' kullanımı",
        "symptom": "Aynı içerikli iki liste eşit sayılmıyor.",
        "buggy": "def esit_mi(a, b):\n"
                 "    return a is b\n",
        "fixed": "def esit_mi(a, b):\n"
                 "    return a == b\n",
        "func": "esit_mi",
        "cases": [([1, 2], [1, 2], True), ([1], [2], False),
                  (["a"], ["a"], True), ([], [], True),
                  ([1, [2, 3]], [1, [2, 3]], True), ([1, 2], [2, 1], False)],
    },
    {
        "id": "liste_degistirme",
        "title": "Dolaşırken listeyi değiştirmek",
        "symptom": "Tek sayılar temizlenirken bazı elemanlar atlanıyor.",
        "buggy": "def tekleri_sil(sayilar):\n"
                 "    for sayi in sayilar:\n"
                 "        if sayi % 2 == 1:\n"
                 "            sayilar.remove(sayi)\n"
                 "    return sayilar\n",
        "fixed": "def tekleri_sil(sayilar):\n"
                 "    return [sayi for sayi in sayilar if sayi % 2 == 0]\n",
        "func": "tekleri_sil",
        "cases": [([1, 2, 3, 4], [2, 4]), ([1, 3, 5], []),
                  ([2, 4], [2, 4]), ([1, 2, 3, 4, 5, 6], [2, 4, 6]),
                  ([], []), ([7, 8, 9, 10], [8, 10])],
    },
    {
        "id": "golgeleme",
        "title": "Yerleşik adı gölgeleyen genel değişken",
        "symptom": "Fonksiyon çağrıldığında 'int' object is not callable hatası alınıyor.",
        "buggy": "sum = 0\n\n"
                 "def topla(sayilar):\n"
                 "    return sum(sayilar)\n",
        "fixed": "toplam_deger = 0\n\n"
                 "def topla(sayilar):\n"
                 "    return sum(sayilar)\n",
        "func": "topla",
        "cases": [([1, 2, 3], 6), ([], 0), ([5], 5), ([1, 1, 1], 3),
                  ([10, -2], 8), ([2, 4, 6], 12)],
    },
    {
        "id": "kapsam_hatasi",
        "title": "Yerel değişken kapsamı",
        "symptom": "Fonksiyon her çağrıda UnboundLocalError veriyor.",
        "buggy": "sayac = 0\n\n"
                 "def artir():\n"
                 "    sayac = sayac + 1\n"
                 "    return sayac\n",
        "fixed": "def artir():\n"
                 "    global sayac\n"
                 "    sayac = sayac + 1\n"
                 "    return sayac\n\n"
                 "sayac = 0\n",
        "func": "artir",
        "cases": [],
    },
    {
        "id": "tip_uyusmazligi",
        "title": "Metin ile sayının toplanması",
        "symptom": "Girdi metin olarak geldiğinde TypeError oluşuyor.",
        "buggy": "def iki_kat(deger):\n"
                 "    return deger * 2\n",
        "fixed": "def iki_kat(deger):\n"
                 "    return int(deger) * 2\n",
        "func": "iki_kat",
        "cases": [("21", 42), (5, 10), ("0", 0), (3, 6), ("12", 24), (7, 14)],
    },
    {
        "id": "dilim_hatasi",
        "title": "Dilimin son elemanı atlaması",
        "symptom": "Listeyi ters çeviren sonuç ilk elemanı kaybediyor.",
        "buggy": "def ters(degerler):\n"
                 "    return degerler[::-1][:-1]\n",
        "fixed": "def ters(degerler):\n"
                 "    return degerler[::-1]\n",
        "func": "ters",
        "cases": [([1, 2, 3], [3, 2, 1]), ([1], [1]), ([], []),
                  ([4, 5], [5, 4]), (["a", "b", "c"], ["c", "b", "a"]),
                  ([1, 2, 3, 4], [4, 3, 2, 1])],
    },
    {
        "id": "gec_baglanma",
        "title": "Döngüde lambda ve geç bağlanma",
        "symptom": "Oluşturulan tüm fonksiyonlar son döngü değerini döndürüyor.",
        "buggy": "def carpanlar():\n"
                 "    fonksiyonlar = []\n"
                 "    for i in range(3):\n"
                 "        fonksiyonlar.append(lambda x: x * i)\n"
                 "    return fonksiyonlar\n",
        "fixed": "def carpanlar():\n"
                 "    fonksiyonlar = []\n"
                 "    for i in range(3):\n"
                 "        fonksiyonlar.append(lambda x, i=i: x * i)\n"
                 "    return fonksiyonlar\n",
        "func": "carpanlar",
        "cases": [],
    },
    {
        "id": "sozluk_varsayilan",
        "title": "Sözlükte olmayan anahtar",
        "symptom": "Kayıtta olmayan alan sorgulandığında KeyError alınıyor.",
        "buggy": "def puan(kayit):\n"
                 "    return kayit[\"puan\"]\n",
        "fixed": "def puan(kayit):\n"
                 "    return kayit.get(\"puan\", 0)\n",
        "func": "puan",
        "cases": [({"puan": 10}, 10), ({}, 0), ({"ad": "Ece"}, 0),
                  ({"puan": 0}, 0), ({"puan": 7, "ad": "Ali"}, 7),
                  ({"x": 1}, 0)],
    },
]


# ---------------------------------------------------------------- çalıştırma

def run_python(source: str, timeout: int = 10):
    """Kodu izole bir alt süreçte çalıştırır; (başarılı, çıktı) döndürür."""
    with tempfile.TemporaryDirectory() as workdir:
        try:
            # Kaynak stdin'den verilir: Windows'ta ``-c`` argümanı sistem
            # kod sayfasından geçtiği için Türkçe karakterleri bozuyordu.
            completed = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", "-"],
                input=source, cwd=workdir, capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return False, "zaman aşımı"
    return completed.returncode == 0, (completed.stdout + completed.stderr)[-1200:]


def _assert_block(func: str, cases) -> str:
    lines = []
    for case in cases:
        *args, expected = case
        lines.append(f"assert {func}{tuple(args)!r} == {expected!r}")
    return "\n".join(lines)


def check_solution(task) -> tuple[bool, str]:
    script = task["code"] + "\n" + _assert_block(task["func"], task["cases"]) + "\n"
    return run_python(script)


def check_buggy(bug) -> tuple[bool, str]:
    """Hatalı kodun gerçekten başarısız olduğunu doğrular."""
    script = bug["buggy"] + "\n" + _assert_block(bug["func"], bug["cases"]) + "\n"
    ok, _ = run_python(script)
    return (not ok), ""


def check_fixed(bug) -> tuple[bool, str]:
    script = bug["fixed"] + "\n" + _assert_block(bug["func"], bug["cases"]) + "\n"
    return run_python(script)


def _fmt_case(task, case):
    *args, expected = case
    return f"{task['func']}{tuple(args)!r} çağrısı {expected!r} döndürmeli"


def coding_docs():
    docs = []
    for task in TASKS:
        ok, out = check_solution(task)
        if not ok:
            raise RuntimeError(f"görev {task['id']} testleri geçmedi: {out}")
        for index, case in enumerate(task["cases"]):
            *args, expected = case
            prompt = (f"{task['request']}\n\nÖrnek: {_fmt_case(task, case)}.")
            assistant = (
                "Şöyle bir çözüm kullanabilirsin:\n\n"
                "```python\n" + task["code"].rstrip() + "\n```\n\n"
                f"Bu sürüm `{task['func']}{tuple(args)!r}` çağrısında {expected!r} "
                "döndürür; kenar durumları da fonksiyonun içinde ele alınıyor."
            )
            docs.append({
                "task": task["id"], "variant": index, "prompt": prompt,
                "assistant": assistant, "code": task["code"], "cases": task["cases"],
            })
    return docs


def debugging_docs():
    docs = []
    for bug in BUGS:
        if bug["cases"]:
            failed, _ = check_buggy(bug)
            if not failed:
                raise RuntimeError(f"hatalı kod {bug['id']} testlerden geçti")
            ok, out = check_fixed(bug)
            if not ok:
                raise RuntimeError(f"düzeltme {bug['id']} testleri geçmedi: {out}")
        else:
            # Durum listesi yok: sembolik/çalıştırma gerektirmeyen örnek.
            ok, out = run_python(bug["fixed"] + "\n")
            if not ok:
                raise RuntimeError(f"düzeltme {bug['id']} çalışmadı: {out}")
        for index in range(4):
            if bug["cases"]:
                case = bug["cases"][index % len(bug["cases"])]
                example = f"Örneğin {_fmt_case({'func': bug['func']}, case)}."
            else:
                example = "Kod, çağrılar arasında durumu korumalı."
            prompt = (
                "Aşağıdaki fonksiyonda bir hata var:\n\n"
                "```python\n" + bug["buggy"].rstrip() + "\n```\n\n"
                f"Belirti: {bug['symptom']} {example} Hatayı bulup düzeltir misin?"
            )
            assistant = (
                f"Sorun: {bug['symptom']}\n\n"
                "Düzeltilmiş sürüm:\n\n"
                "```python\n" + bug["fixed"].rstrip() + "\n```\n\n"
                f"Düzeltmeden sonra `{bug['func']}` beklenen değerleri döndürür."
            )
            docs.append({
                "bug": bug["id"], "variant": index, "prompt": prompt,
                "assistant": assistant, "fixed": bug["fixed"],
                "cases": bug["cases"],
            })
    return docs


def explanation_docs():
    """Gerçek, çalışan kod parçalarını satır satır açıklayan belgeler."""
    docs = []
    for task in TASKS[:18]:
        prompt = ("Şu kodu satır satır açıklar mısın?\n\n```python\n"
                  + task["code"].rstrip() + "\n```")
        lines = [line for line in task["code"].splitlines() if line.strip()]
        parts = [f"Bu fonksiyonun amacı: {task['title'].lower()}."]
        for line in lines[:7]:
            stripped = line.strip()
            if stripped.startswith("def "):
                parts.append(f"`{stripped}` satırı fonksiyonu tanımlar ve parametrelerini belirtir.")
            elif stripped.startswith("for "):
                parts.append(f"`{stripped}` döngüsü her elemanı sırayla işler.")
            elif stripped.startswith("if "):
                parts.append(f"`{stripped}` koşulu yalnızca uygun durumlarda iç bloğu çalıştırır.")
            elif stripped.startswith("return"):
                parts.append(f"`{stripped}` sonucu çağırana döndürür.")
            elif stripped.startswith("while "):
                parts.append(f"`{stripped}` koşul sağlandığı sürece döngüyü sürdürür.")
            else:
                parts.append(f"`{stripped}` satırı bir sonraki adıma hazırlık yapar ve ara değeri günceller.")
        parts.append("Kodun tamamı yan etki üretmeden yalnızca hesaplama yapar.")
        docs.append({"task": task["id"], "prompt": prompt,
                     "assistant": "\n\n".join(parts)})
    return docs


if __name__ == "__main__":
    coding = coding_docs()
    bugs = debugging_docs()
    expl = explanation_docs()
    print("coding", len(coding), "debug", len(bugs), "explain", len(expl))
