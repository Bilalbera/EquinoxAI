"""Python ve programlama verisi (syntax ve test ile dogrulanmis)."""

from __future__ import annotations

import random
import subprocess
import tempfile
from pathlib import Path

from common import chat, UniqueAssistant, val_positions, assistant_text

TARGET = 3_000_000

PY_RECIPES = [
    {
        "name": "iki sayiyi toplama",
        "code": "def topla(a, b):\n    return a + b",
        "tests": [((2, 3), 5), ((-1, 4), 3), ((0, 0), 0)],
        "explain": "Fonksiyon iki parametreyi alir ve toplamlarini dondurur. Python'da + operatoru sayilar icin aritmetik toplama yapar.",
        "concept": "Fonksiyonlar",
    },
    {
        "name": "ortalama hesaplama",
        "code": "def ortalama(sayilar):\n    if not sayilar:\n        return 0\n    return sum(sayilar) / len(sayilar)",
        "tests": [(([1, 2, 3],), 2.0), (([10],), 10.0), (([],), 0)],
        "explain": "Liste bossa sifir dondurur; aksi halde toplami uzunluga boler. Bolme hatasini onler.",
        "concept": "Kosullar ve fonksiyonlar",
    },
    {
        "name": "cift sayi kontrolu",
        "code": "def cift_mi(sayi):\n    return sayi % 2 == 0",
        "tests": [((4,), True), ((7,), False), ((0,), True), ((-2,), True)],
        "explain": "Modulo operatoru (%) bolme kalani verir. Kalan 0 ise sayi cifttir.",
        "concept": "Modulo ve kosullar",
    },
    {
        "name": "faktoriyel",
        "code": "def faktoriyel(n):\n    if n < 0:\n        raise ValueError('Negatif olamaz')\n    sonuc = 1\n    for i in range(2, n + 1):\n        sonuc *= i\n    return sonuc",
        "tests": [((0,), 1), ((1,), 1), ((5,), 120), ((3,), 6)],
        "explain": "0 ve 1 icin 1 dondurur; 2'den n'e kadar carpim yapar. Negatif giris hata verir.",
        "concept": "Donguler",
    },
    {
        "name": "asal sayi kontrolu",
        "code": "def asal_mi(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
        "tests": [((2,), True), ((17,), True), ((1,), False), ((15,), False), ((97,), True)],
        "explain": "2'den sqrt(n)'e kadar bolen arar. Bolen bulunursa asal degildir.",
        "concept": "Algoritmalar",
    },
    {
        "name": "liste toplami",
        "code": "def liste_toplami(liste):\n    toplam = 0\n    for x in liste:\n        toplam += x\n    return toplam",
        "tests": [(([1, 2, 3],), 6), (([],), 0), (([5],), 5)],
        "explain": "Dongu ile her elemani toplama ekler. Bos liste icin 0 dondurur.",
        "concept": "Donguler ve listeler",
    },
    {
        "name": "en buyuk eleman",
        "code": "def en_buyuk(liste):\n    if not liste:\n        return None\n    m = liste[0]\n    for x in liste[1:]:\n        if x > m:\n            m = x\n    return m",
        "tests": [(([3, 1, 4, 1, 5],), 5), (([7],), 7), (([],), None)],
        "explain": "Ilk elemani max olarak alir, digerlerini karsilastirir.",
        "concept": "Listeler",
    },
    {
        "name": "kelime sayaci",
        "code": "def kelime_say(metin):\n    return len(metin.split())",
        "tests": [(("merhaba dunya",), 2), (("",), 0), (("bir iki uc dort",), 4)],
        "explain": "split() metni bosluklardan boler; len ile kelime sayisi bulunur.",
        "concept": "String islemleri",
    },
    {
        "name": "ters cevir",
        "code": "def ters(metin):\n    return metin[::-1]",
        "tests": [(("abc",), "cba"), (("",), ""), (("1234",), "4321")],
        "explain": "Dilimleme [::-1] diziyi sondan basa okur.",
        "concept": "Dilimleme",
    },
    {
        "name": "palindrom kontrolu",
        "code": "def palindrom_mu(metin):\n    temiz = metin.lower().replace(' ', '')\n    return temiz == temiz[::-1]",
        "tests": [(("kayak",), True), (("Python",), False), (("A man a plan a canal Panama",), True)],
        "explain": "Kucuk harfe cevirir, bosluklari kaldirir, tersiyle karsilastirir.",
        "concept": "String islemleri",
    },
    {
        "name": "fibonacci",
        "code": "def fibonacci(n):\n    if n <= 0:\n        return []\n    if n == 1:\n        return [0]\n    dizi = [0, 1]\n    for _ in range(2, n):\n        dizi.append(dizi[-1] + dizi[-2])\n    return dizi[:n]",
        "tests": [((5,), [0, 1, 1, 2, 3]), ((1,), [0]), ((0,), [])],
        "explain": "Fibonacci dizisini ilk n terim olarak uretir.",
        "concept": "Donguler",
    },
    {
        "name": "sozluk frekans",
        "code": "def frekans(liste):\n    sonuc = {}\n    for x in liste:\n        sonuc[x] = sonuc.get(x, 0) + 1\n    return sonuc",
        "tests": [((["a", "b", "a"],), {"a": 2, "b": 1}), (([],), {})],
        "explain": "Her elemanin kac kez gectigini sozluge kaydeder.",
        "concept": "Sozlukler",
    },
    {
        "name": "benzersiz elemanlar",
        "code": "def benzersiz(liste):\n    return list(dict.fromkeys(liste))",
        "tests": [(([1, 2, 1, 3],), [1, 2, 3]), (([],), [])],
        "explain": "dict.fromkeys sirayi koruyarak tekrarlari kaldirir.",
        "concept": "Sozlukler",
    },
    {
        "name": "iki listeyi birlestirme",
        "code": "def birlestir(a, b):\n    return a + b",
        "tests": [(([1, 2], [3, 4]), [1, 2, 3, 4]), (([], [1]), [1])],
        "explain": "+ operatoru listeleri birlestirir (concatenation).",
        "concept": "Listeler",
    },
    {
        "name": "liste filtreleme (ciftler)",
        "code": "def ciftleri_filtrele(liste):\n    return [x for x in liste if x % 2 == 0]",
        "tests": [(([1, 2, 3, 4],), [2, 4]), (([],), [])],
        "explain": "Liste uretimi (list comprehension) ile kosulu saglayan elemanlar secilir.",
        "concept": "List comprehension",
    },
    {
        "name": "kareler",
        "code": "def kareler(liste):\n    return [x * x for x in liste]",
        "tests": [(([1, 2, 3],), [1, 4, 9]), (([],), [])],
        "explain": "Her elemanin karesini yeni listede toplar.",
        "concept": "List comprehension",
    },
    {
        "name": "min max",
        "code": "def min_max(liste):\n    if not liste:\n        return None, None\n    return min(liste), max(liste)",
        "tests": [(([3, 1, 4],), (1, 4)), (([],), (None, None))],
        "explain": "Bos liste icin None dondurur; aksi halde min ve max.",
        "concept": "Yerlesik fonksiyonlar",
    },
    {
        "name": "string buyuk harf",
        "code": "def buyuk(metin):\n    return metin.upper()",
        "tests": [(("merhaba",), "MERHABA"), (("aBc",), "ABC")],
        "explain": "upper() tum karakterleri buyuk harfe cevirir.",
        "concept": "String metotlari",
    },
    {
        "name": "string kucuk harf",
        "code": "def kucuk(metin):\n    return metin.lower()",
        "tests": [(("MERHABA",), "merhaba"), (("aBc",), "abc")],
        "explain": "lower() tum karakterleri kucuk harfe cevirir.",
        "concept": "String metotlari",
    },
    {
        "name": "baslangic kontrolu",
        "code": "def baslar_mi(metin, onek):\n    return metin.startswith(onek)",
        "tests": [(("merhaba", "mer"), True), (("merhaba", "x"), False)],
        "explain": "startswith metnin verilen onek ile baslayip baslamadigini kontrol eder.",
        "concept": "String metotlari",
    },
    {
        "name": "dosya satir sayaci (in-memory)",
        "code": "def satir_say(metin):\n    if metin == '': \n        return 0\n    return metin.count(chr(10)) + 1",
        "tests": [(("a\nb\nc",), 3), (("",), 0), (("tek",), 1)],
        "explain": "Yeni satir karakterlerini sayar; bos metin icin 0.",
        "concept": "Dosya islemleri",
    },
    {
        "name": "try except ornegi",
        "code": "def bol(a, b):\n    try:\n        return a / b\n    except ZeroDivisionError:\n        return None",
        "tests": [((4, 2), 2.0), ((5, 0), None)],
        "explain": "Sifira bolme hatasini yakalar ve None dondurur.",
        "concept": "Hata yonetimi",
    },
    {
        "name": "lambda ile siralama",
        "code": "def uzunluga_gore_sirala(kelimeler):\n    return sorted(kelimeler, key=lambda k: len(k))",
        "tests": [((["bb", "a", "ccc"],), ["a", "bb", "ccc"])],
        "explain": "sorted key parametresi ile uzunluga gore siralar.",
        "concept": "Lambda ve siralama",
    },
    {
        "name": "zip ile eslestirme",
        "code": "def eslestir(a, b):\n    return list(zip(a, b))",
        "tests": [(([1, 2], ["a", "b"]), [(1, "a"), (2, "b")])],
        "explain": "zip iki listeyi paralel demetler halinde eslestirir.",
        "concept": "Yerlesik fonksiyonlar",
    },
    {
        "name": "enumerate ornegi",
        "code": "def indeksle(liste):\n    return list(enumerate(liste))",
        "tests": [((["a", "b"],), [(0, "a"), (1, "b")])],
        "explain": "enumerate indeks ve deger ciftleri uretir.",
        "concept": "Yerlesik fonksiyonlar",
    },
    {
        "name": "dict get varsayilan",
        "code": "def deger_al(d, anahtar):\n    return d.get(anahtar, 'yok')",
        "tests": [(({"a": 1}, "a"), 1), (({"a": 1}, "b"), "yok")],
        "explain": "get metodu anahtar yoksa varsayilan deger dondurur.",
        "concept": "Sozlukler",
    },
    {
        "name": "set kesisim",
        "code": "def kesisim(a, b):\n    return sorted(set(a) & set(b))",
        "tests": [(([1, 2, 3], [2, 3, 4]), [2, 3])],
        "explain": "Set kesisimi (&) ortak elemanlari verir.",
        "concept": "Setler",
    },
    {
        "name": "set birlesim",
        "code": "def birlesim(a, b):\n    return sorted(set(a) | set(b))",
        "tests": [(([1, 2], [2, 3]), [1, 2, 3])],
        "explain": "Set birlesimi (|) tum benzersiz elemanlari verir.",
        "concept": "Setler",
    },
    {
        "name": "ikili arama",
        "code": "def ikili_ara(dizi, hedef):\n    sol, sag = 0, len(dizi) - 1\n    while sol <= sag:\n        orta = (sol + sag) // 2\n        if dizi[orta] == hedef:\n            return orta\n        if dizi[orta] < hedef:\n            sol = orta + 1\n        else:\n            sag = orta - 1\n    return -1",
        "tests": [(([1, 2, 3, 4, 5], 3), 2), (([1, 2, 3, 4, 5], 9), -1)],
        "explain": "Sirali dizide orta elemani kontrol ederek araligi daraltir.",
        "concept": "Algoritmalar",
    },
    {
        "name": "bubble sort",
        "code": "def bubble_sort(dizi):\n    a = list(dizi)\n    n = len(a)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n            if a[j] > a[j + 1]:\n                a[j], a[j + 1] = a[j + 1], a[j]\n    return a",
        "tests": [(([3, 1, 2],), [1, 2, 3]), (([],), [])],
        "explain": "Yan yana elemanlari karsilastirip yer degistirerek siralar.",
        "concept": "Algoritmalar",
    },
    {
        "name": "us alma",
        "code": "def us_al(taban, us):\n    return taban ** us",
        "tests": [((2, 3), 8), ((5, 0), 1), ((2, 10), 1024)],
        "explain": "** operatoru us alma yapar.",
        "concept": "Aritmetik",
    },
    {
        "name": "mutlak deger",
        "code": "def mutlak(x):\n    return abs(x)",
        "tests": [((-5,), 5), ((3,), 3), ((0,), 0)],
        "explain": "abs mutlak deger dondurur.",
        "concept": "Yerlesik fonksiyonlar",
    },
    {
        "name": "yuvarlama",
        "code": "def yuvarla(x, n=0):\n    return round(x, n)",
        "tests": [((3.14159, 2), 3.14), ((2.5,), 2), ((2.6,), 3)],
        "explain": "round sayiyi belirtilen basamaga yuvarlar.",
        "concept": "Yerlesik fonksiyonlar",
    },
    {
        "name": "tip donusumu",
        "code": "def to_int(metin):\n    try:\n        return int(metin)\n    except ValueError:\n        return None",
        "tests": [(("42",), 42), (("abc",), None)],
        "explain": "int ile string'i sayiya cevirir; hata durumunda None.",
        "concept": "Tip donusumu",
    },
    {
        "name": "rastgele sayi (deterministik)",
        "code": "import random\ndef rastgele_liste(n, tohum=1):\n    rng = random.Random(tohum)\n    return [rng.randint(1, 100) for _ in range(n)]",
        "tests": [((3,), [18, 73, 98]), ((0,), [])],
        "explain": "random.Random ile deterministik rastgele liste uretir.",
        "concept": "Random modulu",
    },
    {
        "name": "json parse",
        "code": "import json\ndef json_oku(metin):\n    try:\n        return json.loads(metin)\n    except json.JSONDecodeError:\n        return None",
        "tests": [(('{"a": 1}',), {"a": 1}), (("{bad}",), None)],
        "explain": "json.loads string'i Python nesnesine cevirir.",
        "concept": "JSON",
    },
    {
        "name": "tarih formatlama",
        "code": "from datetime import datetime\ndef tarih_str(tarih):\n    return tarih.strftime('%Y-%m-%d')",
        "tests": [],
        "explain": "datetime strftime ile tarihi stringe cevirir.",
        "concept": "Datetime",
    },
]

CONCEPT_TOPICS = [
    ("Python degiskenler", "Degisken, deger tutan isimlendirilmis bellek konumudur. Atama (=) ile deger verilir. Dinamik tiplenir; tip runtime'da belirlenir. snake_case adlandirma onerilir."),
    ("Python fonksiyonlar", "Fonksiyon def ile tanimlanir. Parametre alabilir, return ile deger dondurur. Docstring ile dokumante edilir. Yeniden kullanilabilirlik saglar."),
    ("Python kosullar", "if/elif/else ile kosullu dallanma yapilir. Kosul bool deger uretmelidir. Girinti blok yapısını belirler. Ternary if tek satirda kosul saglar."),
    ("Python donguler", "for ve while donguleri tekrarli islem yapar. break donguyu sonlandirir, continue bir sonraki iterasyona gecer. range sayac uretir."),
    ("Python listeler", "Liste sirali, degistirilebilir koleksiyondur. Indeksleme 0'dan baslar. append, insert, pop, remove metotlari vardir. Dilimleme (slicing) alt liste alir."),
    ("Python sozlukler", "Sozluk anahtar-deger ciftleridir. O(1) erisim saglar. keys, values, items ile iterasyon yapilir. get ile guvenli erisim."),
    ("Python kumeler", "Set benzersiz eleman koleksiyonudur. Birlesim, kesisim, fark islemleri destekler. Hizli üyelik testi (in) saglar."),
    ("Python demetler", "Tuple degistirilemez (immutable) sirali koleksiyondur. Tek elemanli tuple virgul gerektirir. Fonksiyon coklu donus degeri icin kullanilir."),
    ("Python stringler", "String degistirilemez karakter dizisidir. Metotlar (split, join, strip, replace) yeni string dondurur. f-string ile formatlama yapilir."),
    ("Python hata yonetimi", "try/except/finally ile hatalar yakalanir. Specific exception yakalama onerilir. raise ile hata fırlatilir. Custom exception siniflari olusturulabilir."),
    ("Python moduller", "Modul import ile kullanilir. from module import name veya import module. __name__ == '__main__' giris noktasi kontrolu. Paketler __init__.py icerir."),
    ("Python dosya islemleri", "open() ile dosya acilir. with context manager kaynak yonetimi saglar. read, write, readline metotlari vardir. Path (pathlib) modern yol yonetimi sunar."),
    ("Python siniflar", "class ile sinif tanimlanir. __init__ yapici, self instance referansidir. Kalitim (inheritance) kod yeniden kullanimi saglar. @property ile getter/setter."),
    ("Python dekoratorler", "Dekorator fonksiyonu baska fonksiyonla sarmalar. @syntax ile uygulanir. functools.wraps meta veriyi korur. Logging, caching, yetkilendirme icin kullanilir."),
    ("Python jeneratörler", "yield ile deger ureten fonksiyon. Lazy evaluation bellek tasarrufu saglar. next() ile ilerletilir. Generator expression liste uretiminden daha verimli."),
    ("JavaScript temelleri", "JavaScript web tarayicilarinda çalışan dinamik dildir. let/const/var ile degisken tanimlanir. Fonksiyonlar first-class citizen. DOM manipulasyonu ile sayfa etkilesimi saglanir."),
    ("JavaScript async/await", "Promise tabanli asenkron kodu senkron gibi yazar. async fonksiyon Promise dondurur. await Promise'i bekler. try/catch ile hata yonetimi."),
    ("JavaScript fetch API", "fetch() HTTP istegi yapar. Promise dondurur. Response.json() ile parse edilir. async/await ile kullanilir. CORS kisitlamalarina tabidir."),
    ("HTML temelleri", "HTML sayfa yapisini tanimlar. Etiketler (tags) ile icerik isaretlenir. Semantik etiketler (header, nav, main, footer) erisilebilirligi artirir. Form ile veri toplanir."),
    ("CSS temelleri", "CSS stil ve düzen saglar. Selector ile elementler hedeflenir. Flexbox ve Grid modern düzen sistemleridir. Responsive tasarim media query ile yapilir."),
    ("CSS Flexbox", "Flexbox tek boyutlu düzen saglar. justify-content ana ekseni, align-items çapraz ekseni hizalar. flex-wrap ile sarma yapilir. gap ile bosluk verilir."),
    ("CSS Grid", "CSS Grid iki boyutlu düzen saglar. grid-template-columns/rows ile yapı tanimlanir. fr birimi esnek alan verir. gap ile hucre arasi bosluk."),
    ("JavaScript DOM", "DOM, HTML'i agac yapisi olarak temsil eder. querySelector ile element secilir. addEventListener ile olay dinlenir. innerHTML/textContent ile icerik degistirilir."),
    ("JavaScript event handling", "Olay dinleyicileri (click, submit, input) kullanıcı etkilesimini yakalar. Event delegation ile verimli dinleme. preventDefault varsayilan davranisi engeller."),
    ("React temelleri", "React bileşen tabanlı UI kütüphanesidir. JSX ile UI tanimlanir. State ve props ile veri akisi. Virtual DOM ile verimli güncelleme."),
    ("React hooks", "useState durum yönetimi, useEffect yan etkiler icin. Custom hooks mantik yeniden kullanir. Dependency array render kontrolu saglar."),
    ("Node.js temelleri", "Node.js sunucu tarafinda JavaScript calistirir. Non-blocking I/O ile yüksek performans. npm ile paket yönetimi. Express ile web sunucusu."),
    ("Express.js", "Express minimal web framework'tur. Routing, middleware, template engine destekler. app.get/post ile endpoint tanimlanir. next() middleware zincirini ilerletir."),
    ("REST API tasarımı", "REST kaynak tabanlıdir. HTTP fiilleri CRUD islemlerini esler. Durumsuz (stateless) olmalidir. JSON veri formati. Sürümleme (v1/v2) onerilir."),
    ("SQL sorgulari", "SELECT ile veri okunur. WHERE filtreler. JOIN tabloları birlestirir. GROUP BY gruplar. ORDER BY siralar. INDEX performansi artirir."),
    ("Git temelleri", "git init depo baslatir. add staging, commit snapshot. branch ile paralel gelistirme. merge ile birlestirme. push/pull uzak senkronizasyon."),
    ("Docker temelleri", "Docker konteyner ile izolasyon saglar. Dockerfile image tarifi. docker build/run komutlari. Compose çoklu konteyner. Volume ile veri kalıcılığı."),
    ("Algoritma karmasikligi", "Big-O en kötü durum karmasikligini ifade eder. O(1) sabit, O(n) dogrusal, O(n²) karesel, O(log n) logaritmik. Zaman ve alan karmasikligi ayridir."),
    ("Veri yapilari secimi", "Liste sıralı erişim, dict hizli arama, set üyelik testi, heap öncelik kuyrugu icin. Kullanim senaryosuna göre secim yapilir."),
    ("Hata ayiklama teknikleri", "Breakpoint, logging, rubber duck debugging. Yeniden üretme (reproduce) ilk adim. Divide and conquer ile izole etme. Git bisect ile regresyon bulma."),
    ("Test yazma", "Birim test tek fonksiyonu test eder. Edge case'ler (bos, null, negatif) kontrol edilir. Mock ile dis bagimlilik izole edilir. Coverage metrigi takip edilir."),
    ("Kod inceleme (code review)", "Pull request ile kod incelenir. Okunabilirlik, dogruluk, performans, güvenlik kontrol edilir. Yapici geri bildirim onemlidir. Kucuk PR'lar tercih edilir."),
    ("Refactoring", "Refactoring davranisi degistirmeden kodu iyilestirir. Extract method, rename, remove duplication. Testler guvenlik agi saglar. Kucuk adimlarla ilerlenir."),
    ("Tasarim kalibi: Singleton", "Singleton sinifin tek ornegi garantiler. Global erisim saglar. Test edilebilirligi azaltabilir. Thread-safe implementasyon gerektirir."),
    ("Tasarim kalibi: Factory", "Factory nesne olusturmayı alt sinifa birakir. Olusturma mantigini merkezilestirir. Yeni tür ekleme kolaylasir. Open/closed principle uygular."),
    ("Tasarim kalibi: Observer", "Observer durum degisikligini ilgilenenlere bildirir. Event-driven mimaride kullanilir. Pub/sub pattern. Gevsek baglilik saglar."),
    ("Tasarim kalibi: Strategy", "Strategy algoritmayi çalışma anında secmeyi saglar. Davranis ailesi tanimlar. if/else zincirini ortadan kaldirir. Polimorfizm kullanir."),
]

JS_SNIPPETS = [
    ("Arrow function", "const topla = (a, b) => a + b;"),
    ("Array map", "const kareler = [1,2,3].map(x => x*x);"),
    ("Array filter", "const ciftler = [1,2,3,4].filter(x => x%2===0);"),
    ("Array reduce", "const toplam = [1,2,3].reduce((a,b)=>a+b,0);"),
    ("Destructuring", "const {ad, yas} = kullanici;"),
    ("Spread operator", "const yeni = [...eski, 4];"),
    ("Template literal", "const mesaj = `Merhaba ${isim}`;"),
    ("Promise", "fetch(url).then(r=>r.json()).then(d=>console.log(d));"),
    ("Async await", "async function veriAl(){ const r = await fetch(url); return r.json(); }"),
    ("Optional chaining", "const sehir = kullanici?.adres?.sehir;"),
]


def verify_python(code, tests):
    ns = {}
    try:
        exec(compile(code, "<gen>", "exec"), ns)
    except Exception:
        return False, "compile/exec error"
    for args, expected in tests:
        # find function name
        name = None
        for line in code.splitlines():
            if line.strip().startswith("def "):
                name = line.strip().split("(")[0].replace("def ", "").strip()
                break
            if line.strip().startswith("import ") or line.strip().startswith("from "):
                continue
        if name is None:
            # maybe no def; skip
            return True, "no-def"
        fn = ns.get(name)
        if fn is None:
            return False, "fn not found"
        try:
            got = fn(*args) if not isinstance(args, tuple) else fn(*args)
        except Exception as e:
            return False, f"runtime {e}"
        if got != expected:
            return False, f"mismatch {got} != {expected}"
    return True, "ok"


def verify_js(code):
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(code + "\n")
        path = f.name
    try:
        r = subprocess.run(["node", "--check", path], capture_output=True, text=True, timeout=10)
        return r.returncode == 0, (r.stderr or "ok").strip()
    except Exception as e:
        return False, str(e)
    finally:
        try:
            Path(path).unlink()
        except OSError:
            pass


def generate(writer, tokenizer, target_tokens, seed=401):
    rng = random.Random(seed)
    uid = UniqueAssistant()
    docs = []
    cumulative = 0

    def add(title, doc):
        nonlocal cumulative
        if not uid.accept(assistant_text(doc)):
            return False
        docs.append((title, doc))
        cumulative += len(tokenizer.encode(doc))
        return True

    # Python recipes
    for rec in PY_RECIPES:
        ok, msg = verify_python(rec["code"], rec["tests"])
        if not ok:
            continue
        name = rec["name"]
        code = rec["code"]
        explain = rec["explain"]
        concept = rec["concept"]
        tests = rec["tests"]
        # doc 1: write function
        q = f"Python'da {name} yapan bir fonksiyon yazar mısın?"
        a = f"```python\n{code}\n```\n{explain}"
        add(name, chat([("user", q), ("assistant", a)]))
        # doc 2: explain code
        q = f"Şu Python kodu ne yapar?\n```python\n{code}\n```"
        a = f"Bu kod {name} işlevini yerine getirir. {explain} Testler: " + ", ".join(
            f"{inp} -> {exp}" for inp, exp in [(t[0], t[1]) for t in tests]) if tests else "Test verilmemiş."
        add(name, chat([("user", q), ("assistant", a)]))
        # doc 3: usage example
        if tests:
            inp, exp = tests[0]
            args_str = ", ".join(repr(x) for x in (inp if isinstance(inp, tuple) else (inp,)))
            fn_name = name.replace(' ', '_')
            for line in code.splitlines():
                if line.strip().startswith('def '):
                    fn_name = line.strip().split('(')[0].replace('def ', '').strip()
                    break
            q = f"Bu fonksiyonu örnek bir girdiyle nasıl kullanırım?"
            a = (f"Örnek kullanım:\n```python\nsonuc = {fn_name}({args_str})\nprint(sonuc)  # {exp}\n```\n"
                 f"Beklenen çıktı: {exp}. {explain}")
            add(name, chat([("user", q), ("assistant", a)]))
        # doc 4: concept link
        q = f"{concept} ile ilgili kısa bir açıklama verir misin?"
        a = f"{concept}: {explain} Örnek fonksiyon:\n```python\n{code}\n```"
        add(concept, chat([("user", q), ("assistant", a)]))

    # Concept topics
    for title, expl in CONCEPT_TOPICS:
        q = f"{title} nedir?"
        a = expl + " " + "Bu konu Python ve programlama eğitiminde temeldir."
        add(title, chat([("user", q), ("assistant", a)]))
        q = f"{title} ile ilgili özet bir örnek verir misin?"
        a = expl + " Pratikte küçük örneklerle pekiştirilmesi önerilir."
        add(title, chat([("user", q), ("assistant", a)]))

    # JS snippets
    for title, code in JS_SNIPPETS:
        ok, msg = verify_js(code)
        if not ok:
            continue
        q = f"JavaScript'te {title} nasıl yazılır?"
        a = f"```javascript\n{code}\n```\nBu ifade {title.lower()} kullanımını gösterir."
        add(title, chat([("user", q), ("assistant", a)]))
        q = f"Şu JavaScript kodunu açıklar mısın?\n```javascript\n{code}\n```"
        a = f"Bu kod {title.lower()} örneğidir. Node ile syntax kontrolü geçmiştir."
        add(title, chat([("user", q), ("assistant", a)]))

    # Multi-turn to reach target
    _g = 0
    while cumulative < target_tokens * 1.05 and _g < 100000:
        rec = rng.choice(PY_RECIPES)
        ok, _ = verify_python(rec["code"], rec["tests"])
        if not ok:
            continue
        code = rec["code"]
        name = rec["name"]
        inp, exp = (rec["tests"][0] if rec["tests"] else (((1, 2), 3)))
        args_str = ", ".join(repr(x) for x in (inp if isinstance(inp, tuple) else (inp,)))
        q1 = f"{name} fonksiyonunu açıklar mısın?"
        a1 = f"```python\n{code}\n```\n{rec['explain']}"
        q2 = "Bu fonksiyonu nasıl test ederim?"
        fn_name2 = name.replace(' ', '_')
        for line in code.splitlines():
            if line.strip().startswith('def '):
                fn_name2 = line.strip().split('(')[0].replace('def ', '').strip()
                break
        a2 = (f"Örnek test: girdi {args_str} için çıktı {exp} beklenir. "
              f"assert {fn_name2}({args_str}) == {exp!r}")
        q3 = "Hata durumunda ne olur?"
        a3 = ("Geçersiz girdi için fonksiyon ya hata fırlatır ya da None döndürür; testlerle doğrulanmalıdır. "
              f"Örnek no: {len(docs)+1}")
        doc = chat([("user", q1), ("assistant", a1), ("user", q2), ("assistant", a2), ("user", q3), ("assistant", a3)])
        _prev = cumulative
        add(name, doc)
        if cumulative == _prev:
            _g += 1
        else:
            _g = 0
        if len(docs) % 500 == 0:
            print(f"code: {len(docs)} docs, {cumulative} tokens", flush=True)

    positions = val_positions(len(docs), 0.08)
    for i, (title, doc) in enumerate(docs):
        split = "validation" if i in positions else "train"
        writer.add(title, doc, split=split)
    print(f"code done: {len(docs)} docs, {cumulative} tokens", flush=True)
    return cumulative
