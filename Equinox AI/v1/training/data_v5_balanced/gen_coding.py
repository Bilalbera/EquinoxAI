"""Coding records. Python and JavaScript answers are executed; SQL is run in
sqlite3; Java examples are compiled with javac when it is available. A record
whose check fails is not emitted.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from common import make_record

PY_TIMEOUT = 25


def _run(cmd, cwd=None, timeout=PY_TIMEOUT):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                encoding="utf-8", errors="replace",
                                timeout=timeout, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def run_python(code: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.py"
        path.write_text(code, encoding="utf-8")
        return _run([sys.executable, "-X", "utf8", str(path)], cwd=tmp)


def run_node(code: str):
    node = shutil.which("node")
    if not node:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.js"
        path.write_text(code, encoding="utf-8")
        return _run([node, str(path)], cwd=tmp)


def run_sql(schema: str, query: str):
    try:
        with sqlite3.connect(":memory:") as conn:
            conn.executescript(schema)
            rows = conn.execute(query).fetchall()
    except sqlite3.Error:
        return None
    return "\n".join(" | ".join(str(cell) for cell in row) for row in rows)


def compile_java(code: str):
    javac = shutil.which("javac")
    if not javac:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Main.java"
        path.write_text(code, encoding="utf-8")
        result = subprocess.run([javac, "-encoding", "UTF-8", str(path)],
                                capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return None
        java = shutil.which("java")
        if not java:
            return ""
        return _run([java, "-cp", tmp, "Main"], cwd=tmp, timeout=30)


def _answer(code, output, language, note, fence=True):
    body = f"```{language}\n{code}\n```" if fence else code
    lines = [f"{note}", "", body]
    if output is not None:
        lines += ["", f"Çıktı:", "```", output, "```"]
    return "\n".join(lines)


PY_TASKS = [
    ("py-merhaba", "temel", "Ekrana iki satır yazdır",
     "Kullanıcıya kendini tanıtan iki satır yazdıran bir Python programı yaz.",
     'print("Merhaba!")\nprint("Ben EquinoxAI, Python öğrenmene yardımcı olabilirim.")',
     "print fonksiyonu her çağrıda yeni bir satır yazar."),
    ("py-topla", "fonksiyon", "İki sayıyı toplayan fonksiyon",
     "İki sayı alıp toplamını döndüren bir Python fonksiyonu yaz ve bir örnekle göster.",
     'def topla(a, b):\n    return a + b\n\nsonuc = topla(17, 25)\nprint(sonuc)',
     "return, sonucu çağıran tarafa geri verir."),
    ("py-cift-tek", "koşul", "Sayının çift mi tek mi olduğunu bul",
     "Girilen bir sayının çift mi tek mi olduğunu söyleyen Python kodu yaz.",
     'sayi = 27\nif sayi % 2 == 0:\n    print(f"{sayi} çift sayıdır.")\nelse:\n    print(f"{sayi} tek sayıdır.")',
     "% 2 işlemi kalanı verir; kalan sıfırsa sayı çifttir."),
    ("py-faktoriyel", "döngü", "Faktöriyel hesabı",
     "Bir sayının faktöriyelini döngüyle hesaplayan Python fonksiyonu yaz.",
     'def faktoriyel(n):\n    sonuc = 1\n    for i in range(2, n + 1):\n        sonuc *= i\n    return sonuc\n\nprint(faktoriyel(6))',
     "Döngü 2'den n'ye kadar çarpar; 0 ve 1 için sonuç 1 kalır."),
    ("py-palindrom", "string", "Palindrom kontrolü",
     "Bir kelimenin tersinin kendisine eşit olup olmadığını kontrol eden Python kodu yaz.",
     'kelime = "kayak"\nters = kelime[::-1]\nif kelime == ters:\n    print("Palindrom")\nelse:\n    print("Palindrom değil")',
     "kelime[::-1] dilimi metni ters çevirir."),
    ("py-sesli", "string", "Sesli harfleri say",
     "Bir metindeki sesli harflerin sayısını bulan Python kodu yaz.",
     'metin = "EquinoxAI ile Türkçe öğreniyorum"\nsesliler = "aeıioöuüAEIİOÖUÜ"\nsayi = sum(1 for harf in metin if harf in sesliler)\nprint(sayi)',
     "Üretici ifade her sesli harf için 1 ekler."),
    ("py-liste-toplam", "liste", "Listenin toplamı ve ortalaması",
     "Bir sayı listesinin toplamını ve ortalamasını yazdıran Python kodu yaz.",
     'sayilar = [12, 7, 19, 24, 5]\ntoplam = sum(sayilar)\nortalama = toplam / len(sayilar)\nprint(f"Toplam: {toplam}")\nprint(f"Ortalama: {ortalama:.2f}")',
     "len listenin eleman sayısını verir; :.2f iki ondalık basamak yazar."),
    ("py-en-buyuk", "liste", "Listedeki en büyük sayı",
     "Bir listedeki en büyük sayıyı döngüyle bulan Python kodu yaz; hazır max kullanma.",
     'sayilar = [4, 91, 17, 53, 8]\nen_buyuk = sayilar[0]\nfor sayi in sayilar[1:]:\n    if sayi > en_buyuk:\n        en_buyuk = sayi\nprint(en_buyuk)',
     "Başlangıç değeri ilk elemandır; daha büyük her eleman onu günceller."),
    ("py-asal", "algoritma", "Asal sayı kontrolü",
     "Bir sayının asal olup olmadığını kontrol eden Python fonksiyonu yaz.",
     'def asal_mi(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nfor sayi in [1, 2, 9, 17, 23]:\n    print(sayi, asal_mi(sayi))',
     "Bölen ararken sayının kareköküne kadar bakmak yeterlidir."),
    ("py-fibonacci", "algoritma", "Fibonacci dizisi",
     "İlk 10 Fibonacci sayısını yazdıran Python kodu yaz.",
     'a, b = 0, 1\nfor _ in range(10):\n    print(a, end=" ")\n    a, b = b, a + b\nprint()',
     "a, b = b, a + b aynı anda atama yapar; geçici değişken gerekmez."),
    ("py-fizzbuzz", "algoritma", "FizzBuzz",
     "1'den 20'ye kadar sayılarda 3'e bölünenler için Fizz, 5'e bölünenler için Buzz, ikisine de bölünenler için FizzBuzz yazan Python kodu yaz.",
     'for sayi in range(1, 21):\n    if sayi % 15 == 0:\n        print("FizzBuzz")\n    elif sayi % 3 == 0:\n        print("Fizz")\n    elif sayi % 5 == 0:\n        print("Buzz")\n    else:\n        print(sayi)',
     "Önce 15'e bölünebilme kontrol edilir; yoksa 3 ve 5 kontrolleri yanlış sonuç verirdi."),
    ("py-sozluk", "veri yapısı", "Sözlükte öğrenci notu",
     "Bir sözlükte öğrenci adlarını notlarla eşleştir ve 70 üstü notları yazdıran Python kodu yaz.",
     'notlar = {"Ali": 85, "Ayşe": 62, "Mehmet": 91, "Zeynep": 74}\nfor ad, notu in notlar.items():\n    if notu >= 70:\n        print(f"{ad}: {notu}")',
     "items() anahtar ve değeri birlikte dolaşmayı sağlar."),
    ("py-dosya", "dosya", "Dosyaya yaz ve oku",
     "Bir metin dosyasına iki satır yazıp sonra dosyayı okuyan Python kodu yaz.",
     'from pathlib import Path\n\nyol = Path("notlar.txt")\nyol.write_text("Birinci satır\\nİkinci satır\\n", encoding="utf-8")\nprint(yol.read_text(encoding="utf-8"))',
     "encoding=\"utf-8\" Türkçe karakterlerin bozulmamasını sağlar."),
    ("py-hata", "hata ayıklama", "İndeks hatasını düzelt",
     "Aşağıdaki kod hata veriyor. Nedenini açıkla ve düzelt:\nsonuc = [1, 2, 3]\nprint(sonuc[3])",
     'sonuc = [1, 2, 3]\nprint(sonuc[2])',
     "Python'da indeksler 0'dan başlar; 3 elemanlı listenin son indeksi 2'dir."),
    ("py-carpim-tablosu", "döngü", "Çarpım tablosu",
     "1'den 5'e kadar çarpım tablosunu düzenli biçimde yazdıran Python kodu yaz.",
     'for i in range(1, 6):\n    satir = []\n    for j in range(1, 6):\n        satir.append(str(i * j))\n    print(" ".join(satir))',
     "İç döngü her satırı üretir; join listeyi boşlukla birleştirir."),
    ("py-kelime-say", "string", "Kelimeleri say",
     "Bir cümledeki kelime sayısını bulan Python kodu yaz.",
     'cumle = "Python öğrenmek düzenli çalışmayla kolaylaşır"\nkelimeler = cumle.split()\nprint(len(kelimeler))',
     "split() boşluklardan ayırır ve liste döndürür."),
    ("py-buyuk-harf", "string", "İlk harfleri büyüt",
     "Bir cümledeki her kelimenin ilk harfini büyüten Python kodu yaz.",
     'cumle = "bugün hava çok güzel"\nsonuc = cumle.title()\nprint(sonuc)',
     "title() her kelimenin ilk harfini büyütür."),
    ("py-tekrar", "string", "Tekrar eden kelimeleri bul",
     "Bir cümlede birden fazla geçen kelimeleri bulan Python kodu yaz.",
     'from collections import Counter\n\ncumle = "kitap okumak kitap sevmekle başlar"\nsayac = Counter(cumle.split())\nfor kelime, adet in sayac.items():\n    if adet > 1:\n        print(kelime, adet)',
     "Counter her kelimenin kaç kez geçtiğini sayar."),
    ("py-kuvvet", "fonksiyon", "Üs alma fonksiyonu",
     "Taban ve üs alıp sonucu döndüren bir Python fonksiyonu yaz; ** operatörünü kullanma.",
     'def kuvvet(taban, us):\n    sonuc = 1\n    for _ in range(us):\n        sonuc *= taban\n    return sonuc\n\nprint(kuvvet(3, 4))',
     "Döngü tabanı üs kadar kendisiyle çarpar."),
    ("py-ortalama-filtre", "liste", "Ortalamanın üstündekiler",
     "Bir listede ortalamanın üstünde kalan sayıları yazdıran Python kodu yaz.",
     'sayilar = [10, 25, 30, 45, 50, 5]\nortalama = sum(sayilar) / len(sayilar)\nprint("Ortalama:", ortalama)\nprint([s for s in sayilar if s > ortalama])',
     "Liste kavrayışı koşulu sağlayan elemanları seçer."),
    ("py-sirali-mi", "liste", "Listenin sıralı olup olmadığını kontrol et",
     "Bir listenin küçükten büyüğe sıralı olup olmadığını kontrol eden Python kodu yaz.",
     'def sirali_mi(liste):\n    return all(liste[i] <= liste[i + 1] for i in range(len(liste) - 1))\n\nprint(sirali_mi([1, 3, 3, 8]))\nprint(sirali_mi([4, 2, 9]))',
     "all tüm karşılaştırmalar doğruysa True döndürür."),
    ("py-ikili-arama", "algoritma", "İkili arama",
     "Sıralı bir listede ikili arama yapan Python fonksiyonu yaz.",
     'def ikili_arama(liste, hedef):\n    sol, sag = 0, len(liste) - 1\n    while sol <= sag:\n        orta = (sol + sag) // 2\n        if liste[orta] == hedef:\n            return orta\n        if liste[orta] < hedef:\n            sol = orta + 1\n        else:\n            sag = orta - 1\n    return -1\n\nprint(ikili_arama([2, 5, 8, 12, 16, 23, 38], 16))',
     "Her adımda arama aralığı yarıya iner; bu yüzden hızlıdır."),
    ("py-basamak", "sayı", "Rakamları topla",
     "Bir sayının rakamlarının toplamını bulan Python fonksiyonu yaz.",
     'def rakam_toplami(n):\n    toplam = 0\n    while n > 0:\n        toplam += n % 10\n        n //= 10\n    return toplam\n\nprint(rakam_toplami(4729))',
     "% 10 son rakamı verir, // 10 son rakamı atar."),
    ("py-anagram", "string", "Anagram kontrolü",
     "İki kelimenin anagram olup olmadığını kontrol eden Python kodu yaz.",
     'def anagram_mi(a, b):\n    return sorted(a.replace(" ", "").lower()) == sorted(b.replace(" ", "").lower())\n\nprint(anagram_mi("kartopu", "portakal"))',
     "Harf çoklukları aynıysa sıralanmış listeler eşit olur."),
    ("py-json-oku", "json", "JSON okuma",
     "Bir JSON metnini ayrıştırıp içindeki ad ve yaşı yazdıran Python kodu yaz.",
     'import json\n\nmetin = \'{"ad": "Elif", "yas": 28}\'\nveri = json.loads(metin)\nprint(veri["ad"], veri["yas"])',
     "json.loads metni sözlüğe çevirir."),
    ("py-sinif", "nesne yönelimli", "Basit sınıf",
     "Adı ve yaşı tutan, tanıtım metni döndüren bir Python sınıfı yaz.",
     'class Kisi:\n    def __init__(self, ad, yas):\n        self.ad = ad\n        self.yas = yas\n\n    def tanit(self):\n        return f"Ben {self.ad}, {self.yas} yaşındayım."\n\nkisi = Kisi("Ahmet", 31)\nprint(kisi.tanit())',
     "__init__ nesne oluşurken çalışır; self alanları taşır."),
    ("py-hesap-makinesi", "koşul", "Dört işlem",
     "İki sayı ve bir işlem alıp sonucu döndüren Python fonksiyonu yaz; sıfıra bölmeyi kontrol et.",
     'def hesapla(a, b, islem):\n    if islem == "+":\n        return a + b\n    if islem == "-":\n        return a - b\n    if islem == "*":\n        return a * b\n    if islem == "/":\n        if b == 0:\n            return "Sıfıra bölünemez"\n        return a / b\n    return "Geçersiz işlem"\n\nprint(hesapla(12, 4, "/"))',
     "Bölmeden önce sıfır kontrolü gerekir."),
    ("py-asal-liste", "algoritma", "Asal sayıları listele",
     "1 ile 50 arasındaki asal sayıları yazdıran Python kodu yaz.",
     'def asal_mi(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nprint([n for n in range(1, 51) if asal_mi(n)])',
     "Liste kavrayışı asal olan sayıları toplar."),
    ("py-en-kisa-kelime", "string", "En kısa kelimeyi bul",
     "Bir cümledeki en kısa kelimeyi bulan Python kodu yaz.",
     'cumle = "Bugün yeni bir konu öğrendim"\nkelimeler = cumle.split()\nen_kisa = min(kelimeler, key=len)\nprint(en_kisa)',
     "min fonksiyonuna key=len vermek uzunluğa göre seçim yapar."),
    ("py-liste-ters", "liste", "Listeyi yerinde ters çevir",
     "Bir listeyi hazır reverse kullanmadan ters çeviren Python kodu yaz.",
     'sayilar = [1, 2, 3, 4, 5]\nfor i in range(len(sayilar) // 2):\n    j = len(sayilar) - 1 - i\n    sayilar[i], sayilar[j] = sayilar[j], sayilar[i]\nprint(sayilar)',
     "Baştan ve sondan eşleşen elemanlar yer değiştirir."),
    ("py-vergi", "hesap", "KDV hesaplama",
     "Bir fiyatın %20 KDV dahil tutarını hesaplayan Python kodu yaz.",
     'fiyat = 250\nkdvli = fiyat * 1.20\nprint(f"KDV dahil fiyat: {kdvli:.2f} lira")',
     "1.20 çarpanı fiyata %20 ekler."),
    ("py-yas", "koşul", "Yaş grubu",
     "Yaşa göre çocuk, genç veya yetişkin yazan Python kodu yaz.",
     'yas = 17\nif yas < 13:\n    print("Çocuk")\nelif yas < 20:\n    print("Genç")\nelse:\n    print("Yetişkin")',
     "elif yalnızca önceki koşul sağlanmadığında denenir."),
    ("py-not-ort", "liste", "Not ortalaması harf notu",
     "Bir not listesinin ortalamasını hesaplayıp harf notu yazan Python kodu yaz.",
     'notlar = [80, 65, 90, 70]\nortalama = sum(notlar) / len(notlar)\nif ortalama >= 85:\n    harf = "A"\nelif ortalama >= 70:\n    harf = "B"\nelse:\n    harf = "C"\nprint(f"Ortalama: {ortalama:.1f}, harf: {harf}")',
     "Kesme noktaları büyükten küçüğe kontrol edilir."),
    ("py-cokgen", "geometri", "Dikdörtgen alanı",
     "Kullanıcıdan alınan iki kenarla dikdörtgenin alan ve çevresini hesaplayan Python kodu yaz.",
     'kisa = 8\nuzun = 13\nalan = kisa * uzun\ncevre = 2 * (kisa + uzun)\nprint(f"Alan: {alan}, Çevre: {cevre}")',
     "Alan iki kenarın çarpımı, çevre iki kat toplamıdır."),
    ("py-sayi-tahmin", "döngü", "1'den 100'e kadar toplam",
     "1'den 100'e kadar sayıların toplamını döngüyle bulan Python kodu yaz.",
     'toplam = 0\nfor sayi in range(1, 101):\n    toplam += sayi\nprint(toplam)',
     "range(1, 101) 100'ü de kapsar."),
    ("py-en-buyuk-ikinci", "liste", "İkinci en büyük sayı",
     "Bir listedeki ikinci en büyük benzersiz sayıyı bulan Python kodu yaz.",
     'sayilar = [12, 45, 7, 45, 33, 28]\nbenzersiz = sorted(set(sayilar), reverse=True)\nprint(benzersiz[1])',
     "set tekrarları kaldırır; sıralama ikinci elemanı verir."),
    ("py-harf-sikligi", "string", "Harf sıklığı",
     "Bir metinde en sık geçen harfi bulan Python kodu yaz; boşlukları sayma.",
     'from collections import Counter\n\nmetin = "merhaba dünya"\nsayac = Counter(metin.replace(" ", ""))\nharf, adet = sayac.most_common(1)[0]\nprint(harf, adet)',
     "most_common(1) en sık geçen çifti verir."),
    ("py-para-birimi", "biçimlendirme", "Para biçimlendirme",
     "Bir sayıyı binlik ayraçlı ve iki ondalıklı Türkçe para biçiminde yazdıran Python kodu yaz.",
     'tutar = 1234567.891\ntext = f"{tutar:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")\nprint(text + " lira")',
     "Önce İngiliz biçimi alınır, sonra ayraçlar yer değiştirir."),
    ("py-kelime-frekans", "sözlük", "Kelime frekansı",
     "Bir cümledeki kelimelerin kaç kez geçtiğini sözlükte toplayan Python kodu yaz.",
     'cumle = "bir iki bir üç iki bir"\nsayac = {}\nfor kelime in cumle.split():\n    sayac[kelime] = sayac.get(kelime, 0) + 1\nprint(sayac)',
     "get varsayılan değer verir; sözlük eksik anahtarda hata vermez."),
    ("py-koşul-filtre", "liste", "Çift sayıları filtrele",
     "Bir listeden yalnızca çift sayıları seçen Python kodu yaz.",
     'sayilar = [3, 8, 11, 14, 20, 27]\nciftler = [s for s in sayilar if s % 2 == 0]\nprint(ciftler)',
     "Koşul s % 2 == 0 yalnızca çiftleri geçirir."),
    ("py-ortalama-fonksiyon", "fonksiyon", "Ortalama fonksiyonu",
     "Boş liste için hata vermeyen bir ortalama fonksiyonu yaz.",
     'def ortalama(sayilar):\n    if not sayilar:\n        return 0\n    return sum(sayilar) / len(sayilar)\n\nprint(ortalama([4, 8, 15, 16, 23, 42]))\nprint(ortalama([]))',
     "Boş listede len sıfır olur ve bölme hatası çıkar; önce kontrol edilir."),
]

OUTPUT_TASKS = [
    ("py-cikti-1", "çıktı tahmini",
     "Aşağıdaki kodun çıktısı ne olur?\nx = 5\ny = x * 2\nprint(y + 1)",
     'x = 5\ny = x * 2\nprint(y + 1)'),
    ("py-cikti-2", "çıktı tahmini",
     "Aşağıdaki kodun çıktısı ne olur?\nsayilar = [1, 2, 3]\nprint(sayilar[-1])",
     'sayilar = [1, 2, 3]\nprint(sayilar[-1])'),
    ("py-cikti-3", "çıktı tahmini",
     'Aşağıdaki kodun çıktısı ne olur?\nprint(len("Python"))',
     'print(len("Python"))'),
    ("py-cikti-4", "çıktı tahmini",
     'Aşağıdaki kodun çıktısı ne olur?\na = "4"\nb = 2\nprint(a * b)',
     'a = "4"\nb = 2\nprint(a * b)'),
    ("py-cikti-5", "çıktı tahmini",
     "Aşağıdaki kodun çıktısı ne olur?\nprint(10 // 3, 10 % 3)",
     'print(10 // 3, 10 % 3)'),
    ("py-cikti-6", "çıktı tahmini",
     "Aşağıdaki kodun çıktısı ne olur?\nliste = [3, 1, 2]\nliste.sort()\nprint(liste)",
     'liste = [3, 1, 2]\nliste.sort()\nprint(liste)'),
]

JS_TASKS = [
    ("js-topla", "fonksiyon", "İki sayıyı topla",
     "İki sayıyı toplayan bir JavaScript fonksiyonu yaz ve çağır.",
     'function topla(a, b) {\n  return a + b;\n}\n\nconsole.log(topla(14, 29));',
     "function anahtar sözcüğü yeniden kullanılabilir blok tanımlar."),
    ("js-dizi", "dizi", "Diziyi filtrele",
     "Bir dizideki 10'dan büyük sayıları yazdıran JavaScript kodu yaz.",
     'const sayilar = [4, 15, 8, 23, 42];\nconst buyukler = sayilar.filter(s => s > 10);\nconsole.log(buyukler);',
     "filter koşulu sağlayan elemanlardan yeni dizi üretir."),
    ("js-map", "dizi", "Dizideki sayıların karesi",
     "Bir dizideki her sayının karesini alan JavaScript kodu yaz.",
     'const sayilar = [2, 3, 4, 5];\nconst kareler = sayilar.map(n => n * n);\nconsole.log(kareler);',
     "map her elemanı dönüştürür ve yeni dizi döndürür."),
    ("js-reduce", "dizi", "Dizinin toplamı",
     "Bir dizinin toplamını reduce ile bulan JavaScript kodu yaz.",
     'const sayilar = [10, 20, 30, 40];\nconst toplam = sayilar.reduce((acc, n) => acc + n, 0);\nconsole.log(toplam);',
     "reduce biriktirici ile diziyi tek değere indirger."),
    ("js-async", "asenkron", "Gecikmeli selam",
     "Bir saniye bekleyip mesaj yazdıran asenkron JavaScript kodu yaz.",
     'function bekle(ms) {\n  return new Promise(resolve => setTimeout(resolve, ms));\n}\n\nasync function selam() {\n  await bekle(1000);\n  console.log("Merhaba, bir saniye geçti.");\n}\n\nselam();',
     "await Promise çözülene kadar fonksiyonu bekletir."),
    ("js-nesne", "nesne", "Nesne alanlarını yazdır",
     "Bir nesnedeki anahtar-değer çiftlerini yazdıran JavaScript kodu yaz.",
     'const kisi = { ad: "Ayşe", yas: 29, sehir: "İzmir" };\nfor (const [anahtar, deger] of Object.entries(kisi)) {\n  console.log(`${anahtar}: ${deger}`);\n}',
     "Object.entries anahtar-değer çiftlerini dizi olarak verir."),
    ("js-palindrom", "string", "Palindrom kontrolü",
     "Bir kelimenin palindrom olup olmadığını kontrol eden JavaScript kodu yaz.",
     'function palindromMu(kelime) {\n  const ters = kelime.split("").reverse().join("");\n  return kelime === ters;\n}\n\nconsole.log(palindromMu("kayak"));\nconsole.log(palindromMu("kitap"));',
     "split, reverse ve join metni tersine çevirir."),
    ("js-fizzbuzz", "algoritma", "FizzBuzz",
     "1'den 15'e kadar FizzBuzz yazan JavaScript kodu yaz.",
     'for (let i = 1; i <= 15; i++) {\n  if (i % 15 === 0) console.log("FizzBuzz");\n  else if (i % 3 === 0) console.log("Fizz");\n  else if (i % 5 === 0) console.log("Buzz");\n  else console.log(i);\n}',
     "=== hem değeri hem türü karşılaştırır."),
    ("js-dongu", "döngü", "Faktöriyel",
     "Bir sayının faktöriyelini hesaplayan JavaScript fonksiyonu yaz.",
     'function faktoriyel(n) {\n  let sonuc = 1;\n  for (let i = 2; i <= n; i++) {\n    sonuc *= i;\n  }\n  return sonuc;\n}\n\nconsole.log(faktoriyel(7));',
     "let ile tanımlanan sonuc döngü içinde güncellenir."),
    ("js-json", "json", "JSON ayrıştırma",
     "Bir JSON metnini ayrıştırıp alanları yazdıran JavaScript kodu yaz.",
     'const metin = \'{"ad": "Mehmet", "yas": 34}\';\nconst veri = JSON.parse(metin);\nconsole.log(veri.ad, veri.yas);',
     "JSON.parse metni nesneye çevirir."),
]

SQL_TASKS = [
    ("sql-select", "sorgu", "Tüm kayıtları seç",
     "students tablosundaki tüm öğrencileri listeleyen SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali', 85), (2, 'Ayşe', 92), (3, 'Mehmet', 70);",
     "SELECT * FROM students;",
     "SELECT * tüm sütunları getirir."),
    ("sql-where", "filtre", "Notu 80'den büyükler",
     "students tablosunda notu 80'den büyük öğrencileri getiren SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali', 85), (2, 'Ayşe', 92), (3, 'Mehmet', 70);",
     "SELECT ad, notu FROM students WHERE notu > 80;",
     "WHERE satırları koşula göre filtreler."),
    ("sql-order", "sıralama", "Nota göre sırala",
     "Öğrencileri notu büyükten küçüğe sıralayan SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali', 85), (2, 'Ayşe', 92), (3, 'Mehmet', 70);",
     "SELECT ad, notu FROM students ORDER BY notu DESC;",
     "DESC azalan sıralama yapar."),
    ("sql-count", "toplama", "Öğrenci sayısı",
     "students tablosundaki öğrenci sayısını veren SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali', 85), (2, 'Ayşe', 92), (3, 'Mehmet', 70);",
     "SELECT COUNT(*) AS ogrenci_sayisi FROM students;",
     "COUNT(*) satır sayısını sayar."),
    ("sql-avg", "toplama", "Not ortalaması",
     "students tablosundaki notların ortalamasını veren SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali', 85), (2, 'Ayşe', 92), (3, 'Mehmet', 70);",
     "SELECT AVG(notu) AS ortalama FROM students;",
     "AVG sayısal sütunun ortalamasını alır."),
    ("sql-group", "gruplama", "Sınıfa göre sayı",
     "students tablosunda her sınıftaki öğrenci sayısını veren SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, sinif TEXT);\nINSERT INTO students VALUES (1, 'Ali', '9A'), (2, 'Ayşe', '9A'), (3, 'Mehmet', '9B');",
     "SELECT sinif, COUNT(*) FROM students GROUP BY sinif;",
     "GROUP BY aynı değerleri gruplar; COUNT her grubu sayar."),
    ("sql-join", "birleştirme", "İki tabloyu birleştir",
     "students ve grades tablolarını id üzerinden birleştirip ad ve notu listeleyen SQL sorgusu yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT);\nCREATE TABLE grades (id INTEGER, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali'), (2, 'Ayşe');\nINSERT INTO grades VALUES (1, 85), (2, 92);",
     "SELECT students.ad, grades.notu FROM students JOIN grades ON students.id = grades.id;",
     "JOIN iki tabloyu ortak sütuna göre eşleştirir."),
    ("sql-update", "güncelleme", "Notu güncelle",
     "students tablosunda Ali'nin notunu 90 yapan SQL ifadesi yaz.",
     "CREATE TABLE students (id INTEGER, ad TEXT, notu INTEGER);\nINSERT INTO students VALUES (1, 'Ali', 85);",
     "UPDATE students SET notu = 90 WHERE ad = 'Ali';",
     "WHERE olmadan tüm satırlar güncellenir; bu yüzden koşul şarttır."),
]

HTML_TASKS = [
    ("html-basit", "html", "Basit sayfa",
     "Başlık, paragraf ve bağlantı içeren basit bir HTML sayfası yaz.",
     '<!DOCTYPE html>\n<html lang="tr">\n<head>\n  <meta charset="UTF-8">\n  <title>İlk Sayfa</title>\n</head>\n<body>\n  <h1>Merhaba</h1>\n  <p>Bu benim ilk sayfam.</p>\n  <a href="https://example.com">Bağlantı</a>\n</body>\n</html>',
     "lang=\"tr\" ve charset=\"UTF-8\" Türkçe karakterler için gereklidir."),
    ("html-form", "html", "Form",
     "Ad ve e-posta alanı olan bir HTML formu yaz.",
     '<form action="/kaydet" method="post">\n  <label for="ad">Ad:</label>\n  <input id="ad" name="ad" type="text" required>\n  <label for="eposta">E-posta:</label>\n  <input id="eposta" name="eposta" type="email" required>\n  <button type="submit">Gönder</button>\n</form>',
     "label for ve input id eşleşmesi erişilebilirliği artırır."),
    ("css-kutu", "css", "Kutu biçimlendirme",
     "Bir div için arka plan, iç boşluk ve kenarlık veren CSS yaz.",
     '.kutu {\n  background-color: #f0f4f8;\n  padding: 16px;\n  border: 1px solid #cbd5e1;\n  border-radius: 8px;\n}',
     "padding iç boşluk, border kenarlık, border-radius köşe yuvarlaması verir."),
]

JAVA_TASKS = [
    ("java-merhaba", "java", "Merhaba yazdır",
     "Ekrana Merhaba yazdıran bir Java programı yaz.",
     'public class Main {\n    public static void main(String[] args) {\n        System.out.println("Merhaba!");\n    }\n}',
     "main metodu programın giriş noktasıdır."),
    ("java-topla", "java", "İki sayıyı topla",
     "İki sayıyı toplayıp yazdıran bir Java programı yaz.",
     'public class Main {\n    public static void main(String[] args) {\n        int a = 17;\n        int b = 25;\n        System.out.println(a + b);\n    }\n}',
     "int tam sayı tutar; + operatörü toplar."),
]

STATIC_TASKS = [
    ("c-dongu", "c", "C ile döngü",
     "1'den 5'e kadar sayıları yazdıran C programı yaz.",
     '#include <stdio.h>\n\nint main(void) {\n    for (int i = 1; i <= 5; i++) {\n        printf("%d\\n", i);\n    }\n    return 0;\n}',
     "printf biçimli yazdırır; %d tam sayı yer tutucusudur."),
    ("cpp-vektor", "cpp", "C++ ile vektör toplamı",
     "Bir vektördeki sayıların toplamını bulan C++ programı yaz.",
     '#include <iostream>\n#include <vector>\n\nint main() {\n    std::vector<int> sayilar{4, 8, 15, 16, 23};\n    int toplam = 0;\n    for (int s : sayilar) toplam += s;\n    std::cout << toplam << std::endl;\n    return 0;\n}',
     "Aralık tabanlı for vektör elemanlarını sırayla gezer."),
    ("ts-tip", "typescript", "TypeScript tip tanımı",
     "Ad ve yaş alanları olan bir TypeScript arayüzü ve örnek nesne yaz.",
     'interface Kisi {\n  ad: string;\n  yas: number;\n}\n\nconst kisi: Kisi = { ad: "Zeynep", yas: 26 };\nconsole.log(`${kisi.ad} ${kisi.yas} yaşında.`);',
     "interface nesnenin alan tiplerini tanımlar; derleme sırasında kontrol edilir."),
]


def _python_records():
    records = []
    for family, subtopic, title, prompt, code, note in PY_TASKS:
        output = run_python(code)
        if output is None:
            continue
        answer = _answer(code, output, "python", note)
        records.append(make_record(
            "coding_programming", family,
            [("user", prompt), ("assistant", answer)], subtopic,
            origin="programmatic-executed", verification="executed-python",
            extra={"programming_language": "python", "executed": True},
        ))
    for family, subtopic, prompt, code in OUTPUT_TASKS:
        output = run_python(code)
        if output is None:
            continue
        answer = f"Kodun çıktısı:\n```\n{output}\n```"
        records.append(make_record(
            "coding_programming", family,
            [("user", prompt), ("assistant", answer)], subtopic,
            origin="programmatic-executed", verification="executed-python",
            extra={"programming_language": "python", "executed": True},
        ))
    return records


def _js_records():
    records = []
    for family, subtopic, title, prompt, code, note in JS_TASKS:
        output = run_node(code)
        if output is None:
            continue
        answer = _answer(code, output, "javascript", note)
        records.append(make_record(
            "coding_programming", family,
            [("user", prompt), ("assistant", answer)], subtopic,
            origin="programmatic-executed", verification="executed-node",
            extra={"programming_language": "javascript", "executed": True},
        ))
    return records


def _sql_records():
    records = []
    for family, subtopic, title, prompt, schema, query, note in SQL_TASKS:
        output = run_sql(schema, query)
        if output is None:
            continue
        answer = _answer(query, output, "sql", note)
        records.append(make_record(
            "coding_programming", family,
            [("user", prompt), ("assistant", answer)], subtopic,
            origin="programmatic-executed", verification="executed-sqlite",
            extra={"programming_language": "sql", "executed": True},
        ))
    return records


def _java_records():
    if not shutil.which("javac"):
        return []
    records = []
    for family, subtopic, title, prompt, code, note in JAVA_TASKS:
        result = compile_java(code)
        if result is None:
            continue
        answer = _answer(code, result, "java", note)
        records.append(make_record(
            "coding_programming", family,
            [("user", prompt), ("assistant", answer)], subtopic,
            origin="programmatic-executed", verification="compiled-javac",
            extra={"programming_language": "java", "executed": True},
        ))
    return records


def _static_records():
    records = []
    for family, language, title, prompt, code, note in HTML_TASKS + STATIC_TASKS:
        answer = _answer(code, None, language, note)
        records.append(make_record(
            "coding_programming", family,
            [("user", prompt), ("assistant", answer)], title,
            origin="authored-static", verification="static-review",
            extra={"programming_language": language, "executed": False},
        ))
    return records


def build() -> list:
    # Short explanations for several languages; all mark their true check.
    return (_python_records() + _js_records() + _sql_records()
            + _java_records() + _static_records())


if __name__ == "__main__":
    rows = build()
    print(len(rows), sum(r["tokens"] for r in rows))
    from collections import Counter
    print(Counter(r["verification"] for r in rows))
