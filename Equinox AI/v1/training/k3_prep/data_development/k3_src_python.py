# -*- coding: utf-8 -*-
"""K3 staging — Python programlama (20 belge)."""

DOCS = [
    {"title": "Çift sayıların toplamı", "expect": "12\n", "messages": [
        ("user", "Bir listedeki yalnızca çift sayıların toplamını veren bir fonksiyon yaz."),
        ("assistant", "```python\ndef cift_toplam(a):\n    return sum(x for x in a if x % 2 == 0)\nprint(cift_toplam([1, 2, 3, 4, 5, 6]))\n```\nÇiftler toplanır; çıktı 12."),
    ]},
    {"title": "Listeyi ters çevirme", "expect": "[3, 2, 1]\n", "messages": [
        ("user", "Bir listeyi tersine çeviren fonksiyon yaz."),
        ("assistant", "```python\ndef ters(a):\n    return a[::-1]\nprint(ters([1, 2, 3]))\n```\nDilim kopyayı ters çevirir; çıktı `[3, 2, 1]` olur."),
    ]},
    {"title": "Palindrom kontrolü", "expect": "True\n", "messages": [
        ("user", "Bir kelimenin palindrom olup olmadığını kontrol eden fonksiyon yaz."),
        ("assistant", "```python\ndef palindrom(s):\n    s = s.lower().replace(\" \", \"\")\n    return s == s[::-1]\nprint(palindrom(\"kayak\"))\n```\nBoşluklar silinip metin tersiyle karşılaştırılır; sonuç `True`."),
    ]},
    {"title": "Fibonacci", "expect": "[0, 1, 1, 2, 3, 5, 8]\n", "messages": [
        ("user", "İlk n Fibonacci sayısını liste olarak döndüren fonksiyon yaz."),
        ("assistant", "```python\ndef fibonacci(n):\n    d = [0, 1]\n    while len(d) < n:\n        d.append(d[-1] + d[-2])\n    return d[:n]\nprint(fibonacci(7))\n```\nSon iki sayı toplanarak dizi büyütülür; çıktı `[0, 1, 1, 2, 3, 5, 8]`."),
    ]},
    {"title": "Asal sayı kontrolü", "expect": "True\n", "messages": [
        ("user", "Bir sayının asal olup olmadığını kontrol eden fonksiyon yaz."),
        ("assistant", "```python\ndef asal(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\nprint(asal(29))\n```\nKarekök sınırına kadar denenir; 29 için `True`."),
    ]},
    {"title": "Faktöriyel", "expect": "120\n", "messages": [
        ("user", "Verilen bir sayının faktöriyelini hesaplayan fonksiyon yaz."),
        ("assistant", "```python\ndef faktoriyel(n):\n    sonuc = 1\n    for i in range(2, n + 1):\n        sonuc *= i\n    return sonuc\nprint(faktoriyel(5))\n```\n2'den n'e kadar çarpılır; 5! = 120."),
    ]},
    {"title": "Kelime frekansı", "expect": "{'elma': 2, 'armut': 1}\n", "messages": [
        ("user", "Bir cümledeki kelimelerin kaç kez geçtiğini sözlük olarak döndüren kod yaz."),
        ("assistant", "```python\ndef frekans(metin):\n    sayac = {}\n    for k in metin.split():\n        sayac[k] = sayac.get(k, 0) + 1\n    return sayac\nprint(frekans(\"elma armut elma\"))\n```\n`get` ilk karşılaşmada 0 varsayar; çıktı `{'elma': 2, 'armut': 1}`."),
    ]},
    {"title": "Sözlüğü değere göre sıralama", "expect": "[('a', 5), ('b', 2)]\n", "messages": [
        ("user", "Bir sözlüğü değerlerine göre büyükten küçüğe sıralayan kod yaz."),
        ("assistant", "```python\nveri = {\"a\": 5, \"b\": 2}\nprint(sorted(veri.items(), key=lambda x: x[1], reverse=True))\n```\nAnahtar ikinci elemandır ve sıralama terstir; çıktı `[('a', 5), ('b', 2)]`."),
    ]},
    {"title": "İç içe listeyi düzleştirme", "expect": "[1, 2, 3, 4]\n", "messages": [
        ("user", "İç içe bir listeyi tek seviyeye indiren fonksiyon yaz."),
        ("assistant", "```python\ndef duzlestir(a):\n    return [x for alt in a for x in alt]\nprint(duzlestir([[1, 2], [3, 4]]))\n```\nKavrayış her alt listeyi sırayla açar; çıktı `[1, 2, 3, 4]`."),
    ]},
    {"title": "EBOB", "expect": "6\n", "messages": [
        ("user", "İki sayının en büyük ortak bölenini hesaplayan fonksiyon yaz."),
        ("assistant", "```python\nimport math\nprint(math.gcd(18, 24))\n```\n`math.gcd` Euclid algoritmasını kullanır; çıktı 6'dır."),
    ]},
    {"title": "Santigrat-Fahrenheit", "expect": "77.0\n", "messages": [
        ("user", "Santigrat değerini Fahrenheit'a çeviren fonksiyon yaz."),
        ("assistant", "```python\ndef fahrenheit(c):\n    return c * 9 / 5 + 32\nprint(fahrenheit(25))\n```\nF = C × 9/5 + 32; 25 °C için çıktı 77.0."),
    ]},
    {"title": "Anagram kontrolü", "expect": "True\n", "messages": [
        ("user", "İki kelimenin anagram olup olmadığını kontrol eden fonksiyon yaz."),
        ("assistant", "```python\ndef anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())\nprint(anagram(\"kita\", \"atki\"))\n```\nHarfler sıralanıp karşılaştırılır; sonuç `True`."),
    ]},
    {"title": "İkili arama", "expect": "3\n", "messages": [
        ("user", "Sıralı bir listede ikili arama yapan fonksiyon yaz."),
        ("assistant", "```python\nimport bisect\na = [1, 3, 5, 7, 9]\nprint(bisect.bisect_left(a, 7))\n```\n`bisect_left` ikili arama yapar; 7 değeri 3. indekstedir."),
    ]},
    {"title": "FizzBuzz", "expect": "1\n2\nFizz\n4\nBuzz\n", "messages": [
        ("user", "1'den 5'e kadar FizzBuzz yazdıran kodu yaz."),
        ("assistant", "```python\nfor i in range(1, 6):\n    if i % 3 == 0:\n        print(\"Fizz\")\n    elif i % 5 == 0:\n        print(\"Buzz\")\n    else:\n        print(i)\n```\n3'ün katı `Fizz`, 5'in katı `Buzz`; çıktı 1, 2, Fizz, 4, Buzz."),
    ]},
    {"title": "Matris transpozu", "expect": "[[1, 3], [2, 4]]\n", "messages": [
        ("user", "Bir matrisin transpozunu alan kod yaz."),
        ("assistant", "```python\nm = [[1, 2], [3, 4]]\nprint([list(s) for s in zip(*m)])\n```\n`zip(*m)` satırları sütuna çevirir; çıktı `[[1, 3], [2, 4]]`."),
    ]},
    {"title": "Kelime sayısı", "expect": "4\n", "messages": [
        ("user", "Bir metindeki kelime sayısını bulan kod yaz."),
        ("assistant", "```python\ndef kelime_sayisi(m):\n    return len(m.split())\nprint(kelime_sayisi(\"bugün hava çok güzel\"))\n```\n`split` boşluklara göre böler; dört kelime vardır."),
    ]},
    {"title": "Tekrarları silme", "expect": "[1, 2, 3, 4]\n", "messages": [
        ("user", "Bir listedeki tekrarları sırayı koruyarak silen kod yaz."),
        ("assistant", "```python\ndef tekrarsiz(a):\n    return list(dict.fromkeys(a))\nprint(tekrarsiz([1, 2, 2, 3, 1, 4]))\n```\nSözlük anahtarları sırayı korur; çıktı `[1, 2, 3, 4]`."),
    ]},
    {"title": "Banka hesabı sınıfı", "expect": "150\n", "messages": [
        ("user", "Para yatırma yapan basit bir banka hesabı sınıfı yaz."),
        ("assistant", "```python\nclass Hesap:\n    def __init__(self, bakiye=0):\n        self.bakiye = bakiye\n    def yatir(self, miktar):\n        self.bakiye += miktar\nh = Hesap(100)\nh.yatir(50)\nprint(h.bakiye)\n```\nBakiye alanında tutulur; çıktı 150."),
    ]},
    {"title": "Güvenli sayı çevirme", "expect": "gecersiz\n", "messages": [
        ("user", "Kullanıcı girdisini sayıya çevirirken hatayı yakalayan kod yaz."),
        ("assistant", "```python\ndef cevir(m):\n    try:\n        return int(m)\n    except ValueError:\n        return \"gecersiz\"\nprint(cevir(\"abc\"))\n```\nHata yakalanıp güvenli değer döner; çıktı `gecersiz`."),
    ]},
    {"title": "İndeksli listeleme", "expect": "0: a\n1: b\n", "messages": [
        ("user", "Bir listeyi indeksleriyle birlikte yazdıran kod yaz."),
        ("assistant", "```python\nfor i, h in enumerate([\"a\", \"b\"]):\n    print(f\"{i}: {h}\")\n```\n`enumerate` indeks ve elemanı birlikte verir; çıktı `0: a` ve `1: b`."),
    ]},
]
