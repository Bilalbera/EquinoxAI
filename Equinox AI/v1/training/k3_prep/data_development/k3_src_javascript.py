# -*- coding: utf-8 -*-
"""K3 staging — JavaScript programlama (20 belge)."""

DOCS = [
    {"title": "Çift sayıların toplamı", "expect": "12\n", "messages": [
        ("user", "Bir dizideki yalnızca çift sayıların toplamını veren fonksiyon yaz."),
        ("assistant", "```javascript\nconst cift = (a) => a.filter(x => x % 2 === 0).reduce((s, x) => s + x, 0);\nconsole.log(cift([1, 2, 3, 4, 5, 6]));\n```\nÇiftler seçilip toplanır; çıktı 12."),
    ]},
    {"title": "Diziyi ters çevirme", "expect": "[3,2,1]\n", "messages": [
        ("user", "Bir diziyi tersine çeviren fonksiyon yaz."),
        ("assistant", "```javascript\nconst ters = (a) => [...a].reverse();\nconsole.log(JSON.stringify(ters([1, 2, 3])));\n```\nYayılım kopya oluşturur; çıktı `[3,2,1]`."),
    ]},
    {"title": "Palindrom kontrolü", "expect": "true\n", "messages": [
        ("user", "Bir kelimenin palindrom olup olmadığını kontrol eden fonksiyon yaz."),
        ("assistant", "```javascript\nconst palindrom = (k) => {\n  const t = k.toLowerCase().replace(/\\s/g, \"\");\n  return t === [...t].reverse().join(\"\");\n};\nconsole.log(palindrom(\"kayak\"));\n```\nTers karşılaştırma yapılır; çıktı `true`."),
    ]},
    {"title": "Fibonacci", "expect": "[0,1,1,2,3,5,8]\n", "messages": [
        ("user", "İlk n Fibonacci sayısını dizi olarak döndüren fonksiyon yaz."),
        ("assistant", "```javascript\nconst fib = (n) => {\n  const d = [0, 1];\n  while (d.length < n) d.push(d.at(-1) + d.at(-2));\n  return d.slice(0, n);\n};\nconsole.log(JSON.stringify(fib(7)));\n```\n`at(-1)` son elemanı verir; çıktı `[0,1,1,2,3,5,8]`."),
    ]},
    {"title": "Asal sayı kontrolü", "expect": "true\n", "messages": [
        ("user", "Bir sayının asal olup olmadığını kontrol eden fonksiyon yaz."),
        ("assistant", "```javascript\nconst asal = (n) => {\n  if (n < 2) return false;\n  for (let i = 2; i * i <= n; i++) if (n % i === 0) return false;\n  return true;\n};\nconsole.log(asal(29));\n```\nBölenler karekök sınırına kadar denenir; çıktı `true`."),
    ]},
    {"title": "Faktöriyel", "expect": "120\n", "messages": [
        ("user", "Verilen sayının faktöriyelini hesaplayan fonksiyon yaz."),
        ("assistant", "```javascript\nconst fakt = (n) => {\n  let s = 1;\n  for (let i = 2; i <= n; i++) s *= i;\n  return s;\n};\nconsole.log(fakt(5));\n```\n2'den n'e kadar çarpılır; 5! = 120."),
    ]},
    {"title": "Kelime frekansı", "expect": "{ elma: 2, armut: 1 }\n", "messages": [
        ("user", "Bir cümledeki kelimelerin kaç kez geçtiğini nesne olarak döndüren kod yaz."),
        ("assistant", "```javascript\nconst frekans = (m) => m.split(\" \").reduce((s, k) => (s[k] = (s[k] || 0) + 1, s), {});\nconsole.log(frekans(\"elma armut elma\"));\n```\n`reduce` sayacı kurar; çıktı `{ elma: 2, armut: 1 }`."),
    ]},
    {"title": "Nesneyi değere göre sıralama", "expect": "[[\"a\",5],[\"b\",2]]\n", "messages": [
        ("user", "Bir nesneyi değerlerine göre büyükten küçüğe sıralayan kod yaz."),
        ("assistant", "```javascript\nconst s = Object.entries({ a: 5, b: 2 }).sort((x, y) => y[1] - x[1]);\nconsole.log(JSON.stringify(s));\n```\n`entries` çiftleri üretir; çıktı `[[\"a\",5],[\"b\",2]]`."),
    ]},
    {"title": "Diziyi düzleştirme", "expect": "[1,2,3,4]\n", "messages": [
        ("user", "İç içe bir diziyi tek seviyeye indiren kod yaz."),
        ("assistant", "```javascript\nconst duz = (a) => a.flat();\nconsole.log(JSON.stringify(duz([[1, 2], [3, 4]])));\n```\n`flat` bir seviye açar; çıktı `[1,2,3,4]`."),
    ]},
    {"title": "EBOB", "expect": "6\n", "messages": [
        ("user", "İki sayının en büyük ortak bölenini hesaplayan fonksiyon yaz."),
        ("assistant", "```javascript\nconst ebob = (a, b) => b === 0 ? a : ebob(b, a % b);\nconsole.log(ebob(18, 24));\n```\nEuclid algoritması özyinelemeli uygulanır; çıktı 6."),
    ]},
    {"title": "Santigrat-Fahrenheit", "expect": "77\n", "messages": [
        ("user", "Santigrat değerini Fahrenheit'a çeviren fonksiyon yaz."),
        ("assistant", "```javascript\nconst f = (c) => c * 9 / 5 + 32;\nconsole.log(f(25));\n```\nF = C × 9/5 + 32; çıktı 77."),
    ]},
    {"title": "Anagram kontrolü", "expect": "true\n", "messages": [
        ("user", "İki kelimenin anagram olup olmadığını kontrol eden fonksiyon yaz."),
        ("assistant", "```javascript\nconst anagram = (a, b) => {\n  const s = (x) => [...x.toLowerCase()].sort().join(\"\");\n  return s(a) === s(b);\n};\nconsole.log(anagram(\"kita\", \"atki\"));\n```\nHarfler sıralanıp karşılaştırılır; çıktı `true`."),
    ]},
    {"title": "İkili arama", "expect": "3\n", "messages": [
        ("user", "Sıralı bir dizide ikili arama yapan fonksiyon yaz."),
        ("assistant", "```javascript\nconst ara = (a, h) => {\n  let l = 0, r = a.length - 1;\n  while (l <= r) {\n    const m = (l + r) >> 1;\n    if (a[m] === h) return m;\n    a[m] < h ? l = m + 1 : r = m - 1;\n  }\n  return -1;\n};\nconsole.log(ara([1, 3, 5, 7, 9], 7));\n```\nAralık yarıya iner; çıktı 3."),
    ]},
    {"title": "FizzBuzz", "expect": "1\n2\nFizz\n4\nBuzz\n", "messages": [
        ("user", "1'den 5'e kadar FizzBuzz yazdıran kodu yaz."),
        ("assistant", "```javascript\nfor (let i = 1; i <= 5; i++) console.log(i % 3 === 0 ? \"Fizz\" : i % 5 === 0 ? \"Buzz\" : i);\n```\n3'ün katı `Fizz`, 5'in katı `Buzz`; çıktı 1, 2, Fizz, 4, Buzz."),
    ]},
    {"title": "Matris transpozu", "expect": "[[1,3],[2,4]]\n", "messages": [
        ("user", "Bir matrisin transpozunu alan kod yaz."),
        ("assistant", "```javascript\nconst m = [[1, 2], [3, 4]];\nconst t = m[0].map((_, i) => m.map(s => s[i]));\nconsole.log(JSON.stringify(t));\n```\nSütunlar satır olarak kurulur; çıktı `[[1,3],[2,4]]`."),
    ]},
    {"title": "Kelime sayısı", "expect": "4\n", "messages": [
        ("user", "Bir metindeki kelime sayısını bulan kod yaz."),
        ("assistant", "```javascript\nconst say = (m) => m.trim().split(/\\s+/).length;\nconsole.log(say(\"bugün hava çok güzel\"));\n```\nBoşluklar düzenlenir; dört kelime vardır."),
    ]},
    {"title": "Tekrarları silme", "expect": "[1,2,3,4]\n", "messages": [
        ("user", "Bir dizideki tekrarları sırayı koruyarak silen kod yaz."),
        ("assistant", "```javascript\nconst tek = (a) => [...new Set(a)];\nconsole.log(JSON.stringify(tek([1, 2, 2, 3, 1, 4])));\n```\n`Set` benzersiz değerleri sırayla tutar; çıktı `[1,2,3,4]`."),
    ]},
    {"title": "Banka hesabı sınıfı", "expect": "150\n", "messages": [
        ("user", "Para yatırma yapan basit bir banka hesabı sınıfı yaz."),
        ("assistant", "```javascript\nclass Hesap {\n  constructor(b = 0) { this.bakiye = b; }\n  yatir(m) { this.bakiye += m; }\n}\nconst h = new Hesap(100);\nh.yatir(50);\nconsole.log(h.bakiye);\n```\nBakiye alanında tutulur; çıktı 150."),
    ]},
    {"title": "Güvenli JSON çözme", "expect": "gecersiz\n", "messages": [
        ("user", "Geçersiz JSON metnini güvenli biçimde çözen kod yaz."),
        ("assistant", "```javascript\nconst coz = (m) => {\n  try { return JSON.parse(m); }\n  catch { return \"gecersiz\"; }\n};\nconsole.log(coz(\"abc\"));\n```\nHata yakalanıp güvenli değer döner; çıktı `gecersiz`."),
    ]},
    {"title": "map-filter-reduce", "expect": "[16]\n", "messages": [
        ("user", "Bir dizideki sayıların karesini alıp yalnızca 10'dan büyük olanları dizi olarak döndüren kod yaz."),
        ("assistant", "```javascript\nconst s = [1, 2, 3, 4].map(x => x * x).filter(x => x > 10);\nconsole.log(JSON.stringify(s));\n```\nKarelerden 10'dan büyük olan yalnızca 16'dır."),
    ]},
]
