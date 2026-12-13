#!/usr/bin/env python3
"""Genişletme — kodlama kategorisi (10 dil, çalıştırılarak doğrulanan örnekler).

Python, JavaScript, SQL ve Java örnekleri gerçekten çalıştırılır/derlenir;
C, C++, TypeScript, HTML ve CSS örnekleri statik olarak elle denetlenir ve
``verification`` alanında ayrı etiketlenir. Hiçbir örnek çalıştırılmadan
"executed" sayılmaz.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from common import ntok

SOURCE = "EquinoxAI V5 expanded (proje içi özgün içerik)"
LICENSE = "project-authored"

RECORDS = []


def _add(turns, family, subtopic, verification, origin="authored", language="tr"):
    from common import make_record
    record = make_record(
        "coding_programming", family, turns, subtopic,
        origin=origin, verification=verification, language=language,
        source=SOURCE, license=LICENSE, prefix="v5x")
    RECORDS.append(record)
    return record


def _exec_python(code: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.py"
        path.write_text(code, encoding="utf-8")
        proc = subprocess.run([sys.executable, "-X", "utf8", str(path)],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=60, cwd=tmp)
    if proc.returncode != 0:
        raise RuntimeError(f"Python örneği çalışmadı: {code[:80]}\n{proc.stderr}")
    return proc.stdout.rstrip("\n")


def _exec_node(code: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.js"
        path.write_text(code, encoding="utf-8")
        proc = subprocess.run(["node", str(path)], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60, cwd=tmp)
    if proc.returncode != 0:
        return None
    return proc.stdout.rstrip("\n")


def _compile_java(code: str, class_name: str = "Main") -> str | None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{class_name}.java"
        path.write_text(code, encoding="utf-8")
        proc = subprocess.run(["javac", str(path)], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120, cwd=tmp)
        if proc.returncode != 0:
            return None
        run = subprocess.run(["java", "-cp", tmp, class_name], capture_output=True,
                             text=True, encoding="utf-8", errors="replace",
                             timeout=120, cwd=tmp)
        if run.returncode != 0:
            return None
        return run.stdout.rstrip("\n")


def _exec_sqlite(sql: str) -> str | None:
    import sqlite3
    try:
        conn = sqlite3.connect(":memory:")
        conn.executescript(sql)
        rows = conn.execute("SELECT * FROM sonuc").fetchall()
        conn.close()
    except Exception:
        return None
    return "\n".join(" | ".join(str(v) for v in row) for row in rows)


PYTHON_SNIPPETS = [
    ("sayıların toplamı",
     "Bir listedeki çift sayıların toplamını döndüren fonksiyon yaz ve 1 ile 20 "
     "arasındaki sayılarla dene.",
     """def cift_toplam(degerler):
    toplam = 0
    for deger in degerler:
        if deger % 2 == 0:
            toplam += deger
    return toplam


print(cift_toplam(range(1, 21)))
""",
     "Python'da döngü ve koşul kullanır. `range(1, 21)` 1 ile 20 arasındaki "
     "sayıları verir; çift olanlar toplanır."),
    ("kelime sayacı",
     "Bir metindeki her kelimenin kaç kez geçtiğini sözlükte tutan kodu yaz.",
     """metin = "kitap kalem kitap defter kitap"
sayac = {}
for kelime in metin.split():
    sayac[kelime] = sayac.get(kelime, 0) + 1
for kelime in sorted(sayac):
    print(kelime, sayac[kelime])
""",
     "`dict.get` anahtar yoksa 0 döndürür. `sorted` çıktıyı alfabetik yapar, "
     "böylece sonuç her çalıştırmada aynı sırada olur."),
    ("asal sayı kontrolü",
     "Bir sayının asal olup olmadığını söyleyen fonksiyonu yaz ve 97 ile 100 için dene.",
     """def asal_mi(sayi):
    if sayi < 2:
        return False
    bolen = 2
    while bolen * bolen <= sayi:
        if sayi % bolen == 0:
            return False
        bolen += 1
    return True


for deger in (97, 100):
    print(deger, asal_mi(deger))
""",
     "Karekök kadar bölen denemek yeterlidir: daha büyük bir bölen varsa "
     "eşi daha küçüktür ve o zaten denenmiştir."),
    ("liste ters çevirme",
     "Bir listeyi yeni liste oluşturmadan tersine çevirip yazdır.",
     """sayilar = [3, 8, 15, 22, 31]
sol = 0
sag = len(sayilar) - 1
while sol < sag:
    sayilar[sol], sayilar[sag] = sayilar[sag], sayilar[sol]
    sol += 1
    sag -= 1
print(sayilar)
""",
     "İki uçtaki elemanlar yer değiştirir. Döngü ortada durur, bu yüzden "
     "tek sayıda eleman sorun çıkarmaz."),
    ("sözlük birleştirme",
     "İki sözlüğü, ikinci sözlükteki değerler öncelikli olacak şekilde birleştir.",
     """ilk = {"a": 1, "b": 2}
ikinci = {"b": 20, "c": 30}
birlesik = {**ilk, **ikinci}
print(birlesik)
""",
     "`**` açılımı soldan sağa uygulanır; sonra gelen anahtar öncekini ezer."),
    ("metin temizleme",
     "Bir metindeki fazla boşlukları tek boşluğa indirip baştaki ve sondaki "
     "boşlukları at.",
     """metin = "   Merhaba    dünya,   nasılsın?  "
temiz = " ".join(metin.split())
print(repr(temiz))
""",
     "`str.split()` boşluklardan böler, `join` tek boşlukla birleştirir. "
     "Bu, girinti korunmayan düz metinler için doğru yoldur."),
    ("hata yakalama",
     "Kullanıcıdan sayı isteyen ama geçersiz girişte programı durdurmayan kodu yaz.",
     """girdiler = ["12", "abc", "7"]
toplam = 0
for girdi in girdiler:
    try:
        toplam += int(girdi)
    except ValueError:
        print(f"Atlandı: {girdi}")
print("Toplam", toplam)
""",
     "`int` geçersiz metinde `ValueError` verir. Yakalamak programı "
     "durdurmaz ve geçerli değerler işlenir."),
    ("dosya yazma",
     "Bir listeyi satır satır metin dosyasına yazıp geri oku.",
     """from pathlib import Path
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    yol = Path(tmp) / "notlar.txt"
    yol.write_text("bir\\niki\\nüç\\n", encoding="utf-8")
    satirlar = yol.read_text(encoding="utf-8").splitlines()
    print(satirlar)
""",
     "`encoding=\"utf-8\"` Türkçe karakterleri korur. Windows'ta varsayılan "
     "kodlama değişebildiği için kodlama her zaman açıkça verilmelidir."),
    ("sınıf ve kalıtım",
     "Basit bir `Hayvan` sınıfı ve ondan türeyen `Kedi` sınıfı yaz.",
     """class Hayvan:
    def __init__(self, ad):
        self.ad = ad

    def ses(self):
        return "..."


class Kedi(Hayvan):
    def ses(self):
        return "miyav"


kedi = Kedi("Pamuk")
print(kedi.ad, kedi.ses())
print(isinstance(kedi, Hayvan))
""",
     "Alt sınıf üst sınıfın `ses` metodunu geçersiz kılar. `isinstance` "
     "kalıtım zincirini de doğru sayar."),
    ("jeneratör",
     "Sonsuz Fibonacci dizisinden ilk 10 değeri üreten kodu yaz.",
     """def fibonacci():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b


seri = fibonacci()
print([next(seri) for _ in range(10)])
""",
     "`yield` değeri tek tek üretir; tüm dizi belleğe alınmaz. "
     "`next` her çağrıda sıradaki değeri verir."),
    ("sayı tabanı dönüşümü",
     "10 tabanındaki 2026 sayısını ikilik tabana çevir ve sonucu yazdır.",
     """sayi = 2026
print(bin(sayi), bin(sayi)[2:])
""",
     "`bin` başına `0b` ekler. `[2:]` dilimi yalnızca rakamları bırakır."),
    ("sıralama anahtarı",
     "Kayıtları önce puana göre büyükten küçüğe, eşit puanda ada göre sırala.",
     """kayitlar = [
    {"ad": "Zeynep", "puan": 80},
    {"ad": "Ali", "puan": 95},
    {"ad": "Burak", "puan": 80},
]
sirali = sorted(kayitlar, key=lambda k: (-k["puan"], k["ad"]))
for k in sirali:
    print(k["ad"], k["puan"])
""",
     "Anahtar demeti önce negatif puanı, sonra adı kullanır. Eksi işareti "
     "tek bir alanı ters çevirmenin en kısa yoludur."),
]

JS_SNIPPETS = [
    ("dizi toplamı",
     "JavaScript'te bir sayı dizisinin toplamını `reduce` ile bul.",
     """const sayilar = [4, 9, 13, 21];
const toplam = sayilar.reduce((acc, deger) => acc + deger, 0);
console.log(toplam);
"""),
    ("metin şablonu",
     "Bir nesnedeki ad ve yaş bilgisini şablon dizesiyle yazdır.",
     """const kisi = { ad: "Elif", yas: 29 };
console.log(`${kisi.ad} ${kisi.yas} yaşında.`);
"""),
    ("nesne döngüsü",
     "Bir nesnenin anahtar ve değerlerini `Object.entries` ile yazdır.",
     """const stok = { kalem: 12, defter: 5 };
for (const [ad, adet] of Object.entries(stok)) {
  console.log(`${ad}: ${adet}`);
}
"""),
    ("zamanlayıcı",
     "Bir işlemi 100 milisaniye sonra çalıştırıp sonucu yazdır.",
     """setTimeout(() => {
  console.log("Gecikmeli mesaj");
}, 100);
"""),
    ("dizi filtreleme",
     "Sayı dizisinden 10'dan büyük olanları seç ve iki katını al.",
     """const sayilar = [3, 12, 7, 25, 10];
const sonuc = sayilar.filter((n) => n > 10).map((n) => n * 2);
console.log(sonuc.join(","));
"""),
]

SQL_SNIPPETS = [
    ("gruplama",
     "Bir satış tablosunda her ürünün toplam adedini grupla ve sonucu yazdır.",
     """CREATE TABLE satis (urun TEXT, adet INTEGER);
INSERT INTO satis VALUES ('kalem', 4), ('defter', 2), ('kalem', 6);
CREATE TABLE sonuc AS
SELECT urun, SUM(adet) AS toplam
FROM satis
GROUP BY urun
ORDER BY urun;
"""),
    ("birleştirme",
     "İki tabloyu ortak kimlik üzerinden birleştirip müşteri adıyla siparişi listele.",
     """CREATE TABLE musteri (id INTEGER, ad TEXT);
CREATE TABLE siparis (id INTEGER, musteri_id INTEGER, tutar INTEGER);
INSERT INTO musteri VALUES (1, 'Ayşe'), (2, 'Mehmet');
INSERT INTO siparis VALUES (10, 1, 250), (11, 2, 400);
CREATE TABLE sonuc AS
SELECT musteri.ad, siparis.tutar
FROM siparis
JOIN musteri ON musteri.id = siparis.musteri_id
ORDER BY siparis.tutar DESC;
"""),
    ("koşullu sayım",
     "Bir tabloda 100'den büyük ve küçük tutarların sayısını tek sorguda bul.",
     """CREATE TABLE odeme (tutar INTEGER);
INSERT INTO odeme VALUES (50), (150), (200), (80);
CREATE TABLE sonuc AS
SELECT SUM(CASE WHEN tutar > 100 THEN 1 ELSE 0 END) AS buyuk,
       SUM(CASE WHEN tutar <= 100 THEN 1 ELSE 0 END) AS kucuk
FROM odeme;
"""),
]

JAVA_SNIPPETS = [
    ("dizi ortalaması",
     "Java'da bir tam sayı dizisinin ortalamasını hesapla.",
     """public class Main {
    public static void main(String[] args) {
        int[] degerler = {4, 8, 15, 16, 23, 42};
        int toplam = 0;
        for (int deger : degerler) {
            toplam += deger;
        }
        System.out.println((double) toplam / degerler.length);
    }
}
"""),
    ("metin ters çevirme",
     "Java'da `StringBuilder` ile bir metni ters çevir.",
     """public class Main {
    public static void main(String[] args) {
        String metin = "Equinox";
        String ters = new StringBuilder(metin).reverse().toString();
        System.out.println(ters);
    }
}
"""),
    ("sınıf ve metot",
     "Java'da alanı olan bir sınıf ve onu kullanan bir metot yaz.",
     """public class Main {
    static int kare(int x) {
        return x * x;
    }

    public static void main(String[] args) {
        System.out.println(kare(12));
    }
}
"""),
]

STATIC_SNIPPETS = [
    ("C", "C dilinde iki sayının en büyük ortak bölenini bul.",
     """#include <stdio.h>

int ebob(int a, int b) {
    while (b != 0) {
        int gecici = b;
        b = a % b;
        a = gecici;
    }
    return a;
}

int main(void) {
    printf("%d\\n", ebob(84, 36));
    return 0;
}
""",
     "Öklid algoritması kalanı alır. `printf` sonunda satır sonu gerekir, "
     "aksi hâlde çıktı terminal satırıyla birleşir. Beklenen çıktı: 12."),
    ("C++", "C++ dilinde bir vektördeki en büyük ve en küçük değeri bul.",
     """#include <iostream>
#include <vector>
#include <algorithm>

int main() {
    std::vector<int> degerler{7, 2, 19, 4};
    auto [en_kucuk, en_buyuk] = std::minmax_element(degerler.begin(), degerler.end());
    std::cout << *en_kucuk << " " << *en_buyuk << std::endl;
    return 0;
}
""",
     "`minmax_element` iki yineleyici döndürür; yapısal bağlama ile ayrılır. "
     "Beklenen çıktı: 2 19."),
    ("TypeScript", "TypeScript'te tipli bir sözlük ve toplam hesaplayan fonksiyon yaz.",
     """interface Kalem {
  ad: string;
  adet: number;
}

function toplam(kalemler: Kalem[]): number {
  return kalemler.reduce((acc, kalem) => acc + kalem.adet, 0);
}

const liste: Kalem[] = [{ ad: "kalem", adet: 3 }, { ad: "defter", adet: 2 }];
console.log(toplam(liste));
""",
     "`interface` derleme sırasında tip denetimi sağlar, çalışma zamanında "
     "kod üretmez. Beklenen çıktı: 5."),
    ("HTML", "HTML'de erişilebilir bir iletişim formu iskeleti yaz.",
     """<!DOCTYPE html>
<html lang="tr">
  <head>
    <meta charset="utf-8">
    <title>İletişim</title>
  </head>
  <body>
    <main>
      <h1>İletişim</h1>
      <form action="/gonder" method="post">
        <label for="ad">Adınız</label>
        <input id="ad" name="ad" type="text" required>
        <label for="eposta">E-posta</label>
        <input id="eposta" name="eposta" type="email" required>
        <button type="submit">Gönder</button>
      </form>
    </main>
  </body>
</html>
""",
     "Her `input` için `label` ve `for`/`id` eşleşmesi gerekir. `lang` "
     "özniteliği ekran okuyucunun dilini belirler."),
    ("CSS", "CSS'te küçük ekranda tek sütuna düşen iki sütunlu düzen yaz.",
     """* { box-sizing: border-box; }

.kartlar {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
}

.kart {
  padding: 16px;
  border: 1px solid #ccc;
  border-radius: 8px;
}
""",
     "`auto-fit` ve `minmax` birlikte sütun sayısını ekran genişliğine göre "
     "ayarlar; ayrı bir medya sorgusu gerekmez."),
]


def build():
    RECORDS.clear()
    # Python: gerçekten çalıştırılır.
    for name, prompt, code, note in PYTHON_SNIPPETS:
        output = _exec_python(code)
        answer = (f"{note}\n\n```python\n{code}```\n\nÇıktı:\n```\n{output}\n```")
        _add([("user", prompt), ("assistant", answer)],
             family=f"py-{name}", subtopic="python",
             verification="executed-python", origin="programmatic-executed")

    for name, prompt, code in JS_SNIPPETS:
        output = _exec_node(code)
        if output is None:
            continue
        answer = (f"Aşağıdaki JavaScript kodu Node.js ile çalışır.\n\n"
                  f"```javascript\n{code}```\n\nÇıktı:\n```\n{output}\n```")
        _add([("user", prompt), ("assistant", answer)],
             family=f"js-{name}", subtopic="javascript",
             verification="executed-node", origin="programmatic-executed")

    for name, prompt, sql in SQL_SNIPPETS:
        output = _exec_sqlite(sql)
        if output is None:
            continue
        answer = (f"SQLite üzerinde çalışan sorgu:\n\n```sql\n{sql}```\n\n"
                  f"Sonuç:\n```\n{output}\n```")
        _add([("user", prompt), ("assistant", answer)],
             family=f"sql-{name}", subtopic="sql",
             verification="executed-sqlite", origin="programmatic-executed")

    for name, prompt, code in JAVA_SNIPPETS:
        output = _compile_java(code)
        if output is None:
            continue
        answer = (f"`javac` ile derlenen örnek:\n\n```java\n{code}```\n\n"
                  f"Çıktı:\n```\n{output}\n```")
        _add([("user", prompt), ("assistant", answer)],
             family=f"java-{name}", subtopic="java",
             verification="compiled-javac", origin="programmatic-executed")

    for language, prompt, code, note in STATIC_SNIPPETS:
        answer = (f"{note}\n\n```{language.lower()}\n{code}```")
        _add([("user", prompt), ("assistant", answer)],
             family=f"{language.lower()}-static", subtopic=language.lower(),
             verification="static-review", origin="authored-static")

    # Kavram açıklamaları: dil bağımsız ama gerçek bilgi.
    concepts = [
        ("Python'da liste ile demet (tuple) arasındaki fark nedir?",
         "Liste değiştirilebilir, demet değiştirilemez. Liste `[1, 2]`, demet "
         "`(1, 2)` ile yazılır. Demet sözlük anahtarı olabilir ve biraz daha az "
         "bellek kullanır. Sabit bir değer grubunu saklıyorsan demet seç."),
        ("Neden `==` yerine bazen `is` kullanılmamalı?",
         "`==` değerleri karşılaştırır, `is` aynı nesne olup olmadığını sorar. "
         "Küçük tam sayılar ve bazı metinler önbellekten geldiği için `is` "
         "bazen doğru görünür. Bu bir garanti değildir; değer karşılaştırması "
         "için `==` kullan."),
        ("Bir fonksiyonda `return` yazmayı unutursan ne olur?",
         "Fonksiyon `None` döndürür. Hata çıkmaz, bu yüzden sonuç sessizce "
         "yanlış olabilir. Dönüş değeri beklenen her fonksiyonda açıkça "
         "`return` yaz."),
        ("JavaScript'te `var`, `let` ve `const` arasındaki fark nedir?",
         "`var` fonksiyon kapsamlıdır ve yukarı taşınır. `let` blok kapsamlıdır "
         "ve yeniden atanabilir. `const` blok kapsamlıdır ve yeniden atanamaz, "
         "ama nesnenin içeriği değişebilir. Yeni kodda `let` ve `const` yeğlenir."),
        ("SQL'de `WHERE` ile `HAVING` ne zaman kullanılır?",
         "`WHERE` gruplamadan önce satırları süzer. `HAVING` gruplamadan sonra "
         "grupları süzer, bu yüzden `SUM`, `COUNT` gibi toplamlarla birlikte "
         "kullanılır."),
        ("Bir algoritmanın zaman karmaşıklığı neden önemlidir?",
         "Girdi büyüdükçe çalışma süresinin nasıl arttığını gösterir. "
         "O(n log n) sıralama, O(n²) sıralamadan büyük listelerde çok daha "
         "hızlıdır. Karmaşıklık donanımdan bağımsız bir ölçüdür."),
        ("Bellek sızıntısı nedir?",
         "Artık kullanılmayan belleğin serbest bırakılmamasıdır. Python ve "
         "JavaScript'te çöp toplayıcı vardır; yine de kapanışlar veya global "
         "listeler nesneleri canlı tutabilir. Uzun süre çalışan süreçlerde "
         "nesne sayısını izlemek gerekir."),
        ("Kod incelemesinde en çok nelere bakılır?",
         "Adlandırmanın açıklığı, hata durumlarının ele alınması, sınır "
         "değerleri, testlerin gerçekten davranışı ölçmesi ve gereksiz "
         "karmaşıklık. Biçim ayrıntıları otomatik araçlara bırakılabilir."),
        ("Sürüm kontrolünde küçük commit neden daha iyidir?",
         "Tek bir değişikliği geri almak kolaydır ve hata ayıklama daralır. "
         "İnceleme de kısa olur. Her commit tek bir amacı anlatmalıdır."),
        ("Bir hata mesajını okumaya nereden başlamalı?",
         "En sondaki satırdan başla: hata türü ve mesajı oradadır. Sonra "
         "yığın izinde projeye ait ilk satırı bul. Çerçeve kodundaki satırlar "
         "genellikle yalnızca bağlam verir."),
    ]
    for prompt, answer in concepts:
        _add([("user", prompt), ("assistant", answer)],
             family=f"kavram-{prompt[:18]}", subtopic="kavram",
             verification="manual-review")

    return RECORDS


if __name__ == "__main__":
    records = build()
    total = sum(r["tokens"] for r in records)
    print(f"{len(records)} kod kaydı, {total} token")
    for record in records:
        print(f"  {record['verification']:18s} {record['tokens']:5d} "
              f"{record['text'].splitlines()[0][:70]}")
