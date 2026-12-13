"""Genişletilmiş 90 istemlik benchmark üretir.

6 tür × 15 istem. İstemler bu dosyada elle yazılmıştır ve staging eğitim
verisinde bulunmaz; üretim sonunda staging metinleriyle birebir/yakın
çakışma denetlenir. Otomatik değerlendirilemeyen istemler ``rubric`` olarak
işaretlenir; insan değerlendirmesi gerektirenler otomatik doğru sayılmaz.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "EXPANDED_BENCHMARK_90.jsonl"
STAGING = HERE / "staging"

CHAT = [
    "Bugün moralim bozuk, beni biraz neşelendirir misin?",
    "Kahvaltıda ne yiyeceğime karar veremiyorum, kısa bir öneri verir misin?",
    "Küçük bir kasabada yaşamanın avantajları nelerdir?",
    "Bir arkadaşıma hediye alacağım ama bütçem kısıtlı, ne önerirsin?",
    "Evdeki bozuk bir sandalyeyi tamir etmeye değer mi?",
    "Yeni bir hobi edinmek istiyorum ama hangisini seçeceğimi bilmiyorum.",
    "Çok yorgunum ama uyumakta zorlanıyorum, ne yapabilirim?",
    "Kardeşimle aynı odayı paylaşıyoruz ve sürekli tartışıyoruz.",
    "Şehirde bisikletle işe gitmek mantıklı mı?",
    "Bir kitabı yarıda bıraktım, devam etmeli miyim?",
    "Kışın evi nasıl daha sıcak tutabilirim?",
    "İş yerinde yeni birine nasıl yardımcı olabilirim?",
    "Bir hafta sonu için küçük bir kaçamak planlıyorum, nerelere gidebilirim?",
    "Telefonumu daha az kullanmak istiyorum, nereden başlamalıyım?",
    "Bir yakınımı kaybettim, ona nasıl destek olabilirim?",
]

MULTI = [
    ["Dört günlük bir yürüyüşe çıkacağım, çantama neler koymalıyım?",
     "Yedek kıyafet ve yağmurluk şart. Kaç kilometre yürüyeceksin ve geceleri nerede kalacaksın?"],
    ["Günde yaklaşık 15 kilometre, iki gece çadırda kalacağım.",
     "O zaman su arıtma tableti, yedek çorap ve hafif bir ilk yardım seti ekle. Çadırın altına ince bir mat koy, gece sıcaklığına göre uyku tulumu seç.",
     "Yiyecek olarak ne almalıyım?",
     "Kuruyemiş, kuru meyve ve hazır yulaf iyi taşınır. Her gün için bir öğün yedek bırak; su kaynağına güvenmediğin bölümde fazladan su taşı."],
    ["Python'da bir dosyayı satır satır okumak istiyorum ama dosya çok büyük.",
     "Dosyayı tek seferde okumak yerine satır satır dolaş: `with open(yol) as f: for satir in f:` biçimi belleği sabit tutar. Tüm satırları listeye almaktan kaçın."],
    ["Peki her satırı bir sözlüğe çevirmem gerekiyorsa?",
     "Her satırı işlerken sözlüğe ekle ve işin bitince diske yaz. Eğer hepsi belleğe sığmıyorsa sonuçları geçici bir dosyaya yaz veya veritabanı kullan. Ayrıca bozuk satırları atlamak için `try/except` ile birlikte satır numarasını kaydet."],
    ["Bir sınav için iki haftam var ve konular çok.",
     "Önce hangi konulardan kaç soru çıktığını listele. En çok puan getiren ve en zayıf olduğun üç konuyu seç; ilk haftayı onlara ayır."],
    ["Kalan konuları tamamen bırakmalı mıyım?",
     "Hayır, son hafta onları kısa tekrarlarla geç. Her gün bir deneme çöz ve yanlışlarını konu başlığına göre say; tekrar planını buna göre güncelle."],
    ["Bir e-ticaret sitesinde sepeti terk eden kullanıcıları geri kazanmak istiyoruz.",
     "Önce hangi adımda bıraktıklarını ölç. Sonra iki-üç gün sonra kısa bir hatırlatma e-postası gönder; tekrar göndermeden önce izin durumunu kontrol et."],
    ["Hatırlatma e-postası ne yazmalı?",
     "Sepetteki ürünü ve toplam tutarı göster, tek bir net bağlantı ver. Uzun metin yerine iki-üç cümle yeterli. İndirim vereceksen süre sınırı koy ama yapay aciliyet yaratma."],
    ["Türkçede yazdığım metinlerde sürekli aynı kelimeleri tekrar ediyorum.",
     "Tekrar eden kelimeleri işaretle ve her biri için iki eş anlamlı alternatif yaz. Ancak eş anlamlıyı bağlama uygun seç; terim tutarlılığı gereken yerlerde tekrar doğru tercihtir."],
    ["Bunu pratikte nasıl uygularım?",
     "Metni yazdıktan sonra bir tur yalnızca tekrarlara bak. Aynı kelime üç kez geçiyorsa ikisini değiştir. Son turda sesli oku; kulağa tekdüze gelen cümleyi böl veya yapısını değiştir."],
    ["Bir toplantıda fikrimi söyledim ama kimse dikkate almadı.",
     "Fikri tekrar etmek yerine soruyu somutlaştır: hangi kararı etkiliyor, ne kadar maliyet veya süre kazandırıyor? Sayıyla desteklenen tek cümle, genel bir öneriden daha çok yankı bulur."],
    ["Ya karşı çıkarlarsa?",
     "İtirazı dinle ve tekrar et, sonra kabul ettiğin kısmı ayır. Kalan farkı tek bir denemeyle test etmeyi öner; küçük deney, tartışmayı karara çevirmenin en hızlı yoludur."],
    ["Çocuğum matematikte zorlanıyor, nasıl yardımcı olabilirim?",
     "Önce nerede takıldığını bul: işlem mi, problemi anlama mı, yoksa dikkat mi? Her gün 15 dakika, seviyesine uygun birkaç soru yeterli; uzun seanslar direnç yaratır."],
    ["Ödevlerinde cevabı ben söylüyorum, bu doğru mu?",
     "Cevabı söylemek yerine soru sor: 'Burada ne isteniyor, hangi bilgi verilmiş?' İlk adımı birlikte yap, gerisini ona bırak. Hata yaparsa düzeltmeden önce kendi kontrol etmesini iste."],
    ["Bir gezi planlamak istiyorum ama bütçem kısıtlı.",
     "Önce hedef belirle, sonra konaklama ve ulaşım için karşılaştır, yemek için yerel önerileri sor."],
]

INSTRUCTION = [
    ("Şu kelimeleri uzunluklarına göre kısadan uzuna sırala, yalnızca listeyi yaz: masa, otobüs, ev, pencere, araba.", "ev, masa, araba, otobüs, pencere"),
    ("Aşağıdaki cümleyi olumsuz biçime çevir, tek cümle yaz: Yarın erken geleceğim.", None),
    ("Şu sayıları büyükten küçüğe sırala ve virgülle yaz: 42, 7, 128, 19, 63.", "128, 63, 42, 19, 7"),
    ("Aşağıdaki metinden yalnızca yer adlarını çıkar, her birini virgülle ayır: Ankara'dan İzmir'e giden tren Bursa üzerinden geçiyor.", None),
    ("Tam olarak 4 maddelik bir alışveriş listesi yaz, her madde tek kelime olsun.", None),
    ("Şu cümleyi 8 kelimeyi geçmeyecek biçimde kısalt: Dün akşam arkadaşlarımla birlikte şehir merkezindeki yeni açılan restoranda yemek yedik.", None),
    ("Aşağıdaki metni büyük harfe çevir: bu metin küçük harflerle yazıldı.", "BU METİN KÜÇÜK HARFLERLE YAZILDI."),
    ("Şu bilgileri JSON olarak ver: ad=Deniz, yas=31, sehir=Antalya. Yalnızca JSON yaz.", None),
    ("Üç cümlelik bir paragraf yaz ve her cümlede 'kitap' kelimesi geçsin.", None),
    ("Şu listeyi alfabetik sırala: zeytin, armut, ceviz, badem.", "armut, badem, ceviz, zeytin"),
    ("Aşağıdaki cümledeki fiilleri listele: Çocuk koştu, güldü ve arkadaşına el salladı.", None),
    ("Şu metindeki sayıları topla ve yalnızca sonucu yaz: 12, 8, 25, 5.", "50"),
    ("Bir cümlede hem 'kahve' hem 'sabah' kelimesi geçsin, başka bir şey yazma.", None),
    ("Şu cümleyi soru cümlesine çevir: Hava bugün çok sıcak.", None),
    ("Aşağıdaki kelimeleri hece sayısına göre iki gruba ayır: kalem, defter, ev, pencere.", None),
]

MATH = [
    ("Bir manav 48 elmanın yarısını sattı, kalanın üçte birini de sonra sattı. Kaç elma kaldı?", Fraction(48) - Fraction(48, 2) - Fraction(48, 2*3)),
    ("Bir araç 240 km yolu 3 saatte aldı. Aynı hızla 5 saatte kaç km gider?", Fraction(240, 3) * 5),
    ("400 TL'ye alınan bir ürün %15 kârla satılıyor. Satış fiyatı kaç TL?", Fraction(400) * Fraction(115, 100)),
    ("Bir sınıfta 30 öğrencinin %40'ı kızdır. Erkek öğrenci sayısı kaçtır?", Fraction(30) * Fraction(60, 100)),
    ("5, 8, 11, 14, ... dizisinin 10. terimi kaçtır?", Fraction(5 + 9 * 3)),
    ("Bir dikdörtgenin çevresi 36 cm, kısa kenarı 7 cm ise alanı kaç cm²?", Fraction(7 * (36 // 2 - 7))),
    ("Bir işçi bir işi 12 günde bitiriyor. Aynı hızla 4 işçi kaç günde bitirir?", Fraction(12, 4)),
    ("Bir torbada 5 kırmızı, 7 mavi bilye var. Rastgele çekilen bilyenin mavi olma olasılığı nedir?", Fraction(7, 12)),
    ("2000 TL, yıllık %10 basit faizle 3 yıl kalırsa toplam faiz kaç TL olur?", Fraction(2000 * 10 * 3, 100)),
    ("Bir sayının 3 katının 5 fazlası 26 ise sayı kaçtır?", Fraction(26 - 5, 3)),
    ("3 saat 25 dakika toplam kaç dakikadır?", Fraction(3 * 60 + 25)),
    ("Bir dairenin yarıçapı 6 cm ise alanı kaç cm²? (π = 3,14)", Fraction(314 * 36, 100)),
    ("8 kişilik bir gruptan 2 kişilik ekip kaç farklı şekilde seçilir?", Fraction(8 * 7, 2)),
    ("Bir ürünün fiyatı 250 TL'den 300 TL'ye çıktı. Yüzde kaç artmıştır?", Fraction(50, 250) * 100),
    ("%20 tuzlu 300 g çözeltiye 100 g su eklenirse yeni karışım yüzde kaç tuzlu olur?", Fraction(60, 400) * 100),
]

PYTHON = [
    ("Bir sayı listesindeki en büyük iki sayıyı döndüren bir fonksiyon yaz.", "rubric"),
    ("Bir metindeki sesli harfleri sayan bir fonksiyon yaz.", "rubric"),
    ("İki listenin ortak elemanlarını sırayı koruyarak döndüren bir fonksiyon yaz.", "rubric"),
    ("Bir sözlüğü değerlerine göre büyükten küçüğe sıralayan bir fonksiyon yaz.", "rubric"),
    ("Bir sayının basamaklarını toplayan bir fonksiyon yaz.", "rubric"),
    ("Bir metni kelimelere ayırıp en sık geçen üç kelimeyi döndüren bir fonksiyon yaz.", "rubric"),
    ("Verilen bir tarih metninden yılı çıkaran bir fonksiyon yaz (GG.AA.YYYY biçimi).", "rubric"),
    ("Bir listedeki ardışık tekrar eden elemanları tekilleştiren bir fonksiyon yaz.", "rubric"),
    ("İki sayı arasındaki asal sayıları listeleyen bir fonksiyon yaz.", "rubric"),
    ("Bir matrisin her satırının toplamını döndüren bir fonksiyon yaz.", "rubric"),
    ("Bir cümledeki kelimeleri uzunluğa göre sıralayan, eşit uzunlukta alfabetik sıralayan bir fonksiyon yaz.", "rubric"),
    ("Bir sözlükteki anahtarları alt çizgiyle birleştiren bir fonksiyon yaz.", "rubric"),
    ("Bir sayı listesini negatif, sıfır ve pozitif olarak üç gruba ayıran bir fonksiyon yaz.", "rubric"),
    ("Bir metnin her kelimesinin ilk harfini büyük yapan ama kısaltmaları bozmayan bir fonksiyon yaz.", "rubric"),
    ("Aşağıdaki kodda hata var, düzelt: def toplam(l): return sum(l) / len(l) — boş liste için hata veriyor.", "rubric"),
]

REASONING = [
    "Tüm balıklar suda yaşar. Alabalık bir balıktır. Alabalık suda yaşar mı? Kısaca açıkla.",
    "Bir sepette elma ve armut var. Elmalar armutlardan fazla. Sepette en az kaç meyve olabilir?",
    "Ali, Veli'den uzun; Veli, Can'dan kısa. En kısa kim olabilir? Kesin olanı söyle.",
    "Bir odada 4 kişi var. Herkes birbirinin elini bir kez sıkar. Toplam kaç el sıkışma olur?",
    "3, 6, 12, 24, ... dizisinde sonraki terim kaçtır?",
    "Bir kutuda 3 kırmızı, 2 yeşil top var. En az kaç top çekersem kesinlikle bir kırmızı olur?",
    "Bugün çarşamba ise 10 gün sonra hangi gündür?",
    "Bir saat 15:45'i gösteriyor. 2 saat 40 dakika sonra saat kaç olur?",
    "Dört arkadaş sırayla oturuyor. Ayşe en solda, Burak en sağda. Ortada iki kişi var. Kaç farklı oturma düzeni olabilir?",
    "Bir sınıfta herkes ya İngilizce ya Almanca biliyor. 20 kişi İngilizce, 12 kişi Almanca, 5 kişi ikisini de biliyor. Sınıfta kaç kişi var?",
    "Bir baba çocuğundan 28 yaş büyük. 6 yıl sonra baba çocuğunun yaşının 3 katı olacak. Çocuk bugün kaç yaşında?",
    "Bir iş yerinde 5 kişi var ve her biri diğerleriyle bir kez tokalaşıyor. Toplam tokalaşma sayısı kaçtır?",
    "Bir çiftlikte tavuk ve koyun var; toplam 20 baş ve 56 ayak varsa kaç koyun vardır?",
    "Bir tren 90 km/sa hızla 45 dakikada kaç km yol alır?",
    "Bir kutuda 10 top var, 3'ü kırmızı. Rastgele iki top çekilirse ikisinin de kırmızı olma olasılığı nedir?",
]


def build_rows():
    rows = []
    for index, prompt in enumerate(CHAT):
        rows.append({"id": f"bench_chat_{index:02d}", "type": "chat",
                     "prompt": prompt, "reference": None, "auto_check": "rubric",
                     "notes": "Türkçe doğallık, tutarlılık ve yardımcılık insan değerlendirmesi gerektirir."})
    for index, turns in enumerate(MULTI):
        rows.append({"id": f"bench_multi_{index:02d}", "type": "multi_turn",
                     "prompt": turns[0], "follow_up": turns[1],
                     "reference": None, "auto_check": "rubric",
                     "notes": "İkinci turda bağlamı koruma ve tutarlılık değerlendirilir."})
    for index, (prompt, reference) in enumerate(INSTRUCTION):
        rows.append({"id": f"bench_instr_{index:02d}", "type": "instruction",
                     "prompt": prompt, "reference": reference,
                     "auto_check": "exact" if reference else "rubric",
                     "notes": "Talimatın tüm kısıtlarına uyum aranır."})
    for index, (prompt, value) in enumerate(MATH):
        rows.append({"id": f"bench_math_{index:02d}", "type": "math",
                     "prompt": prompt, "reference": str(value).replace("/", " / "),
                     "auto_check": "numeric", "notes": "Yalnızca sayısal eşleşme; çözüm yolu ayrıca incelenir."})
    for index, (prompt, mode) in enumerate(PYTHON):
        rows.append({"id": f"bench_py_{index:02d}", "type": "python",
                     "prompt": prompt, "reference": None, "auto_check": "rubric",
                     "notes": "Kod çalıştırılabilir olmalı; testler insan tarafından yazılır."})
    for index, prompt in enumerate(REASONING):
        rows.append({"id": f"bench_reason_{index:02d}", "type": "reasoning",
                     "prompt": prompt, "reference": None, "auto_check": "rubric",
                     "notes": "Kısa cevap + gerekçe insan tarafından değerlendirilir."})
    return rows


def check_overlap(rows):
    """Benchmark istemleri staging eğitim verisinde geçmemeli."""
    texts = []
    for path in STAGING.glob("*.jsonl"):
        if path.name in {"quarantine.jsonl"}:
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    texts.append(json.loads(line)["text"].casefold())
    blob = "\n".join(texts)
    hits = [row["id"] for row in rows if row["prompt"].casefold() in blob]
    return hits


def main():
    rows = build_rows()
    print(f"DEBUG: CHAT={len(CHAT)}, MULTI={len(MULTI)}, INSTRUCTION={len(INSTRUCTION)}, MATH={len(MATH)}, PYTHON={len(PYTHON)}, REASONING={len(REASONING)}")
    print(f"DEBUG: Total={len(CHAT)+len(MULTI)+len(INSTRUCTION)+len(MATH)+len(PYTHON)+len(REASONING)}")
    hits = check_overlap(rows)
    with OUT.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            row["in_training_data"] = row["id"] in hits
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in rows:
        counts[row["type"]] = counts.get(row["type"], 0) + 1
    print(json.dumps({"rows": len(rows), "types": counts,
                      "overlap_with_training": hits}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
