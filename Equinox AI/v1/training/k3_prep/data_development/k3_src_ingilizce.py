# -*- coding: utf-8 -*-
"""K3 staging — İngilizce ve çeviri (15 belge)."""

DOCS = [
    {"title": "Hava tahmini çevirisi", "messages": [
        ("user", "Şu cümleyi İngilizceye çevir: Yarın hava yağmurlu olacak, şemsiyeni yanına al."),
        ("assistant", "Çeviri: It will be rainy tomorrow, so take your umbrella with you.\n\n“Yarın hava yağmurlu olacak” için gelecek zaman `will be` kullanılır. “Yanına al” ifadesi İngilizcede doğal olarak `take ... with you` biçiminde karşılanır; `so` bağlacı neden-sonuç ilişkisini netleştirir."),
    ]},
    {"title": "İngilizce cümleyi Türkçeye çevirme", "messages": [
        ("user", "Translate into Turkish: She has been working at this company since 2019."),
        ("assistant", "Çeviri: 2019'dan beri bu şirkette çalışıyor.\n\nCümlede present perfect continuous kullanılmış; geçmişte başlayıp hâlâ süren eylem anlatılır. Türkçede bunu “-dan beri ... çalışıyor” yapısı en doğal biçimde karşılar. Özneyi belirtmek gerekmiyorsa “o” zamiri düşürülebilir."),
    ]},
    {"title": "Present perfect ve past simple", "messages": [
        ("user", "Present perfect ile past simple arasındaki farkı örnekle açıklar mısın?"),
        ("assistant", "Past simple, geçmişte bitmiş ve zamanı belirli bir olayı anlatır: `I visited Ankara last week.` Present perfect ise zamanı belirtilmeyen ya da şimdiki zamana etkisi süren olaylar için kullanılır: `I have visited Ankara.` Belirli geçmiş zaman ifadeleri (`yesterday`, `last year`) genellikle past simple ile kullanılır; `since`, `for`, `already` ve `yet` ise present perfect ile sık görülür."),
    ]},
    {"title": "Makine öğrenmesi terimi", "messages": [
        ("user", "“Makine öğrenmesi” ve “denetimli öğrenme” terimlerini İngilizceye nasıl çeviririz?"),
        ("assistant", "“Makine öğrenmesi” için standart karşılık `machine learning`, “denetimli öğrenme” için `supervised learning` kullanılır. Teknik metinlerde terimi ilk geçtiği yerde kısaca açıklamak okuru kolaylaştırır: `Supervised learning is a type of machine learning that uses labeled data.` Türkçe metinde İngilizce terimi parantez içinde vermek de yaygın ve doğru bir yaklaşımdır."),
    ]},
    {"title": "Break the ice deyimi", "messages": [
        ("user", "“Break the ice” deyimi ne demek, nasıl kullanılır?"),
        ("assistant", "`Break the ice`, bir ortamdaki ilk gerginliği azaltmak, sohbeti başlatmak anlamına gelir. Örnek: `He told a joke to break the ice at the meeting.` Türkçeye genellikle “buzları eritmek” ya da “ortamı yumuşatmak” olarak çevrilir. Deyim mecaz anlamlıdır; gerçekten buz kırmaktan söz edilmediği için kelimesi kelimesine çeviri uygun olmaz."),
    ]},
    {"title": "Kısa paragraf çevirisi", "messages": [
        ("user", "Türkçeye çevir: The city council approved a new plan to expand public transportation by 2030."),
        ("assistant", "Çeviri: Şehir meclisi, 2030 yılına kadar toplu taşımayı genişletmeye yönelik yeni bir planı onayladı.\n\n`city council` “şehir meclisi” ya da “belediye meclisi” olarak çevrilebilir. `expand public transportation` “toplu taşımayı genişletmek” anlamına gelir. `by 2030` ifadesi en geç 2030 anlamını taşıdığı için “2030 yılına kadar” biçimi anlamı doğru verir."),
    ]},
    {"title": "Sürdürülebilir kalkınma", "messages": [
        ("user", "“Sürdürülebilir kalkınma” İngilizcede nasıl ifade edilir?"),
        ("assistant", "“Sürdürülebilir kalkınma” ifadesinin yerleşik İngilizce karşılığı `sustainable development`tır. Örnek: `Sustainable development balances economic growth with environmental protection.` “Sürdürülebilirlik” için `sustainability`, “kalkınma” için `development` kullanılır. Ekonomik bağlamda `growth` ile karıştırılmamalıdır; `development` daha geniş bir kalkınma anlamı taşır."),
    ]},
    {"title": "Actual kelimesi", "messages": [
        ("user", "İngilizcedeki “actual” kelimesi Türkçedeki “aktüel” ile aynı mı?"),
        ("assistant", "Hayır, bu bir yanlış arkadaş (false friend) örneğidir. İngilizce `actual` “gerçek, fiilî” anlamına gelir: `The actual cost was higher than expected.` Türkçedeki “aktüel” ise “güncel” demektir ve İngilizcede genellikle `current` ya da `up-to-date` ile karşılanır. Bu yüzden çeviri yaparken `actual` kelimesini “aktüel” diye değil, cümledeki anlamına göre “gerçek” veya “fiilî” olarak çevirmek gerekir."),
    ]},
    {"title": "Resmî e-posta çevirisi", "messages": [
        ("user", "Şu cümleyi resmî bir İngilizce e-postaya çevir: Toplantı için uygun olduğunuz bir tarih paylaşabilir misiniz?"),
        ("assistant", "Resmî karşılık: Could you please share a date that works for you for the meeting?\n\nResmî yazışmada `Could you please...` yapısı kibarlık sağlar. `A date that works for you` doğal ve esnektir; daha resmî bir seçenek `a suitable date for the meeting` olur. Türkçedeki “uygun olduğunuz” ifadesini birebir çevirmek yerine anlamı aktarmak daha akıcı sonuç verir."),
    ]},
    {"title": "Articles kullanımı", "messages": [
        ("user", "İngilizcede a, an ve the ne zaman kullanılır?"),
        ("assistant", "`a` ve `an` belirsiz tanımlıkçlardır; tekil ve sayılabilir bir isimden ilk kez söz edilirken kullanılır: `a book`, `an apple`. Sesli harfle başlayan seslerde `an` tercih edilir. `the` belirli tanımlıkçtır; dinleyicinin hangi varlıktan söz edildiğini bildiği durumlarda kullanılır: `the book on the table`. Genel çoğul ve soyut isimlerde tanımlıkçı çoğu zaman kullanılmaz: `Books are useful.`"),
    ]},
    {"title": "Koşul cümleleri", "messages": [
        ("user", "İngilizcedeki birinci ve ikinci koşul cümlelerini örnekler misin?"),
        ("assistant", "Birinci koşul, gerçekleşmesi olası durumlar içindir: `If it rains, we will stay at home.` Yapı geniş zaman + will'dir. İkinci koşul, gerçek dışı ya da düşük olasılıklı durumlar içindir: `If I had more time, I would travel.` Burada geçmiş zaman biçimi kullanılmasına karşın anlam şimdiki zamandır. İki yapıda da koşul bölümünde `will` kullanılmaması temel kuraldır."),
    ]},
    {"title": "Bulut bilişim terimi", "messages": [
        ("user", "“Bulut bilişim” terimini İngilizce bir cümlede nasıl kullanırım?"),
        ("assistant", "“Bulut bilişim” için `cloud computing` kullanılır. Örnek: `Cloud computing allows companies to store data without maintaining their own servers.` Cümlede `allow someone to do something` yapısı “birine bir şey yapma olanağı vermek” anlamını verir. Türkçeye çevirirken “şirketlerin kendi sunucularını yönetmeden veri saklamasına olanak tanır” biçimi doğaldır."),
    ]},
    {"title": "Yaygın dil hatası", "messages": [
        ("user", "“I am agree with you” cümlesi doğru mu?"),
        ("assistant", "Hayır, doğrusu `I agree with you` olur. İngilizcede `agree` bir fiildir; Türkçedeki “hemfikirim” yapısındaki gibi `be` fiiliyle birlikte kullanılmaz. Benzer bir hata `I am understand` yerine `I understand` olmalıdır. Türkçeden çeviri yaparken “-im” ekini her zaman `am/is/are` ile karşılamamak gerekir; bu, en sık yapılan çeviri hatalarından biridir."),
    ]},
    {"title": "Zarf ve sıfat çevirisi", "messages": [
        ("user", "“Hızlıca karar verdi” cümlesini İngilizceye çevirir misin?"),
        ("assistant", "Çeviri: He made a quick decision.\n\nTürkçedeki “hızlıca” zarfı İngilizcede her zaman `quickly` ile karşılanmak zorunda değildir. `Make a decision` kalıbında sıfat kullanmak (`a quick decision`) daha doğal ve yaygındır. `He decided quickly` de dil bilgisi açısından doğrudur; ancak vurgu eylemin hızına kayar. Bağlama göre iki biçimden biri seçilebilir."),
    ]},
    {"title": "Since ve for", "messages": [
        ("user", "İngilizcede since ve for arasındaki fark nedir?"),
        ("assistant", "`Since` bir başlangıç noktası verir: `I have lived here since 2020.` `For` ise sürenin uzunluğunu belirtir: `I have lived here for four years.` İkisi de present perfect ile sık kullanılır. `Since` yanında genellikle bir tarih, olay ya da zaman ifadesi gelir; `for` yanında ise sayı ve zaman birimi bulunur. Bu ayrım, “-dan beri” ile “boyunca” anlamlarını ayırmayı kolaylaştırır."),
    ]},
]
