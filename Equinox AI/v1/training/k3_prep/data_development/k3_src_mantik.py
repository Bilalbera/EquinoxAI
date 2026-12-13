# -*- coding: utf-8 -*-
"""K3 staging — Mantık ve akıl yürütme (15 belge)."""

DOCS = [
    {"title": "Dürüstler ve yalancılar", "messages": [
        ("user", "Bir adada herkes ya her zaman doğru söyler ya da her zaman yalan söyler. A: “B yalancıdır.” B: “İkimiz farklı türdeniz.” Buna göre A ve B kimdir?"),
        ("assistant", "A'nın doğru söylediğini varsayalım: B yalancı olur. O zaman B'nin “farklı türdeniz” cümlesi doğru olur; ama yalancı doğru söyleyemez, çelişki. Demek ki A yalancıdır. A'nın cümlesi yanlış olduğundan B yalancı değildir, yani doğru söyleyendir. B'nin “farklı türdeniz” cümlesi de doğrudur, çünkü A yalancı ve B dürüsttür. Sonuç: A yalancı, B dürüst."),
    ]},
    {"title": "Kıyas geçerliliği", "messages": [
        ("user", "“Bütün kediler memelidir. Bazı memeliler uçabilir. O hâlde bazı kediler uçabilir.” Çıkarım geçerli mi?"),
        ("assistant", "Çıkarım geçerli değildir. Öncüller doğru olsa bile sonuç zorunlu olarak doğru olmaz. “Bazı memeliler uçabilir” ifadesi uçan memelilerin kedi olabileceğini söylemez; yarasalar bu kümenin bir örneğidir. Kedi ile uçan memeliler arasında kesişim varsayımı yapılmıştır. Geçerli bir kıyas, sonucun öncüllerden zorunlu olarak çıkmasını gerektirir; burada böyle bir zorunluluk yoktur."),
    ]},
    {"title": "Yan yana oturma", "messages": [
        ("user", "Ali, Burak, Can ve Deniz yan yana oturuyor. Deniz en sağda. Burak, Ali'nin hemen sağında. Ali en solda değil. Soldan sağa sıralama nedir?"),
        ("assistant", "Dört koltuğu 1'den 4'e numaralandıralım; Deniz 4'te. Burak, Ali'nin hemen sağında olduğundan Ali 2 veya 3 olabilir. Ali 3 olursa Burak 4 olur, ama 4 Deniz'in yeridir; çelişki. Demek Ali 2'de, Burak 3'te. Kalan Can 1'e yerleşir. Sıralama soldan sağa: Can, Ali, Burak, Deniz. Ali'nin en solda olmaması koşulu da sağlanır."),
    ]},
    {"title": "Nehir geçişi", "messages": [
        ("user", "Bir çiftçi kurt, keçi ve lahanayı nehirden geçirecek. Kayıkta çiftçiyle birlikte yalnızca bir şey taşınabilir. Kurt keçiyle, keçi de lahanayla yalnız kalamaz. Nasıl geçirir?"),
        ("assistant", "Sıra şöyle olmalı: 1) Çiftçi keçiyi karşıya götürür. 2) Yalnız döner. 3) Kurdu götürür. 4) Keçiyi geri getirir. 5) Lahanayı götürür. 6) Yalnız döner. 7) Keçiyi tekrar götürür. Böylece kurt keçiyle, keçi de lahanayla hiçbir zaman çiftçisiz yalnız kalmaz. Yedi adımda tüm geçiş tamamlanır."),
    ]},
    {"title": "Sayı dizisi", "messages": [
        ("user", "1, 4, 9, 16, 25, ... dizisinde bir sonraki sayı nedir?"),
        ("assistant", "Terimler sırasıyla 1², 2², 3², 4² ve 5²dir. Yani dizi ardışık sayıların karelerinden oluşur. Bir sonraki terim 6² = 36 olur. Farklara bakmak da aynı sonucu verir: farklar 3, 5, 7, 9 biçiminde tek sayılar olarak artar; sıradaki fark 11, dolayısıyla 25 + 11 = 36."),
    ]},
    {"title": "Terazi dengesi", "messages": [
        ("user", "Terazide 2 elma 6 armuta denk geliyor. 1 armut 2 limona denkse 1 elma kaç limona denk gelir?"),
        ("assistant", "Önce elmayı armut cinsinden bulalım: 2 elma = 6 armut, yani 1 elma = 3 armut. Sonra armudu limona çevirelim: 1 armut = 2 limon. Dolayısıyla 1 elma = 3 × 2 = 6 limon. Cevap 6 limondur. Ara adımları ayrı ayrı yazmak, birim karıştırma hatasını önler."),
    ]},
    {"title": "İki kapı", "messages": [
        ("user", "İki kapı var; biri güvenli, biri tuzak. Kapıların başında biri doğru, biri yalan söylüyor ama hangisinin hangisi olduğunu bilmiyorsun. Tek soruyla güvenli kapıyı nasıl bulursun?"),
        ("assistant", "Kapılardan birini gösterip şunu sor: “Diğer bekçiye göre bu kapı güvenli mi?” Doğru söyleyen bekçi, yalancının yanlış cevabını aktarır; yalancı ise doğru cevabı tersine çevirir. Her iki durumda da “evet” yanıtı gösterdiğin kapının tuzak, “hayır” yanıtı ise güvenli olduğunu gösterir. Böylece tek soruyla doğru kapıyı seçebilirsin."),
    ]},
    {"title": "Fotoğraftaki kişi", "messages": [
        ("user", "Bir adam fotoğrafa bakıp “Kardeşim yok; ama bu adamın babası, babamın oğludur” diyor. Fotoğraftaki kimdir?"),
        ("assistant", "Adamın kardeşi olmadığına göre “babamın oğlu” ifadesi adamın kendisini gösterir. Yani fotoğraftaki kişinin babası, konuşan adamdır. Bu durumda fotoğraftaki kişi adamın oğludur. Çözümün anahtarı, “babamın oğlu” ifadesini kardeş sanmamak; kardeş olmadığı açıkça söylendiği için bu ifadenin konuşanı işaret ettiğini görmektir."),
    ]},
    {"title": "Görev planlama", "messages": [
        ("user", "Üç görev var: rapor, sunum ve e-posta. Rapor sunumdan önce bitmeli. E-posta raporla aynı gün yapılabilir ama sunumdan sonra olmalı. Olası sıralamalardan biri nedir?"),
        ("assistant", "Koşulları yazalım: R < S ve E > S. Buradan E'nin sunumdan sonra, raporun sunumdan önce olması gerektiği çıkar. Geçerli bir sıralama rapor, sunum, e-posta biçimindedir. E-posta raporla aynı gün yapılabildiği için rapor ve e-posta aynı gün, sunum ertesi gün de olabilir; ancak e-posta sunumdan önce olamaz. Tek bir sıra dayatılmıyor, koşulları sağlayan birden çok plan mümkündür."),
    ]},
    {"title": "Küme çıkarımı", "messages": [
        ("user", "“Bütün güller çiçektir. Bazı çiçekler sarıdır. O hâlde bazı güller sarıdır.” Bu çıkarım geçerli mi?"),
        ("assistant", "Geçerli değildir. Sarı çiçekler gül olmayabilir; örneğin papatya ya da ayçiçeği olabilir. Öncüller, sarı çiçekler kümesiyle güller kümesinin kesiştiğini garanti etmez. Geçerli bir sonuç için “bütün sarı çiçekler güldür” ya da “bazı güller sarıdır” gibi ek bir öncül gerekir. Bu nedenle verilen iki öncülden zorunlu olarak çıkan tek şey, güllerin çiçek olduğudur."),
    ]},
    {"title": "Ağır madeni para", "messages": [
        ("user", "9 madeni paradan biri daha ağır. Eşit kollu teraziyle en az kaç tartıda bulunur?"),
        ("assistant", "İki tartı yeterlidir. Paraları üçerli üç gruba ayır: A, B, C. İlk tartıda A ile B'yi karşılaştır. Biri ağırsa ağır para o gruptadır; denge varsa ağır para C grubundadır. İkinci tartıda belirlenen üçlüden birini diğeriyle karşılaştır; ağır taraf ya da denge kalan parayı verir. Her tartı üç olası sonuç ürettiği için 3² = 9 para ayırt edilebilir."),
    ]},
    {"title": "Boy sıralaması", "messages": [
        ("user", "Ayşe Burak'tan uzun. Cem Ayşe'den kısa ama Burak'tan uzun. Deniz en kısa. Buna göre sıralama nedir?"),
        ("assistant", "Verilenleri yazalım: Ayşe > Burak; Cem, Ayşe'den kısa ve Burak'tan uzun, yani Burak < Cem < Ayşe; Deniz en kısa. Bu durumda Deniz < Burak < Cem < Ayşe olur. Ayşe en uzun, Deniz en kısadır. Cem ile Burak arasındaki ilişki doğrudan verilmiştir; bu yüzden sıralama tek anlamlıdır ve ek varsayım gerekmez."),
    ]},
    {"title": "Doğru ve yalan sayı", "messages": [
        ("user", "Bir sayı için Ali “sayı çift” diyor, Burak “sayı 10'dan büyük” diyor. Yalnızca biri doğru söylüyorsa sayı ne olabilir?"),
        ("assistant", "İki durumu ayıralım. Ali doğruysa sayı çifttir ve Burak yanılıyordur, yani sayı 10'dan büyük değildir: 2, 4, 6, 8 veya 10 olabilir. Burak doğruysa sayı 10'dan büyüktür ve Ali yanılıyordur, yani sayı tek olmalıdır: 11, 13, 15 gibi tek sayılar. Dolayısıyla tek bir cevap yoktur; koşulu sağlayan birden çok sayı vardır. Soru “ne olabilir” diye sorduğu için bu belirsizlik doğaldır."),
    ]},
    {"title": "Tavuk ve koyun", "messages": [
        ("user", "Bir çiftlikte tavuk ve koyun var. Toplam 10 baş ve 28 ayak olduğuna göre kaç tavuk vardır?"),
        ("assistant", "Tavuk sayısı t, koyun sayısı k olsun. Baş sayısı: t + k = 10. Ayak sayısı: 2t + 4k = 28. İlk denklemden t = 10 − k yazalım. Yerine koyalım: 2(10 − k) + 4k = 28, yani 20 + 2k = 28 ve k = 4. Buradan t = 6 bulunur. Kontrol: 6 tavuk 12 ayak, 4 koyun 16 ayak; toplam 28 ayak ve 10 baş. Cevap 6 tavuk."),
    ]},
    {"title": "Olasılıkta varsayım", "messages": [
        ("user", "İki çocuklu bir ailede en az biri kız. İkisinin de kız olma olasılığı nedir?"),
        ("assistant", "Cinsiyetlerin bağımsız ve eşit olasılıklı olduğunu varsayarsak olası durumlar KK, KZ, ZK ve ZZ'dir. “En az biri kız” bilgisi ZZ durumunu eler; geriye KK, KZ ve ZK kalır. Bunlardan yalnızca biri iki kızdır, dolayısıyla olasılık 1/3'tür. Ancak bu sonuç varsayıma bağlıdır: bilgi “belirli bir çocuk kız” biçiminde verilseydi olasılık 1/2 olurdu. Sorunun hangi bilgiyi verdiği sonucu değiştirir."),
    ]},
]
