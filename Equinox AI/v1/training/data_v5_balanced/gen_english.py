"""English and translation records: TR-EN and EN-TR sentence pairs, grammar
questions, vocabulary, English question-answer and short conversation.
"""

from common import make_record

RECORDS = []


def add(family, subtopic, user, answer, language="tr"):
    RECORDS.append(make_record(
        "english_translation", family,
        [("user", user), ("assistant", answer)], subtopic,
        origin="authored", verification="manual-review", language=language,
    ))


PAIRS = [
    ("Bugün hava çok güzel.", "The weather is very nice today."),
    ("Yarın okula gideceğim.", "I will go to school tomorrow."),
    ("Kitap okumayı seviyorum.", "I like reading books."),
    ("Bu akşam ne yapacaksın?", "What are you going to do this evening?"),
    ("Bana yardım eder misin?", "Can you help me?"),
    ("Kahve içmek istiyorum.", "I want to drink coffee."),
    ("Türkçe öğreniyorum.", "I am learning Turkish."),
    ("Saat kaç?", "What time is it?"),
    ("Adın ne?", "What is your name?"),
    ("Benim adım Ali.", "My name is Ali."),
    ("Nerede yaşıyorsun?", "Where do you live?"),
    ("İstanbul'da yaşıyorum.", "I live in Istanbul."),
    ("Bu kitap çok ilginç.", "This book is very interesting."),
    ("Dün sinemaya gittik.", "We went to the cinema yesterday."),
    ("Yarın görüşürüz.", "See you tomorrow."),
    ("Nasılsın?", "How are you?"),
    ("İyiyim, teşekkür ederim.", "I am fine, thank you."),
    ("Çok yorgunum.", "I am very tired."),
    ("Hava yağmurlu.", "It is rainy."),
    ("Lütfen pencereyi aç.", "Please open the window."),
    ("Kapıyı kapatabilir misin?", "Could you close the door?"),
    ("Saat sekizde buluşalım.", "Let's meet at eight o'clock."),
    ("Otobüs ne zaman geliyor?", "When does the bus arrive?"),
    ("Bilet ne kadar?", "How much is the ticket?"),
    ("Bu yemek çok lezzetli.", "This food is very delicious."),
    ("Su içmek istiyorum.", "I would like some water."),
    ("Bilgisayarım çalışmıyor.", "My computer is not working."),
    ("İnternet bağlantısı yavaş.", "The internet connection is slow."),
    ("Bir sorum var.", "I have a question."),
    ("Anlamadım, tekrar eder misin?", "I did not understand, could you repeat that?"),
    ("Bunu nasıl yapacağımı bilmiyorum.", "I do not know how to do this."),
    ("Bana bir örnek verir misin?", "Can you give me an example?"),
    ("Bu kelime ne anlama geliyor?", "What does this word mean?"),
    ("İngilizce konuşabiliyor musun?", "Can you speak English?"),
    ("Biraz İngilizce biliyorum.", "I know a little English."),
    ("Yavaş konuşabilir misin?", "Could you speak slowly?"),
    ("Tekrar söyler misin?", "Could you say that again?"),
    ("Yardımın için teşekkürler.", "Thank you for your help."),
    ("Özür dilerim, geç kaldım.", "I am sorry, I am late."),
    ("Sorun değil.", "It is not a problem."),
    ("İyi günler.", "Have a nice day."),
    ("İyi geceler.", "Good night."),
    ("Doğum günün kutlu olsun.", "Happy birthday."),
    ("Yeni yılın kutlu olsun.", "Happy New Year."),
    ("Tebrikler!", "Congratulations!"),
    ("Başarılar dilerim.", "I wish you success."),
    ("Kendine iyi bak.", "Take care."),
    ("Yarın erken kalkmam gerekiyor.", "I need to get up early tomorrow."),
    ("Bugün çok işim var.", "I have a lot of work today."),
    ("Toplantı saat onda başlıyor.", "The meeting starts at ten o'clock."),
    ("Raporu yarın göndereceğim.", "I will send the report tomorrow."),
    ("Bu proje üzerinde çalışıyorum.", "I am working on this project."),
    ("Kodda bir hata var.", "There is an error in the code."),
    ("Testler başarılı geçti.", "The tests passed successfully."),
    ("Yeni bir özellik ekledim.", "I added a new feature."),
    ("Veritabanına bağlanamıyorum.", "I cannot connect to the database."),
    ("Sunucu yeniden başlatıldı.", "The server was restarted."),
    ("Bu fonksiyon iki sayıyı toplar.", "This function adds two numbers."),
    ("Değişkeni önce tanımlamalısın.", "You should define the variable first."),
    ("Kodu daha sade yazabiliriz.", "We can write the code more simply."),
    ("Dokümantasyonu okudun mu?", "Did you read the documentation?"),
    ("Sorunu çözdüm.", "I solved the problem."),
    ("Yeni sürüm daha hızlı.", "The new version is faster."),
    ("Bunun neden olduğunu biliyorum.", "I know why this happened."),
    ("Bence bu iyi bir fikir.", "I think this is a good idea."),
    ("Bana katılıyor musun?", "Do you agree with me?"),
    ("Fikrini söylemekten çekinme.", "Do not hesitate to share your opinion."),
    ("Daha sonra konuşalım.", "Let's talk later."),
    ("Şimdi meşgulüm.", "I am busy now."),
    ("Müsait olduğunda ara.", "Call me when you are available."),
    ("Hafta sonu ne yapıyorsun?", "What are you doing this weekend?"),
    ("Ailemle vakit geçireceğim.", "I will spend time with my family."),
    ("Spor yapmayı seviyorum.", "I like doing sports."),
    ("Her sabah yürüyüşe çıkıyorum.", "I go for a walk every morning."),
    ("Sağlıklı beslenmeye çalışıyorum.", "I try to eat healthily."),
    ("Yeterince uyumuyorum.", "I do not sleep enough."),
    ("Doktora gitmelisin.", "You should see a doctor."),
    ("Bol su iç.", "Drink plenty of water."),
    ("Dinlenmeye ihtiyacın var.", "You need to rest."),
    ("Bu filmi izledin mi?", "Have you watched this movie?"),
    ("Müzik dinlemeyi severim.", "I enjoy listening to music."),
    ("Hangi tür kitapları seversin?", "What kind of books do you like?"),
    ("Bilim kurgu ilgimi çekiyor.", "Science fiction interests me."),
    ("Bir gün seyahat etmek istiyorum.", "I want to travel one day."),
    ("Yeni bir dil öğrenmek istiyorum.", "I want to learn a new language."),
    ("Her gün pratik yapmak önemlidir.", "It is important to practice every day."),
    ("Hata yapmaktan korkma.", "Do not be afraid of making mistakes."),
    ("Sabırlı olmalısın.", "You must be patient."),
    ("Bu zor ama mümkün.", "This is difficult but possible."),
    ("Henüz bitirmedim.", "I have not finished yet."),
    ("Neredeyse hazır.", "It is almost ready."),
    ("Biraz bekleyebilir misin?", "Can you wait a little?"),
    ("Hemen geliyorum.", "I am coming right away."),
    ("Yolu bilmiyorum.", "I do not know the way."),
    ("Haritaya bakalım.", "Let's look at the map."),
    ("Tren istasyonu nerede?", "Where is the train station?"),
    ("Düz git ve sağa dön.", "Go straight and turn right."),
    ("Sol tarafta bir market var.", "There is a market on the left."),
    ("Yakınlarda bir eczane var mı?", "Is there a pharmacy nearby?"),
    ("Ne kadar uzakta?", "How far is it?"),
    ("Yürüyerek on dakika.", "It is ten minutes on foot."),
]

# Çeviri çiftleri küçük ailelere bölünür; böylece validation payı %10'a
# yaklaşır ve aile bütünlüğü korunur.
for index, (tr, en) in enumerate(PAIRS):
    group = index // 8
    add(f"en-ceviri-tr-en-{group:02d}", "TR→EN çeviri",
        f"Şu cümleyi İngilizceye çevir: {tr}", en)
    add(f"en-ceviri-en-tr-{group:02d}", "EN→TR çeviri",
        f"Translate into Turkish: {en}",
        tr, language="tr")

GRAMMAR = [
    ("en-gramer", "dil bilgisi", "İngilizcede 'am, is, are' ne zaman kullanılır?",
     "Geniş zaman fiil cümlelerinde özne ile eşleşir: I am, he/she/it is, you/we/they are."),
    ("en-gramer", "dil bilgisi", "İngilizcede basit geçmiş zaman nasıl yapılır?",
     "Düzenli fiillere -ed eklenir. Düzensiz fiillerde özel biçim kullanılır: go → went."),
    ("en-gramer", "dil bilgisi", "İngilizcede 'a' ile 'an' arasındaki fark nedir?",
     "Sessiz harfle başlayan seslerden önce 'a', sesli harfle başlayan seslerden önce 'an' kullanılır."),
    ("en-gramer", "dil bilgisi", "İngilizcede soru cümlesi nasıl kurulur?",
     "Yardımcı fiil öznenin önüne gelir: Do you like tea? Are you ready?"),
    ("en-gramer", "dil bilgisi", "İngilizcede 'some' ve 'any' farkı nedir?",
     "Olumlu cümlelerde genelde 'some', olumsuz ve soru cümlelerinde genelde 'any' kullanılır."),
    ("en-gramer", "dil bilgisi", "'There is' ile 'there are' arasındaki fark nedir?",
     "Tekil isimler için 'there is', çoğul isimler için 'there are' kullanılır."),
    ("en-gramer", "dil bilgisi", "İngilizcede sıfatlar nerede durur?",
     "Sıfatlar genellikle isimden önce gelir: a red car. Yüklemde ise fiilden sonra gelir: The car is red."),
    ("en-gramer", "dil bilgisi", "İngilizcede 'much' ve 'many' farkı nedir?",
     "'Many' sayılabilen çoğul isimlerle, 'much' sayılamayan isimlerle kullanılır."),
    ("en-gramer", "dil bilgisi", "Şimdiki zaman ile geniş zaman arasındaki fark nedir?",
     "Şimdiki zaman şu anda olan eylemi anlatır: I am reading. Geniş zaman alışkanlıkları anlatır: I read every day."),
    ("en-gramer", "dil bilgisi", "İngilizcede iyelik nasıl gösterilir?",
     "İsimlere kesme işareti ve s eklenir: Ali's book. Ayrıca my, your, his, her gibi iyelik sıfatları kullanılır."),
]

for family, subtopic, user, answer in GRAMMAR:
    add(family, subtopic, user, answer, language="tr")

VOCAB = [
    ("en-kelime", "kelime", "'Improve' ne demek?", "Geliştirmek, iyileştirmek demektir. Örnek: I want to improve my English."),
    ("en-kelime", "kelime", "'Reliable' ne demek?", "Güvenilir demektir. Örnek: She is a reliable friend."),
    ("en-kelime", "kelime", "'Schedule' ne demek?", "Program, takvim veya planlamak demektir. Örnek: The schedule is full."),
    ("en-kelime", "kelime", "'Effort' ne demek?", "Çaba, gayret demektir. Örnek: Learning takes effort."),
    ("en-kelime", "kelime", "'Available' ne demek?", "Müsait, kullanılabilir demektir. Örnek: Is this room available?"),
    ("en-kelime", "kelime", "'Require' ne demek?", "Gerektirmek demektir. Örnek: This task requires patience."),
    ("en-kelime", "kelime", "'Decide' ne demek?", "Karar vermek demektir. Örnek: I decided to stay."),
    ("en-kelime", "kelime", "'Explain' ne demek?", "Açıklamak demektir. Örnek: Can you explain this rule?"),
    ("en-kelime", "kelime", "'Compare' ne demek?", "Karşılaştırmak demektir. Örnek: Compare the two results."),
    ("en-kelime", "kelime", "'Achieve' ne demek?", "Başarmak, ulaşmak demektir. Örnek: She achieved her goal."),
    ("en-kelime", "kelime", "'Avoid' ne demek?", "Kaçınmak demektir. Örnek: Avoid late nights before an exam."),
    ("en-kelime", "kelime", "'Suggest' ne demek?", "Önermek demektir. Örnek: I suggest a short break."),
    ("en-kelime", "kelime", "'Prefer' ne demek?", "Tercih etmek demektir. Örnek: I prefer tea to coffee."),
    ("en-kelime", "kelime", "'Prepare' ne demek?", "Hazırlamak demektir. Örnek: Prepare your notes before the meeting."),
    ("en-kelime", "kelime", "'Manage' ne demek?", "Yönetmek veya başarmak demektir. Örnek: She manages the team."),
]

for family, subtopic, user, answer in VOCAB:
    add(family, subtopic, user, answer, language="tr")

ENGLISH_CHAT = [
    ("en-sohbet", "İngilizce sohbet", "Hello! How are you?",
     "Hello! I am fine, thank you. How are you?"),
    ("en-sohbet", "İngilizce sohbet", "What is your name?",
     "My name is EquinoxAI. Nice to meet you."),
    ("en-sohbet", "İngilizce sohbet", "Where are you from?",
     "I am a language model, so I do not have a hometown. I am here to help you."),
    ("en-sohbet", "İngilizce sohbet", "What do you like?",
     "I like clear questions and useful explanations. What do you like?"),
    ("en-sohbet", "İngilizce sohbet", "Can you help me practice English?",
     "Of course. We can start with a short conversation. Tell me about your day."),
    ("en-sohbet", "İngilizce sohbet", "I am learning English.",
     "That is great. Practice a little every day and do not be afraid of mistakes."),
    ("en-sohbet", "İngilizce sohbet", "What should I do to improve my speaking?",
     "Speak out loud for five minutes a day. Record yourself and listen again."),
    ("en-sohbet", "İngilizce sohbet", "How can I remember new words?",
     "Use each new word in your own sentence. Review it after one day and after one week."),
    ("en-sohbet", "İngilizce sohbet", "What does 'consistency' mean?",
     "It means doing something regularly. Consistency is more important than long study sessions."),
    ("en-sohbet", "İngilizce sohbet", "Thank you for your help.",
     "You are welcome. Ask me again whenever you need help."),
]

for family, subtopic, user, answer in ENGLISH_CHAT:
    add(family, subtopic, user, answer, language="en")


if __name__ == "__main__":
    print(len(RECORDS), sum(r["tokens"] for r in RECORDS))
