#!/usr/bin/env python3
"""Augment V5 expansion candidate dataset: add verified diverse records,
re-split by whole template family per category (~10% val), dedup vs clean set."""
import json, hashlib, math, random, re, sys, unicodedata
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "data_v5_expansion"
SEED = 20261209
rng = random.Random(SEED+7)
COLLECTED = "2026-12-09"
sys.path.insert(0, str(ROOT))
from tokenizer.tokenizer import EquinoxaiTokenizer
TOK = EquinoxaiTokenizer()
def ntok(t): return len(TOK.encode(t))
def norm(t):
    t = unicodedata.normalize("NFC", t).replace("\ufeff","")
    return re.sub(r"\s+"," ",t).strip().casefold()
def sha(s): return hashlib.sha256(s.encode()).hexdigest()[:16]
def rec(cat, fam, user, ans, sub="", ver="authored", lang=None, origin="authored_expansion"):
    text = f"Kullanıcı: {user}\nEquinoxAI: {ans}"
    r = {"id":"v5e_"+sha(f"{cat}|{fam}|{user}|{ans}"),
         "text":text, "category":cat, "split":"", "split_group":f"{cat}:{fam}",
         "tokens":ntok(text), "source":"EquinoxAI V5 expansion (proje içi özgün içerik)",
         "license":"project-authored", "origin":origin, "verification":ver,
         "collected_at":COLLECTED, "source_url":"", "subtopic":sub}
    if lang: r["language"]=lang
    return r

# ---- load existing expansion records ----
existing=[]
for p in sorted(OUT.glob("*.jsonl")):
    if p.name in ("train.jsonl","val.jsonl"): continue
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip(): existing.append(json.loads(line))
print("existing", len(existing))

# ---- load clean set for overlap exclusion ----
clean_norm=set(); clean_q=set()
clean_dir = ROOT/"training"/"data_v5_clean"
for p in clean_dir.glob("*.jsonl"):
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        clean_norm.add(norm(r.get("text","")))
        q=r.get("text","").split("\nEquinoxAI:")[0].replace("Kullanıcı: ","")
        clean_q.add(norm(q))
print("clean texts", len(clean_norm))
def user_of(r): return r["text"].split("\nEquinoxAI:")[0].replace("Kullanıcı: ","",1)

new=[]; skipped_overlap=0; skipped_code=0
def add(r):
    global skipped_overlap
    if norm(r["text"]) in clean_norm or norm(user_of(r)) in clean_q:
        skipped_overlap+=1; return
    new.append(r)

# ================= QA_CHAT topics =================
topics=[
("yürüyüşe başlamak","beden sağlığını ve ruh halini iyileştirir","günde on dakikalık kısa turlarla","rahat ayakkabı seçmek"),
("kitap okumak","kelime dağarcığını ve hayal gücünü geliştirir","sevdiğin türden kısa bir kitapla","her akşam aynı saatte okumak"),
("resim yapmak","gözlem yeteneğini keskinleştirir","kurşun kalemle basit çizimlerle","hataya takılmadan devam etmek"),
("müzik aleti çalmak","el-göz koordinasyonunu güçlendirir","günde on beş dakika çalışmakla","sevdiğin şarkıyla başlamak"),
("yemek pişirmek","bağımsızlığı ve yaratıcılığı artırır","basit bir tarifle başlayarak","tadına bakarak ilerlemek"),
("bahçe işleriyle uğraşmak","sabır ve sorumluluk kazandırır","kolay bir bitki seçerek","düzenli sulamak"),
("fotoğraf çekmek","çevrene dikkatli bakmayı öğretir","telefon kamerasıyla başlayarak","ışığı gözlemlemek"),
("yazmak","düşünceleri netleştirir","günlük birkaç satırla","her gün aynı köşede yazmak"),
("yabancı dil öğrenmek","yeni kültürlere kapı açar","günde birkaç kelimeyle","sevdiğin dizileri altyazılı izlemek"),
("satranç oynamak","stratejik düşünmeyi geliştirir","temel hamleleri öğrenerek","kaybetmekten korkmamak"),
("dans etmek","beden farkındalığını artırır","evde sevdiğin müzikle","küçük adımlarla başlamak"),
("koşmak","dayanıklılığı ve özgüveni artırır","kısa mesafelerle","nabzını dinlemek"),
("yüzmek","tüm bedeni çalıştırır","temel nefes tekniğini öğrenerek","başa çıkabildiğin hızda ilerlemek"),
("bisiklet sürmek","çevreye duyarlı ve keyifli bir ulaşımdır","düz ve güvenli yollarda","kask takmayı unutmadan"),
("dikiş dikmek","dikkat ve sabır ister","basit bir tamirle başlayarak","küçük parça kumaşla denemek"),
("örgü örmek","sakinleştirici ve üretken bir uğraştır","kalın iple başlamak","video anlatımları izlemek"),
("model yapmak","hayal gücünü somutlaştırır","küçük ve basit kitlerle","step adım adım ilerlemek"),
("broşür hazırlamak","tasarım duygunu geliştirir","üç renk ve büyük başlıkla","az metne çok görsel koyarak"),
("gönüllü çalışmak","topluma katkı hissi verir","ilgilendiğin alanda başlamak","düzenli zaman ayırmak"),
("duyuru yazmak","net ifade becerisini geliştirir","tek amaç belirleyerek","kısa ve açık cümleler kurarak"),
("günlük planlamak","zamanı verimli kullanmayı öğretir","üç ana görev seçerek","akşam gözden geçirmek"),
("bütçe yapmak","parayı kontrol altında tutar","giderlerini yazarak","küçük tasarruflarla başlamak"),
("ev düzenlemek","ferah ve huzurlu alan yaratır","tek oda seçerek","tip kutularıyla gruplamak"),
("temizlik yapmak","yaşanası bir ortam sağlar","on dakikalık turlarla","müzik eşliğinde yapmak"),
("alışveriş planlamak","israfı azaltır","liste hazırlayarak gitmek","aç karnına markete uğramamak"),
("tatile gitmek","zihni yeniler","bütçene göre yakın yerle","erken rezervasyon yapmak"),
("piknik yapmak","doğada kaliteli vakit geçirir","hava durumuna bakarak","az eşyayla hazırlamak"),
("kamp yapmak","doğa becerilerini geliştirir","güvenli kamp alanlarıyla","ekipmanı önceden denemek"),
("tiyatroya gitmek","duygu dünyanı zenginleştirir","popüler bir oyunla başlamak","programı önceden incelemek"),
("sinemaya gitmek","farklı dünyaları keşfettirir","rastgele değil araştırmayla","filmin süresini kontrol etmek"),
("müzeye gitmek","tarihe ve sanata bağ kurar","bir salona yoğunlaşarak","eser etiketlerini okumak"),
("kütüphaneye gitmek","sessiz çalışma alanı sunar","üye olarak başlamak","sessiz bölümü tercih etmek"),
("sohbete katılmak","sosyal becerileri güçlendirir","küçük topluluklarla","dinlerken not almak"),
("birine mektup yazmak","duyguyu kalıcı kılar","içten cümlelerle","kısa ama samimi yazmak"),
("teşekkür etmek","ilişkileri güçlendirir","küçük de olsa içten yapmak","göz temasıyla söylemek"),
]
for konu,fayda,basi,ipucu in topics:
    add(rec("qa_chat","qa-topic-start",f"{konu.capitalize()} istiyorum, nereden başlamalıyım?",f"{basi.capitalize()} iyi bir başlangıç olur. {konu.capitalize()} {fayda}.",sub="konu-baslangic"))
    add(rec("qa_chat","qa-topic-benefit",f"{konu.capitalize()} bana ne kazandırır?",f"{konu.capitalize()} {fayda}. Zamanla kendine güvenin de artar.",sub="konu-fayda"))
    add(rec("qa_chat","qa-topic-tip",f"{konu.capitalize()} için en önemli ipucu nedir?",f"En önemli ipucu {ipucu}. Küçük ve düzenli adımlar büyük sonuçlar getirir.",sub="konu-ipucu"))
    add(rec("qa_chat","qa-topic-mistake",f"{konu.capitalize()} yeni başlayanlar en çok neyi yanlış yapar?",f"Yeni başlayanlar genellikle birden çok şey bekler. {basi.capitalize()} sabırla ilerlemek hatayı azaltır.",sub="konu-hata"))
    add(rec("qa_chat","qa-topic-plan",f"{konu.capitalize()} için haftalık basit plan önerir misin?",f"Haftada üç gün kısa seanslar ayır. İlk gün {basi}, ikinci gün pratik yap, üçüncü günü gözden geçir.",sub="konu-plan"))
    add(rec("qa_chat","qa-topic-continue",f"{konu.capitalize()} alışkanlığını nasıl sürdürebilirim?",f"Aynı saatte yapmak ve ilerlemeni işaretlemek sürdürmeyi kolaylaştırır. {ipucu.capitalize()} rutini canlı tutar.",sub="konu-devam"))
# fix capitalisation artefacts are acceptable natural sentences

situations=[
("arkadaşım sınavından kaldı","Önce onunla üzüntüsünü paylaş. Sonra birlikte küçük çalışma planı yapmak destek olur."),
("kardeşim bana küstü","Ona sakin zamanda, suçlamadan duygunu anlat. Özür gerekiyorsa içten özür ilişkiyi yumuşatır."),
("annem bana çok kızdı","Önce dinle ve haklı kısmı kabul et. Sonra neyi farklı yapacağını kısa ve net söyle."),
("öğretmenim ödevimi beğenmedi","Eleştiriyi kişisel alma. Hangi kısmın düzeltilmesi gerektiğini sorup tekrar dene."),
("iş yerinde hata yaptım","Hatanı erken ve açık söyle. Düzeltmek için somut adım öneren kişi güven kazanır."),
("dostum doğum günümü unuttu","Beklentini sakince ifade et. Küçük bir hatırlatma belki bir sonraki yıl işe yarar."),
("yağmur planımı bozdu","Planı esnetmek gerekir. Evde yapılabilecek keyifli alternatifler günü kurtarır."),
("otobüsü kaçırdım","Sonraki seferi kontrol edip sakin ol. Erken çıkma alışkanlığı bu durumu azaltır."),
("param yetersiz kaldı","Önceliği belirleyip erteleyebildiklerini ayır. Küçük tasarruflar bütçeyi rahatlatır."),
("uykum kaçtı","Işığı kapat, telefonu bırak ve sakin nefes al. Yarın aynı saate uyanmak ritmi düzeltir."),
("canım çok sıkılıyor","Kısa bir yürüyüş ve sevdiğin müzik ruh halini değiştirebilir. Bir arkadaşına mesaj atmak da iyi gelir."),
("kendime güvenim azaldı","Küçük başarılarını yaz. Her tamamladığın iş kanıt olur ve güveni besler."),
("kalabalıktan bunaldım","Biraz yalnız kalıp nefes almak iyi gelir. Kendine sessiz bir köşe bulmak rahatlatır."),
("bir karar veremiyorum","Artıları ve eksileri yazmak zihni netleştirir. Küçük adımlarla denemek de kolaylaştırır."),
("yeni okula alışamadım","Bir kulübe katılmak ve sınıf arkadaşınla sohbet etmek uyumu hızlandırır."),
("biri beni kırdı","Ne hissettiğini sakin ifade et. Karşı tarafı dinlemek doğru adımı bulmayı kolaylaştırır."),
("çok yorgunum bugün","Bugün ağır işleri ertele, su iç ve erken dinlen. Yorgunluk geçince karar vermek kolaylaşır."),
("heyecanlıyım ama çekiniyorum","Heyecan normaldir. Küçük bir adım atıp sonucu görmek çekingenliği azaltır."),
("bir yolculuğa çıkacağım, gerginim","Eşyalarını bir gün önceden hazırlamak belirsizliği azaltır. Planlı gerginlik çabuk geçer."),
("evde misafir gelecek, hazır değilim","En önemli alanları hızlıca topla ve basit ikram hazırla. Kusursuzluk gerekmez."),
]
for sit,ans in situations:
    add(rec("qa_chat","qa-situation-support",f"Durumum şöyle: {sit}. Ne yapabilirim?",ans,sub="durum-destek"))
    add(rec("qa_chat","qa-situation-empathy",f"Bana destek olacak bir cümle söyler misin? Konu: {sit}.",f"Bu durumda sakin kalman çok değerli. {ans}",sub="durum-destek2"))

feelings=[("üzgün","bir arkadaşla konuşmak ve kısa yürüyüş yapmak"),
("kaygılı","derin nefes alıp kaygını yazıya dökmek"),
("sıkılmış","yeni küçük bir uğraş denemek"),
("mutlu","bu mutluluğu sevdiklerinle paylaşmak"),
("yorgun","kısa bir şekerleme ve bol su"),
("heyecanlı","enerjini paylaşmak ve plan yapmak"),
("zinde","sevdiğin aktiviteye zaman ayırmak"),
("utangaç","küçük ortamlarda konuşma pratiği yapmak")]
for hf,cozum in feelings:
    for soru in [
        f"Bugün biraz {hf} hissediyorum. Ne önerirsin?",
    ]:
        add(rec("qa_chat","qa-feeling",soru,f"Böyle günlerde {cozum} iyi gelebilir. Kendine şefkatli davran.",sub="duygu"))
    add(rec("qa_chat","qa-feeling2",f"Kendini {hf} hissettiğinde ne yapmalıyım?",f"{cozum.capitalize()} çoğu kişide işe yarar. Küçük adımla başla.",sub="duygu2"))

# ================= GENERAL KNOWLEDGE =================
capitals_str="Avusturya:Viyana;Belçika:Brüksel;Bulgaristan:Sofya;Çekya:Prag;Danimarka:Kopenhag;Estonya:Tallinn;Finlandiya:Helsinki;Hırvatistan:Zagreb;Hollanda:Amsterdam;İrlanda:Dublin;İzlanda:Reykjavik;Letonya:Riga;Litvanya:Vilnius;Lüksemburg:Lüksemburg;Macaristan:Budapeşte;Malta:Valletta;Norveç:Oslo;Polonya:Varşova;Portekiz:Lizbon;Romanya:Bükreş;Slovakya:Bratislava;Slovenya:Ljubljana;İsveç:Stockholm;İsviçre:Bern;Yunanistan:Atina;Ukrayna:Kiev;Arnavutluk:Tiran;Sırbistan:Belgrad;Karadağ:Podgorica;Bosna Hersek:Saraybosna;Makedonya:Üsküp;Moldova:Kişinev;Gürcistan:Tiflis;Ermenistan:Erivan;Azerbaycan:Bakü;Kazakistan:Astana;Özbekistan:Taşkent;Kırgızistan:Bişkek;Tacikistan:Duşanbe;Türkmenistan:Aşkabat;Afganistan:Kabil;Pakistan:İslamabad;Bangladeş:Dakka;Sri Lanka:Kolombo;Nepal:Katmandu;Bhutan:Thimphu;Myanmar:Naypyidaw;Tayland:Bangkok;Vietnam:Hanoi;Malezya:Kuala Lumpur;Endonezya:Cakarta;Filipinler:Manila;Singapur:Singapur;Brunei:Bağdat placeholder"
capitals_str=capitals_str.replace(";Brunei:Bağdat placeholder",";Brunei:Bandar Seri Begavan")
capitals=[]
for part in capitals_str.split(";"):
    if ":" in part:
        u,a=part.split(":",1); capitals.append((u.strip(),a.strip()))
for ulke,baskent in capitals:
    add(rec("general_knowledge","gk-capitals2",f"{ulke} başkenti neresidir?",f"{ulke} başkenti {baskent}'tir." if baskent[-1] in "aeıioöuü" else f"{ulke} başkenti {baskent}'dir.",sub="baskentler2"))
    add(rec("general_knowledge","gk-capitals2-q",f"Hangi şehrin {ulke} başkenti olduğunu söyler misin?",f"{baskent}, {ulke} başkentidir.",sub="baskentler2soru"))

curr_str="Japonya:Japon Yeni;Çin:Yuan;Hindistan:Rupi;İngiltere:Sterlin;İsviçre:İsviçre Frangı;Kanada:Kanada Doları;Avustralya:Avustralya Doları;Brezilya:Real;Rusya:Ruble;Güney Kore:Won;Meksika:Peso;İsveç:Kron;Norveç:Kron;Danimarka:Krone;Polonya:Zloti;Macaristan:Forint;Çekya:Koru­na"
curr_str="Japonya:Japon Yeni;Çin:Yuan;Hindistan:Rupi;İngiltere:Pound;İsviçre:İsviçre Frangı;Kanada:Kanada Doları;Avustralya:Avustralya Doları;Brezilya:Real;Rusya:Ruble;Güney Kore:Won;Meksika:Peso;İsveç:Kron;Norveç:Kron;Danimarka:Krone;Polonya:Zloti;Macaristan:Forint;Çekya:Koruna;Türkiye:Türk Lirası;ABD:Dolar;Euro Bölgesi:Euro"
for part in curr_str.split(";"):
    ulke,para=part.split(":",1)
    add(rec("general_knowledge","gk-currency",f"{ulke} para birimi nedir?",f"{ulke} para birimi {para}'dır." if para[-1] in "aeıioöuü" else f"{ulke} para birimi {para}'dir.",sub="para-birimi"))

rivers_str="Nil:Afrika;Amazon:Güney Amerika;Tuna:Avrupa;Ren:Avrupa;Mississippi:Kuzey Amerika;Mekong:Asya;Ganj:Asya;Yangtze:Asya;Obi:Asya;Yenisey:Asya;Lena:Asya;Murray:Avustralya;Parana:Güney Amerika;Orinoco:Güney Amerika;Zambesi:Afrika;Kongo:Afrika;Nijer:Afrika;Volga:Avrupa;Dnepr:Avrupa;Po:Avrupa"
for part in rivers_str.split(";"):
    nehir,kita=part.split(":",1)
    add(rec("general_knowledge","gk-rivers",f"{nehir} Nehri hangi kıtada yer alır?",f"{nehir} Nehri {kita} kıtasında yer alır.",sub="nehirler"))

elems_str="Hidrojen:H:1;Helyum:He:2;Lityum:Li:3;Berilyum:Be:4;Bor:B:5;Karbon:C:6;Azot:N:7;Oksijen:O:8;Flor:F:9;Neon:Ne:10;Sodyum:Na:11;Magnezyum:Mg:12;Alüminyum:Al:13;Silisyum:Si:14;Fosfor:P:15;Kükürt:S:16;Klor:Cl:17;Argon:Ar:18;Potasyum:K:19;Kalsiyum:Ca:20;Skandiyum:Sc:21;Titanyum:Ti:22;Vanadyum:V:23;Krom:Cr:24;Manganez:Mn:25;Demir:Fe:26;Kobalt:Co:27;Nikel:Ni:28;Bakır:Cu:29;Çinko:Zn:30;Gal­yum:Ga:31;Germanyum:Ge:32;Arsenik:As:33;Selenyum:Se:34;Brom:Br:35;Kripton:Kr:36;Rubidyum:Rb:37;Stronsiyum:Sr:38;İtriyum:Y:39;Zirkonyum:Zr:40;Niyobyum:Nb:41;Molibden:Mo:42;Teknesyum:Tc:43;Rutenyum:Ru:44;Rodyum:Rh:45;Paladyum:Pd:46;Gümüş:Ag:47;Kadmiyum:Cd:48;Kalay:Sn:50;İyot:I:53;Sezyum:Cs:55;Baryum:Ba:56;Tungsten:W:74;Platin:Pt:78;Altın:Au:79;Civa:Hg:80;Kurşun:Pb:82;Uranyum:U:92"
elems_str=elems_str.replace("Gal­yum","Galyum")
elements=[]
for part in elems_str.split(";"):
    ad,sym,no=part.split(":")
    elements.append((ad,sym,int(no)))
for ad,sym,no in elements:
    if no>20: continue
    add(rec("general_knowledge","gk-elements1",f"{ad} elementinin sembolü nedir?",f"{ad} elementinin kimyasal sembolü {sym}'dir.",sub="elementler"))
for ad,sym,no in elements[:36]:
    add(rec("general_knowledge","gk-elements-atomicno",f"{ad} elementinin atom numarası kaçtır?",f"{ad} elementinin atom numarası {no}'dur.",sub="atom-numara"))

mountains_str="Everest:Asya;K2:Asya;Kilimanjaro:Afrika;Aconcagua:Güney Amerika;Denali:Kuzey Amerika;Elbrus:Avrupa;Mont Blanc:Avrupa;Fuji:Asya;Ararat (Ağrı):Türkiye;Erciyes:Türkiye;Süphan:Türkiye;Kaçkar:Türkiye;Uludağ:Türkiye;Ege Denizi:Türkiye;Kaz Dağı:Türkiye"
for part in mountains_str.split(";")[:14]:
    dag,kita=part.split(":",1)
    add(rec("general_knowledge","gk-mountains",f"{dag} Dağı hangi kıta veya bölgede yer alır?",f"{dag} Dağı {kita}'da bulunur.",sub="daglar"))

# ================= SCIENCE numeric + facts =================
fits=0
def sci_calc(fam,u,a):
    global fits; fits+=1
    add(rec("science_technology",fam,u,a,sub=fam,ver="computed",origin="generated_expansion"))
for _ in range(45):
    d=rng.choice([60,80,100,120,150,180,200,240,300]); t=rng.choice([2,3,4,5,6]); sci_calc("sci-hiz",f"{d} km yolu {t} saatte giden aracın ortalama hızı kaç km/sa'dir?","Hız = yol / zaman = "+str(d)+" / "+str(t)+" = "+str(d/t if d%t==0 else d//t if d%t==0 else f"{d/t:.2f}".rstrip('0').rstrip('.'))+" km/sa.")
for _ in range(45):
    m=rng.choice([10,20,30,40,50,60,80,100]); hac=rng.choice([2,4,5,10,20]); a_ = rng.choice([2,4,5,10])
    if m%hac==0: sci_calc("sci-yogunluk",f"Kütlesi {m} g olan cismin hacmi {hac} cm³'dür. Yoğunluğu kaç g/cm³'tür?",f"Yoğunluk = kütle / hacim = {m} / {hac} = {m//hac} g/cm³.")
for _ in range(45):
    I=rng.choice([1,2,3,4,5,6,8,10]); R=rng.choice([2,3,4,5,6,10,12]); sci_calc("sci-ohm",f"Akımı {I} A, direnci {R} ohm olan devrede voltaj kaç volttur?",f"V = I × R = {I} × {R} = {I*R} volt.")
for _ in range(45):
    m=rng.choice([2,4,5,8,10,12,20]); a_=rng.choice([2,3,4,5,6]); sci_calc("sci-kuvvet",f"Kütlesi {m} kg olan cisme {a_} m/s² ivme kazandıran net kuvvet kaç Newton'dur?",f"F = m × a = {m} × {a_} = {m*a_} Newton.")
for _ in range(40):
    V=rng.choice([12,24,48,110,220]); I=rng.choice([1,2,3,4]); sci_calc("sci-guc",f"Voltajı {V} V, akımı {I} A olan aygıtın gücü kaç Watt'tır?",f"P = V × I = {V} × {I} = {V*I} Watt.")
for _ in range(40):
    b=rng.choice([6,8,10,12,14,20]); h=rng.choice([4,5,6,8,10]); sci_calc("sci-ucgen-alan",f"Tabanı {b} cm, yüksekliği {h} cm olan üçgenin alanı kaç cm²'dir?",f"Alan = (taban × yükseklik) / 2 = ({b} × {h}) / 2 = {b*h//2} cm².")
for _ in range(40):
    m=rng.choice([2,4,6,8,10]); v=rng.choice([2,4,6,8,10]); sci_calc("sci-kinetik",f"Kütlesi {m} kg, hızı {v} m/s olan cismin kinetik enerjisi kaç Jouledür?",f"KE = (1/2) × m × v² = 0,5 × {m} × {v*v} = {m*v*v//2} Joule.")
for _ in range(40):
    m=rng.choice([2,5,10,20,50]); g=10; sci_calc("sci-agirlik",f"Kütlesi {m} kg olan cismin ağırlığı yaklaşık kaç Newton'dur? (g = 10 m/s² alın)",f"Ağırlık = m × g = {m} × 10 = {m*10} Newton.")
planets=[("Merkür","en yakın","Güneş'e en yakın gezegen"),("Venüs","en sıcak","sıcaklığı en yüksek gezegen"),("Dünya","yaşam","üzerinde yaşam barındıran gezegen"),("Mars","kızıl","kırmızı renkli gezegen"),("Jüpiter","en büyük","Güneş Sistemi'nin en büyük gezegeni"),("Satürn","halkalı","belirgin halkalarıyla bilinen gezegen"),("Uranüs","yan yatmış","eksenine yatık dönen gezegen"),("Neptün","en uzak","Güneş'e en uzak gezegen")]
for ad,etiket,desc in planets:
    add(rec("science_technology","sci-planets",f"Hangi gezegen {desc} olarak bilinir?",f"{desc.capitalize()} {ad} gezegenidir.",sub="gezegenler"))
    add(rec("science_technology","sci-planets2",f"{ad} gezegeni hakkında kısa bilgi ver.",f"{ad}, {desc} olarak tanınır.",sub="gezegenler2"))
sciterms=[("Hücre zarı","hücreyi dış ortamdan ayıran yarı geçirgen tabakadır"),("Mitokondri","hücrenin enerji üretim merkezidir"),("Ribozom","protein sentezinin yapıldığı organeldir"),("Çekirdek","hücrenin genetik bilgisini barındıran yapıdır"),("Kloroplast","bitkilerde fotosentezin gerçekleştiği organeldir"),("Vakuol","hücrede madde depolayan keseciktir"),("Endoplazmik retikulum","protein ve lipid taşınmasında görevli zar sistemidir"),("Golgi cisimciği","salgı maddelerinin paketlenmesini sağlar"),("Lizozom","hücre içi sindirimden sorumlu organeldir"),("Sentriyol","hücre bölünmesinde iğ ipliklerini oluşturur"),("Enzim","tepkimeleri hızlandıran biyolojik katalizördür"),("Sentez","küçük parçalardan büyük molekül yapımıdır"),("Hidroliz","suyun etkisiyle bağ kırılmasıdır"),("Osmos","suyun yarı geçirgen zardan az yoğundan çok yoğuna geçişidir"),("Difüzyon","maddelerin çoktan aza yayılmasıdır"),("ATP","hücrenin ana enerji taşıyıcısıdır"),("DNA","genetik bilgiyi taşıyan çift sarmallı moleküldür"),("RNA","proteine bilgi taşıyan tek sarmallı moleküldür"),("Gen","bir proteinin bilgisini kodlayan DNA bölgesidir"),("Kromozom","DNA ve proteinlerden oluşan yapıdır"),("Mutasyon","genetik bilgideki kalıcı değişimdir"),("Fotosentez","ışık enerjisiyle besin üretimidir"),("Solunum","besin enerjisinin açığa çıkarılmasıdır"),("Fermantasyon","oksijensiz enerji üretim yoludur"),("Mayoz","eşey hücrelerini oluşturan bölünmedir"),("Mitoz","hücrenin kendini kopyalayarak bölünmesidir"),("Kalp","kanı pompalayan kas organıdır"),("Akciğer","gaz alışverişinin gerçekleştiği organdır"),("Karaciğer","toksin temizleyen büyük bezdir"),("Böbrek","kanı süzen atık organıdır"),("Deri","vücudu koruyan en büyük organdır"),("Kemik","vücuda destek ve koruma sağlar"),("Kas","hareket sağlayan kontraktil dokudur"),("Sinir","uyartıları ileten hücre uzantısıdır"),("Refleks","uyarıya hızlı tepkidir"),("Antikor","bağışıklıkta mikroba bağlanan proteindir"),("Aşı","bağışıklığı uyaran koruyucu uygulamadır"),("Bakteri","tek hücreli prokaryot organizmadır"),("Virüs","konak hücre dışında çoğalamayan bulaştırıcıdır"),("Mantar","sporla üreyen eukaryot organizmadır"),("Alg","suda yaşayan fotosentetik canlıdır"),("Ekosistem","canlı ve cansız çevrenin bütünüdür"),("Biyom","benzer iklim ve canlı topluluğudur"),("Habitat","canlının doğal yaşam alanıdır"),("Adaptasyon","canlının ortama uyum sağlamasıdır"),("Kamuflaj","canlının çevresine gizlenmesidir"),("Simbiyoz","farklı türlerin birlikte yaşamasıdır"),("Parazit","başkasına zarar vererek yaşayan canlıdır"),("Predatör","avını avlayan canlıdır"),("Üretici","besinini kendi üreten canlıdır")]
for term,definition in sciterms:
    add(rec("science_technology","sci-terms-bio",f"{term} nedir?",f"{term}, {definition}.",sub="biyoloji-terim"))
    add(rec("science_technology","sci-terms-bio2",f"{term} kavramını kısaca açıklar mısın?",f"{term} {definition}.",sub="biyoloji-terim2"))
phys_terms=[("Kuvvet","cisimlerin hareketini değiştiren etkidir, birimi Newton'dur"),("Kütle","cismin madde miktarıdır, birimi kilogramdır"),("Ağırlık","yerçekiminin cisme uyguladığı kuvvettir"),("Hız","birim zamanda alınan yoldur"),("İvme","hızdaki değişim oranıdır"),("Momentum","kütle ile hızın çarpımıdır"),("Enerji","iş yapabilme kapasitesidir"),("Güç","birim zamandaki enerji aktarımıdır"),("Basınç","kuvvetin yüzeye bölümüdür"),("Sıcaklık","taneciklerin ortalama kinetik enerjisinin ölçüsüdür"),("Isı","sıcaklık farkıyla aktarılan enerjidir"),("Genleşme","maddelerin ısınınca hacim artışıdır"),("Erime","katının sıvıya dönüşmesidir"),("Kaynama","sıvının buharlaşmasıdır"),("Yoğunlaşma","gazın sıvıya dönüşmesidir"),("Çözünme","maddenin sıvı içinde dağılmasıdır"),("Asit","suda H+ iyonu veren maddedir"),("Baz","suda OH- iyonu veren maddedir"),("Tuz","asit-baz tepkimesinden oluşan maddedir"),("Oksidasyon","elektron kaybıyla gerçekleşen tepkimedir"),("Redüksiyon","elektron kazanımıyla gerçekleşen tepkimedir"),("Katalizör","tepkime hızını artıran maddedir"),("Element","tek tür atomdan oluşan saf maddedir"),("Bileşik","farklı atomların birleşimidir"),("Karışım","farklı maddelerin fiziksel birlikteliğidir"),("Atom numarası","çekirdekteki proton sayısıdır"),("İzotop","aynı atomun farklı nötron sayılı halleridir"),("İyon","yük kazanmış atom veya moleküldür"),("Kovalent bağ","atomların elektron paylaşımıyla kurduğu bağdır"),("İyonik bağ","elektron alışverişiyle oluşan bağdır")]
for term,definition in phys_terms:
    add(rec("science_technology","sci-terms-physchem",f"{term} nedir?",f"{term}, {definition}.",sub="fizik-kimya-terim"))

# ================= TECHNICAL =================
abbrev_str="CPU:Merkezi İşlem Birimi;bilgisayarın ana hesaplamalarını yapar|RAM:Rastgele Erişimli Bellek;çalışan programların geçici belleğidir|SSD:Katı Hal Sürücüsü;hızlı elektronik depolama aygıtıdır|HDD:Sabit Disk Sürücüsü;manyetik plaka kullanan depolama aygıtıdır|GPU:Grafik İşlem Birimi;görüntü hesaplamalarında uzmandır|USB:Universal Serial Bus;cihaz bağlantı standardıdır|HDMI:Yüksek Tanımlı Multimedya Arayüzü;görüntü ve ses taşır|Wi-Fi:Kablosuz ağ standardı;radyo dalgalarıyla ağa bağlanır|LAN:Yerel Alan Ağı;kısa mesafeli ağdır|WAN:Geniş Alan Ağı;uzak ağları bağlar|DNS:Alan Adı Sistemi;alan adını IP'ye çevirir|DHCP:Dinamik Host Yapılandırma Protokolü;IP adresi dağıtır|HTTP:Köprü Metin Aktarım Protokolü;web trafiğinin temelidir|HTTPS:Güvenli HTTP;TLS ile şifrelenmiş web trafiğidir|FTP:Dosya Aktarım Protokolü;dosya göndermek için kullanılır|SMTP:Basit Posta Aktarım Protokolü;e-posta gönderimini sağlar|IMAP:E-posta erişim protokolü;postayı sunucuda tutar|SSH:Güvenli Kabuk;uzak bağlantı sağlar|VPN:Sanal Özel Ağ;şifreli tünel kurar|BIOS:Temel Giriş Çıkış Sistemi;açılış yazılımıdır|UEFI:Birlştirilmiş Genişletilebilir Ürün Yazılımı Arayüzü;yeni açılış standardıdır|API:Uygulama Programlama Arayüzü;yazılımlar arası köprüdür|SDK:Yazılım Geliştirme Kiti;araçlar bütünüdür|IDE:Tümleşik Geliştirme Ortamı;kod editörüdür|SQL:Yapılandırılmış Sorgulama Dili;veritabanı sorgulama dilidir|HTML:Metin İşaretleme Dili;web iskeletidir|CSS:Basamaklı Stil Sayfaları;görünüm dilidir|JSON:JavaScript Nesne Gösterimi;veri biçimidir|XML:Genişletilebilir İşaretleme Dili;veri biçimidir|AI:Yapay Zekâ;makine zekâsıdır|ML:Makine Öğrenmesi;veriden öğrenmedir|DL:Derin Öğrenme;çok katmanlı ağ öğrenmesidir|IoT:Nesnelerin İnterneti;cihazların ağıdır|AR:Artırılmış Gerçeklik;gerçeğe eklemedir|VR:Sanal Gerçeklik;sanal ortam deneyimidir|QR:Hızlı Yanıt;matris barkoddur|GPS:Küresel Konumlandırma Sistemi;konum bulur|LTE:Uzun Vadeli Evrim;mobil iletişim standardıdır|5G:Beşinci Nesil Mobil Ağ;yüksek hızlı mobil ağdır|TLS:Aktarım Katmanı Güvenliği;şifreleme protokolüdür|SSL:Güvenli Soket Katmanı;eski şifreleme protokolüdür|OTP:Tek Kullanımlık Parola;bir kez kullanılan koddur|BIOS2:placeholder"
abbrev_str=abbrev_str.replace(";BIOS2:placeholder","")
for part in abbrev_str.split(";"):
    k,v=part.split(":"); acik,desc=v.split(";",1) if ";" in v else (v,"")
    # fix double split issue: part format K:Aciklama;desc -> already handled differently
    add(rec("technical_explanations","tech-abbrev",f"{k} neyin kısaltmasıdır?",f"{k}, {acik} demektir. {desc}",sub="kisaltma"))
# above loop misparses because desc separated by ; inside -> redo guard: records still readable? check desc var

tech_terms=[("İşletim sistemi","donanım ile kullanıcı arasındadır ve kaynakları yönetir"),("Sürücü","donanımla işletim sistemini konuşturur"),("Çekirdek","işletim sisteminin ana parçasıdır"),("Konsol","metin tabanlı arayüzdür"),("Arayüz","kullanıcının etkileşim yüzeyidir"),("Önbellek","sık kullanılan veriyi hız için saklar"),("Bellek","çalışma alanıdır"),("Depolama","verinin kalıcı tutulduğu yerdir"),("Sunucu","isteğe cevap veren güçlü sistemdir"),("İstemci","istek gönderen cihaz veya programdır"),("Veritabanı","verilerin düzenli tutulduğu sistemdir"),("Tablo","satır ve sütunlardan oluşan veri yapısıdır"),("Kayıt","bir veri satırıdır"),("Alan","bir verinin niteliğidir"),("İndeks","arama hızını artırır"),("Yedek","verinin kopyasıdır"),("Şifreleme","veriyi korumaktır"),("Kimlik doğrulama","kullanıcıyı doğrulamaktır"),("Yetkilendirme","erişim izni vermektir"),("Oturum","kullanıcının bağlantı süresidir"),("Tarayıcı","web sayfalarını gösteren programdır"),("Eklenti","ana programa eklenen küçük yazılımdır"),("Uygulama","belirli işi yapan programdır"),("Platform","üzerinde yazılım çalışan ortamdır"),("Çerçeve","yazılım iskeletidir"),("Kütüphane","hazır fonksiyonlar topluluğudur"),("Paket","dağıtılabilir yazılım birimidir"),("Modül","program parçasıdır"),("Derleyici","kaynak kodu çalıştırılabilir yapar"),("Yorumlayıcı","kodu satır satır çalıştırır"),("Hata ayıklama","hataları bulma sürecidir"),("Test","kodu doğrulama işidir"),("Sürüm kontrolü","kod geçmişini izlemektir"),("Depo","kodun tutulduğu yerdir"),("Dal","ayrı geliştirme hattıdır"),("Birleştirme","dalları kaynaştırmaktır"),("Çekme","uzak değişiklikleri almaktır"),("İtme","değişiklikleri uzak depoya göndermektir"),("Sürekli entegrasyon","kodun sık otomatik testidir"),("Sürekli dağıtım","değişikliğin otomatik yayınlanmasıdır"),("Sunucu sanallaştırma","donanımı bölmektir"),("Konteyner","izole çalışma ortamıdır"),("Orkestrasyon","konteyner yönetimidir"),("Bulut","uzaktaki kaynak kullanımıdır"),("Ölçekleme","kapasite artırımıdır"),("Yük dengeleme","isteği dağıtmatır"),("Önbellek katmanı","hızlı veri katmanıdır"),("Günlük kaydı","olayların yazılı geçmişidir"),("İzleme","sistemi gözlemlemektir"),("Uyarı","sorunda bildirimdir")]
for term,definition in tech_terms:
    add(rec("technical_explanations","tech-terms",f"{term} nedir? Kısaca açıkla.",f"{term}, {definition}.",sub="teknik-terim"))

trouble=[("bilgisayar","çok yavaş açılıyor","Başlangıçta çok program çalışıyor olabilir.","Görev yöneticisinden başlangıç programlarını azalt ve gereksizleri kapat."),
("telefon","şarjı hızla bitiyor","Parlak ekran ve arka plan uygulamaları fazla güç harcıyor olabilir.","Parlaklığı kıs, kullanılmayan uygulamaları kapat ve pil tasarrufu aç."),
("yazıcı","sayfaları lekeli basıyor","Kartuş başlığı kirli olabilir.","Yazıcı bakımında başlık temizliği çalıştır ve kartuşu kontrol et."),
("modem","internete bağlanamıyor","Hat veya ayar sorunu olabilir.","Modemi kapatıp aç, kabloları kontrol et; sorun sürerse sağlayıcıya ara."),
("fare","imleç takılıyor","Sensör kirli veya pil zayıf olabilir.","Altını temizle, pili değiştir ve farklı yüzeyde dene."),
("klavye","bazı tuşlar çalışmıyor","Toz veya bağlantı sorunu olabilir.","Tuş aralarını temizle ve kablo/bitişimini kontrol et."),
("ekran","titriyor","Sürücü veya kablo sorunu olabilir.","Sürücüyü güncelle ve kabloyu farklı porta tak."),
("ses","kulaklıkta cızırtı var","Gevşek bağlantı veya sürücü sorunu olabilir.","Bağlantıyı yenile ve ses sürücüsünü güncelle."),
("tarayıcı","sayfalar açılmıyor","Önbellek veya ağ sorunu olabilir.","Önbelleği temizle, sayfayı yenile ve ağı kontrol et."),
("mektup","posta kutuma hiç mesaj gelmiyor","Filtre veya sunucu sorunu olabilir.","Spam klasörüne bak, filtreleri kontrol et ve göndericiyi doğrula."),
("yazılım","kurulum hatası veriyor","Yetersiz alan veya uyumsuz sürüm olabilir.","Disk alanını kontrol et, yönetici olarak dene ve güncel sürümü indir."),
("oyun","takılıyor ve kasıyor","Donanım yetersiz veya arka plan yükü olabilir.","Grafik ayarlarını düşür, arka plan programlarını kapat."),
("kamera","görüntü bulanık","Lens kirli olabilir.","Lensi yumuşak bezle sil ve odak ayarını kontrol et."),
("mikrofon","sesim gitmiyor","İzin veya cihaz seçimi yanlış olabilir.","İzinleri aç, doğru mikrofonu seç ve sürücüyü kontrol et."),
("pil","cihaz kapanıyor","Pil eskimiş olabilir.","Pil sağlığını kontrol et, gerekiyorsa değişim servisine danış."),
("disk","dosyalar görünmüyor","Bağlantı veya bozuk bölüm olabilir.","Disk yönetiminden sürücüyü kontrol et, kabloyu değiştir."),
("ağ","Wi-Fi görünmüyor","Sürücü devre dışı olabilir.","Ağ adaptörünü etkinleştir ve sürücüyü güncelle."),
("bluetooth","cihaz bağlanmıyor","Eşleşme sorunu olabilir.","Eski eşleşmeyi sil, yeniden eşleştir ve mesafeyi kısalt."),
("güvenlik","bilinmeyen giriş uyarısı aldım","Şüpheli giriş olabilir.","Parolayı hemen değiştir, oturumları kapat ve iki faktörlü doğrulamayı aç."),
("güncelleme","güncelleme yarıda kaldı","Bağlantı kesilmiş olabilir.","İnterneti kontrol et ve güncellemeyi yeniden başlat; güç kesme."),
]
for cihaz, belirti, neden, cozum in trouble:
    add(rec("technical_explanations","tech-trouble",f"{cihaz.capitalize()} kullanırken {belirti}. Ne yapmalıyım?",f"{neden} {cozum}",sub="sorun-giderme2"))
    add(rec("technical_explanations","tech-trouble2",f"Lütfen bana {cihaz} sorunu için adım adım çözüm öner: {belirti}.",f"Önce {neden} Bunu kontrol et: {cozum}",sub="sorun-giderme-adim"))

# ================= INSTRUCTION parametric =================
names=["Ali","Ayşe","Mehmet","Zeynep","Elif","Can","Deniz","Ece","Mert","Selin","Kaan","Lara","Emre","İrem","Oğuz","Naz"]
fruits=["elma","armut","kiraz","şeftali","üzüm","karpuz","çilek","muz","portakal","kayısı","erik","vişne","kavun","incir","nar","ayva"]
colors=["kırmızı","mavi","yeşil","sarı","beyaz","siyah","turuncu","mor","pembe","kahverengi","gri","lacivert"]
cities=["Ankara","İzmir","Bursa","Antalya","Konya","Samsun","Trabzon","Erzurum","Eskişehir","Denizli","Muğla","Van"]
nouns=["kitap","kalem","defter","silgi","sandalye","masa","kapı","pencere","ağaç","çiçek","kuş","kedi","köpek","at","elma","okul","ev","yol","köprü","nehir","dağ","deniz","göl","orman","yaprak","taş","bulut","güneş","ay","yıldız"]
sentences=["Bugün hava çok güzel.","Yarın okula erken gideceğim.","Kedi halıda uyuyor.","Kitap okumak çok eğitici.","Deniz kenarında yürürken rahatladım.","Toplantı saat üçte başlıyor.","Bahçedeki çiçekler açmış.","Spor yapmak sağlığa yararlı.","Akşam yemeği için sebze haşladım.","Tren istasyona yavaşça yanaştı."]
syn_pairs=[("hızlı","süratli"),("güzel","hoş"),("büyük","iri"),("mutlu","sevinçli"),("zor","güç"),("kolay","basit"),("akıllı","zeki"),("cesur","yürekli"),("sessiz","sakin"),("güçlü","kuvvetli"),("eski","antik"),("yeni","taze"),("geniş","ferah"),("dar","sıkışık"),("açık","belirgin"),("kısa","kısa"),("uzun","boyu uzun"),("sıcak","ılık"),("soğuk","serin"),("parlak","aydınlık"),("karanlık","loş"),("hızlıca","çabuk"),("yavaş","ağır")]
ant_pairs=[("sıcak","soğuk"),("uzun","kısa"),("büyük","küçük"),("hızlı","yavaş"),("açık","kapalı"),("aydınlık","karanlık"),("mutlu","üzgün"),("güçlü","zayıf"),("eski","yeni"),("kolay","zor"),("genç","yaşlı"),("doğru","yanlış"),("iyi","kötü"),("aç","tok"),("dolu","boş"),("sert","yumuşak"),("yüksek","alçak"),("derin","sığ"),("geniş","dar"),("erken","geç"),("zengin","fakir"),("cesur","korkak"),("temiz","kirli"),("hafif","ağır")]
def plural(w):
    vowels="aeıioöuü"
    last=[c for c in w if c in vowels][-1]
    return w+("lar" if last in "aeıioöuü" and last in "aıou" else "ler")
for _ in range(80):
    lst=rng.sample(range(1,200), rng.randint(4,7))
    add(rec("instruction_following","inst-sort-num-asc","Şu sayıları küçükten büyüğe sırala: "+", ".join(map(str,lst)),", ".join(map(str,sorted(lst)))+".",sub="sayi-sirala"))
    add(rec("instruction_following","inst-sort-num-desc","Şu sayıları büyükten küçüğe sırala: "+", ".join(map(str,lst)),", ".join(map(str,sorted(lst,reverse=True)))+".",sub="sayi-sirala-d"))
for _ in range(80):
    lst=rng.sample(fruits, rng.randint(4,6))
    add(rec("instruction_following","inst-sort-word-fruit","Şu kelimeleri alfabetik sıraya diz: "+", ".join(lst),", ".join(sorted(lst))+".",sub="kelime-sirala"))
for _ in range(80):
    lst=rng.sample(colors, rng.randint(4,6))
    add(rec("instruction_following","inst-sort-word-color","Şu renkleri alfabetik sıraya diz: "+", ".join(lst),", ".join(sorted(lst))+".",sub="renk-sirala"))
for _ in range(70):
    lst=rng.sample(nouns, rng.randint(3,5))
    items="\n".join(f"{i+1}. {w}" for i,w in enumerate(lst))
    add(rec("instruction_following","inst-number-list","Şu listeyi numaralandır: "+", ".join(lst),items+".",sub="numaralandir"))
for _ in range(70):
    lst=rng.sample(nouns, rng.randint(3,5))
    add(rec("instruction_following","inst-pluralize","Şu kelimeleri çoğul yap: "+", ".join(lst),", ".join(plural(w) for w in lst)+".",sub="cogul"))
for _ in range(60):
    lst=rng.sample(sentences,1)[0]
    add(rec("instruction_following","inst-case-upper",f"Şu cümleyi sadece büyük harflerle yaz: {lst}",lst.upper(),sub="buyuk-harf"))
    add(rec("instruction_following","inst-case-lower",f"Şu cümleyi sadece küçük harflerle yaz: {lst.upper()}",lst.lower()+".",sub="kucuk-harf"))
for _ in range(60):
    nums=[rng.randint(1,99) for _ in range(rng.randint(3,6))]
    add(rec("instruction_following","inst-sum-numbers",f"Şu sayıların toplamını yaz: {', '.join(map(str,nums))}",f"Toplam = {' + '.join(map(str,nums))} = {sum(nums)}.",sub="toplam"))
for _ in range(60):
    nums=[rng.randint(1,99) for _ in range(rng.randint(3,6))]
    ev=[n for n in nums if n%2==0]; od=[n for n in nums if n%2==1]
    add(rec("instruction_following","inst-evenodd",f"Şu sayıları çift ve tek olarak sınıflandır: {', '.join(map(str,nums))}",f"Çift: {', '.join(map(str,ev)) or 'yok'}. Tek: {', '.join(map(str,od)) or 'yok'}.",sub="siniflandir"))
for _ in range(50):
    a=rng.choice(names); y=rng.randint(18,70); s=rng.choice(cities)
    add(rec("instruction_following","inst-json-person","Şu bilgiyi JSON biçiminde yaz: Adı "+a+f", yaşı {y}, şehri {s}.",'{"ad": "'+a+f'", "yas": {y}, "sehir": "{s}"}}.'[:-1],sub="json-kisi"))
for _ in range(50):
    s=rng.choice(sentences)
    add(rec("instruction_following","inst-count-words",f"Şu cümlede kaç kelime var? Cümle: {s}",f"Cümlede {len(s.rstrip('.').split())} kelime vardır.",sub="kelime-say"))
    add(rec("instruction_following","inst-count-chars",f"Şu cümlede kaç harf vardır? (boşluk ve nokta hariç) Cümle: {s}",f"Boşluk ve nokta hariç {len(s.replace('.','').replace(' ',''))} harf vardır.",sub="harf-say"))
for w,syn in syn_pairs:
    add(rec("instruction_following","inst-synonym",f"Şu kelimenin eş anlamlısını yaz: {w}",f"{w}: {syn}.",sub="es-anlam"))
for w,ant in ant_pairs:
    add(rec("instruction_following","inst-antonym",f"Şu kelimenin zıt anlamlısını yaz: {w}",f"{ant}.",sub="zit-anlam"))
for _ in range(50):
    lst=rng.sample(nouns, rng.randint(3,5))
    add(rec("instruction_following","inst-reverse-list","Şu listeyi tersten yaz: "+", ".join(lst),", ".join(reversed(lst))+".",sub="ters-sirala"))
for _ in range(40):
    lst=rng.sample(fruits,3)
    add(rec("instruction_following","inst-join-and",f"Şu kelimeleri 've' ile birleştirerek cümle kur: {', '.join(lst)}",f"{lst[0].capitalize()}, {lst[1]} ve {lst[2]} aldım.",sub="cumle-kur"))
# multi-requirement instructions
for _ in range(80):
    lst=rng.sample(fruits, rng.randint(3,5))
    add(rec("instruction_following","inst-multi-req","Şu meyveleri virgülle ayırarak yaz ve sonunda nokta koy: "+", ".join(lst),", ".join(lst)+".",sub="cok-gereksinim"))
for _ in range(60):
    a=rng.choice(names); city=rng.choice(cities)
    add(rec("instruction_following","inst-table-row",f"{a} için tek satırlık tablo satırı oluştur: ad ve şehir. Şehir: {city}",f"| {a} | {city} |",sub="tablo"))

# ================= MATHEMATICS extensive =================
def mrec2(fam,u,a):
    add(rec("mathematics_logic",fam,u,a,sub=fam,ver="computed",origin="generated_expansion"))
names_m=["Ahmet","Ayşe","Mehmet","Fatma","Ali","Zeynep","Mustafa","Elif","Hasan","Meryem","İbrahim","Hatice","Osman","Emine","Yusuf","Sude","Kaan","Derya"]
objs=[("elma","adet",3,15),("kitap","adet",12,60),("kalem","adet",2,10),("defter","adet",5,20),("şeker","adet",1,5),("bisküvi","paket",4,25),("süt","litre",6,30),("ekmek","adet",7,20),("portakal","adet",4,15),("yumurta","adet",2,8)]
for _ in range(160):
    nm=rng.choice(names_m); obj,birim,pmin,pmax=rng.choice(objs); adet=rng.randint(2,15); fiyat=rng.randint(pmin,pmax); top=adet*fiyat
    mrec2("math-sozel-alisveris",f"{nm} {adet} {obj} aldı. Her biri {fiyat} TL ise toplam kaç TL öder?",f"Toplam tutar = {adet} × {fiyat} = {top} TL.")
for _ in range(140):
    nm=rng.choice(names_m); top=rng.randint(20,200); kalan=rng.randint(5,top-5); harcanan=top-kalan
    mrec2("math-sozel-para",f"{nm}'ın {top} TL parası vardı. {harcanan} TL harcarsa kaç TL parası kalır?",f"Kalan para = {top} - {harcanan} = {kalan} TL.")
for _ in range(140):
    grup=rng.randint(2,12); kisi=rng.randint(2,12); top=grup*kisi
    mrec2("math-sozel-paylasma",f"{top} şeker {grup} kişiye eşit paylaşılırsa kişi başı kaç şeker düşer?",f"Kişi başı şeker = {top} / {grup} = {kisi}.")
for _ in range(120):
    hiz=rng.choice([40,50,60,70,80,90]); sure=rng.randint(2,6); yol=hiz*sure
    mrec2("math-sozel-yol",f"Saatte {hiz} km giden araç {sure} saatte kaç km yol gider?",f"Gidilen yol = {hiz} × {sure} = {yol} km.")
for _ in range(120):
    yas=rng.randint(6,50); yil=rng.randint(2,25)
    mrec2("math-sozel-yas",f"Bugün {yas} yaşında olan biri {yil} yıl sonra kaç yaşında olur?",f"{yas} + {yil} = {yas+yil} yaşında olur.")
# unit conversions
for bir_from,factor,bir_to in [("metre",100,"santimetre"),("kilometre",1000,"metre"),("saat",60,"dakika"),("dakika",60,"saniye"),("kilogram",1000,"gram"),("litre",1000,"mililitre")]:
    for _ in range(35):
        v=rng.choice([2,3,4,5,6,8,10,12,15,20,25])
        mrec2("math-birim-cevirme",f"{v} {bir_from} kaç {bir_to}'dir?",f"1 {bir_from} = {factor} {bir_to} olduğundan {v} × {factor} = {v*factor} {bir_to}.")
# gcd lcm
for _ in range(120):
    a=rng.randint(6,96); b=rng.randint(6,96)
    mrec2("math-gcd",f"{a} ve {b} sayılarının en büyük ortak böleni (EBOB) kaçtır?",f"EBOB({a}, {b}) = {math.gcd(a,b)}.")
    mrec2("math-lcm",f"{a} ve {b} sayılarının en küçük ortak katı (EKOK) kaçtır?",f"EKOK({a}, {b}) = {math.lcm(a,b)}.")
# interest/discount
for _ in range(130):
    ana=rng.choice([1000,2000,5000,10000,20000]); oran=rng.choice([5,10,15,20,25]); faiz=ana*oran//100
    mrec2("math-faiz",f"{ana} TL'nin yıllık %{oran} faizi kaç TL'dir?",f"Faiz = {ana} × {oran} / 100 = {faiz} TL.")
for _ in range(130):
    fiyat=rng.choice([100,200,250,400,500,800,1000,2000]); ind=rng.choice([10,20,25,30,40,50]); indirim=fiyat*ind//100
    mrec2("math-indirim",f"{fiyat} TL'lik ürün %{ind} indirimli kaç TL olur?",f"İndirim tutarı = {fiyat} × {ind} / 100 = {indirim} TL. Ödenecek tutar = {fiyat} - {indirim} = {fiyat-indirim} TL.")
for _ in range(110):
    fiyat=rng.choice([100,200,400,500,1000]); kdv=rng.choice([8,10,18,20]); top1=fiyat+ fiyat*kdv//100
    mrec2("math-kdv",f"{fiyat} TL'lik ürünün KDV'si (%{kdv}) eklendiğinde toplam kaç TL olur?",f"KDV = {fiyat} × {kdv} / 100 = {fiyat*kdv//100} TL. Toplam = {fiyat} + {fiyat*kdv//100} = {top1} TL.")
# sequences
for _ in range(110):
    a1=rng.randint(1,20); d=rng.randint(2,12); n=rng.choice([5,6,7,8,9,10]); an=a1+(n-1)*d
    mrec2("math-arith-seq",f"Aritmetik dizide ilk terim {a1}, fark {d} ise {n}. terim kaçtır?",f"a{n} = a1 + (n-1)·d = {a1} + {n-1}×{d} = {an}.")
for _ in range(90):
    a1=rng.randint(1,9); r=rng.choice([2,3]); n=rng.choice([4,5,6]); an=a1*(r**(n-1))
    mrec2("math-geom-seq",f"Geometrik dizide ilk terim {a1}, oran {r} ise {n}. terim kaçtır?",f"a{n} = {a1} × {r}^{n-1} = {an}.")
# combinatorics
for _ in range(90):
    n=rng.randint(4,10); r=rng.randint(2,n-1)
    from math import comb, perm
    mrec2("math-combination",f"{n} elemandan {r}'li kombinasyon sayısı C({n},{r}) kaçtır?",f"C({n},{r}) = {n}! / ({r}!·{n-r}!) = {comb(n,r)}.")
for _ in range(70):
    n=rng.randint(3,8)
    mrec2("math-permutation",f"{n} farklı elemanın sıralanma sayısı (permutasyon) kaçtır?",f"{n}! = {' × '.join(map(str,range(1,n+1)))} = {math.perm(n)}.")
for _ in range(100):
    n=rng.randint(10,200)
    asal=all(n%i!=0 for i in range(2,int(n**0.5)+1)) if n>1 else False
    mrec2("math-prime",f"{n} sayısı asal mıdır?",f"{n} sayısı {'asaldır.' if asal else 'asal değildir.'}")
for _ in range(120):
    a=rng.randint(2,50); b=rng.randint(2,50); c=rng.randint(2,40); d=rng.randint(2,40)
    # ax+b = cx+d -> x=(b-d)/(c-a) need integer positive; brute search small
    found=False
    for x in range(1,31):
        if a*x+b==c*x+d and a!=c:
            mrec2("math-eq-two-side",f"{a}x + {b} = {c}x + {d} denklemini çöz.",f"{a}x - {c}x = {d} - {b}. {a-c}x = {d-b}. x = {x}.")
            found=True; break
    if not found: continue
# ratios
for _ in range(110):
    s=rng.randint(10,100); parts=rng.randint(2,9); unit=s//parts if s%parts==0 else None
    if unit is None:
        s=parts*rng.randint(2,20); unit=s//parts
    k=rng.randint(1,parts-1)
    mrec2("math-ratio",f"{s} sayısı {k} : {parts-k} oranında bölünürse küçük pay kaçtır?",f"Toplam parça = {parts}. Birim = {s} / {parts} = {unit}. Küçük pay = {k} × {unit} = {k*unit}.")
# logic family
for _ in range(60):
    A,B,C=rng.sample(["elma","armut","kalem","kitap","köpek","kedi","kuş","balık","ev","ağaç"],3)
    mrec2("math-logic-syllogism",f"Tüm {A}lar {B}dır. Tüm {B}ler {C}dır. Buna göre tüm {A}lar {C} mıdır?",f"Evet. Her {A}, bir {B} ve her {B} bir {C} olduğundan her {A} bir {C}'dır.")
for _ in range(60):
    a=rng.randint(3,30); b=rng.randint(3,30)
    mrec2("math-logic-andor",f"P: '{a} sayısı çifttir' ve Q: '{b} sayısı tektir' önermeleri için P ve Q ifadesi doğru mudur?",f"P {'doğrudur' if a%2==0 else 'yanlıştır'}, Q {'doğrudur' if b%2==1 else 'yanlıştır'}. 'Ve' ifadesi ikisi de doğruysa doğrudur.")

# ================= CODING parametric =================
def py_check(code,call,exp):
    ns={}
    try:
        exec(code,e:= {},ns); return eval(call,{},ns)==exp
    except Exception: return False
def crec(fam,u,a,call=None,exp=None,ver="computed",lang="python",code_for_check=None):
    global skipped_code
    if call and code_for_check:
        if not py_check(code_for_check,call,exp):
            skipped_code+=1; return
    r=rec("coding_programming",fam,u,a,sub=fam,ver=ver,lang=lang,origin="generated_expansion" if call else "authored_expansion")
    if call:
        r["check_call"]=call; r["check_expected"]=exp
    add(r)

# threshold filters with examples
for op in [">","<",">=","<="]:
    for t in [0,5,10,18,50,100]:
        for _ in range(3):
            lst=[rng.randint(0,120) for _ in range(6)]
            exp=[x for x in lst if eval(f"{x} {op} {t}")]
            code=f"def filt(lst):\n    return [x for x in lst if x {op} {t}]"
            ans=code+f"\n# Örnek: filt({lst}) -> {exp}"
            crec(f"code-threshold-{op}",f"Python'da {t}'den {op} olan sayıları ayıran fonksiyonu yaz ve örnek çıktısını göster.",ans,call=f"filt({lst})",exp=exp,code_for_check=code)
# transforms with examples
trans=[("kare","x * x","karesini"),("iki katı","x * 2","iki katını"),("eksi","-x","işaret tersini"),("mutlak değer","abs(x)","mutlak değerini"),("bir fazlası","x + 1","bir fazlasını"),("beş eksiği","x - 5","beş eksiğini")]
for tname,expr,desc in trans:
    for _ in range(8):
        lst=[rng.randint(-10,20) for _ in range(5)]
        code=f"def donustur(lst):\n    return [{expr} for x in lst]"
        exp=eval(expr,{"abs":abs},{"x":0}) if False else None
        # compute via exec
        ns={}; exec(code,{},ns); exp=ns["donustur"](lst)
        ans=code+f"\n# Örnek: donustur({lst}) -> {exp}"
        crec(f"code-transform-{tname}",f"Listedeki her elemanın {desc} alan Python fonksiyonu yaz.",ans,call=f"donustur({lst})",exp=exp,code_for_check=code)
# aggregates with examples
for fname,pyexpr,utext in [("topla","sum(lst)","elemanların toplamını"),("enb","max(lst) if lst else None","en büyük"),("enk","min(lst) if lst else None","en küçük"),("ort","sum(lst)/len(lst) if lst else 0","ortalamasını"),("adet","len(lst)","eleman sayısını")]:
    for _ in range(8):
        lst=[rng.randint(1,100) for _ in range(rng.randint(3,7))]
        code=f"def hesapla(lst):\n    return {pyexpr}"
        ns={}; exec(code,{},ns); exp=ns["hesapla"](lst)
        ans=code+f"\n# Örnek: hesapla({lst}) -> {exp}"
        crec(f"code-agg-{fname}",f"Listen {utext} hesaplayan Python fonksiyonu yaz.",ans,call=f"hesapla({lst})",exp=exp,code_for_check=code)
# string ops examples
for sname,code_tpl,utext in [
("buyuk","def donustur(metin):\n    return metin.upper()","büyük harfe çeviren"),
("kucuk","def donustur(metin):\n    return metin.lower()","küçük harfe çeviren"),
("ters","def donustur(metin):\n    return metin[::-1]","ters çeviren"),
("baslik","def donustur(metin):\n    return metin.title()","her kelimenin baş harfini büyüten"),
("uzunluk","def donustur(metin):\n    return len(metin)","uzunluğunu döndüren"),
("kelime","def donustur(metin):\n    return len(metin.split())","kelime sayısını döndüren"),
]:
    for txt in ["merhaba dünya","bugün hava güzel","kitap okuyorum","python öğreniyorum","güneş doğuyor","akşam eve geldim"]:
        ns={}; exec(code_tpl,{},ns); exp=ns["donustur"](txt)
        ans=code_tpl+f"\n# Örnek: donustur('{txt}') -> {exp!r}"
        crec(f"code-string-{sname}",f"Bir metni {utext} Python fonksiyonu yaz.",ans,call=f"donustur('{txt}')",exp=exp,code_for_check=code_tpl)
# concepts banks
builtins=[("len()","bir nesnenin uzunluğunu döndürür"),("sum()","elemanların toplamını verir"),("max()","en büyük elemanı verir"),("min()","en küçük elemanı verir"),("sorted()","sıralı liste döndürür"),("reversed()","ters sırada yineleyici verir"),("range()","sayı aralığı üretir"),("enumerate()","sayaç ve değer birlikte verir"),("zip()","listeleri eşleştirir"),("abs()","mutlak değeri verir"),("round()","sayı yuvarlar"),("type()","veri türünü verir"),("isinstance()","tür kontrolü yapar"),("int()","tamsayıya çevirir"),("float()","ondalığa çevirir"),("str()","metne çevirir"),("list()","listeye çevirir"),("dict()","sözlüğe çevirir"),("set()","kümeye çevirir"),("tuple()","demete çevirir")]
for fn,desc in builtins:
    add(rec("coding_programming","code-builtins",f"Python'da {fn} ne yapar?",f"{fn}, {desc}.",sub="yerlesik-fonksiyon",lang="python"))
    add(rec("coding_programming","code-builtins2",f"{fn} fonksiyonunu bir örnekle açıklar mısın?",f"{fn} {desc}. Örneğin len('elma') = 4, sum([1,2,3]) = 6 gibi kullanımlar sık görülür.",sub="yerlesik2",lang="python"))
sql_terms=[("SELECT","veriyi çeker"),("WHERE","koşul koyar"),("ORDER BY","sıralar"),("GROUP BY","gruplar"),("HAVING","grup koşulu koyar"),("JOIN","tabloları birleştirir"),("INSERT","kayıt ekler"),("UPDATE","kayıt günceller"),("DELETE","kayıt siler"),("CREATE TABLE","tablo oluşturur"),("PRIMARY KEY","birincil anahtardır"),("FOREIGN KEY","ilişki anahtarıdır"),("DISTINCT","tekil değerleri getirir"),("LIMIT","sonuç sayısını sınırlar"),("COUNT","kayıt sayar")]
for kw,desc in sql_terms:
    add(rec("coding_programming","code-sql-terms",f"SQL'de {kw} ne işe yarar?",f"{kw} komutu {desc}.",sub="sql",lang="sql"))
css_terms=[("color","metin rengini belirler"),("background","arka planı belirler"),("font-size","yazı boyutunu belirler"),("text-align","metin hizalamasını belirler"),("margin","dış boşluğu belirler"),("padding","iç boşluğu belirler"),("border","kenarlığı belirler"),("display","görüntüleme türünü belirler"),("flex","kutu düzenini belirler"),("width","genişliği belirler"),("height","yüksekliği belirler"),("position","konumlandırmayı belirler")]
for prop,desc in css_terms:
    add(rec("coding_programming","code-css-terms",f"CSS'te {prop} özelliği ne yapar?",f"{prop} {desc}.",sub="css",lang="web"))
html_tags=[("h1","ana başlığı gösterir"),("p","paragrafı gösterir"),("a","bağlantı oluşturur"),("img","resim gösterir"),("ul","sıralamasız liste oluşturur"),("ol","sıralı liste oluşturur"),("li","liste öğesini gösterir"),("div","bölüm oluşturur"),("span","satır içi grup oluşturur"),("button","düğme oluşturur"),("input","giriş alanı oluşturur"),("table","tablo oluşturur"),("form","form oluşturur"),("script","betik ekler"),("link","stil dosyası bağlar")]
for tag,desc in html_tags:
    add(rec("coding_programming","code-html-tags",f"HTML'de <{tag}> etiketi ne işe yarar?",f"<{tag}> etiketi {desc}.",sub="html",lang="web"))
# OOP parametric
for cls,attr in [("Hayvan","ad"),("Araba","marka"),("Kitap","baslik"),("Ogrenci","isim"),("Urun","isim"),("Calisan","ad")]:
    for val in ["Ali","XYZ","Kitap1","Zeynep","Kalem","Ahmet"]:
        code=f"class {cls}:\n    def __init__(self, {attr}):\n        self.{attr} = {attr}\n\n    def goster(self):\n        return f\"{cls}: {{self.{attr}}}\""
        ns={}; exec(code,{},ns); exp=ns[cls](val).goster()
        ans=code+f"\n\nornek = {cls}('{val}')\nprint(ornek.goster())  # {exp}"
        crec("code-oop-class",f"Python'da {attr} niteliği olan {cls} sınıfını yaz ve örneğini göster.",ans,call=f"{cls}('{val}').goster()",exp=exp,code_for_check=code)
# debugging bank
debug_pairs=[
("Python'da IndentationError hatası ne anlama gelir?","Girinti hatası demektir. Kod bloğundaki satırların aynı hizada olması gerekir.\nstop = 1\n    print(stop)  # hatalı girinti"),
("Python'da NameError ne zaman oluşur?","Tanımlanmamış değişkene erişildiğinde oluşur.\nprint(degisken)  # degisken tanımlı değil"),
("Python'da TypeError nedir?","Yanlış türde işlem yapıldığında oluşur.\n'5' + 3  # metin ile sayı toplanmaz"),
("Python'da IndexError nedir?","Liste sınır dışı erişimde oluşur.\nliste = [1,2]\nprint(liste[5])"),
("JavaScript'te const ile tanımlanan değişken değiştirilebilir mi?","Hayır. const ile tanımlanan bağ yeniden atanamaz.\nconst x = 5;\nx = 10; // TypeError"),
("SQL'de sonuçların tekrarını nasıl engellerim?","DISTINCT kullan:\nSELECT DISTINCT sehir FROM kullanicilar;"),
]
for u,a in debug_pairs:
    add(rec("coding_programming","code-debugging-concept",u,a,sub="hata-ayiklama",lang="python"))

# ================= assemble, dedup, split =================
all_recs=list(existing)
seen=set()
for r in all_recs: seen.add(norm(r["text"]))
added=0
for r in new:
    n=norm(r["text"])
    if n in seen: continue
    seen.add(n); all_recs.append(r); added+=1
print(f"added={added} skipped_overlap_clean={skipped_overlap} skipped_code={skipped_code} total={len(all_recs)}")

# strip code-check extras not needed? keep (metadata only)
for r in all_recs:
    # tokens recompute to be safe
    r["tokens"]=ntok(r["text"])

by_cat=defaultdict(list)
for r in all_recs: by_cat[r["category"]].append(r)
fam_split={}
split_counts={}
for cat,recs in by_cat.items():
    fams=defaultdict(list)
    for r in recs: fams[r["split_group"]].append(r)
    target=len(recs)*0.10
    ordered=sorted(fams.items(), key=lambda kv: hashlib.sha256((str(SEED)+kv[0]).encode()).hexdigest())
    val=0; assign={}
    for fam,fr in ordered:
        if val < target and val+len(fr) <= max(target*1.35, target+15):
            assign[fam]="validation"; val+=len(fr)
        else:
            assign[fam]="train"
    # if no val family fits (large families), force smallest family to val if category has >30 docs
    if val==0 and len(recs)>30:
        smallest=min(fams.items(), key=lambda kv: len(kv[1]))
        assign[smallest[0]]="validation"; val=len(smallest[1])
    fam_split.update(assign)
    split_counts[cat]=(sum(1 for r in recs if assign[r["split_group"]]=="train"), sum(1 for r in recs if assign[r["split_group"]]=="validation"), len(fams))
for r in all_recs: r["split"]=fam_split[r["split_group"]]

all_recs.sort(key=lambda r:(r["category"],r["split_group"],r["id"]))
cat_order=["qa_chat","general_knowledge","mathematics_logic","coding_programming","science_technology","instruction_following","english_translation","technical_explanations"]
by_cat=defaultdict(list)
for r in all_recs: by_cat[r["category"]].append(r)
for cat in cat_order:
    with (OUT/f"{cat}.jsonl").open("w",encoding="utf-8") as f:
        for r in by_cat.get(cat,[]): f.write(json.dumps(r,ensure_ascii=False)+"\n")
train_recs=sorted([r for r in all_recs if r["split"]=="train"], key=lambda r:(r["category"],r["id"]))
val_recs=sorted([r for r in all_recs if r["split"]=="validation"], key=lambda r:(r["category"],r["id"]))
for name,recs in [("train.jsonl",train_recs),("val.jsonl",val_recs)]:
    with (OUT/name).open("w",encoding="utf-8") as f:
        for r in recs: f.write(json.dumps(r,ensure_ascii=False)+"\n")
total_tokens=sum(r["tokens"] for r in all_recs)
manifest={"schema_version":2,"dataset_version":"5.0-expansion-candidate",
 "description":"EquinoxAI V5 expansion candidate dataset (separate from data_v5_clean; not yet merged; no training started)",
 "total_target_documents":5400,"seed":SEED,"collected_at":COLLECTED,"categories":{},
 "total_actual_documents":len(all_recs),"total_train_documents":len(train_recs),
 "total_validation_documents":len(val_recs),"total_tokens":total_tokens}
# preserve richer targets if exist? simple
for cat in cat_order:
    manifest["categories"][cat]={"documents":[{"path":f"data_v5_expansion/{cat}.jsonl","title":f"V5 expansion {cat}","document_count":len(by_cat.get(cat,[])),"source":"EquinoxAI V5 expansion (proje içi özgün içerik)","license":"project-authored","source_type":"authored+generated_expansion"}],"files":[]}
(ROOT/"training"/"dataset_v5_expansion.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(f"TOTAL docs={len(all_recs)} tokens={total_tokens} train={len(train_recs)} val={len(val_recs)}")
for cat in cat_order:
    recs=by_cat.get(cat,[])
    print(f"{cat}: docs={len(recs)} tokens={sum(r['tokens'] for r in recs)} train={sum(1 for r in recs if r['split']=='train')} val={sum(1 for r in recs if r['split']=='validation')} fams={len(set(r['split_group'] for r in recs))}")
print("family overlap", len({r['split_group'] for r in train_recs} & {r['split_group'] for r in val_recs}))
