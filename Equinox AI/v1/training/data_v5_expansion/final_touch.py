#!/usr/bin/env python3
"""Fix broken abbrev descriptions + top-up to >=5400 docs, family split, dedup vs clean."""
import json, hashlib, math, random, re, sys, unicodedata
from collections import defaultdict
from pathlib import Path
from fractions import Fraction
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "data_v5_expansion"
SEED=20261209; rng=random.Random(SEED+99); COLLECTED="2026-12-09"
sys.path.insert(0,str(ROOT))
from tokenizer.tokenizer import EquinoxaiTokenizer
TOK=EquinoxaiTokenizer()
def ntok(t): return len(TOK.encode(t))
def norm(t):
    t=unicodedata.normalize("NFC",t).replace("\ufeff","")
    return re.sub(r"\s+"," ",t).strip().casefold()
def sha(s): return hashlib.sha256(s.encode()).hexdigest()[:16]
def rec(cat,fam,user,ans,sub="",ver="authored",origin="authored_expansion",lang=None,call=None,exp=None):
    text=f"Kullanıcı: {user}\nEquinoxAI: {ans}"
    r={"id":"v5e_"+sha(f"{cat}|{fam}|{user}|{ans}"),"text":text,"category":cat,"split":"","split_group":f"{cat}:{fam}","tokens":ntok(text),"source":"EquinoxAI V5 expansion (proje içi özgün içerik)","license":"project-authored","origin":origin,"verification":ver,"collected_at":COLLECTED,"source_url":"","subtopic":sub}
    if lang: r["language"]=lang
    if call is not None: r["check_call"]=call; r["check_expected"]=exp
    return r
# load train+val
all_recs=[]
for name in ("train.jsonl","val.jsonl"):
    for line in (OUT/name).read_text(encoding="utf-8").splitlines():
        if line.strip(): all_recs.append(json.loads(line))
print("loaded",len(all_recs))
# fix abbrev records whose answer ends with 'demektir. ' truncated
for r in all_recs:
    if r["split_group"]=="technical_explanations:tech-abbrev" and r["text"].rstrip().endswith("demektir."):
        # regenerate from user
        k=r["text"].split("\nEquinoxAI:")[0].replace("Kullanıcı: ","").replace(" neyin kısaltmasıdır?","")
        descs={"CPU":"Merkezi İşlem Birimi;bilgisayarın ana hesaplamalarını yapar","RAM":"Rastgele Erişimli Bellek;çalışan programların geçici belleğidir","SSD":"Katı Hal Sürücüsü;hızlı elektronik depolama aygıtıdır","HDD":"Sabit Disk Sürücüsü;manyetik plaka kullanan depolama aygıtıdır","GPU":"Grafik İşlem Birimi;görüntü hesaplamalarında uzmandır","USB":"Evrensel Seri Veri Yolu;cihaz bağlantı standardıdır","HDMI":"Yüksek Tanımlı Multimedya Arayüzü;görüntü ve ses taşır","LAN":"Yerel Alan Ağı;kısa mesafeli ağdır","WAN":"Geniş Alan Ağı;uzak ağları bağlar","DNS":"Alan Adı Sistemi;alan adını IP adresine çevirir","DHCP":"Dinamik Ana Bilgisayar Yapılandırma Protokolü;IP adresi dağıtır","HTTP":"Köprü Metin Aktarım Protokolü;web trafiğinin temelidir","HTTPS":"Güvenli HTTP;TLS ile şifrelenmiş web trafiğidir","FTP":"Dosya Aktarım Protokolü;dosya gönderimi için kullanılır","SMTP":"Basit Posta Aktarım Protokolü;e-posta gönderimini sağlar","IMAP":"E-posta erişim protokolü;postayı sunucuda tutar","SSH":"Güvenli Kabuk;uzak bağlantı sağlar","VPN":"Sanal Özel Ağ;şifreli tünel kurar","BIOS":"Temel Giriş/Çıkış Sistemi;açılış yazılımıdır","UEFI":"Birleştirilmiş Genişletilebilir Ürün Yazılımı Arayüzü;yeni açılış standardıdır","API":"Uygulama Programlama Arayüzü;yazılımlar arası köprüdür","SDK":"Yazılım Geliştirme Kiti;araçlar bütünüdür","IDE":"Tümleşik Geliştirme Ortamı;kod editörüdür","SQL":"Yapılandırılmış Sorgulama Dili;veritabanı sorgulama dilidir","HTML":"Metin İşaretleme Dili;web iskeletidir","CSS":"Basamaklı Stil Sayfaları;görünüm dilidir","JSON":"JavaScript Nesne Gösterimi;veri biçimidir","XML":"Genişletilebilir İşaretleme Dili;veri biçimidir","AI":"Yapay Zekâ;makine zekâsıdır","ML":"Makine Öğrenmesi;veriden öğrenmedir","DL":"Derin Öğrenme;çok katmanlı ağ öğrenmesidir","IoT":"Nesnelerin İnterneti;cihazların ağıdır","AR":"Artırılmış Gerçeklik;gerçeğe eklemedir","VR":"Sanal Gerçeklik;sanal ortam deneyimidir","QR":"Hızlı Yanıt;matris barkoddur","GPS":"Küresel Konumlandırma Sistemi;konum bulur","LTE":"Uzun Vadeli Evrim;mobil iletişim standardıdır","5G":"Beşinci Nesil Mobil Ağ;yüksek hızlı mobil ağdır","TLS":"Aktarım Katmanı Güvenliği;şifreleme protokolüdür","SSL":"Güvenli Soket Katmanı;eski şifreleme protokolüdür","OTP":"Tek Kullanımlık Parola;bir kez kullanılan koddur"}
        d=descs.get(k)
        if d:
            acik,desc=d.split(";",1)
            newtext=f"Kullanıcı: {k} neyin kısaltmasıdır?\nEquinoxAI: {k}, {acik} demektir. {desc}."
            r["text"]=newtext; r["id"]="v5e_"+sha(f"{r['category']}|tech-abbrev|{k}|{desc}"); r["tokens"]=ntok(newtext)
# clean overlap sets
clean_norm=set(); clean_q=set()
for p in (ROOT/"training"/"data_v5_clean").glob("*.jsonl"):
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r0=json.loads(line); clean_norm.add(norm(r0.get("text","")))
            clean_q.add(norm(r0.get("text","").split("\nEquinoxAI:")[0].replace("Kullanıcı: ","")))
def user_of(r): return r["text"].split("\nEquinoxAI:")[0].replace("Kullanıcı: ","",1)
new=[]; skipped=0
def add(r):
    global skipped
    if norm(r["text"]) in clean_norm or norm(user_of(r)) in clean_q: skipped+=1; return
    new.append(r)
def mrec(fam,u,a): add(rec("mathematics_logic",fam,u,a,sub=fam,ver="computed",origin="generated_expansion"))
# --- top-up maths diverse ---
for _ in range(90):
    a=rng.randint(5,60); b=rng.randint(5,60); c=rng.randint(2,20); d=rng.randint(2,20)
    mrec("math-cokadimli2",f"({a} + {b}) × ({c} - {d if d<a else a}) + {a} işlemini adım adım yap.",f"Önce parantezler: {a+b} ve {c-(d if d<a else a)}. {a+b} × {c-(d if d<a else a)} = {(a+b)*(c-(d if d<a else a))}. Artı {a} = {(a+b)*(c-(d if d<a else a))+a}.")
for _ in range(90):
    f1=Fraction(rng.randint(1,30),rng.randint(2,12)); f2=Fraction(rng.randint(1,30),rng.randint(2,12)); r=f1*f2
    mrec("math-fraction-mul2",f"{f1.numerator}/{f1.denominator} × {f2.numerator}/{f2.denominator} kaçtır?",f"Çarpım = {f1.numerator*f2.numerator}/{f1.denominator*f2.denominator} = {r.numerator}/{r.denominator}.")
for _ in range(80):
    base=rng.choice([120,180,240,300,360,420,500,600,720,900,1000,1500]); pct=rng.choice([15,35,45,55,65,75,85,95])
    v=base*pct//100
    mrec("math-percent2",f"{base} sayısının yüzde {pct}'si kaçtır?",f"{base} × {pct} / 100 = {v}. Sonuç: {v}.")
for _ in range(80):
    a=rng.randint(3,30); b=rng.randint(3,30)
    mrec("math-geometry2",f"Üçgenin tabanı {2*a} cm, yüksekliği {b} cm ise alanı kaç cm²'dir?",f"Alan = (taban × yükseklik) / 2 = ({2*a} × {b}) / 2 = {a*b} cm².")
for _ in range(60):
    a=rng.randint(2,20); b=rng.randint(2,20)
    mrec("math-logic-or",f"P: '{a} çifttir', Q: '{b} tektir'. P veya Q ifadesi ne zaman doğrudur?",f"P {'doğru' if a%2==0 else 'yanlış'}, Q {'doğru' if b%2==1 else 'yanlış'}. 'Veya' en az biri doğruysa doğrudur.")
for _ in range(60):
    nums=[rng.randint(1,50) for _ in range(rng.choice([3,4,5]))]; s=sum(nums); med=sorted(nums)[len(nums)//2]
    mrec("math-median",f"Sayıların medyanını bul: {', '.join(map(str,nums))}.",f"Sıralı liste: {', '.join(map(str,sorted(nums)))}. Medyan = {med}.")
# --- top-up instruction ---
fruits=["elma","armut","kiraz","şeftali","üzüm","karpuz","çilek","muz","portakal","kayısı","erik","vişne","kavun","incir"]
colors=["kırmızı","mavi","yeşil","sarı","beyaz","siyah","turuncu","mor","pembe"]
for _ in range(50):
    lst=rng.sample(fruits,rng.randint(3,5))
    add(rec("instruction_following","inst-topup-sort","Şu meyveleri alfabetik sırala: "+", ".join(lst),", ".join(sorted(lst))+".",sub="topup"))
for _ in range(50):
    nums=[rng.randint(1,99) for _ in range(4)]
    add(rec("instruction_following","inst-topup-sum","Şu sayıların toplamını ve en büyüğünü yaz: "+", ".join(map(str,nums)),f"Toplam = {sum(nums)}, en büyük = {max(nums)}.",sub="topup2"))
for _ in range(30):
    lst=rng.sample(colors,4)
    add(rec("instruction_following","inst-topup-color","Şu renkleri sırala: "+", ".join(lst),", ".join(sorted(lst))+".",sub="topup3"))
# --- top-up QA/GK/Sci/Tech facts ---
more_qa=[("Sabah erken kalkmak için ne yapabilirim?","Akşam aynı saatte yatmak ve alarmı uzağa koymak erken kalkmayı kolaylaştırır."),
("Kitap okurken dikkatim dağılıyor. Ne yaparım?","Sessiz köşe seç, telefonu uzaklaştır ve küçük oturumlar yap."),
("Bir plan yapmak motivasyonumu nasıl etkiler?","Görünür plan küçük adımlar verir, ilerlemeyi görmek motivasyonu canlı tutar."),
("Arkadaş ilişkilerimi güçlendirmek istiyorum.","Düzenli görüşme, küçük jestler ve iyi dinleme ilişkileri güçlendirir."),
("Kendime zaman ayırmak bencillik midir?","Hayır. Dinlenmek tükenmeyi önler ve çevrene daha iyi enerjiyi taşırsın."),
("Zor bir günü nasıl atlatabilirim?","En küçük işle başla, su iç, kısa yürüyüş yap ve günü erken kapat."),
("Yeni bir şehre taşınmak zor mu?","Alışma süreci zaman alır. Rutin kurmak ve komşularla tanışmak uyumu hızlandırır."),
("Hedef belirlerken hata yapmaktan korkuyorum.","Hata öğrenmenin parçasıdır. Küçük denemeler korkuyu azaltır ve yolu gösterir."),
("Kendi kendime konuşmak normal midir?","Evet, birçok kişi düşünürken kendine söyler. Zihni düzenlemeye yardımcı olur."),
("Gündelik işlerimde zaman kazanmak istiyorum.","Listede öncelik sırası yapmak ve küçük işleri gruplamak zaman kazandırır.")]
for u,a in more_qa:
    add(rec("qa_chat","qa-topup",u,a,sub="topup"))
more_gk=[("Türkiye'nin başkenti hangi bölgededir?","Ankara, İç Anadolu Bölgesi'ndedir."),
("Dünyanın en uzun nehri Amazon mudur Nil midir?","Genel kabulde Nil en uzun nehir sayılır; Amazon ise su debisiyle en büyüğüdür."),
("Kuzey Kutbu hangi okyanusun üzerindedir?","Kuzey Kutbu Arktik (Arktik) Okyanusu üzerindedir."),
("Türkiye'nin üç tarafı hangi denizlerle çevrilidir?","Karadeniz, Ege Denizi ve Akdeniz ile çevrilidir."),
("Göbeklitepe'nin önemi nedir?","Göbeklitepe, insanlık tarihinin en eski anıtsal yapılarından biridir."),
("Konya'nın ünlü yapısı Mevlana Müzesi'nde kimlerin türbesi vardır?","Mevlana Celaleddin Rumi ve ailesinin türbeleri bulunur."),
("İstanbul Boğazı hangi iki kıta arasında yer alır?","Asya ve Avrupa kıtaları arasındadır."),
("Kızılırmak kaynağını nereden alır?","Sivas il sınırlarındaki Kızıldağ'dan alır."),
("Sakarya Nehri'nin en büyük kolu hangisidir?","Porsuk Çayı Sakarya'nın önemli kollarındandır."),
("Toros Dağları hangi bölgemizde uzanır?","Toroslar Akdeniz Bölgesi ve Güneydoğu Anadolu'ya uzanır.")]
for u,a in more_gk:
    add(rec("general_knowledge","gk-topup",u,a,sub="topup"))
more_sci=[("Metan gazı nedir?","Metan (CH4), güçlü bir sera gazıdır ve doğal gazın ana bileşenidir."),
("Ozon tabakası nerede bulunur?","Ozon tabakası atmosferin stratosfer katmanındadır."),
("DNA çift sarmal modelini kimler önermiştir?","Watson ve Crick, Rosalind Franklin'in verilerine dayanarak önermiştir."),
("Kök hücre nedir?","Kök hücre birçok hücre türüne dönüşebilen özelleşmemiş hücredir."),
("Aşılar neden tekrar gerekir?","Bağışıklık zamanla zayıflar; hatırlatma dozu korumayı yeniler."),
("Süpersonik hız nedir?","Ses hızını aşma durumudur; Mach sayısı ile ifade edilir."),
("Su altında neden nefes alamayız?","Akciğerler oksijeni sudan değil havadan alır; su akciğerlere girerse boğulma olur."),
("Yıldırım nasıl oluşur?","Bulut ile yer arasındaki elektrik boşalmasıdır ve çok hızlı ısı üretir."),
("Mıknatıs demiri çeker mıknatısı iter mi?","Aynı kutuplar iter, zıt kutuplar çeker; demir mıknatıs tarafından çekilir."),
("Suyun yüzey gerilimi nedir?","Moleküler kohesyon nedeniyle yüzeyde oluşan gerilimdir; böcekler üzerinde yürüyebilir.")]
for u,a in more_sci:
    add(rec("science_technology","sci-topup",u,a,sub="topup"))
more_tech=[("BIOS ayarlarına nasıl girilir?","Açılışta genellikle Del veya F2 tuşuna basılır; üreticiye göre değişir."),
("Güç kaynağı (PSU) ne işe yarar?","PSU şebeke elektriğini bileşenlerin kullanacağı voltaja çevirir."),
("Kablosuz fare pili nasıl değiştirilir?","Alt kapağını kaydırarak pili çıkar, yeni pili doğru yönde tak."),
("Monitörde ölü piksel nedir?","Kalıcı olarak yanmayan veya tek renk takılı kalan pikseldir."),
("SSD TRIM komutu ne yapar?","Kullanılmayan blokların SSD tarafından silinmesini hızlandırır."),
("RAM frekansı neden önemlidir?","Yüksek frekans daha hızlı veri aktarımı demektir; anakart uyumu gerekir."),
("Tarayıcı geçmişi nasıl temizlenir?","Ayarlardan geçmişi seç ve zaman aralığını belirleyip temizle."),
("E-posta eki boyutu nasıl küçültülür?","Resmi sıkıştır veya PDF'e çevir; bulut bağlantısı da paylaşılabilir."),
("Antivirüs taraması ne sıklıkla yapılmalı?","Gerçek zamanlı koruma açıkken haftalık tam tarama yeterlidir."),
("Ortak yazıcı ağı nasıl kurulur?","Yazıcıyı ağa bağla ve her bilgisayardan ağ yazıcısı olarak ekle.")]
for u,a in more_tech:
    add(rec("technical_explanations","tech-topup",u,a,sub="topup"))
more_code_qa=[("Python'da yorum satırı nasıl yazılır?","Yorum satırı # ile başlar ve kod çalıştırılırken yok sayılır.\n# bu bir yorumdur\nprint('Merhaba')"),
("JavaScript'te değişken nasıl tanımlanır?","let veya const kullanılır.\nlet yas = 25;\nconst ad = 'Ali';"),
("SQL'de tablo nasıl oluşturulur?","CREATE TABLE kullanılır.\nCREATE TABLE kullanicilar (id INT, ad VARCHAR(50));"),
("HTML'de sayfa başlığı nasıl eklenir?","<title> etiketi kullanılır.\n<title>Sayfam</title>"),
("CSS'te arka plan rengi nasıl değişir?","background veya background-color özelliği.\nbody { background-color: #f0f0f0; }"),
("Python'da dosya nasıl okunur?","open() ile.\nwith open('metin.txt') as f:\n    icerik = f.read()"),
("JavaScript'te diziye eleman nasıl eklenir?","push() metodu kullanılır.\nconst dizi = [1,2];\ndizi.push(3);"),
("Python'da koşulda 've' nasıl yazılır?","and anahtar kelimesi kullanılır.\nif a > 5 and b < 10: print('Uygun')"),
("Git'te uzak depo nasıl eklenir?","git remote add origin <url> komutu kullanılır.\ngit remote add origin https://github.com/ornek/repo.git"),
("Python'da try-except ne yapar?","Hataları yakalar ve programın çökmesini önler.\ntry:\n    x = 1/0\nexcept ZeroDivisionError:\n    print('Sıfıra bölünmez')")]
for u,a in more_code_qa:
    add(rec("coding_programming","code-topup-explain",u,a,sub="topup",lang="python",ver="authored"))
# dedup + append
seen={norm(r["text"]) for r in all_recs}; added=0
for r in new:
    n=norm(r["text"])
    if n in seen: continue
    seen.add(n); all_recs.append(r); added+=1
print(f"added {added} skipped_clean {skipped} total {len(all_recs)}")
# coding exec verification recount
for r in all_recs: r["tokens"]=ntok(r["text"])
by_cat=defaultdict(list)
for r in all_recs: by_cat[r["category"]].append(r)
fam_split={}
for cat,recs in by_cat.items():
    fams=defaultdict(list)
    for r in recs: fams[r["split_group"]].append(r)
    target=len(recs)*0.10
    ordered=sorted(fams.items(), key=lambda kv: hashlib.sha256((str(SEED)+kv[0]).encode()).hexdigest())
    val=0; assign={}
    for fam,fr in ordered:
        if val < target and val+len(fr) <= max(target*1.35,target+15):
            assign[fam]="validation"; val+=len(fr)
        else: assign[fam]="train"
    if val==0 and len(recs)>30:
        sm=min(fams.items(), key=lambda kv: len(kv[1])); assign[sm[0]]="validation"
    fam_split.update(assign)
for r in all_recs: r["split"]=fam_split[r["split_group"]]
all_recs.sort(key=lambda r:(r["category"],r["split_group"],r["id"]))
cat_order=["qa_chat","general_knowledge","mathematics_logic","coding_programming","science_technology","instruction_following","english_translation","technical_explanations"]
by_cat=defaultdict(list)
for r in all_recs: by_cat[r["category"]].append(r)
for cat in cat_order:
    with (OUT/f"{cat}.jsonl").open("w",encoding="utf-8") as f:
        for rr in by_cat.get(cat,[]): f.write(json.dumps(rr,ensure_ascii=False)+"\n")
tr=sorted([r for r in all_recs if r["split"]=="train"],key=lambda r:(r["category"],r["id"]))
va=sorted([r for r in all_recs if r["split"]=="validation"],key=lambda r:(r["category"],r["id"]))
for name,recs in [("train.jsonl",tr),("val.jsonl",va)]:
    with (OUT/name).open("w",encoding="utf-8") as f:
        for rr in recs: f.write(json.dumps(rr,ensure_ascii=False)+"\n")
total_tokens=sum(r["tokens"] for r in all_recs)
mf={"schema_version":2,"dataset_version":"5.0-expansion-candidate","description":"EquinoxAI V5 expansion candidate dataset (separate from data_v5_clean; not yet merged; no training started)","total_target_documents":len(all_recs),"seed":SEED,"collected_at":COLLECTED,"categories":{},"total_actual_documents":len(all_recs),"total_train_documents":len(tr),"total_validation_documents":len(va),"total_tokens":total_tokens}
for cat in cat_order:
    mf["categories"][cat]={"documents":[{"path":f"data_v5_expansion/{cat}.jsonl","title":f"V5 expansion {cat}","document_count":len(by_cat.get(cat,[])),"source":"EquinoxAI V5 expansion (proje içi özgün içerik)","license":"project-authored","source_type":"authored+generated_expansion"}],"files":[]}
(ROOT/"training"/"dataset_v5_expansion.json").write_text(json.dumps(mf,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(f"TOTAL docs={len(all_recs)} tokens={total_tokens} train={len(tr)} val={len(va)} overlaps={len({r['split_group'] for r in tr}&{r['split_group'] for r in va})}")
for cat in cat_order:
    rr=by_cat.get(cat,[]); print(cat,len(rr),sum(x['tokens'] for x in rr),sum(1 for x in rr if x['split']=='train'),sum(1 for x in rr if x['split']=='validation'))
