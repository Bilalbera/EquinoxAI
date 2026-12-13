# K2 Veri Büyütme Planı

Bu belge **yalnızca plan**dır: bu aşamada yeni veri üretilmedi, mevcut korpusta
tekilleştirme dışında içerik değişikliği yapılmadı. Amaç, K2 sonrası için
önceliklendirilmiş ve doğrulanabilir bir büyütme yol haritası bırakmaktır.

## 1. Mevcut durum (tekilleştirme sonrası)

| Kategori | Belge | Train token | Val token | Train payı |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 202 | 407.673 | 49.742 | 28,98% |
| coding_programming | 39 | 82.935 | 11.459 | 5,90% |
| mathematics_logic | 20 | 13.280 | 1.713 | 0,94% |
| science_technology | 184 | 361.906 | 49.550 | 25,73% |
| qa_chat | 77 | 22.135 | 2.222 | 1,57% |
| technical_explanations | 92 | 157.420 | 26.631 | 11,19% |
| english_other_languages | 258 | 361.241 | 39.039 | 25,68% |
| **Toplam** | **872** | **1.406.590** | **180.356** | **100%** |

Toplam korpus: **1.586.946 token**. Eğitimde kullanılan ağırlıklar karekök-token
dağılımına göre yeniden hesaplandı; bu yüzden küçük kategoriler (matematik, QA,
kodlama) ağırlıkta token paylarından daha yüksek görünür.

## 2. Tespit edilen boşluklar

### 2.1 Kodlama (`coding_programming`)

Mevcut 39 belge yalnızca Python resmî öğreticisinin (giriş, kontrol akışı, veri
yapıları, modüller, G/Ç, hatalar, sınıflar, standart kütüphane, venv, kayan
nokta) Türkçe uyarlamalarından oluşuyor. Ölçülen eksikler:

- **JavaScript/TypeScript yok denecek kadar az** (`javascript` 4 kez, çoğu
  başlık/dipnot; `typescript` 0).
- **Asenkron programlama yok**: `async` 4, `await` 0.
- **Test kültürü yok**: `pytest` 0; `unittest` yalnızca 7 kez, çoğu doctest
  bağlamında. Test yazma, fixture, mock, coverage konuları yok.
- **Dekoratör yok** (`decorator` 0), üretici/iterator yüzeysel (`generator` 29).
- **Hata ayıklama ve araç zinciri** (pdb, logging, profil çıkarma, paketleme,
  type hint) sistematik değil.
- **Türkçe açıklamalı, çalıştırılabilir örnek** az: belgeler çoğunlukla resmî
  öğreticinin çevirisi; proje/ödev bağlamı yok.
- Veri bilimi kütüphaneleri (`numpy` 8, `pandas` 0) kapsam dışı kalmış.

### 2.2 Matematik (`mathematics_logic`)

20 belge / 13.280 train token ile en küçük kategori. Konular temel düzeyde ve
tekrar eden başlıklar içeriyor (üslü-köklü sayılar, oran-orantı, geometri ve
olasılık iki kez). Eksikler: adım adım çözümlü problemler, cebirsel sadeleştirme,
fonksiyon grafiği yorumlama, istatistikte yayılım/regresyon, mantıkta doğruluk
tabloları ve ispat sezgisi, olasılıkta koşullu olasılık ve Bayes.

### 2.3 QA (`qa_chat`)

77 belge / 813 tur. İçerik ağırlıklı olarak günlük sohbet ve temel bilgi
soruları. Ölçülen sorun: **hedef `Kullanıcı: ... / EquinoxAI: ...` biçimi
korpusta hiç yok**; mevcut diyaloglar `Ad: ...` biçiminde. Ayrıca çok kısa
diyaloglar (ör. "Teşekkür ve kapanış") ve 3 kelime ve altı 6 cevap var.

### 2.4 Bilim, teknik ve genel kültür

- Bilim 184 belge / 361.906 train token; teknik 92 belge / 157.420 token.
  Hacim yeterli görünse de içerik ağırlıklı ansiklopedik/öğretici metin;
  **soru-cevap, deney düzeneği, hata analizi ve Türkçe özgün anlatım** seyrek.
- Genel kültür 202 belge; Türkiye odaklı ve tekrar eden alt başlıklar var
  (bölüm 1/8 gibi parçalar). Dünya coğrafyası, kurumlar, güncel olmayan
  tarih dışı konular sınırlı.
- İngilizce 258 belge / 361.241 train token; dil kategorisi korunmalı ve
  Türkçe kategorilerle karıştırılmamalı.

## 3. Önerilen büyütme (K2 sonrası, öncelik sırasıyla)

Miktarlar **token** cinsinden hedeftir; kaynak doğrulanmadan hiçbir satır
eklenmemelidir. Toplam öneri: **+320.000 token** (mevcut korpusun ~%20'si).

| Öncelik | Kategori | Konu | Öneri | Gerekçe |
|---|---|---|---:|---|
| P0 | coding | JavaScript temelleri (dil, DOM, fetch, async/await) | 30.000 | Tamamen yok; kullanıcı talebi yüksek |
| P0 | coding | pytest/unittest, fixture, mock, hata ayıklama | 25.000 | Test kültürü ve doğrulanabilirlik yok |
| P0 | qa_chat | Hedef formatlı 60 diyalog (Kullanıcı/EquinoxAI) | 20.000 | Format uyumsuzluğu doğrudan üretim kalitesini etkiler |
| P1 | coding | Türkçe açıklamalı, çalıştırılabilir Python projeleri | 20.000 | Öğretici çevirisi yerine uygulama örneği |
| P1 | mathematics_logic | Çözümlü problemler + koşullu olasılık/Bayes | 50.000 | En düşük pay (0,94%) ve konu tekrarı |
| P1 | coding | Dekoratör, üretici, type hint, paketleme | 15.000 | Dilin ileri ama temel özellikleri |
| P2 | science_technology | Türkçe özgün deney/açıklama, soru-cevap | 60.000 | Ansiklopedik metin ile akıl yürütme farkı |
| P2 | technical_explanations | Sistem/performans/hata analizi senaryoları | 40.000 | Teknik anlatımda uygulama bağlamı |
| P3 | turkish_general_knowledge | Dünya coğrafyası, kurumlar, kültür | 30.000 | Türkiye dışı kapsam seyrek |
| P3 | english_other_languages | Kısa diyalog ve açıklama çeşitliliği | 20.000 | Dil kategorisini Türkçe ile karıştırmadan |
| — | **Toplam** | | **+310.000** | |

> Not: Tablo satırları 310.000'e toplanır; üstteki 320.000 üst sınır/tampon
> payıdır. Kesin miktar kaynak bulunabilirliğine göre revize edilir.

## 4. Kalite ve doğrulama kuralları

1. **Kaynak uydurma yok.** Her yeni belge için lisansı ve URL'si doğrulanmış
   kaynak gerekir; doğrulanmamış bilgi eğitim verisine girmez.
2. **Aynı bilgiyi farklı cümlelerle çoğaltma yok.** Yeni belgeler mevcut
   paragraflarla birebir veya yoğun yakın-kopya olmamalı; ekleme sonrası
   `audit_k2.py` tekrar çalıştırılmalı.
3. **QA eşleşmesi korunur.** Her soru tek bir doğru cevap/yanıtla eşleşmeli;
   rol sırası `Kullanıcı` → `EquinoxAI` olmalı; cevaplar 3 kelimeden uzun.
4. **Kod çalıştırılabilir olmalı.** Her kod bloğu sözdizimi kontrolünden geçmeli;
   bilinçli hatalı örnekler açıkça işaretlenmeli (mevcut doctest istisnası gibi).
5. **Dil ayrımı korunur.** İngilizce belgeler `english_other_languages`
   altında kalır; Türkçe kategorilere karıştırılmaz.
6. **Bölme sızıntısı yok.** Yeni belgeler kaynak URL/topic grubuyla atanır;
   aynı grup train ve validation'a bölünemez. `split` ipucu gerekiyorsa yazılır.
7. **Tekilleştirme.** Ekleme sonrası birebir paragraf tekrarı varsa
   `training/dedupe_coding.py` (ve gerekirse genel bir sürümü) kuru provayla
   çalıştırılır; yalnızca kanonik kopyada bulunan birebir paragraflar çıkarılır.
8. **Manifest ve rapor.** Her ekleme `dataset.json` belge sayısını, token
   toplamını ve train/validation dağılımını günceller; `verify_dataset.py`
   sıfır hata vermeden iş bitmiş sayılmaz.

## 5. Uygulama sırası

1. P0 kaynaklarını topla ve lisanslarını doğrula.
2. QA hedef formatını yeni diyaloglarda uygula; mevcut 77 belgeye dokunma.
3. Kodlama için çalıştırılabilir örnekleri `pytest` ile doğrula.
4. Ekleme sonrası `verify_dataset.py`, `audit_k2.py`, üç test paketi.
5. Ağırlıkları karekök-token formülüyle yeniden hesapla ve `config.py`'ye yaz.
6. Yeni korpusla K3 planını ayrı bir onayla başlat.
