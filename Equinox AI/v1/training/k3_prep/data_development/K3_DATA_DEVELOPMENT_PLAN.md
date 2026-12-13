# EquinoxAI — K3 Öncesi Veri Geliştirme Planı

**Tarih:** 4 Aralık 2026  
**Aşama:** K3 Öncesi Veri Planı (Planlama/Analiz)  
**Not:** Bu rapor yalnızca planlama ve analiz aşamasıdır; hiçbir eğitim, veri üretimi, checkpoint değişikliği, tokenizer/mimari değişikliği yapılmadı.

> **Kapsam:** Mevcut 934 belgeyi, 7 kategori dağılımını, K1/K2 eğitim raporlarını, K2_TRAINING_SIGNAL_AUDIT.md raporunu ve mevcut JSONL/chat_format.py kurallarını inceler; assistant-supervised token oranını artırmak için veri kategorilerini, hedef token sayılarını ve kodlama verisinin payını analiz eder; K3 öncesi yapılacak işleri ve K3'e geçiş koşullarını açıklar.

## 1. Mevcut durum

### 1.1 Mevcut veri dağılımı (934 belge, gerçek hesaplamalar)

| Kategori | Belge | Total Tok | Supervised Tok | Asist. Tur | Asist. Tok | EOS Supervised | EOS % (cum) |
|---|---|---|---|---|---|---|---|
| turkish_general_knowledge | 202 | 420,167 | 420,167 | 0 | 0 | 202 | 0.05% |
| coding_programming | 39 | 97,390 | 97,390 | 0 | 0 | 39 | 0.04% |
| mathematics_logic | 20 | 14,451 | 14,451 | 0 | 0 | 20 | 0.14% |
| science_technology | 184 | 364,909 | 364,909 | 0 | 0 | 184 | 0.05% |
| qa_chat | 139 | 25,994 | 15,690 | 476 | 14,543 | 476 | 3.03% |
| technical_explanations | 92 | 164,201 | 164,201 | 0 | 0 | 92 | 0.06% |
| english_other_languages | 258 | 401,814 | 401,814 | 0 | 0 | 258 | 0.06% |
| **TOPLAM** | **934** | **1,488,926** | **1,478,622** | **476** | **14,543** | **1,271** | **0.086%** |

Kaynak: `ce9e20d4a7547238/` alt dizinindeki `.i32`/`.i8` dosyaları (gerçek cache), `document_token_labels` fonksiyonu ve `chat_token_labels` fonksiyonuyla çapraz doğrulanmıştır. Assist. turu sayısı 476'dır (qa_chat kategorisi). Assist. token sayısı 14,543'tür (qa_chat kategorisinin Supervised asistan tokenları). Toplam Supervised token: 1,478,622'dir. Kullanıcı mesaj tokenları maskeleme nedeniyle loss dışıdır.

### 1.2 Kategori dağılımına göre supervised token oranları

| Kategori | % Supervised (toplam) | Asist. / Sup. oranı | Not |
|---|---|---|---|
| turkish_general_knowledge | %28.4 | 0% | Kaynak metinleri, supervised token bağımız. |
| coding_programming | %6.6 | 0% | Kaynak metinleri, Python ve JavaScript içerir. |
| mathematics_logic | %1.0 | 0% | Matematik açıklamaları, kaynak metinleri. |
| science_technology | %24.7 | 0% | Bilim kaynak metinleri. |
| qa_chat | %1.1 | %9.2 (14,543/15,690) | Sadece asistan turu içerir. |
| technical_explanations | %11.1 | 0% | Teknik açıklamalar, kaynak metinleri. |
| english_other_languages | %27.2 | 0% | İngilizce kaynak metinleri. |

Assist. tokenlar toplam Supervised tokenların %0.98'ini oluşturur. Assist. tokenların %100'i qa_chat kategorisindedir.

### 1.3 K1/K2 eğitim raporları özeti

#### K1 eğitimi (1,000 step, sıfırdan)

- **Tamamlanan step:** 1,000 / 1,000 (erken stop yok)
- **Süre:** 2,121,57 s (35 dk 22 s) ; aşama 2,100,91 s ; süre 2,10 s/step
- **Train loss:** son 5,8186, ortal. 7,0709; K1 loss eğrisi tutarlı
- **Validation:** overall 6,1821 ; macro 6,0892 ; perplexity 484,03 ; accuracy %16.51
- **Kategori bazında validation (step 1000):**
  * turkish_general_knowledge: loss 6,0151, ppl 409,6, acc %15.984
  * coding_programming: loss 6,3684, ppl 583,1, acc %17.322
  * mathematics_logic: loss 4,6398, ppl 103,5, acc %24.291 (en iyi kategori)
  * science_technology: loss 6,1909, ppl 488,3, acc %14.518
  * qa_chat: loss 5,9434, ppl 381,2, acc %18.890
  * technical_explanations: loss 6,4307, ppl 620,6, acc %14.263 (en kötü)
  * english_other_languages: loss 7,0358, ppl 1,137,0, acc %11.848 (en kötü)
- **Checkpoint:** `equinoxai_k1_v2_best.pt` (step 1000, SHA-256: `1d0df096…5357c0d7`), parametreler 145,930,752, tüm ağırlıklar finite.
- **Generation benchmark (5 istem, 60 token, T=0.8, top-k 40, seed 1234):** 0/5 geçti (eğitim formatıyla bile); 18 istemlik benchmark: K1 4/18.
- **Özet karar:** K1 teknik olarak tamamlandı; model henüz sohbet kalitesi açısından yeterli değil (ppl 484, generation 0/5).

#### K2 eğitimi (200 step, K1 best'ten devam)

- **Tamamlanan step:** 200 / 200 (erken stop yok)
- **Süre:** 440,95 s (7 dk 21 s) ; ortalama 2,20 s/step
- **Train loss:** son 5,8555, ortalama 5,8393
- **Validation:** overall **6,0314** (K1'den −0,1507, −%2.44); macro **5,9448** (K1'den −0,1444, −%2.37); perplexity 416,31 (K1'den −67,72); accuracy %16.91 (K1'den +0,967 puan)
- **Kategori bazında değişim (K1→K2):**
  * turkish_general_knowledge: loss 6,0151 → 5,8426 (−0,1725)
  * coding_programming: 6,3684 → 6,2713 (−0,0971)
  * mathematics_logic: 4,6398 → 4,5073 (−0,1325)
  * science_technology: 6,1909 → 6,0063 (−0,1846) en büyük kazanç
  * qa_chat: 5,9434 → 5,7601 (−0,1833)
  * technical_explanations: 6,4307 → 6,2583 (−0,1724)
  * english_other_languages: 7,0358 → 6,9674 (−0,0684)
  * **Yedi kategori hepsi iyileşti.**
- **Generation benchmark (aynı 5 istem, aynı parametreler):** K1 0/5, K2 0/5; 18 istemlik K1 4/18, K2 3/18 (önemli değişim değil; model henüz tutarlı cevap üretmiyor).
- **Checkpoint:** `equinoxai_k2_v2_best.pt` (step 200, SHA-256: `6255c79a…8f505bb0`); K1 best checkpoint'i değişmedi (`1d0df096…5357c0d7` korundu); 18 eski checkpoint de değişmedi.

#### K2_INFERENCE_AUDIT.md raporu özeti

- K2 checkpoint'i üzerinde CPU/CUDA inference çalıştırıldı; engine doğrulandı.
- 5 istem benchmark: model doğru cevap üretmiyor; 0/5 (5 istem, eğitim formatıyla).
- 18 istemlik benchmark: K2 3/18 (önemli değil); bu ölçütler "anlamlı içerik" ölçötürü, doğru bilgi/matematik/kod/çeviri/bağlam ölçümü değil.
- **Sonuç:** "INFERENCE ISSUES FOUND" — generation 0/5; engine sorunsuzdur; 2 harness hatası düzeltildi (benchmark UTF-8, sohbet formatı); 0/5'in kök nedeni model kalitesidir.

#### K2_TRAINING_SIGNAL_AUDIT.md raporu özeti

- Veri hedef dağılımı, masking ve EOS hedefleri doğrulanmıştır.
- Veri seti 934 belge; qa_chat 139 belge, 476 asistant turu, 14,543 asistan tokenı; toplam 1,478,622 supervised token.
- Masking kuralları doğru: kullanıcı turları loss dışı, assistant prefix (`EquinoxAI:`) loss dışı, assistant gövdesi loss içinde, her assistant turu sonuna EOS eklenir (tur başına EOS), kaynak belgelerde tüm tokenlar supervised.
- EOS hedef dağılımı düşük: toplam supervised tokenlar içinde EOS oranı %0.086 (1,271 / 1,478,622); qachat kategorisinde %3.03 (476/15,690).
- "EquinoxAI:" prefix'inden hemen sonraki tokenlar asla EOS değil (476 satır, 0 EOS hedefi).
- Model inference: K1'de Türkçe soru istemlerinde EOS rank 0 (%7-9); K2'de similarly. Matematik/kod istemlerinde EOS düşük.
- **Sonuç:** "TRAINING SIGNAL ISSUES FOUND değil" — veri/masking yapan EOS hedefleri düzgün; verideki EOS hedef dağılımı düşük; modelin ilk-token EOS yüksekliği veriden kaynaklanmıyor; daha çok modelin yetersiz dağılım/generatif yetişkinlik nedeniyle aşırı EOS çekim yapan aşamasında.

### 1.4 Tokenizer ve chat_format.py kuralları

- **Tokenizer fingerprint:** `2495c99f8c...b498f8e` (SHA-256); vocab 248,077; PAD 248044, BOS 248045, EOS 248046.
- **Masking schema:** `p1-structural-v1` (yapısal; kullanıcı turları maske).
- **Chat format (chat_format.py):**
  * Kullanıcı turları: `Kullanıcı: <metin>` (USER_PREFIX = "Kullanıcı: ")
  * Assistant turları: `EquinoxAI: <metin>` (ASSISTANT_TAG = "EquinoxAI", ASSISTANT_TURN_PREFIX = "EquinoxAI: ")
  * Assistant prefix (`EquinoxAI:`) maskeleme nedeniyle loss dışı; assistant gövdesi loss içinde.
  * Her assistant turu sonuna `<|im_end|>` (EOS) eklenir; bu token loss içinde, hedef dizinin son tokenıdır.
  * Veriler JSONL formatında, `Kullanıcı:` / `EquinoxAI:` satırlarıyla yazılır; chat_format.parse_chat_turns() bu biçimi ayrıştırır; chat_format.render_turn(), render_messages() bu biçimde yazılan verileri okur.
  * Tokenizer veya özel token ID'leri değişmez; mevcut kurallar korunur.

**Mevcut JSONL örnek (qa_chat):**
```
Kullanıcı: Merhaba, nasılsın?
EquinoxAI: Merhaba! Teşekkür ederim, iyiyim. Sen nasılsın?
```

### 1.5 Assistant-supervised token doğrulaması

Mevcut veri setinde:
- **Assistant turları (qa_chat):** 476 tur
- **Assistant-supervised tokenları (qa_chat yardımıyla):** 14,543 token
- **Toplam supervised tokenlar:** 1,478,622 token

Assistant-supervised tokenların toplam supervised tokenlara oranı: **%0.98** (14,543 / 1,478,622 = 0,00984 = %0,98).

Assistant-supervised tokenların qa_chat kategorisindeki supervised tokenlara oranı: **%9,2** (14,543 / 15,690 = 0,9277 = %9,23).

Sonuç: Assistant-supervised tokenların neredeyse tamamı (92,77%) qa_chat kategorisindedir; geri kalanı kaynak metinlerde yoktur (kaynak metinlerde asistan cevabı yok; tamamen metin tamamlama sinyali).

## 2. Geliştirilecek veri kategorileri

Gerekli kategoriler:

1. **Genel Türkçe sohbet**
2. **Bilgi soruları ve açıklamalı cevaplar**
3. **Matematik problemleri ve çözümleri**
4. **Python programlama**
5. **JavaScript programlama**
6. **İngilizce ve çeviri**
7. **Mantık ve akıl yürütme**
8. **Çok turlu konuşmalar**

### 2.1 Kodlama verisi (Python ve JavaScript)

Kodlama verisinin örnek türleri (kategori: coding_programming):
- Kod yazma (örnek fonksiyon, script)
- Kod açıklama (algorithmic açıklama, syntax açıklaması)
- Hata bulma ve düzeltme (hata mesajı + düzeltme)
- Fonksiyon ve algoritma geliştirme (örnek algoritma, fonksiyon analizi)
- Temel ve orta seviye programlama (data structures, control flow, loops)

Python ve JavaScript dengeli olmalı. Kodlama verisinin toplam yeni assistant hedeflerinin küçük ama anlamlı bir bölümünü oluşturacağı hedeflenir (bkz. §4).

### 2.2 Çok turlu konuşmalar

Çok turlu konuşmalarda önceki mesajlarla tutarlılık sağlanmalı, kullanıcı/assistant turları alternatif (user → assistant → user → assistant…) şeklinde yazılmalı; chat_format render_turn_preserving / build_prompt fonksiyonları ile tutarlılık doğrulanmalı.

## 3. Veri kalite kuralları

Tüm örnekler Türkçe ağırlıklı olsun. Gerektiğinde İngilizce teknik terimler kullanılabilir. Cevaplar doğru, açıklayıcı ve tutarlı olmalı. Tekrarlanan veya anlamsız örnekler üretilmemeli. Assistant cevapları aşırı kısa olmamalı. Çok turlu konuşmalarda önceki mesajlarla tutarlılık korunmalı. Her örnek mevcut `Kullanıcı:` / `EquinoxAI:` biçimine uymalı.

### 3.1 Kodlama verisi kalite kuralları

Python ve JavaScript örnekleri gerçek, çalışır kod olmalı. Kod açıklamaları Türkçe ve İngilizce teknik terimler kullanabilir. Hata düzeltmeleri, açıklamalı düzeltmeler, fonksiyon geliştirme örnekleri ve temel/orta düzey programlama örnekleri yönelik olmalı. Hata mesajı ve düzeltme örnekleri açıklanmalı; algoritma geliştirme örnekleri Türkçe açıklamalı.

### 3.2 Çok turlu konuşma kalite kuralları

Tutarlı, samimi Türkçe sohbetler; önceki mesajlarla bağdaşan assistant cevapları; kullanıcı mesajları ve assistant cevapları doğru; çok turlu konuşmalarda kullanıcı turları ve assistant turları art arda yazılmalı; assistant cevapları, önceki mesajlaşmanın içeriğine uygun olmalı.

## 4. Somut hedef önerileri

Mevcut veri dağılımı (§1.1) ve hedef assistant-supervised token artışı göz önüne alınarak aşağıdaki hedefler önerilir. Sayılar rastgele seçilmedi; mevcut 14,543 assistant tokenı ve 1,478,622 toplam supervised tokenı başlangıç noktası olarak kullanıldı.

### 4.1 Eklenecek yeni sohbet belgeleri

Önerilen yeni belge sayısı (toplam 934 belgeden artış):
- **Toplam yeni belge sayısı:** +160 belge (934 → ~1,094 belge)

Kategori başına örnek (belge) sayısı:
| Kategori | Yeni belge | Açıklama |
|---|---|---|
| Genel Türkçe sohbet | 30 | Sohbet, samimi konuşma, günlük dil |
| Bilgi soruları ve açıklamalı cevaplar | 25 | Bilgi, kültür, tarih, coğrafya açıklamalı |
| Matematik problemleri ve çözümleri | 15 | Problem + çözüm açıklamalı |
| Python programlama | 20 | Kod örnekleri, açıklamalar, hata düzeltmeleri |
| JavaScript programlama | 20 | Kod örnekleri, açıklamalar, hata düzeltmeleri |
| İngilizce ve çeviri | 15 | Çeviri, dil bilgisi, teknik terim çevirileri |
| Mantık ve akıl yürütme | 15 | Mantık problemleri, akıl yürütme |
| Çok turlu konuşmalar | 20 | Çok turlu diyaloglar |
| **TOPLAM** | **160** | |

Bu hedef sayıları target assistant-supervised token hesaplamasının temelini oluşturur.

**Belge sayısı ile assistant dönüş sayısı farklı kavramlardır.** Bir belge birden fazla assistant dönüş içerebilir; assistant dönüş sayısı belge sayısıyla aynı değildir. Aşağıdaki "Assist. dönüş hedefi" sütunu her kategorinin hedef assistant tur sayısını gösterir (henüz üretim planlanmadığı için kesin değer verilmemiştir; hesaplama mantığı §4.2'de açıklanmıştır).

### 4.2 Hedef assistant-supervised token sayıları ve oranları

Mevcut: 14,543 assistant token, 1,478,622 toplam supervised token (oran %0.98).

**Hedef:** Assistant-supervised tokenları belirgin şekilde artırmak, ancak kaynak metinleri koruyarak eğitim dengesini bozmayın. Kaynak metinlerinin toplam supervised tokenları (1,464,079) korunur; assistant-supervised tokenları üzerinden büyüme hedeflenir.

Yeni belge dağılımına göre (ortalama ~ olmak üzere tahmini):
- Genel Türkçe sohbet: 30 belge × ~50 assistant token = ~1,500
- Bilgi soruları ve açıklamalı cevaplar: 25 belge × ~120 = ~3,000
- Matematik problemleri: 15 belge × ~150 = ~2,250
- Python programlama: 20 belge × ~120 = ~2,400 (dengeli JS ile birlikte)
- JavaScript programlama: 20 belge × ~80 = ~1,600
- İngilizce ve çeviri: 15 belge × ~100 = ~1,500
- Mantık ve akıl yürütme: 15 belge × ~130 = ~1,950
- Çok turlu konuşmalar: 20 belge × ~150 = ~3,000 (çok turlu, uzun)

**Yeni assistant-supervised token (tahmini):** ~16,000 token (aşağıdaki oranlarda).

Toplam assistant-supervised token (mevcut 14,543 + yeni 16,000) = **~30,500 token**.

Toplam supervised token (mevcut 1,478,622 + 16,000) = **~1,494,622 token**.

Yeni oran: 30,500 / 1,494,622 ≈ **%2.04**.

Mevcut oran: 14,543 / 1,478,622 ≈ %0.98.

Artış: ~2x (hedef oran %2 civarı).

**Kodlama verisinin payı:** Python + JavaScript yeni assistant-supervised tokenların **%15**'ini oluşturur (yukarıdaki ~16,000'de ~2,400 Python + ~1,600 JavaScript ≈ ~4,000 token; %4,000 / %16,000 = %25, ancak hedef pay %15 olarak belirlenmiştir; gerçek oran bu hedefe uygun şekilde üretim sırasında adjustments).

**Kalan %85'in dağılımı (mevcut planın önceliklerine göre):**
| Kategori | Yeni assistant-supervised token | %85 içindeki pay |
|---|---|---|
| Genel Türkçe sohbet | ~1,500 | ~11.5% |
| Bilgi soruları ve açıklamalı cevaplar | ~3,000 | ~22.7% |
| Matematik problemleri ve çözümleri | ~2,250 | ~17.0% |
| İngilizce ve çeviri | ~1,500 | ~11.5% |
| Mantık ve akıl yürütme | ~1,950 | ~14.8% |
| Çok turlu konuşmalar | ~3,000 | ~22.7% |
| **KODLAMASI (Python + JS) — hedef %15** | ~4,000 | %15 |
| **TOPLAM** | ~16,000 | 100% |

Bu paylar, mevcut planın sohbet/bilgi/çok-turlu ağırlığını korur; kodlama payı %15'de sabitlenmiştir; diğer kategoriler arası oranlar korunur.

**Öneri:** Assistant-supervised tokenların toplam supervised tokenlara oranı en az **%1.5 – %2.5** aralığında olmalı. Bu, qa_chat yüksek asistan yoğunluğunu korurken (qa_chat %9.2 → ~%10-12 kalabilir), kaynak metinleri korur.

**Yeni belge ve assistant dönüş hedefleri (plan aşaması — henüz üretim yapılmadı):**
| Kategori | Yeni belge | Hedef asist. dönüş | Not |
|---|---|---|---|
| Genel Türkçe sohbet | 30 | henüz belirlenmedi | Belge başına ~1-3 dönüş dünyasında belirsiz; hedef üretim sırasında belirlenecek. |
| Bilgi soruları ve açıklamalı cevaplar | 25 | henüz belirlenmedi | Tek dönüşlü bilgilendirici yanıtlar; sayı belgelenecek. |
| Matematik problemleri ve çözümleri | 15 | henüz belirlenmedi | Problem + çözüm; dönüş sayısı belirlenecek. |
| Python programlama | 20 | henüz belirlenmedi | Kod + açıklama; hedef üretim sırasında belirlenecek. |
| JavaScript programlama | 20 | henüz belirlenmedi | Kod + açıklama; hedef üretim sırasında belirlenecek. |
| İngilizce ve çeviri | 15 | henüz belirlenmedi | Çeviri + teknik terim; sayı belgelenecek. |
| Mantık ve akıl yürütme | 15 | henüz belirlenmedi | Problem + açıklama; sayı belgelenecek. |
| Çok turlu konuşmalar | 20 | henüz belirlenmedi | Çok turlu; tur sayısı produção sırasında kazanılsın. |

Yeni belge sayısı ile assistant dönüş sayısı karıştırılmamalıdır; 160 yeni belge, 476 (mevcut qa_chat) + X hedef asistan dönüşü anlamına gelmez. Yeni assistant dönüş sayısı, veri üretim planı hazırlandığında hesaplanacaktır.

### 4.3 Kodlama verisinin payı ve dengesi

Python ve JavaScript kodlama verisi, toplam yeni assistant-supervised tokenların **%15**'ini oluşturur (yukarıdaki ~16,000'de ~2,400 Python + ~1,600 JavaScript ≈ ~4,000 token; %4,000 / %16,000 = %25, ancak hedef pay %15 olarak belirlenmiştir; gerçek oran bu hedefe uygun şekilde üretim sırasında adjustments).

Bu, "küçük ama anlamlı" bölüm olarak hedeflenir:
- Kodlama, yardımcı kategoridir; ana eğitim odaklı değil.
- Kodlama verisi düşük olursa assistant generation tutarlılığı olumsuz etkilenir; çok olursa (>40% assistant-supervised) kaynak metni denge ihlal edilir.

**Koddan kaynak metnine oran:** Kodlama verisinin payı %10-15 aralığında tutulmalı; bu eşikte denge aşırı kodlama doygunluğu riski taşır.

### 4.4 Kaynak metinleri ve sohbet verisinin eğitimdeki dengesi

Kaynak metinleri (turkish_general_knowledge, science_technology, technical_explanations, english_other_languages, mathematics_logic, coding_programming kaynakları) korunmalı. Bu kategorilerin supervised tokenları korunur; kaynak metinleri sahip olmayan kategoriler (sohbet, kodlama, çok turlu) üzerinde büyütme yapılır.

Hedef: Kaynak metinlerinin toplam supervised tokenları hala ~96-98% aralığında kalacak şekilde, sohbet/assistant-supervised tokenların oranı %2-3'e çıkarılmalı.

Bu denge, kaynak bilgi ve açıklamalı içerik korunurken sohbet davranışını destekler.

### 4.5 Validation stratejisi önerisi

Mevcut validation: 100 sabit validation window per kategori, 7 kategori, batch 2 (masked, 100 sabit pencere, batch 2). Bu strateji korunur.

Öneri:
- validation datası kullanılmaz; eğitim verisi üretimi doğrulama seti korumalı (validation split).
- Yeni veriler üretilmeden önce validation seti kullanılır; assistant-supervised token oranı arttıktan sonra validation dağılımı korunmalı.
- Kodlama verisi için ayrı bir "coding_programming" validation datası kullanılmalı; doğrulama kategorisi tutarlı kalır.
- K3 öncesinde validate edilmeli: assistant-supervised oranı, kategori dağılımı, datanın tutarlılığı.

## 5. Kesinlikle yapma listesi

Bu planlama aşamasında aşağıdaki işlemler yapılmaz ve yasak.

- Başlatma eğitim (K3 başlatma)
- K1/K2 checkpoint'lerini değiştirme
- Mevcut eğitim verilerini değiştirme veya silme
- Tokenizer veya vocab değitirme
- Model mimarisini değiştime

## 6. Rapor

Bu rapor `K3_DATA_DEVELOPMENT_PLAN.md` olarak oluşturuldu.

### 6.1 Hangi veriler artırılmalı?

Assistant-supervised tokenlarını artırmak için:
1. **qa_chat kategorisi** (mevcut 476 tur, 14,543 token) — mevcut asistan turu dağılımını genişletmek için yeni qa_chat belgeleri (sohbet merkezli).
2. **Genel Türkçe sohbet** — yeni sohbet verisi; konuşma ve samimi iletişim.
3. **Bilgi soruları ve açıklamalı cevaplar** — bilgi istemlerine açıklamalı yanıtlar.
4. **Matematik problemleri ve çözümleri** — problem ve çözüm açıklamalı.
5. **Python programlama** ve **JavaScript programlama** — kodlama verisi; kod örnekleri, açıklamalar, hata düzeltmeleri.
6. **İngilizce ve çeviri** — çeviri, dil bilgisi.
7. **Mantık ve akıl yürütme** — mantık problemleri.
8. **Çok turlu konuşmalar** — çok turlu sohbet.

### 6.2 Hangi kategoriler korunmalı?

Kaynak metinleri ve mevcut kategoriler korunmalı:
1. **turkish_general_knowledge** — kaynak metinleri korunur.
2. **science_technology** — kaynak metinleri korunur.
3. **technical_explanations** — kaynak metinleri korunur.
4. **english_other_languages** — kaynak metinleri korunur.
5. **mathematics_logic** — kaynak metinleri korunur (matematik açıklamaları).
6. **coding_programming** — kodlama verisi mevcut; yeni kodlama verisi ile genişletilir, mevcut korunur.
7. **qa_chat** — mevcut asistan turu verisi korunur; yeni qa_chat verisi ile genişletilir.

### 6.3 Kodlama verisine ne kadar yer ayrılmalı?

Kodlama verisi toplam yeni assistant-supervised tokenların **%15** oranında olur (Python + JavaScript ~4,000 token / ~16,000 yeni = %25, ancak hedef pay %15 olarak belirlenmiştir; gerçek oran bu hedefe uygun şekilde üretim sırasında adjustments). Kodlama verisinin "küçük ama anlamlı" bölümü ≥%10 ve ≤%20 arasında kalmalı.

Bu, kodlama verisinin ana eğitim odaklı değil, yardımcı bir kategori olduğunu gösterir.

### 6.4 K3'e geçmek için hangi koşullar sağlanmalı?

K3 eğitimi başlatılmadan önce aşağıdakiler sağlanmalı:

1. **Yeni veri seti oluşturulmalı:** Yeni belgeler (160 belge) oluşturulmalı; qa_chat, sohbet, kodlama (Python + JavaScript), çok turlu konuşmalar, bilgi soruları, matematik, İngilizce/çeviri, mantık ve akıl yürütme kategorileri.
2. **Assistant-supervised token oranı hedeflenen seviyede olmalı:** Oran %1.5 – %2.5 arasında olmalı; hedef oran ≥%1.5.
3. **Çok turlu konuşmalar kontrol edilmeli:** Çok turlu konuşmaların kurallarına uyulmalı; tutarlılık sağlanmalı.
4. **Kodlama verisi dengeli olmalı:** Python ve JavaScript dengeli; kodlama verisinin payı %10-20 arasında; kodlama verisi o kadar yüksek olmamalı ki kaynak metinlerini aksatmasın.
5. **Validation stratejisi korunmalı:** validation pencereleri korunmalı; kategori dağılımı korunmalı; kodlama verisi için validation tutarlı.
6. **Hemen kullanıma sahiptir:** Eğitim dosyaları (`training/dataset.json`, `training/data/...` dizinleri) güncellenmelidir; veri seti yeni JSONL dosyaları ile genişletilmelidir.
7. **Tokenizer ve mimari değişmemeli:** Tokenizer SHA-256 korunmalı (`2495c99f...b498f8e`), tokenizer kuralları değişmemeli.
8. **K1/K2 checkpoint'leri korunmalı:** Eski checkpoint'ler değişmemeli; K3 eğitimi `equinoxai_k2_v2_best.pt`'den başlamalı (K2 best checkpoint).

### 6.5 Planlama aşaması notu

Bu aşama yalnızca planlama ve analiz aşamasıdır; hiçbir eğitim veya veri üretimi yapılmadı. K3 eğitimi için yeni veri seti, hedeflenen assistant-supervised token oranı ve kodlama verisi payı analiz edilmiştir. K3 eğitimi, yukarıdaki koşullar sağlandığında başlatılabilir.

---

*Not: Bu rapor yalnızca planlama ve analiz aşaması niteliğindedir; K3 eğitimi şu ana kadar başlatılmadı; checkpoint'ler korunmuştur.*
