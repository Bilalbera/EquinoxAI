# EquinoxAI — K3 Kontrollü Eğitim Verisi Üretim Raporu

**Tarih:** 4 Aralık 2026  
**Aşama:** K3 öncesi veri üretimi (staging)  
**Staging konumu:** `training/k3_prep/data_development/k3_generated/`  
**Durum:** 160/160 belge üretildi, gerçek tokenizer ile ölçüldü, kalite denetiminden geçirildi, mevcut dosyaların SHA-256 değerleri değişmedi.

> **Kritik:** Bu aşamada model eğitimi başlatılmadı. `dataset.json`, mevcut JSONL eğitim verileri, K1/K2 ve diğer checkpoint'ler, tokenizer, model mimarisi ve eğitim/değerlendirme kodları değiştirilmedi. Yeni veriler yalnızca staging alanında tutulur; mevcut eğitim setine eklenmedi.

---

## 1. Özet

| Ölçüt | Değer |
|---|---|
| Üretilen belge | **160** |
| Assistant dönüşü | **180** |
| Assistant-supervised token (gövde) | **16.236** |
| Hedef assistant token | 16.000 (fark: **+236**, %1,48) |
| Python + JavaScript token | **2.519** (toplamın **%15,515**'i) |
| Eklenen supervised token (EOS ve sınır tokenları dahil) | **16.959** |
| Mevcut supervised token | 1.478.622 |
| Yeni toplam supervised token | **1.495.581** |
| Mevcut assistant token | 14.543 |
| Yeni toplam assistant token | **30.779** |
| Assistant / supervised oranı | %0,98 → **%2,058** |
| Reddedilen belge (nihai) | **0** |
| Korumalı dosya SHA-256 | **53/53 değişmedi** |

Assistant-supervised token tanımı, mevcut veri denetimindeki tanımla **aynen** korunmuştur:

```python
assistant_tokens = sum(len(tokenizer.encode(turn.body))
                       for turn in parse_chat_turns(text)
                       if turn.role == "assistant")
```

Bu tanım mevcut 139 `qa_chat` belgesinde **14.543** değerini birebir üretmiştir; yeni veriler de aynı fonksiyonla ölçülmüştür. EOS ve tur sınırı tokenları bu tanıma dahil değildir; supervised toplamı ayrıca hesaplanmıştır (§8).

---

## 2. Üretilen belgeler ve kategori dağılımı

| Kategori | Belge hedefi | Üretilen | Assistant dönüşü |
|---|---:|---:|---:|
| Genel Türkçe sohbet | 30 | **30** | 30 |
| Bilgi soruları ve açıklamalar | 25 | **25** | 25 |
| Matematik problemleri ve çözümleri | 15 | **15** | 15 |
| Python programlama | 20 | **20** | 20 |
| JavaScript programlama | 20 | **20** | 20 |
| İngilizce ve çeviri | 15 | **15** | 15 |
| Mantık ve akıl yürütme | 15 | **15** | 15 |
| Çok turlu konuşmalar | 20 | **20** | 40 |
| **TOPLAM** | **160** | **160** | **180** |

**Belge sayısı ile assistant dönüşü ayrı kavramlardır.** Tek turlu kategorilerde her belge bir assistant dönüşü içerir; çok turlu kategoride 20 belge toplam 40 assistant dönüşü içerir. 160 belge, 160 assistant dönüşü anlamına gelmez.

Dosyalar (`k3_generated/`):

| Dosya | Belge |
|---|---:|
| `genel_turkce_sohbet.jsonl` | 30 |
| `bilgi_sorulari.jsonl` | 25 |
| `matematik.jsonl` | 15 |
| `python_programlama.jsonl` | 20 |
| `javascript_programlama.jsonl` | 20 |
| `ingilizce_ceviri.jsonl` | 15 |
| `mantik_akil_yurutme.jsonl` | 15 |
| `cok_turlu_konusma.jsonl` | 20 |

Her satır bağımsız ve geçerli bir JSON nesnesidir. Ortak şema:

```json
{"id":"k3gen_<kategori>_<nnn>","title":"...","category":"...","dataset_category":"qa_chat",
 "doc_type":"dialogue|code","dialogue_type":"...","source_type":"authored_for_k3",
 "license":"Proje içi özgün içerik","provenance":"K3 veri üretimi (2026-12-04), staging",
 "split":"train","text":"Kullanıcı: ...\nEquinoxAI: ..."}
```

`dataset_category: "qa_chat"` alanı, ileride mevcut manifeste entegre edilecekse hangi yükleme kategorisine bağlanacağını belgeler. Bu aşamada `dataset.json` değiştirilmemiştir.

---

## 3. Kategori bazında assistant-supervised token

| Kategori | Assistant token | Hedef | Fark | Toplam içindeki pay | Hedef pay |
|---|---:|---:|---:|---:|---:|
| Genel Türkçe sohbet | 1.571 | 1.560 | +11 | %9,68 | %9,75 |
| Bilgi soruları | 3.081 | 3.080 | +1 | %18,98 | %19,26 |
| Matematik | 2.392 | 2.310 | +82 | %14,73 | %14,42 |
| Python | 1.194 | 1.200 | −6 | %7,35 | %7,50 |
| JavaScript | 1.325 | 1.200 | +125 | %8,16 | %7,50 |
| İngilizce ve çeviri | 1.566 | 1.560 | +6 | %9,65 | %9,75 |
| Mantık ve akıl yürütme | 2.030 | 2.010 | +20 | %12,50 | %12,55 |
| Çok turlu konuşmalar | 3.077 | 3.080 | −3 | %18,95 | %19,26 |
| **TOPLAM** | **16.236** | **16.000** | **+236** | **%100** | **%100** |

**Kodlama payı:** Python 1.194 + JavaScript 1.325 = **2.519 token**, yeni toplamın **%15,515**'i. Hedef %15; sapma **+0,515 puan**. Python ve JavaScript birbirine yakın tutulmuştur (fark 131 token). Kodlama verisi ana eğitim odağı değil, küçük ve anlamlı bir pay olarak kalmıştır.

**Kalan %85'in dağılımı** yukarıdaki altı kategoriye, planın önceliklerine göre dağıtılmıştır: genel sohbet %9,68, bilgi %18,98, matematik %14,73, İngilizce %9,65, mantık %12,50, çok turlu %18,95.

---

## 4. Gerçek tokenizer bilgisi

| Alan | Değer |
|---|---|
| Tokenizer | `EquinoxaiTokenizer` (`tokenizer/tokenizer.json`) |
| SHA-256 | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| Vocab boyutu | 248.077 |
| PAD (`<|endoftext|>`) | 248044 |
| BOS (`<|im_start|>`) | 248045 |
| EOS (`<|im_end|>`) | 248046 |
| Maskeleme şeması | `p1-structural-v1` |

Token sayıları karakter veya kelime tahminiyle değil, yukarıdaki tokenizer ile ölçülmüştür. Tokenizer dosyası ve özel token ID'leri değiştirilmemiştir.

---

## 5. Veri formatı ve maskeleme doğrulaması

- Kullanıcı turları `Kullanıcı: `, assistant turları `EquinoxAI: ` etiketiyle yazılmıştır.
- Turlar `user → assistant → user → …` sırasında dönüşümlüdür; `chat_format.parse_chat_turns` her belgeyi başarıyla ayrıştırmıştır.
- Kod blokları `render_messages_preserving` ile satır sonları korunarak yazılmıştır.
- `chat_format.document_token_labels` ile her belge için maske üretilmiş ve şu denetim yapılmıştır:
  - Kullanıcı turuna tamamen düşen hiçbir token loss'a girmiyor (**0 ihlal**).
  - Her assistant gövdesinde loss'a giren token sayısı > 0.
  - Assistant gövde token sayısı, bağımsız assistant token ölçümüyle birebir eşleşiyor.
- Her assistant turundan sonra `<|im_end|>` (248046) EOS eklenir ve loss içinde tutulur; toplam **180 supervised EOS** vardır.
- Assistant prefix'i (`EquinoxAI:`) loss dışıdır; assistant gövdesi loss içindedir.
- Hiçbir belgede assistant prefix'inden hemen sonra yalnızca EOS üretilmez; tüm assistant gövdeleri gerçek içerik taşır.

---

## 6. Kalite denetimi sonuçları

### 6.1 JSON / JSONL ve boş mesaj

| Denetim | Sonuç |
|---|---|
| JSONL parse | 160/160 geçti |
| Boş kullanıcı mesajı | 0 |
| Boş assistant mesajı | 0 |
| Geçersiz tur sırası | 0 |
| Assistant prefix-only örnek | 0 |
| Kategori etiketi tutarlılığı | 160/160 |

### 6.2 Tekrar kontrolü

- **Tam tekrar (kendi içinde):** 0.
- **Tam tekrar (mevcut 934 belgeye karşı):** 0.
- **Yakın tekrar** (`SequenceMatcher` benzerliği ≥ 0,90): 0.
- **Train/validation sızıntısı:** Yeni belgelerin tamamı `split: "train"` olarak işaretlendi ve mevcut train + validation metinleriyle karşılaştırıldı; çakışma yok. Mevcut `k3_chat_validation.jsonl` içeriğiyle de tekrar bulunmadı.

### 6.3 Python doğrulama

- **20/20** Python belgesi gerçek Python 3.14 yorumlayıcısında çalıştırıldı.
- Her örnek için sözdizimi ve çalışma zamanı hatası kontrol edildi (stderr boş).
- Beklenen stdout ile gerçek stdout birebir karşılaştırıldı; **20/20 eşleşti**.
- Kullanılan kütüphaneler yalnızca standart kütüphanedir (`math`, `bisect`).

### 6.4 JavaScript doğrulama

- **20/20** JavaScript belgesi Node.js **v24.22.2** ile çalıştırıldı.
- Sözdizimi ve çalışma zamanı hatası kontrol edildi (stderr boş).
- Beklenen stdout ile gerçek stdout birebir karşılaştırıldı; **20/20 eşleşti**.
- Dizi/nesne çıktıları `JSON.stringify` veya Node'un kararlı biçimiyle doğrulandı.

### 6.5 Matematik doğrulama

- **15/15** problem, çözümden bağımsız bir aritmetik ifadeyle yeniden hesaplandı.
- Her problemde `check` ifadesinin sonucu, cevapta verilen değerle eşleşti.
- Yüzde, oran, hız, işçi, faiz, olasılık, geometri, dizi ve kesir problemleri farklı zorluk seviyelerinde dağıtıldı.
- Adım sırası ve birimler kontrol edildi; yuvarlama gerektiren örnek yok.

### 6.6 Çok turlu konuşma denetimi

- 20 belge, 40 assistant dönüşü; her belgede en az 2 kullanıcı ve 2 assistant turu vardır.
- Turlar dönüşümlüdür ve her assistant cevabı önceki kullanıcı mesajındaki bilgiye dayanır (ör. bütçe kısıtı, diz ağrısı, sınav tarihi).
- Aynı belge içinde birebir tekrarlanan assistant cevabı yoktur.
- İkinci ve sonraki cevaplar, ilk cevapta önerilen planı sürdürür; çelişkili bilgi verilmez.
- Not: Bağlam tutarlılığı yapısal olarak ve içerik incelemesiyle doğrulanmıştır; otomatik anlamsal çıkarım (entailment) denetimi kullanılmamıştır.

---

## 7. Düzeltilen ve reddedilen örnekler

Üretim sırasında ilk denemede **7 kod örneği** ve **1 matematik doğrulama ifadesi** düzeltildi. Nihai üretimde **reddedilen belge yoktur (0)**.

| Örnek | İlk sorun | Düzeltme |
|---|---|---|
| Python — Kelime sayısı | Beklenen çıktı 3, gerçek çıktı 4 (cümlede 4 kelime) | Beklenen çıktı 4 yapıldı; açıklama güncellendi |
| JS — Diziyi ters çevirme | Node çıktısı `[ 3, 2, 1 ]`, beklenen `[3, 2, 1]` | `JSON.stringify` ile kararlı çıktı; beklenti düzeltildi |
| JS — Fibonacci | Node diziyi çok satırlı yazdırdı | `JSON.stringify` kullanıldı |
| JS — Diziyi düzleştirme | Boşluklu dizi biçimi | `JSON.stringify` kullanıldı |
| JS — Kelime sayısı | Beklenen 3, gerçek 4 | Beklenen 4 yapıldı |
| JS — Tekrarları silme | Boşluklu dizi biçimi | `JSON.stringify` kullanıldı |
| JS — map-filter-reduce | Beklenen `[4,16]`, gerçek `[16]` (4, 10'dan büyük değil) | Beklenen ve açıklama `[16]` yapıldı |
| Matematik — Elma problemi | Kontrol ifadesi yalnızca ilk adımı hesaplıyordu (16) | İfade tüm adımları kapsayacak şekilde düzeltildi (8) |

Ayrıca token dağılımını hedefe yaklaştırmak için:
- Kod kategorilerinde açıklamalar sıkılaştırıldı ve bazı snippet'ler kısaltıldı.
- Bilgi, matematik, mantık ve çok turlu kategorilerinde belgeye özgü ek açıklama cümleleri eklendi.
- Hiçbir örnek, doğrulamadan geçmeden başarılı sayılmadı.

---

## 8. Supervised token muhasebesi

Assistant-supervised tanımı yalnızca assistant **gövdesini** sayar. Eğitim maskesi ayrıca her assistant turu için bir EOS ve tur sınırındaki newline tokenlarını loss'a dahil eder. Bu nedenle eklenen toplam supervised token, assistant gövde tokenından fazladır:

| Kalem | Token |
|---|---:|
| Assistant gövde (assistant-supervised) | 16.236 |
| Supervised EOS (`<|im_end|>`) | 180 |
| Tur sınırı / newline (supervised) | 543 |
| **Eklenen toplam supervised** | **16.959** |

Güncel toplamlar (mevcut veri değiştirilmeden):

| Ölçüt | Önce | Sonra |
|---|---:|---:|
| Belge | 934 | 1.094 |
| Toplam token | 1.488.926 | 1.505.885 |
| Supervised token | 1.478.622 | **1.495.581** |
| Assistant-supervised token | 14.543 | **30.779** |
| Assistant / supervised | %0,98 | **%2,058** |

Yeni veriler staging'de ayrı durduğu için bu toplamlar, entegrasyon yapılmadan mevcut eğitim yükleyicisini etkilemez; yukarıdaki "sonra" değerleri, staging verisi mevcut sete eklendiğinde oluşacak teorik toplamlardır.

---

## 9. SHA-256 bütünlük doğrulaması

Üretim öncesinde **53** korumalı dosyanın SHA-256 değeri kaydedildi; üretim sonrasında yeniden hesaplandı.

| Sonuç | Değer |
|---|---|
| Korumalı dosya | 53 |
| Değişen | **0** |
| Eksik | **0** |
| Değişmeyen | **53** |

Kapsam: `training/dataset.json`, `training/chat_format.py`, `training/dataset.py`, `config.py`, `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json`, `tokenizer/tokenizer.py`, `training/data/**/*.jsonl` (24 dosya) ve `training/checkpoints/*.pt` + `training/k3_prep/*.pt` (22 checkpoint).

Doğrulanan kritik değerler:

| Dosya | SHA-256 |
|---|---|
| `training/dataset.json` | `ce020fdc568faf142620f784c1d666c020c77b07b54a239a73de1e8c44d28069` |
| `tokenizer/tokenizer.json` | `2495c99f8cb85c286c11867e4dc49852dfa02c7efa696a3dcafc1a216b498f8e` |
| `equinoxai_k1_v2_best.pt` | `1d0df096fad4ed303b7a90950af234bc6bd26ffed3fe682d7ad678dc5357c0d7` |
| `equinoxai_k2_v2_best.pt` | `6255c79aefd684d345d25df4025899a0afef0a3731e444f1f23fb2078f505bb0` |

Tam liste ve karşılaştırma `k3_generated/_integrity.json` içindedir.

---

## 10. Eksik kalan hedefler ve bilinen sorunlar

1. **Toplam token hedefi:** 16.236 / 16.000 → **+236 (%1,48)**. 160 belge hedefi sabit tutulduğu ve içerik doğal uzunlukta bırakıldığı için küçük bir aşım oluştu; hedefe ulaşıldıktan sonra üretim durduruldu.
2. **Kodlama payı:** %15,515 (hedef %15) → **+0,515 puan**. Python 1.194 (hedef 1.200), JavaScript 1.325 (hedef 1.200). JavaScript'teki +125 sapma, kod snippet'lerinin doğal token yoğunluğundan kaynaklanır; içerik kalitesi düşürülmeden daha fazla kısaltma yapılmadı.
3. **Matematik:** 2.392 / 2.310 → +82. Adım adım çözümler ve doğrulama cümleleri korundu.
4. **Staging entegrasyonu:** Yeni veriler `dataset.json`'a eklenmedi ve eğitim yükleyicisine bağlanmadı. Bu, görev kapsamı gereği bilinçli bir sınırdır; entegrasyon ayrı bir adımdır.
5. **Çok turlu anlamsal denetim:** Yapısal ve içerik incelemesi yapıldı; otomatik anlamsal tutarlılık (entailment) modeli kullanılmadı.
6. **Kaynak metin kategorileri:** `turkish_general_knowledge`, `science_technology`, `technical_explanations`, `english_other_languages`, `mathematics_logic` ve `coding_programming` kaynak belgelerine dokunulmadı; yalnızca yeni staging belgeleri üretildi.

---

## 11. Yasaklara uyum

| Yasak | Durum |
|---|---|
| Eğitim başlatma | Yapılmadı |
| K1/K2 checkpoint değiştirme | Değişmedi (SHA aynı) |
| Eski veri setine yeni veri ekleme | Yapılmadı; staging ayrı |
| Mevcut eğitim verilerini silme/yeniden yazma | Yapılmadı |
| Tokenizer / vocab değiştirme | Değişmedi |
| Model mimarisi / config değiştirme | Değişmedi |
| Doğrulanmamış örneği başarılı raporlama | Tüm örnekler doğrulandı; reddedilen 0 |
| Token tahminiyle 16.000 deme | Gerçek tokenizer ile ölçüldü (16.236) |

---

## 12. Üretim dosyaları

```
training/k3_prep/data_development/
├── k3_build_and_audit.py          # üretim + doğrulama + SHA karşılaştırma
├── k3_src_sohbet.py               # 30 belge
├── k3_src_bilgi.py                # 25 belge
├── k3_src_matematik.py            # 15 belge
├── k3_src_python.py               # 20 belge
├── k3_src_javascript.py           # 20 belge
├── k3_src_ingilizce.py            # 15 belge
├── k3_src_mantik.py               # 15 belge
├── k3_src_cok_turlu.py            # 20 belge
├── k3_extras.py                   # hedefe göre ek açıklama cümleleri
├── K3_DATA_GENERATION_REPORT.md   # bu rapor
└── k3_generated/
    ├── genel_turkce_sohbet.jsonl
    ├── bilgi_sorulari.jsonl
    ├── matematik.jsonl
    ├── python_programlama.jsonl
    ├── javascript_programlama.jsonl
    ├── ingilizce_ceviri.jsonl
    ├── mantik_akil_yurutme.jsonl
    ├── cok_turlu_konusma.jsonl
    ├── _stats.json                # makine okunur özet
    └── _integrity.json            # 53 dosyanın SHA-256 karşılaştırması
```

---

*Bu rapor yalnızca veri üretimi ve kalite kontrolü aşamasını belgeler. K3 eğitimi başlatılmamıştır; mevcut veri, checkpoint ve tokenizer dosyaları değiştirilmemiştir.*
