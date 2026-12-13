# EquinoxAI K3 — Veri Kalite Standartları (DATA_QUALITY_STANDARDS)

Tarih: 2026-12-02
Kapsam: Yeni üretilecek **tüm** veri (sohbet, talimat, matematik, kod, bilgi).
Her standart bir **kural** ve bir **otomatik kontrol** içerir; kontrol yoksa standart
uygulanamaz sayılır.

---

## 0. Biçim: tek kaynak `training/chat_format.py`

Yeni veri kendi biçimini **tanımlamaz**. Metin şu fonksiyonlarla üretilir:

```python
from chat_format import render_messages
text = render_messages([("user", "..."), ("assistant", "...")])
```

- Etiketler: `Kullanıcı: ` ve `EquinoxAI: ` (ASSISTANT_TURN_PREFIX, sonda boşluk).
- Turlar `user, assistant, user, assistant…` sırasında.
- EOS (151645) **elle yazılmaz**; `dataset.py` / `chat_token_labels` her assistant
  turundan sonra ekler.
- JSONL satırı: `{"text": "...", ...}`; ek metadata (`id`, `topic`, `split`,
  `source_type`, `provenance`) serbest, `text` zorunlu.

**Kontrol:** `is_chat_text(text) == True` ve `parse_chat_turns(text)` hata vermiyor.

---

## 1. Doğru ve doğrulanabilir bilgi

**Kural:** Her olgusal iddia doğrulanabilir olmalı. Emin olunmayan bilgi yazılmaz;
belirsizlik açıkça söylenir ("kesin değil", "bilmiyorum").

**Kontrol:**
- Matematik: her sonuç makineyle yeniden hesaplanır (`math.isclose`).
- Kod: her kod bloğu `compile()` + çalıştırılır, beklenen çıktı karşılaştırılır.
- Bilgi: her cevap için `source`/`fact_id` alanı; iki bağımsız kaynak veya tek
  güvenilir kaynak zorunlu.

Eşik: **%100** doğrulanmış (doğrulanamayan örnek veri setine girmez).

---

## 2. Doğal Türkçe

**Kural:** Çeviri kokusu, İngilizce sözdizimi, "Bu bir sorudur" türü mekanik kalıplar
yasak. Konuşma dili doğal, Türkçe ek uyumu doğru.

**Kontrol:**
- `turkish_ratio(text) > 0.03` (mevcut `test_conversation_benchmark` fonksiyonu).
- İngilizce stopword oranı < Türkçe stopword oranı.
- Yasaklı kalıplar listesi: `"bu bir", "aşağıdaki gibi", "işte cevap"`,
  `"as an ai"`, `"here is"`, `"certainly"`.
- İnsan örneklemi: her 100 belgeden 10'u gözle okunur (A1'de %20).

Eşik: otomatik kontroller **%100**, insan onayı **≥%95**.

---

## 3. Gereksiz tekrar yok

**Kural:** Aynı cümle/ifade aynı cevapta iki kez geçmez; dolgu cümlesi yok.

**Kontrol:**
- 4-gram tekrar oranı < **0,10**.
- Ardışık iki cümle arasında Jaccard < **0,60**.
- Cevap içinde aynı 8+ kelimelik dizi tekrarı yasak.

---

## 4. Yapay ve mekanik diyalog yok

**Kural:** Her örnek tek bir kullanıcı ihtiyacından doğmuş gibi okunur; "Soru 1 /
Cevap 1" kalıbı, ansiklopedi üslubu, listelerin üst üste yığılması yasak.

**Kontrol:**
- Aynı dosyada ilk 12 kelime tekrarı: aynı açılış **en fazla 2 belgede**.
- Cümle başı çeşitliliği: en az **5 farklı açılış tipi** / 50 belge.
- Her 50 belgede en az 10 farklı konu başlığı.

---

## 5. Gerçek kullanıcı–asistan formatı

**Kural:** Kullanıcı mesajı gerçek bir insanın yazacağı gibi (kısa, eksik, argo
olabilir); assistant cevabı doğrudan o mesaja cevap verir.

**Kontrol:**
- Kullanıcı mesajı ortalama **8–40 kelime**; %10'u 5 kelimeden kısa olabilir.
- Her assistant cevabı, kullanıcı mesajındaki en az bir anahtar kavramı içerir
  (anahtar listesi örnekle birlikte yazılır).
- Assistant cevabı soruyu **tekrar etmez** (ilk 6 kelime kullanıcı mesajıyla
  örtüşmez).

---

## 6. Assistant cevabı tamamlanmış

**Kural:** Cevap yarım cümleyle bitmez; kod bloğu kapanmamış bırakılmaz.

**Kontrol:** Son karakter `.!?` veya ``` ``` ``; kod bloğu aç/kapa sayısı eşit;
`compile()` başarılı.

---

## 7. Her assistant turunun sonunda doğru EOS

**Kural:** EOS elle eklenmez; format katmanı ekler. Belge sonunda tam bir EOS olur.

**Kontrol:** `document_token_labels(text, tok, eos)` sonrası `ids[-1] == 151645` ve
assistant turu sayısı == EOS sayısı (mevcut veride 476/476 — korunmalı).

---

## 8. Tutarlı çok turlu konuşma

**Kural:** 2. turdan itibaren cevap önceki turlara **açıkça** dayanır: ad, sayı,
tercih, düzeltme. Konu değişimi kullanıcı isterse olur.

**Kontrol:** Her çok turlu belge için `context_anchor` alanı zorunlu (hangi bilgi
hatırlanmalı). Doğrulama: son assistant cevabında `context_anchor` geçiyor mu?
Eşik: **%100**.

---

## 9. Yanlış bilgi içermemesi

**Kural:** Yanlış öncül içeren kullanıcı mesajı **düzeltilir** ("Aslında X değil Y").
Uydurma kaynak, uydurma sayı, uydurma API yasak.

**Kontrol:**
- `incorrect_premise: true` etiketli örneklerde cevap düzeltme ifadesi içerir.
- Sayı/URL/API adları otomatik çıkarılır ve beyaz listede yoksa reddedilir.
- Kod: import edilen modül gerçekten var mı (`importlib.util.find_spec`).

---

## 10. Kullanıcı mesajına doğrudan cevap

**Kural:** Cevap, sorunun sorduğu şeyi yapar; konu dışına çıkmaz, soruyu başka soruyla
geçiştirmez (gerekli değilse).

**Kontrol:** `expected_keywords` alanı (en az 1); cevap bunlardan ≥1'ini içerir.
`forbidden_keywords` (varsa) hiçbiri geçmez. Eşik: **%100**.

---

## 11. Gereksiz rol etiketi üretimini öğretmemesi

**Kural:** Assistant cevabının **içinde** `EquinoxAI:`, `Kullanıcı:` veya uydurma
isim etiketi (`Can:`, `Hasta:`) geçmez. Etiket yalnızca tur başındadır.

**Kontrol:** `text` içinde satır başı dışında `": "` öncesi rol etiketi aranır;
cevap gövdesinde bulunursa reddedilir. Üretim benchmark'ında echo ≤ 2/36 korunmalı.

---

## 12. Kısa ve uzun cevap dengesi

**Kural:** Tek tip uzunluk yok. Kısa (1–20 token), orta (21–120), uzun (121–400)
cevaplar dengeli.

**Kontrol:** Kategori başına dağılım hedefi: kısa **%30**, orta **%45**, uzun **%25**
(±10 puan). Sohbet dışı QA'da kısa oranı en az %40 (tek sayı/tek cümle cevaplar).

Gerekçe: mevcut sohbet verisi ortalama 200,8 token; kısa cevap örneği az olduğu için
model "üç kelimeyle cevap ver" talimatını uygulayamıyor (0/6 talimat).

---

## 13. Dil ve kod karışımı temizliği

**Kural:** Türkçe sohbet verisinde İngilizce cümle yok (teknik terim hariç). Kod
yorumları Türkçe, tanımlayıcılar İngilizce olabilir.

**Kontrol:** Cümle bazında dil tespiti; bir cevapta İngilizce cümle oranı > %20 ise
reddedilir (çeviri örnekleri hariç, `translation: true`).

---

## 14. Kaynak ve lisans

**Kural:** Her dosyada `source`, `license`, `provenance` alanları bulunur. Dış
kaynaklı içerik lisansıyla uyumlu olur.

**Kontrol:** JSONL satırında zorunlu alanlar; lisans beyaz listesi
(`Proje içi özgün içerik`, `CC BY-SA 4.0`, `PSF License 2.0`).

---

## 15. Otomatik kabul özeti (tek tablo)

| # | Standart | Otomatik eşik |
|---|---|---|
| 1 | Doğruluk | Matematik %100 hesaplanır, kod %100 çalışır, bilgi kaynaklı |
| 2 | Doğal Türkçe | `turkish_ratio > 0.03`, yasaklı kalıp 0 |
| 3 | Tekrar | 4-gram < 0,10, ardışık cümle Jaccard < 0,60 |
| 4 | Mekanik diyalog | Aynı açılış ≤2 belge/50 |
| 5 | Format | `parse_chat_turns` OK, kullanıcı 8–40 kelime |
| 6 | Tamamlanmışlık | Son noktalama + kod bloğu kapalı |
| 7 | EOS | Belge sonu 151645, tur başına 1 |
| 8 | Çok turlu tutarlılık | `context_anchor` cevapta %100 |
| 9 | Yanlış bilgi | Yanlış öncül düzeltilir, uydurma URL/API 0 |
| 10 | Doğrudan cevap | `expected_keywords` ≥1 |
| 11 | Rol etiketi | Cevap gövdesinde 0 |
| 12 | Uzunluk dengesi | %30/45/25 ±10 |
| 13 | Dil temizliği | İngilizce cümle ≤%20 |
| 14 | Kaynak/lisans | Zorunlu alanlar dolu |

Bu tablo, `DATA_VALIDATION_PLAN.md`'deki kapıların temelidir. Bir örnek bu
tablodan herhangi birini geçemezse **veri setine girmez**; "sonra düzeltilir"
diye işaretlenmez.
