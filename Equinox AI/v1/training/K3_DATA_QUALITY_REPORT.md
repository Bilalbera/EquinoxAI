# EquinoxAI 1.0 — K3 VERİ KALİTESİ RAPORU

**Tarih:** 2026-11-29
**Kapsam:** K3 sohbet verisinin eklenmesi, mevcut korpusun yeniden denetimi
**Durum:** Tamamlandı — **eğitim başlatılmadı**, yeni checkpoint üretilmedi.

> Bu rapordaki tüm sayılar bu depodaki dosyalardan ölçülerek alınmıştır.
> Ölçülmeyen hiçbir değer "gerçek" gibi sunulmamıştır.

---

## 1. Yönetici özeti

K1/K2'nin sohbet edememesinin ölçülen ana nedenlerinden biri **konuşma verisinin
yokluğu**ydu: 780 train belgesi içinde `Kullanıcı:` / `EquinoxAI:` etiketi
toplam **51 kez** (≈36 / 1M token) geçiyordu. Bu oranla modelin "sıra bende,
kullanıcıya cevap yazıyorum" davranışını öğrenmesi mümkün değildi.

K3 için **55 train + 8 validation diyalog** yazıldı ve manifeste bağlandı.
Veri, sayıyı büyütmek için değil, davranış kapsamını kapatmak için üretildi:

| Ölçüt | Değer |
|---|---|
| Train diyalog | **55** |
| Validation diyalog | **8** |
| Train token (EOS dahil) | **3.599** |
| Validation token (EOS dahil) | **365** |
| Ortalama diyalog uzunluğu (train) | **65,4 token** |
| En kısa / en uzun diyalog | 23 / 137 token |
| Kullanıcı turu / asistan turu (train) | 73 / 73 (birebir eşit) |
| Çok turlu diyalog (≥4 satır) | **14** |
| Ortalama 8-gram tekrar oranı | **%0,75** (validation %0,00) |
| Tam kopya (korpus geneli) | **0** |

---

## 2. Korpusun tamamı (K3 verisi dahil son durum)

`training/dataset.json` + gerçek tokenizer ile üretilen özet:

| Ölçüt | Değer |
|---|---|
| Toplam belge | **935** (train 835 / validation 100) |
| Toplam token | **1.590.910** (train 1.410.189 / validation 180.721) |
| K3 öncesi toplam | 872 belge / 1.586.946 token |
| Eklenen | **+63 belge / +3.964 token** |

### qa_chat kategorisi

| Ölçüt | K3 öncesi | K3 sonrası |
|---|---|---|
| Train belge | 74 | **129** (+55) |
| Validation belge | 3 | **11** (+8) |
| Train token | 22.135 | **25.734** |
| Validation token | — | **2.587** |
| Kategori ağırlığı (karekök-token) | 0,053328 | **0,057268** |

Ağırlık değişimi zorunluydu: `TRAIN_CATEGORY_WEIGHTS` karekök-token politikasıyla
türetiliyor ve veri büyüyünce eski ağırlık politikayla tutarsız kalıyordu
(`test_k2_readiness.test_weights_match_sqrt_token_distribution` bunu yakaladı).
Yeni ağırlıklar aynı politikayla yeniden hesaplandı, toplam tam 1,0.

---

## 3. Kategori dağılımı (yeni diyaloglar)

| Kategori (dialogue_type) | Train | Kapsam |
|---|---|---|
| `daily` | 7 | selamlaşma, nasılsın, günlük olay, teşekkür, özür, vedalaşma |
| `context` | 7 | çok turlu bağlam (animasyon, alışveriş, seyahat, plan) |
| `explain` | 6 | basit anlatım, adım adım öğretme, terim açıklama, yanlış anlamayı düzeltme |
| `knowledge` | 7 | tarih, coğrafya, bilim, teknoloji, sinema/animasyon, müzik |
| `math` | 8 | toplama/çıkarma/çarpma/bölme, yüzde, cebir, işlem sırası, mantık |
| `code` | 8 | Python, JavaScript, HTML, CSS, algoritma, hata ayıklama, kod açıklama |
| `instruction` | 7 | format, kısa/uzun cevap, liste, özet, çeviri, yeniden yazma |
| `reliability` | 5 | bilmediğini söyleme, uydurmama, nazik düzeltme, aşırı iddia etmeme |

Validation (8): `daily` 1, `math` 1, `explain` 1, `knowledge` 1, `instruction` 2,
`code` 1, `reliability` 1.

**Denge gerekçesi:** En küçük sınıf 5, en büyük 8. Kasıtlı olarak eşitlenmedi:
her kategori davranış kapsamı farklı sayıda örnek gerektiriyor (matematik ve kod
için daha çok varyasyon). K3 planındaki ağırlık kuralı (doğal payın en çok 2 katı)
bu dengesizliğin eğitime aşırı yansımasını engeller.

---

## 4. Format tutarlılığı

Tek kaynak: `training/chat_format.py`.

```
Kullanıcı: <mesaj>
EquinoxAI: <cevap>
```

Kurallar ve denetim sonucu:

| Kural | Durum |
|---|---|
| Her satır bir tur, satır içi çok satırlı cevap yok | ✅ (1 ihlal bulundu ve düzeltildi — `k3_chat_040` listesi tek satıra alındı) |
| Kullanıcı/EquinoxAI dönüşümlü, kullanıcı ile başlar | ✅ 73/73 |
| Her diyalog asistan turuyla biter (EOS hedefi alır) | ✅ |
| Boş cevap yok | ✅ |
| `equinoxai`/`kullanıcı` küçük harf varyantı yok | ✅ |
| Özel token yalnızca tokenizer'da gerçekten varsa | ✅ (`<|im_end|>` = 151645) |

`Kullanıcı` tokenizer'da **tek token değildir** (alt-kelime parçalanır) ve
roundtrip doğrudur. Bu bir hata değil; sadece prompt sıkıştırmasında 1 token
yerine birkaç token maliyeti olduğu bilinmelidir.

---

## 5. Kalite denetimleri

### 5.1 Tekrar
- Ortalama 8-gram tekrar oranı: train **%0,0075**, validation **%0,0000**.
- Aynı dosya içinde tam kopya: **0**.
- Korpus genelinde (tüm `training/data/**.jsonl`) normalize edilmiş tam kopya: **0**.

> Denetim sırasında gerçek kopyalar bulundu ve düzeltildi:
> 1. `k3_chat_019` ("Türkiye'nin başkenti") K2'nin `qa_002` diyaloğuyla
>    **birebir aynıydı** → "Türkiye Cumhuriyeti'nin başkenti hangi şehirdir? /
>    Ankara'dır." olarak yeniden yazıldı.
> 2. `k3_chat_023` cevabı `qa_chat_03`'ün "Güneş Sistemi sohbeti" cevabıyla
>    **kelimesi kelimesine aynıydı** → "Güneş Sistemi'nde sekiz gezegen bulunur;
>    Dünya da bunlardan biridir." olarak yazıldı.
>
> Son durum: `audit_k2` → `exact_normalized = 0`, `loose = 0`,
> `duplicated_answers = 0` (140 QA belgesi üzerinde).

### 5.2 Sızıntı (leakage)
- Train/validation split'leri ayrı dosyalarda; başlıklar **iki split arasında
  benzersiz** (dataset group-key çakışması bu yüzden oluşmuyordu).
- `train_groups ∩ validation_groups = ∅` — `test_no_group_leak_between_splits` ✅
- Validation diyalogları train'de birebir veya normalize hâlde bulunmuyor.

### 5.3 İçerik doğruluğu
- Matematik cevapları elle doğrulandı (7×6=42, 9×8=72, 12×8=96, %20 indirim vb.).
- Tarih/coğrafya iddiaları yalnızca tartışmasız olgularla sınırlandı
  (29 Ekim 1923, Ankara, H2O, 100 °C).
- `reliability` örnekleri modele **uydurmama** davranışını gösterir; modelin
  bunu öğrendiği iddia edilmez, yalnızca hedef davranış veride gösterilir.
- Uydurma kaynak/URL **yok** (mevcut korpustaki URL yığını sorunu yeni veride
  tekrarlanmadı; bkz. teknik rapor §2).

### 5.4 Provenance
Her satırda: `source_type: authored_for_k3`, `provenance: K3 oturumunda yazıldı
(2026-11-29)`, `license: Proje içi özgün içerik`, `split: train|validation`.

---

## 6. Değiştirilen / eklenen dosyalar

| Dosya | Değişiklik |
|---|---|
| `training/data/qa_chat/k3_chat_train.jsonl` | **Yeni**, 55 diyalog |
| `training/data/qa_chat/k3_chat_validation.jsonl` | **Yeni**, 8 diyalog |
| `training/dataset.json` | 2 yeni kaynak (`document_count` 55 / 8, `split` alanları) |
| `training/k3_prep/backup_before_chat_data/dataset.json.bak` | Manifest yedeği (SHA `0011165d…`) |

Mevcut veri **silinmedi, taşınmadı, yeniden yazılmadı**. Yalnızca 2 yeni dosya
eklendi ve manifest genişletildi.

---

## 7. Bilinen sınırlar

1. **Veri hacmi hâlâ küçük.** 3.599 token, 1,41M tokenlık train korpusunun
   %0,26'sı. Sohbet davranışının tam oturması için bu oran düşüktür; K3
   sonrası ölçüm bunu gösterecektir.
2. **Tek yazarlı veri.** Üslup çeşitliliği sınırlı; modelin tek bir "ses"
   öğrenme riski var. K3 sonrası 100–200 diyalog daha eklenmesi önerilir.
3. **Validation 8 diyalog** — istatistiksel olarak zayıf; yalnızca sızıntı ve
   format denetimi için yeterli, ayrı bir "sohbet validation loss" iddiası
   kurulamaz.
4. **Uzun bağlam** denenmedi: en uzun diyalog 137 token; 1000 tokenlık bağlam
   penceresini dolduran çok turlu örnek yok.

Bu sınırlar K3'ün başarısını abartmamak için burada açıkça yazılmıştır.
