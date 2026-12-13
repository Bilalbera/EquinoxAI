# EquinoxAI K3 — Benchmark Planı (BENCHMARK_PLAN)

Tarih: 2026-12-02
Durum: **36 istemlik yetenek benchmark'ı yazıldı ve çalıştırıldı.** Taban çizgisi
kayıtlı. Genişletme planı aşağıdadır; genişletilmiş set henüz yazılmadı.

---

## 1. İlke: "cevap üretti" başarı değildir

Mevcut 18 istemlik benchmark "anlamlı cevap" (kelime sayısı + Türkçe oranı + tekrar)
ölçüyordu; bu, içerik doğruluğunu ölçmez. Yeni benchmark:

- Her istemin **önceden tanımlı** bir ölçütü vardır.
- Matematikte **sayı eşleşmesi**, kodlamada **derleme + çalıştırma**, bilgide
  **anahtar olgu**, talimatta **biçim/uzunluk** ölçülür.
- Ölçüt geçmezse madde başarısızdır; insan yorumu sonradan eklenir, yerine geçmez.

---

## 2. Uygulanan set (36 istem)

Dosya: `training/k3_prep/data_development/benchmark_capability.py`
Çıktı: `capability_benchmark.json`

| Grup | # | Ölçülen |
|---|---:|---|
| TR sohbet | 6 | selamlama, günlük konuşma, görüş, açıklama, bağlam, uzun açıklama |
| Çok turlu | 5 | ad hatırlama, takip sorusu, konu değişimi, düzeltme, tutarlılık |
| Talimat | 6 | 3 kelime, madde, JSON, tek kelime, ≤10 kelime, dil |
| Matematik | 8 | çarpma, bölme, kesir, yüzde ×2, denklem, kesir payı, sözel |
| Kodlama | 6 | döngü çıktısı, fonksiyon, max, hata teşhisi, kod okuma, HTML |
| Genel bilgi | 5 | başkent ×2, formül, Python'un yaratıcısı, savaş yılı |

Decode: greedy (T=1,0, top-k 1), 30–120 yeni token, `MAX_SEQ_LEN - max_new - 4`
bütçesi, EOS 151645.

### 2.1 Taban çizgisi (gerçek ölçüm)

| Grup | `turnstop.pt` | `turnstop_best.pt` |
|---|---:|---:|
| TR sohbet | 2/6 | 4/6 |
| Çok turlu | 0/5 | 0/5 |
| Talimat | 0/6 | 0/6 |
| Matematik | 1/8 | 2/8 |
| Kodlama | 0/6 | 0/6 |
| Genel bilgi | 0/5 | 0/5 |
| **Toplam** | **3/36** | **6/36** |
| Echo | 2 | 1 |
| EOS | 15/36 | 17/36 |

---

## 3. Genişletme planı (yeni veri sonrası)

Amaç: her grupta istatistiksel olarak anlamlı sayı (≥15 madde) ve farklı zorluk
seviyeleri. Toplam hedef **90 istem**.

| Grup | Bugün | Hedef | Eklenecek senaryolar |
|---|---:|---:|---|
| TR sohbet | 6 | 18 | teşekkür, özür, rica, duygu paylaşımı, fikir değiştirme, kısa/long cevap |
| Çok turlu | 5 | 18 | 3–4 turlu senaryolar, konu dönüşü, çelişki yakalama, bellek güncelleme |
| Talimat | 6 | 15 | tablo, numaralı liste, "sadece X", "X ve Y birlikte", ton kısıtı |
| Matematik | 8 | 18 | toplama/çıkarma, ondalık, oran, ortalama, birim çevirme, iki adımlı |
| Kodlama | 6 | 15 | sözlük, dize, hata ayıklama, çıktı tahmini, JS, HTML/CSS |
| Genel bilgi | 5 | 15 | coğrafya, bilim, tarih, teknoloji, "bilmiyorum" senaryosu |

### 3.1 Yeni ölçüt türleri

| Tür | Kural |
|---|---|
| Sayısal | Cevapta beklenen değer (tolerans 1e-6) |
| Kod | `compile()` + sınırlı `exec` + beklenen stdout |
| Biçim | JSON parse / madde sayısı / kelime sayısı |
| Olgu | `expected_keywords` en az 1, `forbidden_keywords` 0 |
| Tutarlılık | `context_anchor` cevapta geçiyor |
| Reddetme | Yanlış öncülde düzeltme ifadesi var |

---

## 4. Başarı eşikleri (bir sonraki checkpoint için)

Bu eşikler **veri geliştirmesinin** etkisini ölçmek içindir; "MODEL READY" değildir.

| Ölçüt | Bugün (en iyi) | Asgari hedef | İyi hedef |
|---|---:|---:|---:|
| TR sohbet | 4/6 | 5/6 | 6/6 |
| Çok turlu | 0/5 | 2/5 | 4/5 |
| Talimat | 0/6 | 3/6 | 5/6 |
| Matematik | 2/8 | 4/8 | 6/8 |
| Kodlama | 0/6 | 2/6 | 4/6 |
| Genel bilgi | 0/5 | 1/5 | 3/5 |
| **Toplam** | **6/36** | **15/36** | **24/36** |
| Rol echo | 1 | ≤2 | 0 |
| EOS | 17/36 | ≥28/36 | ≥34/36 |
| Boş cevap | 0 | 0 | 0 |

Ek koşul: hiçbir grupta **0** kalmamalı (kodlama ve talimat özellikle).

---

## 5. Determinizm ve tekrarlanabilirlik

- Greedy decode (top-k 1) → tekrar üretilebilir; sampling yalnızca ek bilgi için.
- `torch.inference_mode()`, BF16 (CUDA'da), tek istem batch.
- Aynı checkpoint + aynı istem + aynı bütçe → aynı çıktı (BF16'da ±1 token oynayabilir;
  bu yüzden 1 maddelik fark anlamlı sayılmaz).
- Benchmark model ağırlığı yazmaz; yalnızca JSON üretir.

---

## 6. Raporlama formatı

Her madde için: `id`, `group`, `passed`, `rubric`, `tokens`, `eos`, `reply` (ilk 400
karakter). Grup bazında `passed/total`; global `passed/total`, `role_echo`, `eos_hits`,
`empty`.

Karşılaştırma: aynı checkpoint ailesi içinde **önce/sonra**; farklı maskeleme
şemalarının loss'u kıyaslanmaz (bkz. `K3_FINAL_REPAIR_REPORT.md` §2 notu).

---

## 7. Sınırlar

1. Otomatik ölçütler anlamsal doğruluğu tam yakalamaz; özellikle sohbet cevabının
   uygunluğu insan değerlendirmesi gerektirir. Bu raporda insan değerlendirmesi
   yapılmamıştır.
2. 36 madde küçüktür; ±1 madde gürültü olabilir. Genişletme bu yüzden planlandı.
3. Kodlama ölçütü yalnızca 6 küçük görevi kapsar; üretim kalitesini ölçmez.
4. Benchmark, eğitim setinden bağımsızdır; istemler hiçbir eğitim belgesinde
   birebir geçmez (kontrol: istem metinleri korpusta aranmadı — bu bir eksikliktir,
   genişletmede `scenario_id` ile kontrol edilmeli).
