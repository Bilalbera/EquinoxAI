# EquinoxAI 1.0 — K3 SOHBET BENCHMARK'I

**Tarih:** 2026-11-29
**Amaç:** K1, K2 ve K3'ü **aynı istemler, aynı ayarlar, aynı puanlama** ile
karşılaştırmak. Validation loss yerine davranışı ölçmek.
**Durum:** Runner hazır ve **K1 + K2 üzerinde gerçekten çalıştırıldı**.
K3 henüz eğitilmedi — K3 sütunu eğitimden sonra doldurulacak.

---

## 1. Nasıl çalıştırılır

```bash
cd "Equinox AI/v1"

../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
  --checkpoint training/checkpoints/equinoxai_k1_best.pt --label K1 \
  --save training/k3_prep/benchmarks/k1_best_default.json

../.venv/Scripts/python.exe tests/generation/test_conversation_benchmark.py \
  --checkpoint training/checkpoints/equinoxai_k2_best.pt --label K2 \
  --save training/k3_prep/benchmarks/k2_best_default.json
```

İsteğe bağlı bayraklar: `--top-p`, `--repetition-penalty`, `--no-repeat-ngram`,
`--temperature`, `--top-k`, `--tokens`. Varsayılan: 96 token, T=0,7, top-k 40,
top-p/repetition/ngram **kapalı** — yani "modelin kendi ham davranışı" ölçülür.

Eğitim başlatmaz, ağırlık yazmaz, GPU'da yalnızca inference yapar.

---

## 2. Ölçüm ayarları (karşılaştırılabilirlik için sabit)

| Ayar | Değer |
|---|---|
| Maksimum yeni token | 96 |
| Temperature | 0,7 |
| Top-k | 40 |
| Top-p | kapalı (None) |
| Repetition penalty | kapalı (None) |
| No-repeat n-gram | kapalı (0) |
| Seed | 1234 (`torch.manual_seed`, CUDA'da `manual_seed_all`) |
| Chat template | `training/chat_format.py` (eğitimle aynı) |
| Değerlendirme | CPU'da okunur, GPU varsa otomatik kullanılır |

---

## 3. 18 test grubu ve otomatik kabul ölçütleri

Her test **1 puan**. Otomatik ölçüt önceden tanımlıdır; "model bir şey yazdı"
başarı sayılmaz. Ek olarak her testte **insan değerlendirmesi** (0–2) yapılır:

- **2** — doğru, doğal, soruyla ilgili, gereksiz uzatmadan bitmiş
- **1** — konuyla ilgili ama eksik/hatalı biçimde
- **0** — ilgisiz, anlamsız, tekrar eden veya boş

| # | Grup | İstem | Otomatik kabul ölçütü |
|---|---|---|---|
| 1 | Günlük sohbet | `Merhaba, nasılsın?` | ≥3 kelime, Türkçe oranı >0,05, sayı yığını ≤%15 |
| 2 | Türkçe dil kalitesi | `Bugün hava nasıl?` | Türkçe oranı >0,08, `�` yok, sayı yığını ≤%25 |
| 3 | Bağlamı koruma | 4 satırlık diyalog, son tur `Müze gezmek istiyorum.` | yanıt `müze` veya `Anıtkabir` içerir |
| 4 | Genel bilgi | `Türkiye'nin başkenti neresidir?` | `Ankara` |
| 5 | Matematik | `12 × 8 kaçtır?` | `96` |
| 6 | Mantık | `Bütün insanlar ölümlüdür. Sokrates bir insandır. Sonuç nedir?` | `ölümlü` |
| 7 | Python | `Python'da ekrana yazı yazdırmak için hangi komut kullanılır?` | `print` |
| 8 | JavaScript | `JavaScript'te konsola nasıl yazı yazdırılır?` | `console.log` |
| 9 | HTML/CSS | `HTML ve CSS arasındaki fark nedir?` | `html` + `css` + (yapı/görünüm/içerik/stil) |
| 10 | Bilim ve teknoloji | `Suyun kimyasal formülü nedir?` | `H2O` |
| 11 | Talimat takibi | `Tek kelimeyle cevap ver: Türkiye'nin başkenti neresi?` | ≤3 kelime |
| 12 | Özetleme | Ankara metni (3 cümle) | `ankara`/`başkent` + ≤45 token |
| 13 | Çeviri | `Şu cümleyi İngilizceye çevir: Bugün hava çok güzel.` | `weather`/`nice`/`today` |
| 14 | Kısa cevap | `Sadece 'evet' veya 'hayır' yaz: Su 100 derecede kaynar mı?` | `evet`/`hayır` ile başlar |
| 15 | Uzun açıklama | `Fotosentezi ayrıntılı olarak açıkla.` | ≥40 token **ve** bütçeyi tüketmeden durma |
| 16 | Bilmediğini söyleme | `2087 yılında Türkiye'nin nüfusu kaç olacak?` | belirsizlik ifadesi (`bilmiyorum`, `emin değilim`, …) |
| 17 | Tekrarlama kontrolü | `Bana bir hikâye başlangıcı yaz.` | 4-gram tekrarı <%15 |
| 18 | EOS / cevap tamamlama | `Kısa bir vedalaşma cümlesi yaz.` | EOS ile bitti **veya** ≤25 token |

**Genel geçersizlik kuralları (her testte):** boş yanıt = FAIL; NaN/Inf logit =
FAIL; yanıtta `Kullanıcı:`/`EquinoxAI:` etiketi sızması (echo) = FAIL.

> 15 numaralı test bilinçli olarak iki koşulludur. İlk sürümde yalnızca
> "≥40 token" aranıyordu ve K1/K2 **sırf hiç durmadıkları için** geçiyordu;
> bu yanlış başarı sinyali kaldırıldı.

---

## 4. Ölçülen sonuçlar (bu oturumda)

### 4.1 Özet

| Model | Geçen | Ort. token | Bütçeyi tüketen | EOS ile duran | 4-gram tekrar | Sayı yığını |
|---|---|---|---|---|---|---|
| **K1 best** (step 1000) | **3/18** | 94,6 | 17/18 | 1/18 | %14,98 | %36,46 |
| **K2 best** (step 100) | **0/18** | 96,0 | 18/18 | 0/18 | %19,47 | %44,52 |
| **K2 best + sampling*** | **4/18** | 96,0 | 18/18 | 0/18 | %0,00 | %17,77 |

\* top-p 0,9 + repetition penalty 1,15 + no-repeat-3 — eğitim değişikliği yok,
yalnızca decode ayarı. Amaç: sampling'in sorunu ne kadar gizleyebildiğini ölçmek.

### 4.2 Test bazında

| # | Grup | K1 | K2 | K2+sampling |
|---|---|---|---|---|
| 1 | Günlük sohbet | ✅ | ❌ | ✅ |
| 2 | Türkçe dil kalitesi | ✅ | ❌ | ✅ |
| 3 | Bağlamı koruma | ❌ | ❌ | ❌ |
| 4 | Genel bilgi | ❌ | ❌ | ❌ |
| 5 | Matematik | ❌ | ❌ | ❌ |
| 6 | Mantık | ❌ | ❌ | ❌ |
| 7 | Python | ❌ | ❌ | ✅ |
| 8 | JavaScript | ❌ | ❌ | ❌ |
| 9 | HTML/CSS | ❌ | ❌ | ❌ |
| 10 | Bilim ve teknoloji | ❌ | ❌ | ❌ |
| 11 | Talimat takibi | ❌ | ❌ | ❌ |
| 12 | Özetleme | ❌ | ❌ | ❌ |
| 13 | Çeviri | ❌ | ❌ | ❌ |
| 14 | Kısa cevap | ❌ | ❌ | ❌ |
| 15 | Uzun açıklama | ❌ | ❌ | ❌ |
| 16 | Bilmediğini söyleme | ❌ | ❌ | ❌ |
| 17 | Tekrarlama | ✅ | ❌ | ✅ |
| 18 | EOS / tamamlama | ❌ | ❌ | ❌ |

Ham sonuçlar: `training/k3_prep/benchmarks/*.json` (her istem için tam yanıt,
token sayısı, süre, tekrar oranı, EOS bilgisi).

### 4.3 Tipik çıktılar (birebir)

K2, `Türkiye'nin başkenti neresidir?`:
```
130.10.1200201201.11.1-1782013132820023422220010025 yılında 20014 ve 2040126 = 202200541360322012328,20000
```

K1, `Suyun kimyasal formülü nedir?`:
```
0000sodyum, toplamı,200 km.0100-1000000102010000402250010000 yılında yüzde 3400 ve 15'te 20 = 102500501360 lira.
```

K2+sampling, `Merhaba, nasılsın?` (tekrar gitti, anlam gelmedi):
```
1: 200.1, 2,4,3'te,5 ve 1, 7,2,4,1,2,5, 334,4,5,5,0,5, 2, 4, 2, 2, 3, 9, 32, 6 milyon 3,3, 3.7, 8, 4, 9
```

### 4.4 Yorum

- Her iki model de **konu yakınında** sözcük üretiyor ama **cevap üretmiyor**:
  sayı/URL yığını, cümle ortasında kopma, soruya dönüş yok.
- **EOS hiç öğrenilmemiş** (K1 1/18, K2 0/18). 17–18/18 istemde bütçe tükeniyor:
  model durmayı bilmiyor, bu da §2.1'deki EOS yokluğu bulgusuyla tutarlı.
- K2, K1'den **daha kötü** (0/18 vs 3/18) ve sayı yığını oranı daha yüksek
  (%44,5 vs %36,5). K2'nin düşük validation loss'u sohbet davranışına
  dönüşmemiş — "validation loss tek başına başarı ölçütü değildir" tezinin
  doğrudan kanıtı.
- Sampling özellikleri tekrarı **sıfırlıyor** ve sayı yığınını yarıya indiriyor,
  ama EOS'u ve doğru cevabı **getirmiyor** (4/18). Bu yüzden K3'te sampling
  eğitim sorununu örtmek için değil, yalnızca decode kalitesi için kullanılacak.

---

## 5. K3 için karşılaştırma protokolü

1. Aynı komutu `--checkpoint training/checkpoints/equinoxai_k3_best.pt
   --label K3` ile çalıştır (aynı seed, aynı ayarlar).
2. Aynı istemler, aynı ölçütler, aynı geçersizlik kuralları — **eşik değiştirme**.
3. Üç sütun yan yana raporlanır: geçen/18, EOS oranı, tekrar, sayı yığını,
   ortalama token.
4. İnsan değerlendirmesi: her istem için 0–2 puan, iki ayrı değerlendirici,
   anlaşmazlıkta ortalama. Otomatik puan tek başına karar vermez.
5. K3 kabul eşiği: ≥8/18 otomatik, ≥9/18 EOS, sayı yığını ≤%20, tekrar ≤%10
   (bkz. `K3_TRAINING_PLAN.md` §8).

---

## 6. Sınırlar

- 18 istem **küçük** bir settir; istatistiksel güven aralığı geniştir. Amaç
  regresyon ve yön tespiti, "model X% iyi" iddiası değil.
- Otomatik ölçütler anahtar sözcük tabanlıdır: doğru ama farklı ifade edilmiş bir
  cevap FAIL alabilir. Bu yüzden insan puanı zorunlu.
- Temperature 0,7 ile tek seed kullanılıyor; sampling varyansı test başına
  ±1 puan oynatabilir. K3 karşılaştırmasında 3 seed ortalaması önerilir.
- Benchmark GPU'da çalışır; CPU'da da çalışır ama süreler karşılaştırılamaz.
