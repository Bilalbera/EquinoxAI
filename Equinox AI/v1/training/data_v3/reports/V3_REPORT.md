# EquinoxAI V3 — V2 Veri Setinden Kaliteli Türkçe Eğitim Verisi

Üretim zamanı (UTC): 2026-12-07T15:34:25.566339+00:00

## 1. Özet

| Ölçüm | V2 | V3 |
|---|---:|---:|
| Belge | 137.660 | 6.521 |
| Gerçek token (tokenizer) | 19.215.596 | 763.300 |
| Assistant cevabı (tur) | 315.194 | 10.482 |
| Benzersiz assistant cevabı | 132.880 | 6.058 |
| Tur bazında tekrar oranı | %57,84 | %42,21 |
| İskelet (yakın) tekrar oranı | %93,11 | %56,22 |
| Cevap uzunluğu ortalama / medyan (karakter) | 93,8 / 88,0 | 116,3 / 100,0 |
| Tek kelimelik cevap oranı | %0,18 | %0,18 |

V3, V2'nin **gerçek benzersiz içeriğini** korur; tekrarı ve şablon dolgusunu atar. Bu yüzden belge ve token sayısı V2'den çok daha küçüktür. Bu bir kayıp değil, ölçüm sonucudur: V2'de 315.194 assistant cevabının yalnızca 132.880'i farklıydı ve cevapların %93,11 kadarı iskelet düzeyinde birbirinin kopyasıydı.

## 2. Tekrar temizliği

### 2.1 ` ```python ` neden 15.564 kez geçiyordu?

Ölçüm: V2'de **15.566 assistant cevabı** ` ```python ` ile başlıyor. Hiçbir cevap yalnızca çubuktan (` ```python `) oluşmuyor; yani tekrar eden şey cevabın kendisi değil, cevapların **ortak açılışı**.

Nedeni `training/data_v2_build/gen_code.py`: üretici yalnızca 33 Python tarifi tanımlıyor ve her tarif için dört belge üretiyor (fonksiyonu yaz, kodu açıkla, örnek kullanım, kavram bağlantısı). Çok turlu döngü aynı kod bloğunu tekrar tekrar, sadece `Örnek no: N` sayısı değişerek yazıyor. Sonuç: 15.734 kodlama belgesi, 208 farklı iskelet, tek bir kod bloğu açılışı. Yani model 15 bin kez aynı açılışı ve aynı 33 fonksiyonu görüyordu.

### 2.2 Uygulanan kurallar

1. **Şablon karşılama çifti atıldı.** 20.909 sohbet belgesi aynı iki turla başlıyordu (`Merhaba, ben X. Sana birkaç soru sormak istiyorum.` / `Merhaba X! Tabii, ...`). Bu iki tur silindi, belgenin geri kalan turları korundu.
2. **Jenerik dolgu cümleleri atıldı.** Ölçüt: cümle 1.000+ farklı başlıkta geçiyor ve rakam içermiyor. Ölçümde dolgu cümleleri 4.415–4.502 başlıkta, konuya özgü gerçek cümleler en fazla 169 başlıkta geçti; eşik bu boşluğa konuldu. Bu ölçütü geçen **3** cümle var:
   - `birlikte öğrenildiğinde daha kalıcı olurlar.`
   - `her ikisi de genel kültürün önemli parçalarıdır.`
   - `tarihsel ve coğrafi bağlamda ilişkilendirilebilirler.`
3. **Üretim artıkları silindi.** `Örnek no: 12`, `(örnek 545)` gibi doğrulama sayaçları metinden çıkarıldı; içeriği tamamen bu artıktan oluşan tur, eşlik eden kullanıcı turuyla birlikte atıldı.
4. **Tekilleştirme.** Birebir aynı tur dizisi tek belgeye indirildi. Aynı normalize cevap en fazla 6 belgede tutuldu: aynı cevabın farklı sorulara verildiği kayıtlar tamamen silinmedi.
5. **Aşırı ağırlık engellendi.** Aynı iskelet ailesi (sayılar nötrlenmiş) en fazla 12 belge (matematikte 60); aynı şablon (`title`) en fazla 250–300 belge; hiçbir kategori belgelerin %25,00'inden fazlasını alamaz.

### 2.3 Kategori bazında tekrar

| Kategori | Belge | Assistant cevabı | Benzersiz | Tekrar oranı | En çok tekrar |
|---|---:|---:|---:|---:|---:|
| qa_chat | 244 | 500 | 210 | %58,00 | 6 |
| general_knowledge | 893 | 1.237 | 555 | %55,13 | 7 |
| mathematics_logic | 1.420 | 1.420 | 1.420 | %0,00 | 1 |
| coding_programming | 181 | 196 | 191 | %2,55 | 6 |
| science_technology | 383 | 579 | 437 | %24,52 | 6 |
| instruction_following | 1.630 | 2.130 | 1.992 | %6,48 | 6 |
| english_translation | 140 | 184 | 133 | %27,72 | 6 |
| technical_explanations | 1.630 | 4.236 | 1.163 | %72,54 | 6 |

Tekrar dağılımı: bir cevap en fazla **12** kez geçiyor (11.190 cevap içinde %0,11). Cevapların 4.911 tanesi tamamen tekil.

## 3. Türkçe sohbet kalitesi

`qa_chat` ve `instruction_following` için V2'nin şablon tavsiyelerinin yerine elle yazılmış, gerekçeli ve takip sorulu örnekler eklendi (`training/data_v3_build/authored_v3.py`). Örnekler gerçek diyalog akışı taşır: kullanıcı bir sorun anlatır, model somut adım verir, kullanıcı itiraz veya takip sorusu sorar, model cevabı daraltır.

| Kategori | V2 belgesi | V3 belgesi | V3 elle yazılan | V3 çok turlu |
|---|---:|---:|---:|---:|
| qa_chat | 20.909 | 244 | 22 | 244 |
| general_knowledge | 15.851 | 893 | 8 | 344 |
| mathematics_logic | 30.396 | 1.420 | 8 | 0 |
| coding_programming | 15.734 | 181 | 4 | 9 |
| science_technology | 19.223 | 383 | 5 | 196 |
| instruction_following | 13.353 | 1.630 | 10 | 250 |
| english_translation | 11.049 | 140 | 4 | 22 |
| technical_explanations | 11.145 | 1.630 | 4 | 1.305 |

Uydurma gerçek yok: elle yazılan örneklerde yalnızca doğrulanabilir bilgiler kullanıldı (ör. Ankara'nın başkent olması, 29 Ekim 1923, 3x+7=22 denkleminin çözümü). Her örneğin `note` alanı hangi ölçüte dayandığını kaydeder.

Sohbet hacmi küçüktür (244 belge). Nedeni V2'deki sohbetin 13 senaryo etrafında dönen, birbirinin aynı tavsiye cümlelerinden oluşmasıdır. V3 bunları tekrar etmek yerine temsilci örnekleri ve elle yazılmış diyalogları tutar; hacim gerçek veri eklenmeden artırılmadı.

## 4. Cevap uzunluğu ve çeşitlilik

| Ölçüm | V2 | V3 |
|---|---:|---:|
| Ortalama karakter | 93,8 | 116,3 |
| Medyan karakter | 88,0 | 100,0 |
| Ortalama kelime | 13,6 | 15,9 |
| Medyan kelime | 12,0 | 13,0 |
| Tek kelimelik cevap oranı | %0,18 | %0,18 |
| En sık açılışın payı | — | %4,19 |
| En sık 3 açılışın payı | — | %12,41 |

Uzunluk tek başına ölçüt alınmadı: kısa cevaplar korundu (ör. `Ankara.`), açıklama gereken yerde gerekçeli cevaplar elle yazıldı. Tek kelimelik cevapların baskın olmadığı ölçümle doğrulandı.

## 5. Kategori dengesi

| Kategori | Belge | Token | Pay (token) | Benzersiz cevap |
|---|---:|---:|---:|---:|
| qa_chat | 244 | 22.426 | %2,94 | 210 |
| general_knowledge | 893 | 59.926 | %7,85 | 555 |
| mathematics_logic | 1.420 | 97.783 | %12,81 | 1.420 |
| coding_programming | 181 | 15.760 | %2,06 | 191 |
| science_technology | 383 | 33.654 | %4,41 | 437 |
| instruction_following | 1.630 | 262.571 | %34,40 | 1.992 |
| english_translation | 140 | 6.332 | %0,83 | 133 |
| technical_explanations | 1.630 | 264.848 | %34,70 | 1.163 |
| **Toplam** | **6.521** | **763.300** | %100 | **6.058** |

Sekiz kategori korundu. Hiçbir kategori belge sayısının %25,00'ini geçemez; bu sınır `technical_explanations` ve `instruction_following` için devreye girdi.

## 6. Kaynak ve lisans

| Kaynak türü | Belge | Lisans |
|---|---:|---|
| V2 türetimi (`synthetic_derived`) | 6.456 | Proje içi özgün içerik |
| Elle yazılmış (`synthetic_authored`) | 65 | Proje içi özgün içerik |

Dış kaynaktan veri toplanmadı. Bu yüzden üçüncü taraf lisansı, atıf veya indirme kaydı yok; `external_sources` boş. Hiçbir örnek gerçek kaynaklı veri gibi etiketlenmedi. V2'nin `synthetic_verified` etiketi V2 üreticisinin kendi doğrulamasını anlatıyordu; V3 bunu `synthetic_derived` olarak daha dar biçimde işaretler.

## 7. Validation ve sızıntı

Split belge grubu bazında yapılır. İki belge şu durumda aynı gruba bağlanır: (a) aynı normalize cevabı paylaşıyorlarsa, (b) aynı iskelet ailesindeyse. Gruplar union-find ile birleştirilir ve bir grup asla iki split'e bölünmez.

| Kontrol | Sonuç |
|---|---|
| Train/validation grubu kesişimi | 0 |
| İki split'te görünen cevap | 0 |
| İki split'e yayılan grup | 0 |
| Validation oranı | %10,00 |
| Gerçek yükleyici ile grup kesişimi | 0 |
| Gerçek yükleyici ile cevap kesişimi | 0 |

Tablo, V3'ü gerçek `CategoryDataset` yükleyicisiyle kuran doğrulama koşusundan gelir. Split deterministiktir: aynı veri yeniden üretilirse aynı gruplar aynı tarafa düşer.

| Kategori | Train belge | Validation belge | Train token | Validation token |
|---|---:|---:|---:|---:|
| qa_chat | 220 | 24 | 20.494 | 1.932 |
| general_knowledge | 852 | 41 | 57.654 | 2.272 |
| mathematics_logic | 1.175 | 245 | 79.898 | 17.885 |
| coding_programming | 157 | 24 | 13.788 | 1.972 |
| science_technology | 352 | 31 | 30.839 | 2.815 |
| instruction_following | 1.474 | 156 | 239.322 | 23.249 |
| english_translation | 136 | 4 | 6.167 | 165 |
| technical_explanations | 1.503 | 127 | 244.531 | 20.317 |

## 8. Koruma kuralları ve doğrulama

| Kural | Durum |
|---|---|
| V2 dosyaları değişmedi | Evet (sha256 aynı) |
| Checkpoint'ler değişmedi | Evet (35 dosya) |
| Tokenizer değişmedi | Evet (aynı dosya; V3 yalnızca okur) |
| Model mimarisi değişmedi | Evet (V3 yalnızca veri) |
| Eğitim başlatılmadı | Evet |
| Manifest sayıları dosyalarla uyumlu | Evet |
| Gerçek yükleyici V3'ü kurdu | Evet |

## 9. Sınırlar

- V3, V2'nin **yeniden düzenlenmiş** halidir; yeni bilgi üretmez. Daha büyük ve çeşitli bir set için dış kaynaklı, lisansı kayıtlı veri gerekir.
- Toplam 763.300 token, 146M parametreli model için küçük bir bütçedir; tek epoch bile sınırlı etki yapar.
- `english_translation` ve `coding_programming` V2'de az sayıda kalıbın tekrarıydı; V3'te 140 ve 181 belgeye indiler. Bu, ölçülen benzersiz içeriktir, eksik üretim değildir.
- Elle yazılan örnekler uzman incelemesinden geçmedi; `synthetic_authored` etiketiyle ayrılmıştır.

## 10. Dosyalar

| Yol | İçerik |
|---|---|
| `training/data_v3/*.jsonl` | 8 kategori dosyası |
| `training/dataset_v3.json` | `dataset.py` uyumlu manifest |
| `training/data_v3/reports/v3_report.json` | tüm ölçümler |
| `training/data_v3/reports/v3_verification.json` | yükleyici doğrulaması |
| `training/data_v3/reports/v2_analysis.json` | V2 analizi |
| `training/data_v3_build/` | üretim ve doğrulama betikleri |

Yeniden üretmek için:

```bash
cd "Equinox AI/v1"
../.venv/Scripts/python.exe training/data_v3_build/analyse_v2.py
../.venv/Scripts/python.exe training/data_v3_build/build_v3.py
../.venv/Scripts/python.exe training/data_v3_build/verify_v3.py
../.venv/Scripts/python.exe training/data_v3_build/make_report_v3.py
```

