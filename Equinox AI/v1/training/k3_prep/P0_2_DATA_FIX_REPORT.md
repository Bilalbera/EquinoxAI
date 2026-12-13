# P0-2 — Sohbet Veri Seti Düzeltmesi Raporu

Tarih: 30 Kasım 2026
Kapsam: `training/data/qa_chat/` altındaki sohbet kayıtlarının K3 chat formatına uygunlaştırılması
Durum: **Düzeltme uygulandı ve doğrulandı — onay bekliyor** (eğitim başlatılmadı, checkpoint'lere dokunulmadı, P1'e geçilmedi)

---

## 1. Özet

| Konu | Sonuç |
|---|---|
| İncelenen sohbet kaydı | 140 (11 dosya: `k2_qa_dialogues.jsonl`, `qa_chat_01..08.jsonl`, `k3_chat_train.jsonl`, `k3_chat_validation.jsonl`) |
| Format dışı kayıt | 32 (tamamı `qa_chat_01..08` "üçüncü şahıs" diyalogları) |
| Dönüştürülen | 31 |
| Karantinaya alınan | 1 (eksik assistant cevabı — tahminle tamamlanmadı) |
| Geçerli sohbet kaydı oranı | %77,14 → **%100** (139/139) |
| Sohbetin token payı (train) | %1,8249 → %1,7710 |
| Train/validation bütünlüğü | **Korundu** — hiçbir kayıt taraf değiştirmedi (11 validation grubu aynı) |
| Testler | `test_k3_chat_pipeline.py` 47/47, `test_k2_readiness.py` 23/23, `test_k3_refinement.py` 16/16, `verify_dataset.py` BAŞARILI |
| P0-1 | Geri alınmadı; `chat_format.py` değiştirilmedi, regresyon testleri geçiyor |

**Dürüst uyarı:** P0-2 kuralları veri eklemeyi yasakladığı için sohbetin toplam içindeki payı bu aşamada artmadı (aksine karantinaya alınan uzun kayıt nedeniyle 0,05 puan düştü). Payın artırılması yeni sohbet verisi üretimi/eklenmesi gerektirir ve bu **ayrı bir onay** konusudur (bkz. §9).

---

## 2. İncelenen dosyalar

Salt okunur inceleme:

- `K3_FAILURE_ANALYSIS.md` (P0-2'nin dayanağı: %0,447 sohbet payı ve %74,8 format uyumsuzluğu iddiaları)
- `training/dataset.py` — grup bazlı split, satır düzeyi `split` ipucu, EOS ekleme
- `training/chat_format.py` — `USER_PREFIX`, `ASSISTANT_PREFIX`, `ASSISTANT_TURN_PREFIX`, `render_turn`, `render_messages`, `build_prompt`
- `training/dataset.json` — kategori/dosya manifesti (`document_count`, `split` hints)
- `training/data/qa_chat/*.jsonl` — 11 sohbet dosyası, 140 kayıt
- `training/verify_dataset.py`, `training/build_manifest.py` — manifest/dosya tutarlılık denetimleri
- `tests/integration/test_k3_chat_pipeline.py`, `test_k2_readiness.py`, `test_k3_refinement.py`

Denetim/ölçüm araçları (bu aşamada yazıldı):

- `training/k3_prep/p0_2_audit.py` → `p0_2_audit.json` (yapısal denetim)
- `training/k3_prep/p0_2_metrics.py` → `p0_2_before.json` / `p0_2_after.json` (öncesi/sonrası metrikler, gerçek tokenizer + gerçek split)
- `training/k3_prep/p0_2_fix.py` → `p0_2_fix_manifest.json`, `p0_2_quarantine.jsonl` (yedek + dönüşüm + karantina)

---

## 3. Bulunan veri sorunları

### 3.1 Gerçek kayıt yapısı

`qa_chat_01..08.jsonl` (32 kayıt) beklenen `Kullanıcı:` / `EquinoxAI:` şemasında **değil**; üçüncü şahıs anlatı diyaloğu biçiminde:

```
Kaynak: EquinoxAI proje içi üretilmiş eğitim diyaloğu. Lisans: Proje içi özgün içerik.
Elif: Günaydın Burak. Kahvaltı için ne hazırlayalım?
Mehmet: Günaydın. Menemen yapabiliriz; domates, biber ve yumurta var.
...
```

- İlk satır provenance başlığı (`Kaynak: … Lisans: …`) — sohbet turu değil.
- İki sabit karakter adı (`Elif` = 1. konuşmacı, `Mehmet` = 2. konuşmacı), kayıt başına 18–24 tur, kesintisiz sıra.
- `text` dışındaki alanlar (`title`, `source`, `license`, `category`, `doc_type`, `url`, `topic`, `source_type`) doğru ve provenance bilgisini zaten taşıyor; başlık satırı bu yüzden **tekrar** niteliğinde.

Diğer 108 kayıt (`k2_qa_dialogues.jsonl` 45, `k3_chat_train.jsonl` 55, `k3_chat_validation.jsonl` 8) zaten doğru formatta: `Kullanıcı: …` / `EquinoxAI: …`, doğru sıra, assistant cevapları tam.

### 3.2 Sorun kategorileri (istenen sınıflandırma)

| Kategori | Kayıt | Açıklama |
|---|---|---|
| Yanlış rol isimleri | 32 | `Elif`/`Mehmet` yerine `Kullanıcı`/`EquinoxAI` olmalı |
| Düz metin / farklı şema | 32 | Tur olmayan `Kaynak: … Lisans: …` başlık satırı (format denetimini ilk turda bozuyor) |
| Eksik assistant cevabı | 1 | `qa_chat_01.jsonl` #0 "Mahallede ilk gün": 23 tur, son tur kullanıcıda (`Elif: Anladım. Yarın görüşürüz.`) — assistant yanıtı yok |
| Eksik kullanıcı mesajı | 0 | — |
| Ters çevrilmiş mesaj sırası | 0 | Tüm kayıtlarda sıra kesintisiz |
| Boş veya anlamsız kayıt | 0 | Boş `text` yok, boş tur yok |
| Çok turlu konuşma bozukluğu | 0 | Alternation (K-A-K-A…) 32/32 sağlam |
| Yinelenen kayıt | 0 | Metin tekrarı yok |
| Hatalı train/validation yerleşimi | 0 | Split grup bazlı ve tutarlı |
| **Toplam etkilenen kayıt** | **32** | 31 dönüştürüldü + 1 karantina |

Not: 32 kayıt aynı anda iki kusur taşıyor (başlık satırı + yanlış rol adı); bu yüzden kategori toplamı kayıt sayısından büyüktür.

### 3.3 K3_FAILURE_ANALYSIS.md sayılarıyla fark (dürüst not)

- **Format uyumsuzluğu:** mevcut korpusta ölçülen değer 32/140 = **%22,86**'dır. `qa_chat_01..08` dosyaları kendi içinde %100 uyumsuzdur (32/32). Rapordaki %74,8 değeri bu korpustan yeniden üretilemedi (muhtemelen daha eski bir anlık görüntü ya da farklı bir tanım); bu raporda **ölçülen** değerler esas alınmıştır.
- **Sohbet payı:** K3 raporundaki %0,447 değeri de korpustan üretilemedi; bu raporda sohbetin train tokenlarına oranı **%1,8249 (öncesi)** olarak ölçüldü. Fark, k2/k3 sohbet dosyaları eklendikten sonraki durumla açıklanabilir, ancak bu doğrulanamadığı için eski değer **geçersiz kabul edilmelidir**.
- Her iki durumda da ana bulgu doğrudur: sohbet payı çok düşük ve `qa_chat_01..08` formatı K3 chat formatıyla uyumsuzdu.

---

## 4. Uygulanan düzeltme

Betik: `training/k3_prep/p0_2_fix.py` (`--apply` ile çalıştırıldı; `--apply` olmadan kuru çalışma aynı sonuçları üretir).

### 4.1 Yedek

- Orijinaller `training/k3_prep/backup_before_p0_2/` altına kopyalandı (8 dosya); yedek varsa **üzerine yazılmaz**.
- Öncesi/sonrası SHA-256 değerleri `p0_2_fix_manifest.json` içinde:

| Dosya | Öncesi (SHA-256, ilk 16) | Sonrası (ilk 16) |
|---|---|---|
| qa_chat_01.jsonl | `51f892af713d766d` | `b9c963ec1a6dd6aa` |
| qa_chat_02.jsonl | `ff3e8c5a032bdc52` | `15f0b51ce996a014` |
| qa_chat_03.jsonl | `6270c144808cf93a` | `515894ee49615e62` |
| qa_chat_04.jsonl | `893042b4a5ec553a` | `f05e9654d0087b5d` |
| qa_chat_05.jsonl | `97a0bc594de0562e` | `122400e3aa91a6b4` |
| qa_chat_06.jsonl | `817917e8e683927d` | `8be8d450967bd33f` |
| qa_chat_07.jsonl | `f4a518b4a5932232` | `263fc1a138eaf9aa` |
| qa_chat_08.jsonl | `eb9ea65085e3c52e` | `97dcab9eaa212985` |

### 4.2 Dönüşüm kuralları (31 kayıt)

Dönüşüm yalnızca yapısı **kesin** olan kayıtlara uygulandı. Bir kayıt şu koşullardan birini ihlal etseydi dönüştürülmez, karantinaya giderdi:

1. İlk satır `Kaynak: … Lisans: …` başlığı olmalı (provenance alanlarda korunuyor, satır düşürülür).
2. Tam olarak iki konuşmacı adı; sıra kesintisiz `A-B-A-B…`.
3. İlk tur 1. konuşmacı (→ `Kullanıcı`), son tur 2. konuşmacı (→ `EquinoxAI`).
4. Hiçbir turda boş gövde yok.
5. Son cevap tam cümle ile bitiyor (kesilme yok) → `truncated_tail` yok.
6. Metin, tur dışı satır içermiyor (`non_dialogue_lines` yok).

Dönüşümde **gövde metinlerine dokunulmadı**; sadece (a) başlık satırı atıldı, (b) rol etiketleri eşlendi. Çıktı `chat_format.render_messages()` ile üretildi, yani eğitimde kullanılan formatın birebir aynısı (`Kullanıcı: ` / `EquinoxAI: `, tek satır aralıkları, sonda `EquinoxAI: ` prefix'i).

Örnek (qa_chat_01 #0 "Kahvaltı sofrası"):

```
ÖNCESİ: Kaynak: EquinoxAI proje içi üretilmiş eğitim diyaloğu. Lisans: Proje içi özgün içerik.
        Elif: Günaydın Burak. Kahvaltı için ne hazırlayalım?
        Mehmet: Günaydın. Menemen yapabiliriz; domates, biber ve yumurta var.

SONRASI: Kullanıcı: Günaydın Burak. Kahvaltı için ne hazırlayalım?
         EquinoxAI: Günaydın. Menemen yapabiliriz; domates, biber ve yumurta var.
```

### 4.3 Split'in sabitlenmesi

Dönüşüm token sayısını değiştirdiği için, grup bazlı split'in kaymaması adına her dönüştürülen kayda satır düzeyinde `split` ipucu eklendi (29→28 `train`, 3 `validation`). İpuçları, dönüşüm **öncesi** korpustan ölçülen gerçek tarafa göre yazıldı; tahmin edilmedi.

### 4.4 Karantina (1 kayıt)

`training/k3_prep/p0_2_quarantine.jsonl` — orijinal kayıt olduğu gibi saklandı:

- Dosya/kayıt: `qa_chat_01.jsonl` #0
- Başlık: "Mahallede ilk gün"
- Neden: `missing_assistant` — 23 tur, son tur kullanıcıda; assistant yanıtı yok. Tahminle tamamlanmadı, dilimlenmedi.

Bu kayıt `qa_chat_01.jsonl`'dan çıkarıldı; `dataset.json` içindeki `qa_chat_01` girdisi buna göre güncellendi (`document_count` 4 → 3, `title` "Kahvaltı sofrası ve 2 belge daha"). `document_count` yalnızca `verify_dataset.py`/`build_manifest.py` tarafından denetlenir, loader kullanmaz; tutarlılık `verify_dataset.py` ile doğrulandı.

**Onay seçeneği:** Bu kayıt, son kullanıcı turu (`Elif: Anladım. Yarın görüşürüz.`) atılarak 22 turla kurtarılabilir. İçerik silme anlamına geldiği için onayınız olmadan yapılmadı.

---

## 5. Öncesi / sonrası metrikler

Ölçüm: gerçek tokenizer (`EquinoxaiTokenizer`), gerçek manifest ve gerçek split (`dataset.py`, `seed=42`, `validation_fraction=0.1`). Öncesi değerler **yedek dizinden** üretildi (`p0_2_metrics.py --dir training/k3_prep/backup_before_p0_2`), böylece iki ölçüm aynı kodla alındı.

| Metrik | Öncesi | Sonrası | Fark |
|---|---|---|---|
| Toplam kayıt | 140 | 139 | −1 (karantina) |
| Sohbet kaydı (qa_chat kategorisi) | 140 | 139 | −1 |
| Geçerli sohbet kaydı | 108 | 139 | +31 |
| qa_chat geçerli kayıt oranı | %77,14 | **%100,00** | +22,86 |
| qa_chat toplam token | 28.181 | 27.429 | −752 |
| Sohbet payı (train token / tüm train token) | %1,8249 | %1,7710 | −0,0539 |
| Türkçe sohbet oranı | %100 (140/140) | %100 (139/139) | ±0 |
| Tek turlu / çok turlu | 88 / 52 | 88 / 51 | 0 / −1 |
| Çok turlu oranı | %37,14 | %36,69 | −0,45 |
| Ort. kullanıcı mesajı | 37,2 karakter | 39,9 karakter | +2,7 |
| Ort. assistant cevabı | 84,3 karakter | 100,0 karakter | +15,7 |
| EOS hedef sayısı | 140 | 139 | −1 |
| EOS hedefi / 1000 token | 4,97 | 5,07 | +0,10 |
| Toplam token (train+validation) | 1.590.910 | 1.590.157 | −753 |

Türkçe oranı notu: ilk ölçümde kullanılan katı sezgisel kural (Türkçe harf **ve** ≥3 işlev sözcüğü) kısa kayıtları kaçırıp %52,86 veriyordu. Kural, "Türkçe'ye özgü harf **veya** ≥3 işlev sözcüğü" olarak düzeltildi; her iki durumda da tüm kayıtlar Türkçe içerikli (%100). Öncesi ölçüm bu düzeltilmiş kurala göre yeniden alındı.

Ortalama uzunlukların artması beklenen bir sonuçtur: başlık satırı ve kısa karakter adları yerine daha uzun rol etiketleri geldi, ayrıca en kısa/bozuk kayıt (karantina) düştü.

### 5.1 Split dağılımı

| Split | Öncesi | Sonrası |
|---|---|---|
| train belge | 129 | 128 |
| train token | 25.734 | 24.961 |
| validation belge | 11 | 11 |
| validation token | 2.587 | 2.607 |
| validation grup sayısı | 11 | 11 |

---

## 6. Train/validation bütünlüğü

`dataset.py` iki kez (öncesi = yedek dosyalarla, sonrası = güncel dosyalarla) çalıştırıldı ve **grup bazında** karşılaştırıldı:

```
before docs: 140 | after docs: 139
kaybolan anahtarlar: [('title:qa_chat:mahallede ilk gün', 'train')]
yeni anahtarlar: []
fark: {('title:qa_chat:mahallede ilk gün', 'train'): (1, 0)}
```

Yani:

- Hiçbir kayıt train ↔ validation arasında taşınmadı; hiçbir grup taraf değiştirmedi.
- Tek fark, karantinaya alınan kaydın train'den çıkmasıdır.
- Validation grupları birebir aynı 11 grup: 8 `k3_chat_validation` kaydı + `title:qa_chat:müzik ve sanat`, `topic:qa_chat:güçlü şifre ve hesap güvenliği`, `topic:qa_chat:yavaş internet sorununu teşhis etme`.
- `verify_dataset.py`: `grup sızıntısı=0`, `invalid_documents=0`, 934 belge / 24 dosya, `dataset_token=1.590.157`.

---

## 7. Değişen dosyalar

| Dosya | Değişiklik |
|---|---|
| `training/data/qa_chat/qa_chat_01..08.jsonl` | 32 → 31 kayıt (karantina çıkarıldı), format dönüşümü, `split` ipucu |
| `training/dataset.json` | `qa_chat_01` girdisi: `document_count` 4 → 3, `title` güncellendi |
| `tests/integration/test_k3_chat_pipeline.py` | Yeni `QaChatCorpus` test sınıfı (9 test) + beklenen split sayısı 73+55 |
| `tests/integration/test_k2_readiness.py` | Beklenen belge/token toplamları P0-2 karantinasına göre güncellendi |
| `training/k3_prep/p0_2_fix.py`, `p0_2_metrics.py` | Yeni denetim/dönüşüm/ölçüm araçları |
| `training/k3_prep/p0_2_before.json`, `p0_2_after.json` | Öncesi/sonrası ölçümler |
| `training/k3_prep/p0_2_fix_manifest.json`, `p0_2_quarantine.jsonl`, `backup_before_p0_2/` | Dönüşüm kaydı, karantina, yedek |

Dokunulmayanlar: `training/chat_format.py` (P0-1 düzeltmesi olduğu gibi), `training/tokenizer.py` ve tokenizer dosyaları, `model/`, checkpoint'ler, `k2_qa_dialogues.jsonl`, `k3_chat_train.jsonl`, `k3_chat_validation.jsonl`, diğer kategoriler.

---

## 8. Testler

Gerçek tokenizer ve mevcut chat formatı ile çalıştırıldı:

| Test dosyası | Sonuç |
|---|---|
| `tests/integration/test_k3_chat_pipeline.py` | **47/47 OK** (önceki 38 + 9 yeni) |
| `tests/integration/test_k2_readiness.py` | **23/23 OK** |
| `tests/integration/test_k3_refinement.py` | **16/16 OK** |
| `training/verify_dataset.py` | **TEST BAŞARILI** (manifest/dosya/EOS/split tutarlı) |

Yeni `QaChatCorpus` testleri ve karşıladıkları istekler:

| Test | Doğruladığı |
|---|---|
| `test_every_line_uses_chat_format` | Her satır `Kullanıcı: ` veya `EquinoxAI: ` ile başlıyor (139 kayıt) |
| `test_roles_alternate_and_start_with_user` | Rol sırası `user, assistant, …`, kullanıcı ile başlıyor, assistant ile bitiyor, boş tur yok |
| `test_no_provenance_header_or_character_roles` | `Kaynak:`/`Lisans:` satırı yok, boş assistant cevabı yok |
| `test_quarantined_record_is_not_ingested` | "Mahallede ilk gün" korpusa girmemiş; toplam 139 |
| `test_message_bodies_are_preserved_from_originals` | 31 kaydın mesaj gövdeleri **yedekteki orijinallerle birebir** aynı (anlam korundu) |
| `test_prompt_is_prefix_of_training_ids` | `build_prompt()` çıktısı kayıt tokenlarının prefix'i → eğitim/çıkarım formatı uyumlu; prompt son tokenı 220 değil (P0-1) |
| `test_split_hints_match_dataset_assignment` | Her `split` ipucu, dataset'in gerçek atamasıyla aynı |
| `test_no_text_overlap_between_splits` | Grup kesişimi boş, toplam 139 belge |
| `test_every_document_ends_with_eos` | 139 belgenin tamamı EOS (`<|im_end|>`) ile bitiyor |

"Boş kayıt ve bozuk örnek engelleniyor mu?" → `chat_format.render_turn` boş metni `ValueError` ile reddediyor (mevcut `ChatFormat` testleri) ve dönüşüm betiği boş tur/bozuk sıra/kesik son içeren kaydı dönüştürmeyip karantinaya alıyor (`p0_2_fix.py` içindeki 6 koşul). Korpusta boş kayıt yok.

---

## 9. P0-1 durumu

- P0-1 düzeltmesi **geri alınmadı**; `training/chat_format.py` bu aşamada hiç değiştirilmedi (`ASSISTANT_PREFIX = "EquinoxAI:"`, `ASSISTANT_TURN_PREFIX = "EquinoxAI: "` aynen duruyor).
- P0-1 regresyon testleri geçiyor: prompt son tokenı 220 değil (yeni test `test_prompt_is_prefix_of_training_ids` bunu 139 kayıtta da doğruluyor).
- Checkpoint dosyalarına dokunulmadı; SHA-256'lar P0-1 raporundaki değerlerle aynı (`659e4e6e…`, `ee3c5e3a…`, `5293be5f…`).

---

## 10. Henüz çözülemeyen sorunlar

1. **Sohbet payı hâlâ düşük (%1,77).** Bu aşamada veri eklemek yasak olduğu için pay artırılamadı; dönüşüm veri *kalitesini* düzeltti, *miktarını* değiştirmedi. Payın artırılması yeni sohbet verisi gerektirir (ayrı onay).
2. **Karantinadaki 1 kayıt** korpusta değil. Kurtarma seçeneği onay bekliyor (§4.4).
3. **`qa_chat_07/08` şema farkı:** bu dosyalarda `category` ve `doc_type` alanları yok (diğerlerinde var). Loader bu alanları kullanmadığı ve minimal değişiklik ilkesi gerektiği için **eklenmedi**, yalnızca not edildi.
4. **Split tokenizasyonu veriye bağlı:** `dataset.py` split'i grup bazlı ve deterministik; `split` ipuçları eklenerek dönüşüm sonrası da sabitlendi. Ancak ileride yeni sohbet dosyası eklendiğinde ipucusuz kayıtların tarafı yine tokenizer'a bağlı olarak değişebilir — yeni veri eklenirken `split` ipucu kullanılması önerilir.
5. **Loader'da yapısal sohbet doğrulaması yok:** `dataset.py` bir sohbet kaydının rol/prefix yapısını denetlemiyor; bu bozukluk ancak test/denetim betikleriyle yakalanıyor. Korpusta artık bozuk kayıt yok, fakat kalıcı koruma için loader'a isteğe bağlı bir doğrulama eklenmesi P1 kapsamında değerlendirilebilir.

---

## 11. Tamamlanma koşulları kontrolü

| Koşul | Durum |
|---|---|
| Düzeltmeler gerçek veriler üzerinde doğrulandı | ✅ 139 kayıt gerçek tokenizer + gerçek loader ile test edildi |
| Yalnızca format değil, anlam ve mesaj sırası korundu | ✅ Gövdeler yedekle birebir karşılaştırıldı (31 kayıt) |
| Sohbet oranı için diğer kategorilerden veri silinmedi | ✅ Diğer kategorilerde 0 değişiklik |
| Train/validation ayrımı korundu, sızıntı yok | ✅ Grup bazında birebir; sızıntı 0 |
| Bozuk kayıt tahminle tamamlanmadı | ✅ 1 kayıt karantinaya alındı |
| P0-1 geri alınmadı | ✅ `chat_format.py` değişmedi, testler geçiyor |
| Eğitim başlatılmadı / checkpoint değişmedi | ✅ |
| Rapor oluşturuldu | ✅ Bu dosya |
| Onay beklendi | ⏳ |

---

## 12. Onayınızı bekleyen kararlar

1. **Karantinadaki "Mahallede ilk gün" kaydı:** olduğu gibi karantinada kalsın mı, yoksa son kullanıcı turu atılarak (22 tur) korpusa geri alınsın mı?
2. **Sohbet payı:** %1,77 seviyesini P1'de yeni sohbet verisiyle artırmayı planlayalım mı? (P0-2 kapsamında veri üretilmedi.)
3. **P1'e geçiş onayı.**

Eğitim başlatılmadı, checkpoint'lere dokunulmadı, P1'e geçilmedi — onay bekleniyor.
