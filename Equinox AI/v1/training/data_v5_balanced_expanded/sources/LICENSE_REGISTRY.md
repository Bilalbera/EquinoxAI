# Lisans kayıtları — EquinoxAI V5 genişletilmiş veri seti

Tarih: 2026-12-13

Bu dosya, veri setine giren veya değerlendirilen her dış kaynağın lisansını
kaydeder. Kural: lisansı belirsiz bir kaynak veri setine girmez. Koşullu
lisanslar (CC BY-SA, ODbL, NC, ND) otomatik kabul edilmez; ayrı raporlanır.

## 1. Veri setine giren kaynaklar

| Kaynak | İndirme adresi | Lisans | Ticari | Türev | Atıf | Dil | Kategori | Boyut |
|---|---|---|---|---|---|---|---|---|
| Tatoeba cümle çiftleri (yalnızca CC BY 2.0 FR / CC0 1.0 lisanslı satırlar) | https://downloads.tatoeba.org/exports/sentences_detailed.tar.bz2 ve https://downloads.tatoeba.org/exports/per_language/tur/tur-eng_links.tsv.bz2 | CC BY 2.0 FR | Evet | Evet | Zorunlu | Türkçe–İngilizce | English & Translation | ~750 bin Türkçe cümle; filtre sonrası ölçülen çift sayısı manifestte |
| EquinoxAI proje içi içerik | Bu depo | project-authored (proje sahibi) | Evet | Evet | Gerekmez | Türkçe / İngilizce | Tüm kategoriler | Ölçülen token sayısı manifestte |

Tatoeba atıf metni (her kayıtta `attribution` alanında):

> Tatoeba contributors, https://tatoeba.org (CC BY 2.0 FR)

Tatoeba kullanım şartları: https://tatoeba.org/en/terms_of_use — metin
cümleleri için varsayılan lisans CC BY 2.0 FR. Ticari kullanıma genel olarak
karşı değillerdir; türev serbesttir; atıf zorunludur. Tek tek cümleler farklı
lisans taşıyabildiği için `fetch_tatoeba.py` yalnızca `sentences_detailed`
dosyasındaki lisans alanı `CC0 1.0` veya `CC BY 2.0 FR` olan satırları alır.
Diğer lisanslı satırlar sayılır ve manifestte raporlanır.

## 2. Değerlendirilen ama alınmayan kaynaklar

| Kaynak | Adres | Lisans | Neden alınmadı |
|---|---|---|---|
| Türkçe Vikipedi / Wikimedia dökümleri | https://dumps.wikimedia.org/trwiki/ , https://dumps.wikimedia.org/legal.html | CC BY-SA 4.0 (+ GFDL) | ShareAlike koşulu: türev veri setinin de CC BY-SA olması gerekir. Proje lisansıyla çelişir; kullanıcı onayı gerekir. |
| OPUS wikimedia | https://opus.nlpl.eu/datasets/wikimedia | CC BY-SA 4.0 | Aynı ShareAlike koşulu. |
| OPUS TedTalks / TED2020 | https://opus.nlpl.eu/datasets/TedTalks | CC BY-NC-ND / NC-SA | Ticari kullanım ve türev kısıtlı. |
| OPUS IITB | https://opus.nlpl.eu/datasets/IITB | CC BY-NC 4.0 | Ticari kullanım yok. |
| OPUS Books (Farkas) | https://opus.nlpl.eu/datasets/Books | Özel koşul | Ticari kullanım ve toplu yeniden dağıtım izni yok. |
| Project Gutenberg | https://www.gutenberg.org/policy/license.html | ABD'de kamu malı | Marka/atıf koşulları var; Türkçe katalog çok küçük. Hazırlık yapılmadı. |
| CC-100 / OSCAR | — | Belirsiz / sayfa bazında değişir | Lisansı belirsiz; kural gereği alınmadı. |
| Açık web kazıma | — | — | Robots.txt ve kullanım şartları nedeniyle yapılmadı. |

## 3. Koşullu lisansların gerektirdiği işler

CC BY-SA 4.0 içerik eklenirse:

1. Türev veri seti CC BY-SA 4.0 ile paylaşılmalı.
2. Her makale için kaynak bağlantısı ve katkıda bulunanların listesi saklanmalı.
3. Değişiklik yapıldığı belirtilmeli.

Bu üç koşul kabul edilmeden Vikipedi metni veri setine eklenmemelidir.

## 4. Denetim

`audit_expanded.py` her kaydın `license` alanının bu dosyadaki izinli
liste içinde olduğunu doğrular. İzinli liste:

* `project-authored`
* `CC BY 2.0 FR`
* `CC0 1.0`
* `CC BY 2.0 FR / CC0 1.0` ve tersi (çift taraflı kayıtlar)
