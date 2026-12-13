# Python dosyası envanteri — EquinoxAI/v1

Bu dosya, proje kökü `Equinox AI/v1` içindeki tüm Python dosyaları
veya yalnızca ilgili olanları tek seferde tarayıp aşağıdaki tablolarla
neredeye ait olduklarını, ne işe yaradıklarını, Qwen3.8 geçişinden
etkilediğelerini ve değişiklik gerekip gerekmediğini kaydeder.

## 1. Hangi alt dizinlerin kararına girdi

- `Equinox AI/v1/` kökü: ---- ara aşamasında sadece bu dizinde iş yapıldı.
- Kullanım dışı veya daha önce untouched kaldı: `tests/generation/` ve çoğu
  k3_prep alt dosyası, training/*.py'nin çoğu, checkpoints/, kb.
- Aşama 1–5 kapsamına girmeyen dosyalar tabloda "İlgili değil" olarak işaretlendi.

## 2. Tartis temel çıkarımları

- vocab 248077, eos 248046, bos None; config.py yukarıdaki çerçeveyi şu an
  taşıdığı için mekanizma açısından söz konusu.
- Model boyutlarının kaynağı config.py + model.py: mevcut yapı 248077 vocab ile
  model boyutlarını hesaplıyor; ana tokenizer geçişi bu dosyaları dokumuyor.
- dataset.py, train.py, evaluate.py tokenizer'dan bağımsız: vocab kaynağı config
  ve tokenizer modülleri, masking/kategori dağılımı jsondan.
- generate.py daha önce tokenizer ile çalışıyordu, yeni yapılacak bir kullanım
  da tokenizer'den tayin edilecek.

## 3. Önerilen sayısal kod kaynağı (öneri, kesin değil)

- config.py: VOCAB_SIZE=248077, EOS=248046, BOS=248045 sabitlerini taşıdı.
- tokenizer/tokenizer.py: vocab, eos, bos değerlerini tokenizer nesnesinden alıyor.
- model/model.py: dil modeli mimarisi tanımlıyor (d_model, n_layer, n_head),
  başlangıç embedding boyutu vocab'ten gelir.

## 4. Bir fazla geçişinden etkilenen dosyalar (öneri)

- config.py — sabitler buradan, dolayısıyla etkilenir.
- tokenizer/tokenizer.py — vocab/eos/bos kaynağı, dolayısıyla etkilenir.
- model/model.py — embedding boyutu vocab'a bağlanır, dolayısıyla etkilenir.
- dataset.py, train.py, evaluate.py — tokenizer'den ve config'ten okur; doğrudan
  değişiklik gerektirmez, dolayısıyla etkilenmez (ama kontrol listesinde yer alır).
- generate.py — aynı tokenizer kullanımıyle çalışır; geçişten etkilenmez ama
  tokenizer/baseline kaynağı buradan da gayet okunur.

## 5. Bir fazla geçişinden etkilenmeyen dosyalar (öneri)

- test dosyaları, integration testleri, k3_prep alt dosyaları:
  arka plan içeriklerini/caplarını doğrudan değiştirirler; ana geçişten etkilenmez
  (ancak raporlanırlar).
- checkpoints/, kb., stage_reports/ altı: bu aşamada iş yok.

Tablolar aşağıda.
