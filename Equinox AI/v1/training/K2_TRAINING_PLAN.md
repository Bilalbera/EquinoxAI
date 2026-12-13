# K2 Eğitim Planı (onay bekliyor)

Durum: **hazırlık tamam, eğitim başlatılmadı.** Bu belge K2'nin nasıl
çalıştırılacağını tanımlar; komut ancak kullanıcı onayından sonra çalıştırılır.

## 1. Özet yapılandırma

| Alan | Değer |
|---|---|
| Başlangıç | `training/checkpoints/equinoxai_k1_best.pt` (yalnızca ağırlıklar) |
| Toplam optimizer adımı | 2.500 |
| Batch / grad-accum | 2 × 8 = 16.000 token/adım |
| Toplam görülen token | 40.000.000 (~28,4 epoch) |
| Model | 96.569.856 parametre, değişmedi |
| Precision | BF16 (RTX 5060 Ti) |
| Train sampling | Karekök-token ağırlıklı (`TRAIN_CATEGORY_WEIGHTS`) |
| Validation | Doğal dağılım, 100 sabit pencere/kategori |
| Best kriteri | `macro_val_loss` = 7 kategori loss ortalaması |
| LR | 3e-4 tepe, 100 adım warmup, cosine → ~1,3e-10 |
| Değerlendirme | Her 100 adımda (25 değerlendirme) |
| Erken durdurma | 5 değerlendirme iyileşme yoksa (500 adım) |
| Çıktılar | `equinoxai_k2.pt`, `equinoxai_k2_best.pt` (mevcut dosyalar korunur) |

## 2. K1 best'ten devam etmenin etkisi

K1, 10.000 adımlık cosine horizon ile 2.000 adım eğitildi; en iyi checkpoint
1.000. adımda oluştu. K2'yi bu noktadan başlatmak:

- **Avantaj:** 1.000 adımda öğrenilmiş temsil korunur; K1'in sonraki 1.000
  adımındaki validation bozulması ve gereksiz LR tüketimi tekrarlanmaz.
- **Maliyet:** 1.000–2.000 arası optimizer yörüngesi atılır; K2 ilk yüzlerce
  adımda K1'in 1.000. adım seviyesine yeniden oturur. Kısa warmup bunu telafi
  eder.
- **LR sürekliliği yok:** K1'in 1.000. adımdaki LR'si ~2,94e-4 iken K2 yeni
  warmup ile 3e-6'dan 3e-4'e çıkar. Bu bilinçli bir "yeniden ısınma"dır; eski
  scheduler durumu taşınmaz.

## 3. Optimizer ve scheduler

- **Optimizer:** Yeni `AdamW` (lr 3e-4, weight_decay 0,01, `fused=True`).
  K1 optimizer state'i **yüklenmez**; momentum/variance sıfırdan başlar.
- **Scheduler:** `create_scheduler(optimizer, 2500)`, warmup 100, cosine.
  K1 scheduler state'i **yüklenmez**. Böylece horizon 10.000'den 2.500'e
  taşınmış olur ve LR eğrisi K1'in son adımından kopmaz.
- **Scaler/RNG:** Yeni aşama için scaler yok (BF16), RNG tohumu sabit ve
  dataset örneklemesi yeniden başlatılır.

`train.py` bu ayrım için `--init-from` seçeneği kazandı: yalnızca `model`
ağırlıklarını yükler, optimizer/scheduler/scaler/RNG'yi taşımaz ve mimari
uyumsuzluğunda sessizce devam etmez. `--resume` ise tam durumu yükler; K2'de
kullanılmaz.

## 4. LR eğrisi (doğrulandı)

| Adım | LR |
|---:|---:|
| 0 | 3,00e-06 |
| 50 | 1,53e-04 |
| 100 | 3,00e-04 (tepe) |
| 500 | 2,80e-04 |
| 1.000 | 2,07e-04 |
| 1.500 | 1,11e-04 |
| 2.000 | 3,10e-05 |
| 2.499 | 1,29e-10 |

K1 ile karşılaştırma: 2.000. adımda eski eğri ~2,74e-4 (yalnızca %8,8 düşüş),
yeni eğri ~3,10e-5 (%89,7 düşüş). Scheduler `last_epoch` 2.500'de biter;
optimizer step ile senkron test edildi.

## 5. Değerlendirme ve checkpoint seçimi

Her 100 adımda `evaluate.category_macro_metrics` çağrılır:

1. Her kategori için 100 sabit validation penceresi (doğal dağılım).
2. Kategori loss'ları **eşit** ortalanır → `macro_val_loss`.
3. Overall loss ayrıca raporlanır; seçim kriteri değildir.
4. Eksik kategori, NaN veya Inf → `ValueError`; sessiz atlama yok.
5. `macro_val_loss` iyileşirse `equinoxai_k2_best.pt` yazılır; checkpoint
   `macro_val_loss` ve `best_macro_val_loss` alanlarını içerir.

Kategori ağırlıkları validation'a uygulanmaz; ağırlıklar yalnızca train
örneklemesindedir.

## 6. Önerilen komut (çalıştırılmadı)

```bash
cd "Equinox AI/v1"
../.venv/Scripts/python.exe training/train.py \
  --data training/dataset.json \
  --steps 2500 \
  --batch-size 2 \
  --grad-accum 8 \
  --eval-every 100 \
  --eval-batches 100 \
  --patience 5 \
  --checkpoint training/checkpoints/equinoxai_k2.pt \
  --init-from training/checkpoints/equinoxai_k1_best.pt
```

`--init-from` yalnızca ağırlıkları yükler; `--checkpoint` yeni dosya olduğu
için mevcut checkpoint'ler ezilmez. Eğitim çıktısı `equinoxai_k2.pt` ve
`equinoxai_k2_best.pt` olur.

## 7. Riskler ve izleme

- **Erken durdurma erken tetiklenebilir:** 5 × 100 adım = 500 adım. İlk
  değerlendirmelerde makro loss dalgalanırsa eşik gözden geçirilmeli.
- **Kodlama validation'ı küçük:** 5 belge / 11.459 token. Makro ortalama
  eşitler ama tek belge sapması makroyu oynatabilir; eğri yorumlanırken
  kategori loss'ları ayrı izlenmeli.
- **K1 karşılaştırması:** K1 best farklı veri hacmiyle eğitildi; K2 loss'ları
  birebir kıyaslanmamalı, eğilim ve kategori dengesi izlenmeli.
- **BF16 kararlılığı:** Gradient norm ve overflow günlüğü izlenmeli; ani
  sıçrama görülürse LR düşürülmeli (plan dışı müdahale ayrı onay ister).
- **Disk:** Her 500 adımda checkpoint (~1,2 GB) yazılır; yer kontrol edilmeli.

## 8. Onay kapısı

K2 eğitimi **başlatılmadı**. Başlatma için kullanıcının açık onayı gerekir.
Onaydan önce yapılacaklar:

1. `config.py` değerlerinin son hali gözden geçirilsin.
2. `verify_dataset.py` ve üç test paketi tekrar çalıştırılsın.
3. Checkpoint hash'leri kaydedilsin (bu raporda mevcut).
4. GPU/bellek ve disk alanı doğrulansın.
