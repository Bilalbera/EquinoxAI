# EquinoxAI K1 Aşama Raporu — 1000 adım

- Checkpoint: `training/checkpoints/equinoxai_k1_best.pt`
- Train loss (son adım): 2.4881220757961273
- Validation loss: **4.735044**
- Perplexity: **113.868**
- Token accuracy: 24.3950%
- Değerlendirilen token: 20000
- Sonlu (NaN/Inf yok): True

## Kategori bazında validation

| Kategori | Loss | Perplexity | Accuracy | Token |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 4.385813 | 80.3035 | 23.940% | 10000 |
| coding_programming | 5.769783 | 320.468 | 22.390% | 10000 |
| mathematics_logic | 4.081520 | 59.2354 | 31.740% | 10000 |
| science_technology | 4.596339 | 99.1208 | 24.280% | 10000 |
| qa_chat | 4.338045 | 76.5577 | 28.120% | 10000 |
| technical_explanations | 4.549782 | 94.6118 | 24.330% | 10000 |
| english_other_languages | 6.258196 | 522.276 | 17.040% | 10000 |

## Prompt duyarlılığı (FP32 logitler)

- Minimum çapraz kosinüs: **0.970823**
- Ortalama çapraz kosinüs: 0.981128
- Maksimum çapraz |logit farkı|: 13.62855

| Prompt | Token | Logit std | Entropi | Top-1 |
|---|---:|---:|---:|---|
| turkish_capital | 18 | 1.5164 | 5.2665 | ` Ev` |
| water_formula | 17 | 1.4406 | 5.0445 | ` Y` |
| math_product | 17 | 1.4964 | 2.8454 | ` ` |
| python_print | 15 | 1.9507 | 4.0184 | `lu` |
| javascript_definition | 10 | 1.3542 | 5.5935 | ` H` |

## Shuffle-delta ve zero-embedding-delta

- Baseline loss: 4.735044
- Karıştırılmış giriş loss: 10.421157 (delta **+5.686113**)
- Sıfırlanmış embedding loss: 9.787423 (delta **+5.052380**)

## Üretim testleri

### turkish_capital — BAŞARISIZ

Format: qa_chat diyalog (Name: ...)

Prompt: `Elif: Türkiye'nin başkenti neresidir?
Mehmet:`

```
 Evet. İç ve Kıyı ve 12020'te 2000 = 780 kilometredir.

Mehmet: Yüzde 4020 kilometreyi kaç00 kilometre için kaç saatte gider?
Ece
```

### water_formula — BAŞARISIZ

Format: qa_chat diyalog (Name: ...)

Prompt: `Ayla: Suyun kimyasal formülü nedir?
Burak:`

```
 Evet, su ek olarak nelereya türüyiz, sadrazamda din ve kendi kendini önler kira olur.
Burak: Evet. Suyuğara otellemleyince kısa bir yeterli mi?
Selin: Evet,
```

### math_product — BAŞARISIZ

Format: mathematics_logic (Problem N: ... / Çözüm:)

Prompt: `Problem 1: 12 × 8 kaçtır?
Çözüm:`

```
 Bir işi 10, ikinci için ikinci çözelti kümesi kaç farklı şekilde oluşturulabilir?
Çözüm: Birinci için ikincinin harit faiz getir?
Çözüm: Toplam hız 5 = 20 = 12 × 
```

### python_print — BAŞARISIZ

Format: coding_programming düz metin

Prompt: `Python'da ekrana yazı yazdırmak için kullanılan komut`

```
u. Bu dönemde bu dilden göstere uyumunda, ancak bazı bazı dilişme gibi yerleştirilmiştir.
Zeynep: Fotoğraf ve yedeği olmalı?
Mert: Neden bölgenellikleyebilimi, uygul
```

### javascript_definition — BAŞARISIZ

Format: qa_chat diyalog (Name: ...)

Prompt: `Deniz: JavaScript nedir?
Selin:`

```
 Evet. Hattin yaklaşık on to specify aₙ = 6
taban ve kural, tuz ve kâline getir. Örneğin çor alanı bulunur, kalan orantılık, yani, yine de de, "hayır
```

## Checkpoint bütünlüğü

**best**

```json
{
  "path": "training\\checkpoints\\equinoxai_k1_best.pt",
  "exists": true,
  "size_mb": 1105.3,
  "sha256": "899227ead55acb9201218a9fe844937f7896c703424b510537d59f797590c941",
  "step": 1000,
  "keys": [
    "bad_evals",
    "best_val_loss",
    "config",
    "last_val_loss",
    "model",
    "optimizer",
    "optimizer_step",
    "rng",
    "scaler",
    "scheduler",
    "scheduler_total_steps",
    "step"
  ],
  "model_parameters": 96569856,
  "all_weights_finite": true,
  "has_optimizer": true,
  "has_scheduler": true,
  "scheduler_total_steps": 10000,
  "rng_streams": [
    "cuda",
    "dataset_train",
    "dataset_validation",
    "python",
    "torch"
  ],
  "saved_config": {
    "vocab_size": 151669,
    "d_model": 512,
    "n_layers": 6,
    "n_heads": 8,
    "ffn_dim": 2048,
    "max_seq_len": 1000,
    "dropout": 0.1,
    "tie_embeddings": true,
    "batch_size": 2,
    "grad_accum_steps": 8
  }
}
```

## CUDA bellek

```json
{
  "allocated_gb": 0.372,
  "reserved_gb": 2.57,
  "max_allocated_gb": 1.785,
  "max_reserved_gb": 2.57
}
```

## Önceki koşu ile karşılaştırma

```json
{
  "previous": {
    "step": 1000,
    "val_loss": 7.4918433349609375,
    "perplexity": 1793.354800510455,
    "accuracy": 0.02095,
    "first_generation_completion": "0 ve of.1ı,, to  = 09ı:\n the)k.ı = ve7ı k ofir:1an2 the in (.334 ol,, in. in10.ını bir ve to =.,i ve:",
    "note": "K1 öncesi 1000 adımlık koşu (ölçeklemesiz embedding)."
  },
  "current": {
    "step": 1000,
    "val_loss": 4.7350436889648435,
    "perplexity": 113.86843340352364,
    "accuracy": 0.24395
  },
  "val_loss_change": -2.756799645996094,
  "current_first_completion": " Evet. İç ve Kıyı ve 12020'te 2000 = 780 kilometredir.\n\nMehmet: Yüzde 4020 kilometreyi kaç00 kilometre için kaç saatte gider?\nEce"
}
```

## Not

Promptlar korpustaki gerçek formatlardan alınmıştır: qa_chat diyalogları 'Ad: ...', matematik 'Problem N: ...' / 'Çözüm:', düz metin cümle başlangıçları. Korpusta 'Soru:', 'Cevap:' veya 'EquinoxAI:' geçmez.
