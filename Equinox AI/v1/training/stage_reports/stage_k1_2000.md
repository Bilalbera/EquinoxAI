# EquinoxAI K1 Aşama Raporu — 2000 adım

- Checkpoint: `training/checkpoints/equinoxai_k1_2000.pt`
- Train loss (son adım): 1.5374965611845255
- Validation loss: **5.017494**
- Perplexity: **151.032**
- Token accuracy: 25.4700%
- Değerlendirilen token: 20000
- Sonlu (NaN/Inf yok): True

## Kategori bazında validation

| Kategori | Loss | Perplexity | Accuracy | Token |
|---|---:|---:|---:|---:|
| turkish_general_knowledge | 4.182438 | 65.5254 | 27.720% | 10000 |
| coding_programming | 6.396319 | 599.634 | 20.670% | 10000 |
| mathematics_logic | 4.786306 | 119.858 | 31.830% | 10000 |
| science_technology | 4.496352 | 89.6893 | 26.700% | 10000 |
| qa_chat | 4.778491 | 118.925 | 31.590% | 10000 |
| technical_explanations | 4.697101 | 109.629 | 26.100% | 10000 |
| english_other_languages | 6.421888 | 615.164 | 17.110% | 10000 |

## Prompt duyarlılığı (FP32 logitler)

- Minimum çapraz kosinüs: **0.942933**
- Ortalama çapraz kosinüs: 0.967528
- Maksimum çapraz |logit farkı|: 14.838488

| Prompt | Token | Logit std | Entropi | Top-1 |
|---|---:|---:|---:|---|
| turkish_capital | 18 | 1.3765 | 5.2846 | ` Mer` |
| water_formula | 17 | 2.0288 | 3.006 | ` H` |
| math_product | 17 | 1.4689 | 2.1051 | ` Say` |
| python_print | 15 | 1.9661 | 2.1067 | `u` |
| javascript_definition | 10 | 1.8429 | 3.5235 | ` H` |

## Shuffle-delta ve zero-embedding-delta

- Baseline loss: 5.017494
- Karıştırılmış giriş loss: 11.653265 (delta **+6.635771**)
- Sıfırlanmış embedding loss: 10.302521 (delta **+5.285027**)

## Üretim testleri

### turkish_capital — BAŞARISIZ

Format: qa_chat diyalog (Name: ...)

Prompt: `Elif: Türkiye'nin başkenti neresidir?
Mehmet:`

```
 Merkür. Peki dışına peynirde sıvı boyunca susuzluk hissini söyler.
Mehmet: "Elif: Uyarı boyunca fazla yarın karşısında; öğleden sonra içiyorum.
Mehmet
```

### water_formula — BAŞARISIZ

Format: qa_chat diyalog (Name: ...)

Prompt: `Ayla: Suyun kimyasal formülü nedir?
Burak:`

```
 Hepsini somut sonuçlar, ilk adım neyorsan bir arada kalite ve uygulama üzerinden çönderebilir. Bütüpheli e-posta nelere ihtiyacı vardır. Bulut yemeğini görünüyor.
Selin: Zayı da ne
```

### math_product — BAŞARISIZ

Format: mathematics_logic (Problem N: ... / Çözüm:)

Prompt: `Problem 1: 12 × 8 kaçtır?
Çözüm:`

```
 x yerine 3 yazılır: 3 yazılır. 3 yazılır. 1² = 3x = 12. x = 3.
Kontrol: 2 × 5 + 2 = 2.

Problem 5x + 2 = 
```

### python_print — BAŞARISIZ

Format: coding_programming düz metin

Prompt: `Python'da ekrana yazı yazdırmak için kullanılan komut`

```
u yapılmıştır.

Problem 1: Dik dizisinin bir dizisinin 3. terimi nedir?
Çözüm: Terimler kare sayılardır: 3! = 10'dür. aₙ = a₁ + r^(
```

### javascript_definition — BAŞARISIZ

Format: qa_chat diyalog (Name: ...)

Prompt: `Deniz: JavaScript nedir?
Selin:`

```
 Hacim = neleri, toplamleri de anahtarıyla dikkat etmek etmek iyi bir plan olur. Uzunluğu genelde tutar. Ama bunu daha etkilerdi.
Deniz: Bu akşam için sıcak ve h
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

**final**

```json
{
  "path": "training\\checkpoints\\equinoxai_k1_2000.pt",
  "exists": true,
  "size_mb": 1105.3,
  "sha256": "237366a32a95464cec83db90f3b17b3a9840d1cd9c5142f0e77393deccd019e7",
  "step": 2000,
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
    "step": 2000,
    "val_loss": 5.017494140625,
    "perplexity": 151.03236334299137,
    "accuracy": 0.2547
  },
  "val_loss_change": -2.4743491943359377,
  "current_first_completion": " Merkür. Peki dışına peynirde sıvı boyunca susuzluk hissini söyler.\nMehmet: \"Elif: Uyarı boyunca fazla yarın karşısında; öğleden sonra içiyorum.\nMehmet"
}
```

## Not

Promptlar korpustaki gerçek formatlardan alınmıştır: qa_chat diyalogları 'Ad: ...', matematik 'Problem N: ...' / 'Çözüm:', düz metin cümle başlangıçları. Korpusta 'Soru:', 'Cevap:' veya 'EquinoxAI:' geçmez.
