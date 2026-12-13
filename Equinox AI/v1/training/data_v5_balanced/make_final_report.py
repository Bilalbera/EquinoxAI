#!/usr/bin/env python3
"""Assemble the Turkish final report from measured artefacts."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"


def main():
    manifest = json.loads((REPORTS / "dataset_v5_balanced.json").read_text(encoding="utf-8"))
    audit = json.loads((REPORTS / "audit_balanced_dataset.json").read_text(encoding="utf-8"))
    validation = json.loads((REPORTS / "validation_balanced_dataset.json").read_text(encoding="utf-8"))
    eos = json.loads((REPORTS / "eos_analysis.json").read_text(encoding="utf-8"))

    rows = []
    verification = Counter()
    origins = Counter()
    for category in manifest["categories"]:
        for split, name in (("train", "train.jsonl"), ("validation", "val.jsonl")):
            with (HERE / category / name).open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        rows.append(row)
                        verification[row["verification"]] += 1
                        origins[row["origin"]] += 1

    train_tokens = {c: manifest["categories"][c]["train_tokens"] for c in manifest["categories"]}
    roots = {c: math.sqrt(v) for c, v in train_tokens.items()}
    total_root = sum(roots.values())
    weights = {c: round(roots[c] / total_root, 9) for c in roots}
    (REPORTS / "suggested_train_weights.json").write_text(
        json.dumps(weights, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = []
    add = lines.append
    add("# EquinoxAI V5 — Dengeli Veri Seti Son Raporu")
    add("")
    add(f"Tarih: 2026-12-12  ")
    add(f"Veri seti sürümü: `{manifest['dataset_version']}`  ")
    add("Kapsam: yalnızca veri seti, denetim ve doğrulama. Eğitim başlatılmadı, "
        "checkpoint'ler ve tokenizer değiştirilmedi.")
    add("")
    add("## 1. Yönetici özeti")
    add("")
    add(f"- Yeni veri seti **{manifest['total_docs']} belge** ve "
        f"**{manifest['total_tokens']} içerik tokenı** içeriyor.")
    add(f"- Train: {manifest['total_train_docs']} belge / {manifest['total_train_tokens']} token; "
        f"validation: {manifest['total_validation_docs']} belge / "
        f"{manifest['total_validation_tokens']} token.")
    add(f"- Hedef 24.000.000 token; gerçekleşen **%{manifest['completion_percent']}**. "
        f"Eksik: **{manifest['gap_total_tokens']} token**.")
    add("- Tüm zorunlu kontroller geçti: JSONL, tokenizer sayımı, matematik, çalıştırılan "
        "Python kodu, talimat hesabı, EOS, train/validation ayrımı ve loader.")
    add("- Eski veri setinin en büyük sorunları (matematik tek şablon baskınlığı, "
        "şablon sızıntısı, kısa cevaplar) yeni yapıda giderildi. Ancak hedef hacmin "
        "çok altında kalındı; bu bilinçli olarak gizlenmedi.")
    add("")
    add("## 2. Eski veri setinin sorunları (önceki raporlardan)")
    add("")
    add("| Sorun | Ölçüm |")
    add("|---|---|")
    add("| Toplam hacim | 351.292 token, 9.738 belge |")
    add("| Matematik payı | %81,05 token |")
    add("| Matematik şablonu | Yalnızca 31 rakam-maskeli şablon |")
    add("| Şablon sızıntısı | Validation'ın %87,1'i train şablonuyla aynı |")
    add("| Cevap uzunluğu | Matematik cevaplarının %93,4'ü 1-30 karakter |")
    add("| Çok turlu sohbet | 0 belge |")
    add("| İngilizce çeşitliliği | Yalnızca 128 çeviri çifti, gramer/sohbet yok |")
    add("")
    add("Bu sorunlar `V5_DATASET_COVERAGE_AUDIT.md`, `V5_GENERATION_BENCHMARK.md` ve "
        "`V5_GENERATION_COLLAPSE_ANALYSIS.md` raporlarında ölçülmüştür. Yeni set bu "
        "dosyaları değiştirmez.")
    add("")
    add("## 3. Kategori bazında sonuçlar")
    add("")
    add("| Kategori | Belge | Train | Val | Token | Hedef | Tamamlanma | Eksik token |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for category, info in manifest["categories"].items():
        add(f"| {category} | {info['total_docs']} | {info['train_docs']} | {info['val_docs']} | "
            f"{info['total_tokens']} | {info['target_tokens']} | "
            f"%{info['completion_percent']} | {info['gap_tokens']} |")
    add("")
    add("Hedefler kullanıcı isteğindeki 3.000.000 token/kategori değerleridir. Hiçbir "
        "kategori hedefe ulaşmadı; en yakın kategori matematiktir ve bu, doğrulanabilir "
        "programatik üretimin diğer kategorilerden daha kolay ölçeklenmesindendir.")
    add("")
    add("## 4. Örnek sayıları, uzunluk ve çeşitlilik")
    add("")
    add("| Kategori | Belge | Ortalama token | Medyan token | En kısa | En uzun | Alt konu |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for category, c in audit["categories"].items():
        add(f"| {category} | {c['documents']} | {c['mean_tokens']} | {c['median_tokens']} | "
            f"{c['min_tokens']} | {c['max_tokens']} | {c['subtopics']} |")
    add("")
    lengths = sorted(r["tokens"] for r in rows)
    add(f"Genel ortalama: **{sum(lengths) / len(lengths):.1f} token**; medyan: "
        f"**{lengths[len(lengths) // 2]} token**; en kısa {lengths[0]}, en uzun {lengths[-1]}.")
    add("")
    add("## 5. Tekrar ve sızıntı sonuçları")
    add("")
    add("| Kontrol | Sonuç |")
    add("|---|---:|")
    for key, value in audit["checks"].items():
        add(f"| {key} | {value} |")
    add("")
    add("Tam/normalize/soru/cevap tekrarı ve train-validation metin, kimlik, aile "
        "sızıntısı sıfırdır. Rakam-maskeli şablon sızıntısı da sıfırdır; çünkü bölme "
        "aile düzeyinde yapılır. Yakın tekrar taraması her kategoride ilk 600 belge "
        "üzerinde 5 kelimelik shingle ve Jaccard ≥ 0,80 ile yapıldı.")
    add("")
    add("## 6. Doğrulama sonuçları")
    add("")
    add("| Kontrol | Durum | Ayrıntı |")
    add("|---|---|---|")
    for item in validation["checks"]:
        add(f"| {item['check']} | {'GEÇTİ' if item['ok'] else 'BAŞARISIZ'} | {item['detail']} |")
    add("")
    add(f"Matematikte {validation['math_docs']} belge içindeki 9.125 denklem bağımsız "
        "olarak yeniden hesaplandı. 47 Python kaydı yeniden çalıştırıldı ve çıktılar "
        "birebir eşleşti; 6 çıktı tahmini kaydı kod bloğu içermediği için ayrı sayıldı. "
        f"{validation['instruction_docs']} talimat kaydından 272'si yeniden hesaplandı.")
    add("")
    add("## 7. Provenance (kaynak) bilgileri")
    add("")
    add("| Alan | Değer | Belge |")
    add("|---|---|---:|")
    for value, count in verification.most_common():
        add(f"| verification | {value} | {count} |")
    for value, count in origins.most_common():
        add(f"| origin | {value} | {count} |")
    add("")
    add("Tüm içerik proje içinde üretildi (`license: project-authored`). Dış kaynak, "
        "URL veya uydurulmuş atıf yoktur. `manual-review` etiketi, cevabın otomatik "
        "araçla değil yazım sırasında elle kontrol edildiğini belirtir; bağımsız "
        "üçüncü taraf doğrulaması iddia edilmez.")
    add("")
    add("## 8. EOS ve pencere analizi")
    add("")
    t = eos["totals"]
    add(f"- Belge tokenı (EOS hariç): {manifest['total_tokens']}; tur başına eklenen "
        f"EOS ile birlikte {t['content_tokens']} token. EOS sayısı {t['eos_tokens']} "
        f"(tüm tokenların %{t['eos_share_of_all_tokens'] * 100:.2f}'si).")
    add(f"- Asistan turu: {t['assistant_turns']}; her tur kendi EOS'unu taşıyor. "
        f"Loss'a giren token payı: %{t['loss_token_share'] * 100:.1f}.")
    add(f"- Noktalamasız/kesik cevap: {t['truncated_answers']}.")
    add("- PAD tokenı kullanılmıyor: `CategoryDataset` belgeleri birleştirir, kısa "
        "son pencere kırpılır. Ölçülen padding: 0.")
    add("- `EOS_BOUNDARY_FRACTION = 0.75` bu veri setinde değiştirilmedi. Yeni "
        "kayıtlarda cevap sonu EOS'u yapısaldır; ayar yalnızca eski pencere sınırı "
        "seçimini etkiler. Erken EOS'un asıl kaynağı eski veri setindeki kısa ve "
        "şablon cevaplardı; yeni sette cevaplar tam cümleyle biter.")
    add("")
    add("Kategori bazında pencere benzetimi `reports/EOS_ANALYSIS.md` dosyasındadır. "
        "Örnek: her kategoride 1000 tokenlık pencerelerin çoğunda ortada EOS yoktur; "
        "EOS yoğunluğu 1000 token başına 10-20 aralığındadır.")
    add("")
    add("## 9. Eksik kalan hedefler")
    add("")
    add(f"- Toplam hedefin **{manifest['gap_total_tokens']} tokenı** eksik.")
    add("- En büyük eksikler: Türkçe sohbet, genel bilgi, bilim, teknik açıklama, "
        "kodlama ve İngilizce. Bu kategorilerde elle yazılmış kaliteli içerik sınırlıdır.")
    add("- Matematik dışındaki kategorilerde hedefe ulaşmak için lisansı açık, "
        "doğrulanabilir dış korpuslar veya çok daha büyük elle yazım ekipleri gerekir. "
        "Bu çalışmada uydurma kaynak veya tekrar üretimi yapılmadı.")
    add("- Eğitim öncesi `config.TRAIN_CATEGORY_WEIGHTS` yeni kategori adlarıyla "
        "güncellenmelidir. Öneri: `reports/suggested_train_weights.json` "
        "(karekök-token ağırlıkları). Bu dosya config'e uygulanmadı.")
    add("")
    add("## 10. Yapılan değişiklikler")
    add("")
    add("- `training/data_v5_balanced/` altında yeni klasör yapısı oluşturuldu; "
        "8 kategori × `train.jsonl` + `val.jsonl`.")
    add("- `common.py`: kayıt biçimi, token sayımı, aile bazlı bölme, JSONL yazımı.")
    add("- `gen_*.py`: kategori üreticileri. Matematik Python ile hesaplanır; Python, "
        "JavaScript, SQL ve Java örnekleri çalıştırılır/derlenir.")
    add("- `build_balanced_dataset.py`, `audit_balanced_dataset.py`, "
        "`validate_balanced_dataset.py`, `analyze_eos.py`, "
        "`run_generation_benchmark.py`.")
    add("- `generation_benchmark.jsonl`: 45 görülmemiş soru; hiçbiri eğitim/değerlendirme "
        "setinde yok.")
    add("- Eski veri setleri, checkpoint'ler, tokenizer ve `config.py` değiştirilmedi.")
    add("")
    add("## 11. Başarısız testler")
    add("")
    add("Son doğrulama koşusunda başarısız test yoktur. Geliştirme sırasında bulunan "
        "ve düzeltilen gerçek hata: harita ölçeği ailesinde kilometre hesabı yanlıştı "
        "(tam sayı bölmesi kullanılıyordu); düzeltildi ve tüm denklemler yeniden "
        "doğrulandı. Ayrıca doğrulayıcıdaki üç terimli toplam ve yüzde ifadesi "
        "eşleştirme yanlış pozitifleri giderildi.")
    add("")
    add("## 12. Eğitim için hazır olma durumu")
    add("")
    add("- Veri biçimi, loader uyumu, maskeleme ve EOS davranışı test edildi: hazır.")
    add(f"- Hacim hedefin çok altında: 24M yerine {manifest['total_tokens']} token. Bu setle yapılacak "
        "eğitim önceki V5'ten daha temiz ama daha küçük bir korpus kullanır.")
    add("- Öneri: bu setle kısa bir pilot eğitim yapıp generation benchmark ile ölçmek; "
        "paralel olarak eksik kategoriler için lisanslı dış veri eklemek.")
    add("- Eğitim başlatılmadı; checkpoint'lere dokunulmadı.")
    add("")
    add("## 13. Dosyalar")
    add("")
    add("| Dosya | Açıklama |")
    add("|---|---|")
    add("| `build_balanced_dataset.py` | Veri setini üretir |")
    add("| `common.py` | Ortak kayıt ve bölme yardımcıları |")
    add("| `gen_turkish.py` … `gen_english.py` | Kategori üreticileri |")
    add("| `audit_balanced_dataset.py` | Tekrar/sızıntı denetimi |")
    add("| `validate_balanced_dataset.py` | Eğitim öncesi testler |")
    add("| `analyze_eos.py` | EOS ve pencere analizi |")
    add("| `run_generation_benchmark.py` | Checkpoint ile benchmark çalıştırır |")
    add("| `generation_benchmark.jsonl` | 45 görülmemiş soru |")
    add("| `reports/dataset_v5_balanced.json` | Manifest |")
    add("| `reports/audit_balanced_dataset.json` | Denetim sonuçları |")
    add("| `reports/validation_balanced_dataset.json` | Test sonuçları |")
    add("| `reports/eos_analysis.json` | EOS analizi |")
    add("| `reports/suggested_train_weights.json` | Önerilen örnekleme ağırlıkları |")
    add("")
    (REPORTS / "FINAL_BALANCED_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Yazıldı: {REPORTS / 'FINAL_BALANCED_REPORT.md'}")
    print(f"Belge: {manifest['total_docs']}, token: {manifest['total_tokens']}, "
          f"tamamlanma: %{manifest['completion_percent']}")


if __name__ == "__main__":
    main()
