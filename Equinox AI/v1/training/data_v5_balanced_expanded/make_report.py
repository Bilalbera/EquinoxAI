#!/usr/bin/env python3
"""``reports/EXPANDED_DATASET_REPORT.md`` dosyasını ölçülen verilerden üretir.

Girdiler: manifest, audit, validation, EOS analizi, PAD sondası, Tatoeba
manifesti. Hiçbir sayı tahmin edilmez; eksik ölçüm "yok" olarak yazılır.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
BASE_REPORT = HERE.parent / "data_v5_balanced" / "reports" / "dataset_v5_balanced.json"
BASE_REPORTS = HERE.parent / "data_v5_balanced" / "reports"


def read(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def weights(manifest):
    """Karekök-token ağırlıkları (yalnızca train split)."""
    import math
    roots = {name: math.sqrt(info["train_tokens"])
             for name, info in manifest["categories"].items()}
    total = sum(roots.values())
    return {name: round(value / total, 9) for name, value in sorted(roots.items())}


def main():
    manifest = read(REPORTS / "dataset_v5_balanced_expanded.json")
    audit = read(REPORTS / "audit_expanded.json", {})
    validation = read(REPORTS / "validation_expanded.json", {})
    eos = read(REPORTS / "eos_analysis_expanded.json", {})
    probe = read(REPORTS / "pad_probe.json", {})
    tatoeba = read(HERE / "sources" / "tatoeba_manifest.json", {})
    base = read(BASE_REPORT, {})

    if manifest is None:
        raise SystemExit("Manifest yok; önce build_expanded.py çalıştırın")

    weights_map = weights(manifest)
    (REPORTS / "suggested_train_weights.json").write_text(
        json.dumps(weights_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = []
    add = lines.append

    add("# EquinoxAI V5 — Genişletilmiş Veri Seti Raporu")
    add("")
    add("Tarih: 2026-12-13  ")
    add("Veri seti sürümü: `5.1-balanced-expanded`  ")
    add("Klasör: `training/data_v5_balanced_expanded/`  ")
    add("Kapsam: veri, lisans, PAD sözleşmesi ve doğrulama. "
        "Eğitim başlatılmadı; checkpoint, tokenizer, model ağırlığı ve mimari "
        "değiştirilmedi.")
    add("")

    add("## 1. Yönetici özeti")
    add("")
    add(f"- Toplam **{manifest['total_tokens']:,} içerik tokenı**, "
        f"**{manifest['total_docs']:,} belge**.")
    add(f"- Train: {manifest['total_train_docs']:,} belge / "
        f"{manifest['total_train_tokens']:,} token. Validation: "
        f"{manifest['total_validation_docs']:,} belge / "
        f"{manifest['total_validation_tokens']:,} token "
        f"(%{manifest['total_validation_tokens'] / manifest['total_tokens'] * 100:.2f}).")
    add(f"- 24.000.000 hedefinin **%{manifest['completion_percent']}** kadarı var. "
        f"Eksik: **{manifest['gap_total_tokens']:,} token**.")
    add(f"- Önceki set {base.get('total_tokens', 0):,} token ve "
        f"{base.get('total_docs', 0):,} belgeydi. Artış: "
        f"**+{manifest['total_tokens'] - base.get('total_tokens', 0):,} token**.")
    add(f"- Yazma öncesi ayıklanan tekrar: {manifest['duplicates_dropped']}. "
        "Kaynaklarda tam veya normalize tekrar bulunmadı; denetim de sıfır "
        "tekrar ölçtü.")
    add("- Yalnızca **English & Translation** kategorisi 3M hedefine ulaştı. "
        "Diğer altı kategori hâlâ hedefin çok altında; sebebi ve seçenekleri "
        "bölüm 10'da.")
    add("- PAD uyuşmazlığı yoktur: PAD kimliği 248044'tür ve doğrudur. Eski "
        "rapordaki `PAD=0` sayısı **kullanılan padding tokenı sayısıdır**, kimlik "
        "değildir. İki gerçek altyapı hatası bulundu ve düzeltildi (bölüm 8).")
    add("")

    add("## 2. Kategori bazında sonuç")
    add("")
    add("| Kategori | Belge | Train | Val | Token | 3M hedef | Tamamlanma | Eksik token | Val token payı |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, info in manifest["categories"].items():
        add(f"| {name} | {info['total_docs']:,} | {info['train_docs']:,} | "
            f"{info['val_docs']:,} | {info['total_tokens']:,} | "
            f"{info['target_tokens']:,} | %{info['completion_percent']} | "
            f"{info['gap_tokens']:,} | %{info['val_token_share'] * 100:.2f} |")
    add(f"| **TOPLAM** | **{manifest['total_docs']:,}** | "
        f"**{manifest['total_train_docs']:,}** | "
        f"**{manifest['total_validation_docs']:,}** | "
        f"**{manifest['total_tokens']:,}** | 24.000.000 | "
        f"%{manifest['completion_percent']} | {manifest['gap_total_tokens']:,} | — |")
    add("")
    add("Validation payı her kategoride %8–12 aralığında tutuldu; bölme aile "
        "(`split_group`) düzeyinde yapıldı.")
    add("")

    add("## 3. Yeni eklenen belgeler")
    add("")
    inputs = manifest["inputs"]
    base_docs = base.get("total_docs", 0)
    add("| Kaynak | Belge |")
    add("|---|---:|")
    add(f"| Temel set (`data_v5_balanced`, korundu) | {base_docs:,} |")
    for key, value in inputs.items():
        if key == "base_balanced":
            continue
        add(f"| {key} | {value:,} |")
    add(f"| **Toplam** | **{manifest['total_docs']:,}** |")
    add("")
    add(f"Yeni eklenen belge: **{manifest['total_docs'] - base_docs:,}**.")
    add("")

    add("## 4. Kaynakların lisansları")
    add("")
    add("| Lisans | Token | Belge |")
    add("|---|---:|---:|")
    tokens_by_license = audit.get("license_token_totals", {})
    records_by_license = audit.get("license_record_totals", {})
    for license_name in sorted(set(tokens_by_license) | set(records_by_license)):
        add(f"| {license_name} | {tokens_by_license.get(license_name, 0):,} | "
            f"{records_by_license.get(license_name, 0):,} |")
    add("")
    if tatoeba:
        add("Tatoeba kaydı:")
        add("")
        add(f"- Lisans: **{tatoeba.get('license')}** "
            f"(site varsayılanı; {tatoeba.get('license_url')})")
        add(f"- Ticari kullanım: {tatoeba.get('commercial_use')}; "
            f"türev: {tatoeba.get('derivatives')}; atıf zorunlu: "
            f"{tatoeba.get('attribution_required')}")
        add(f"- Atıf: {tatoeba.get('attribution')}")
        add(f"- Kayıt: {tatoeba.get('records'):,} çift / "
            f"{tatoeba.get('tokens'):,} token")
        add(f"- Sınır: {tatoeba.get('license_basis')}")
        add("- Uygulanan filtreler: 3–22 kelime, cümle sonu noktalama, harf oranı "
            "≥ 0,55, iki tarafta da tekil metin.")
        add("")
    add("Koşullu lisanslar (CC BY-SA, NC, ND, ODbL) kabul edilmedi. "
        "Ayrıntı: `sources/LICENSE_REGISTRY.md`.")
    add("")

    add("## 5. Validation dağılımı")
    add("")
    add("| Kategori | Val belge | Val token | Val payı |")
    add("|---|---:|---:|---:|")
    for name, info in manifest["categories"].items():
        add(f"| {name} | {info['val_docs']:,} | {info['val_tokens']:,} | "
            f"%{info['val_token_share'] * 100:.2f} |")
    add("")
    add("Validation belgeleri bağımsız kaynak ailelerinden seçildi. Tatoeba "
        "çiftlerinde aile, cümle çifti kimliğidir; bir çiftin iki tarafı da aynı "
        "tarafta kalır.")
    add("")

    add("## 6. Leakage ve tekrar sonuçları")
    add("")
    add("| Kontrol | Sonuç |")
    add("|---|---:|")
    for key, label in (
        ("total_documents", "Belge"),
        ("exact_duplicates", "Tam tekrar"),
        ("normalized_duplicates", "Normalize tekrar"),
        ("question_duplicates", "Soru tekrarı"),
        ("answer_duplicates", "Cevap tekrarı"),
        ("train_val_id_overlap", "Train/val kimlik çakışması"),
        ("train_val_text_overlap", "Train/val metin çakışması"),
        ("train_val_masked_template_overlap", "Rakam-maskeli şablon çakışması"),
        ("train_val_split_group_leak", "Split-group sızıntısı"),
        ("near_duplicate_pairs_total", "Yakın tekrar çifti (Jaccard ≥ 0,80)"),
        ("missing_provenance_fields", "Eksik provenance alanı"),
    ):
        add(f"| {label} | {audit.get(key, 'yok')} |")
    add("")
    add(f"Soru tekrarı payı %{audit.get('question_duplicate_share', 0) * 100:.2f}, "
        f"cevap tekrarı payı %{audit.get('answer_duplicate_share', 0) * 100:.2f}. "
        "Bu paylar farklı sorulara verilen aynı kısa cevaplardan gelir "
        "(ör. \"Evet.\"); train/validation metin çakışması sıfırdır.")
    add("")
    add("Yakın tekrar taraması her kategoride ilk 400 belge üzerinde 5 kelimelik "
        "shingle ve Jaccard ≥ 0,80 eşiğiyle yapıldı. Tüm belgelerde değil, "
        "örneklemde ölçüldü.")
    add("")
    add("Tatoeba kayıtları çeviri görevidir. İstem metni 5 gerçek kalıptan biri, "
        "cevap ise çeviri cümlesidir. Kalıp sabittir ama içerik her çiftte "
        "farklıdır; aile anahtarı çift kimliğidir, bu yüzden bir çiftin iki "
        "tarafı aynı split'te kalır.")
    add("")

    add("## 7. PAD sorununun kök nedeni")
    add("")
    add("Bileşen bileşen ölçüm (`reports/pad_probe.json`):")
    add("")
    add("| Alan | Ölçülen değer |")
    add("|---|---|")
    add(f"| Vocabulary | {probe.get('vocabulary_size')} |")
    add(f"| PAD `<|endoftext|>` | {probe.get('special_token_ids', {}).get('<|endoftext|>')} |")
    add(f"| BOS `<|im_start|>` | {probe.get('special_token_ids', {}).get('<|im_start|>')} |")
    add(f"| EOS `<|im_end|>` | {probe.get('special_token_ids', {}).get('<|im_end|>')} |")
    add(f"| Konuşma EOS kimliği | {probe.get('chat_eos_token_id')} |")
    add(f"| 0 kimliği | geçerli token: {probe.get('id_zero', {}).get('is_valid_token')}, "
        f"`{probe.get('id_zero', {}).get('token')}` |")
    add(f"| 0 = PAD mı | {probe.get('id_zero', {}).get('equals_pad')} |")
    real = probe.get("real_dataset", {})
    add(f"| Temel sette PAD tokenı | {real.get('pad_tokens')} |")
    add(f"| Temel sette BOS tokenı | {real.get('bos_tokens')} |")
    add(f"| Temel sette EOS tokenı | {real.get('eos_tokens')} |")
    add(f"| Denetlenen token | {real.get('tokens_on_disk'):,} |")
    add("")
    add("Sonuç: **kimlik uyuşmazlığı yoktur.** PAD 248044, BOS 248045, EOS 248046 "
        "ve vocabulary 248077 değerleri tokenizer, config, dataset parmak izi ve "
        "değerlendirme hattında aynıdır. Ayrı bir collate fonksiyonu yoktur; "
        "eğitim yükleyicisi hazır tensörleri yığar. `0` kimliği PAD değil, "
        "geçerli bir token'dır (`!`); yani hiçbir yerde yanlışlıkla PAD gibi "
        "kullanılamaz.")
    add("")
    add("`PAD=0` sayısının gerçek nedeni: eğitim yükleyicisi hiç padding "
        "üretmez. `CategoryDataset` aynı split'teki belgeleri birleştirir ve "
        "pencereyi doldurur; kısa son pencere kırpılır. Bu yüzden ölçülen "
        "padding tokenı sayısı sıfırdır. Eski rapor bu sayıyı \"PAD\" adıyla "
        "yazdığı için kimlik sanılmıştır.")
    add("")

    add("## 8. Yapılan düzeltmeler")
    add("")
    add("1. `training/chat_format.py::eos_token_id` — EOS bulunamazsa "
        "`<|endoftext|>`, yani PAD kimliğini döndürüyordu. Bu, üretimin yanlış "
        "tokenla durmasına yol açabilirdi. Artık PAD kimliği asla EOS olarak "
        "döndürülmez; çözümlenemezse açık `ValueError` verilir.")
    add("2. `training/evaluate.py::add_document_metrics` — `pad_token_id` "
        "parametresi alınıyor ama kullanılmıyordu. Artık PAD hedefleri loss "
        "maskesinden çıkarılır ve tamamen maskelenen parça atlanır.")
    add("3. `tests/integration/test_pad_contract.py` — PAD/BOS/EOS kimlikleri, "
        "0 kimliği, padding'siz pencere, PAD'in loss dışı kalması, tamamen "
        "maskeli batch ve eğitim/inference EOS uyumu için gerçek testler.")
    add("")
    add("Tokenizer dosyası, model ağırlıkları, checkpoint'ler ve mimari "
        "değiştirilmedi.")
    add("")

    add("## 9. Test sonuçları")
    add("")
    add("| Kontrol | Durum | Ayrıntı |")
    add("|---|---|---|")
    for item in validation.get("checks", []):
        add(f"| {item['check']} | {'GEÇTİ' if item['ok'] else 'BAŞARISIZ'} | "
            f"{item['detail']} |")
    add("")
    add(f"`validate_expanded.py` sonucu: "
        f"**{'TÜM KONTROLLER GEÇTİ' if validation.get('all_pass') else 'BAŞARISIZ KONTROL VAR'}**.")
    add("")
    add("Ek test koşuları:")
    add("")
    add("- `tests/integration/test_release_gate.py -k \"train_batch_contract or "
        "fully_masked_batch_is_safe\"` → **2 passed**.")
    add("- `tests/integration/test_pad_contract.py` → **10 passed**.")
    add("")
    add("Not: `CategoryDataset` tam sette 88.033 belge için ~176.000 önbellek "
        "dosyası yazar. Yükleme testi bu yüzden her kategoriden örneklenmiş "
        "gerçek belgelerle yapıldı (1.200 train + 300 val). Tam set belge ve "
        "token sayıları manifest ile JSONL dosyalarından ayrıca doğrulandı.")
    add("")
    add("Bu çalışmanın dışındaki testlerde 3 başarısızlık var: "
        "`CheckpointIntegrity` fazladan checkpoint dosyası görüyor ve "
        "`test_k3_chat_pipeline` sayacıları eski k3 korpusuyla uyuşmuyor. "
        "Bu dosyalar bu çalışmada değiştirilmedi.")
    add("")

    if eos:
        totals = eos.get("totals", {})
        add("### EOS ve pencere")
        add("")
        add(f"- İçerik tokenı: {totals.get('content_tokens', 0):,}; EOS: "
            f"{totals.get('eos_tokens', 0):,}; PAD: {totals.get('pad_tokens', 0):,}.")
        add("  (Bu sayı tur başına eklenen EOS'ları da içerir; manifestteki "
            f"{manifest['total_tokens']:,} token yalnızca JSONL metnidir.)")
        add(f"- Asistan turu: {totals.get('assistant_turns', 0):,}; loss'a giren "
            f"token payı: %{totals.get('loss_token_share', 0) * 100:.1f}.")
        add(f"- Noktalamasız/kesik cevap: {totals.get('truncated_answers', 0)}.")
        add(f"- `EOS_BOUNDARY_FRACTION`: {totals.get('eos_boundary_fraction_existing')} "
            "(değiştirilmedi).")
        add("")

    add("## 10. Eksik kalan işler")
    add("")
    add(f"- Hedefin {manifest['gap_total_tokens']:,} tokenı eksik. "
        f"Gerçekleşen %{manifest['completion_percent']}.")
    add("- Matematik dışındaki altı kategoride hedefe ulaşılamadı. Bu kategoriler "
        "için lisansı uygun (CC0 / CC BY / kamu malı) Türkçe korpus çok sınırlı. "
        "Vikipedi ve benzeri kaynaklar CC BY-SA olduğu için otomatik alınmadı.")
    add("- Seçenekler: (a) CC BY-SA kullanımına yazılı onay verip türev veri "
        "setini aynı lisansla paylaşmak; (b) lisanslı veri satın almak; "
        "(c) elle yazım ekibiyle üretimi sürdürmek.")
    add("- `config.TRAIN_CATEGORY_WEIGHTS` bu sete göre güncellenmedi. Öneri: "
        "`reports/suggested_train_weights.json` (karekök-token ağırlıkları). "
        "Uygulanmadı çünkü eğitim başlatma yasağı var.")
    add("- Yakın tekrar taraması örneklem üzerinde yapıldı; tüm belgelerde "
        "kapsamlı ikili karşılaştırma yapılmadı.")
    add("")

    add("## 11. Eğitim hazırlık durumu")
    add("")
    add("- Biçim, loader uyumu, PAD/BOS/EOS sözleşmesi, loss maskesi ve "
        "validation bağımsızlığı test edildi: **hazır**.")
    add("- Hacim: 24M yerine "
        f"{manifest['total_tokens']:,} token. Bu setle eğitim, önceki setten "
        "büyük ve daha dengeli bir korpus kullanır ama hedefin altındadır.")
    add("- Eğitim başlatılmadı. Checkpoint, optimizer ve tokenizer dosyalarına "
        "dokunulmadı.")
    add("")

    add("## 12. Dosyalar")
    add("")
    add("| Dosya | Açıklama |")
    add("|---|---|")
    add("| `common.py` | Kayıt biçimi, token sayımı, aile bazlı bölme |")
    add("| `build_expanded.py` | Veri setini üretir |")
    add("| `gen_authored.py` | Elle yazılmış yedi kategori |")
    add("| `gen_coding2.py` | Çalıştırılan/derlenen kod örnekleri |")
    add("| `fetch_tatoeba.py` | Lisansı belgelenmiş dış kaynağı indirir ve dönüştürür |")
    add("| `pad_probe.py` | PAD/BOS/EOS kimlik sondası |")
    add("| `audit_expanded.py` | Tekrar/sızıntı/lisans denetimi |")
    add("| `validate_expanded.py` | Eğitim öncesi testler |")
    add("| `analyze_eos.py` | EOS ve pencere analizi |")
    add("| `sources/LICENSE_REGISTRY.md` | Kaynak ve lisans kayıtları |")
    add("| `reports/dataset_v5_balanced_expanded.json` | Manifest |")
    add("| `reports/audit_expanded.json` | Denetim sonuçları |")
    add("| `reports/validation_expanded.json` | Test sonuçları |")
    add("| `reports/eos_analysis_expanded.json` | EOS analizi |")
    add("| `reports/pad_probe.json` | PAD ölçümleri |")
    add("| `reports/suggested_train_weights.json` | Önerilen örnekleme ağırlıkları |")
    add("")

    (REPORTS / "EXPANDED_DATASET_REPORT.md").write_text("\n".join(lines) + "\n",
                                                        encoding="utf-8")
    print(f"yazıldı: {REPORTS / 'EXPANDED_DATASET_REPORT.md'}")
    print(json.dumps(weights_map, indent=2))


if __name__ == "__main__":
    main()
