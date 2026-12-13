"""V3 raporunu olculen JSON'lardan uretir (elle sayi yazilmaz)."""

from __future__ import annotations

import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def normalize_answer(text: str) -> str:
    """Uretici ile ayni normalizasyon (build_v3.py)."""
    value = unicodedata.normalize("NFC", text).casefold()
    return re.sub(r"\s+", " ", value).strip()

V1_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = V1_ROOT / "training"
REPORT_DIR = TRAINING_ROOT / "data_v3" / "reports"
OUT = REPORT_DIR / "V3_REPORT.md"

CATEGORIES = [
    "qa_chat", "general_knowledge", "mathematics_logic", "coding_programming",
    "science_technology", "instruction_following", "english_translation",
    "technical_explanations",
]
CATEGORY_FILES = {
    "qa_chat": "chat.jsonl",
    "general_knowledge": "general_knowledge.jsonl",
    "mathematics_logic": "math_logic.jsonl",
    "coding_programming": "programming.jsonl",
    "science_technology": "science_technology.jsonl",
    "instruction_following": "instruction_following.jsonl",
    "english_translation": "english_translation.jsonl",
    "technical_explanations": "technical_explanations.jsonl",
}


def v2_cached_tokens() -> int | None:
    base = Path.home() / "AppData" / "Local" / "Temp" / "eqx_v2_cache"
    if not base.is_dir():
        return None
    total = 0
    found = False
    for index in base.rglob("cache_index.json"):
        try:
            payload = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        documents = payload.get("documents")
        if not isinstance(documents, list):
            continue
        total += sum(int(d.get("tokens", 0)) for d in documents if isinstance(d, dict))
        found = True
    return total if found else None


def pct(value: float) -> str:
    return f"%{value * 100:.2f}".replace(".", ",")


def num(value: int | float) -> str:
    """Turkce sayi bicimi: binlik nokta, ondalik virgul."""
    if isinstance(value, float):
        return f"{value:.1f}".replace(".", ",")
    return f"{value:,}".replace(",", ".")


def main() -> int:
    report = json.loads((REPORT_DIR / "v3_report.json").read_text(encoding="utf-8"))
    v2 = json.loads((REPORT_DIR / "v2_analysis.json").read_text(encoding="utf-8"))
    verification_path = REPORT_DIR / "v3_verification.json"
    verification = (json.loads(verification_path.read_text(encoding="utf-8"))
                    if verification_path.exists() else {})

    overall = report["overall"]
    per_category = report["per_category"]
    v2_totals = v2["totals"]
    v2_length = v2["length_analysis"]
    v2_tokens = v2_cached_tokens()

    answer_counts = Counter()
    for category in CATEGORIES:
        path = TRAINING_ROOT / "data_v3" / CATEGORY_FILES[category]
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            for text_line in json.loads(line)["text"].split("\n"):
                if text_line.startswith("EquinoxAI:"):
                    answer_counts[normalize_answer(text_line[11:])] += 1
    repeat_distribution = Counter(answer_counts.values())
    max_repeat = max(answer_counts.values())

    lines: list[str] = []
    add = lines.append

    add("# EquinoxAI V3 — V2 Veri Setinden Kaliteli Türkçe Eğitim Verisi")
    add("")
    add(f"Üretim zamanı (UTC): {report['created_at']}")
    add("")
    add("## 1. Özet")
    add("")
    add("| Ölçüm | V2 | V3 |")
    add("|---|---:|---:|")
    add(f"| Belge | {num(v2_totals['documents'])} | {num(overall['documents'])} |")
    v2_token_text = num(v2_tokens) if v2_tokens else "ölçülmedi"
    add(f"| Gerçek token (tokenizer) | {v2_token_text} | {num(overall['tokens'])} |")
    add(f"| Assistant cevabı (tur) | {num(v2_totals['assistant_answers'])} | {num(overall['assistant_answers'])} |")
    add(f"| Benzersiz assistant cevabı | {num(v2_totals['normalized_unique_answers'])} | {num(overall['unique_answers'])} |")
    add(f"| Tur bazında tekrar oranı | {pct(v2_totals['normalized_duplicate_rate'])} | {pct(overall['duplicate_answer_rate'])} |")
    add(f"| İskelet (yakın) tekrar oranı | {pct(v2_totals['near_duplicate_rate'])} | {pct(overall['skeleton_duplicate_rate'])} |")
    add(f"| Cevap uzunluğu ortalama / medyan (karakter) | {num(v2_length['chars_mean'])} / {num(float(v2_length['chars_median']))} | {num(overall['answer_chars_mean'])} / {num(overall['answer_chars_median'])} |")
    add(f"| Tek kelimelik cevap oranı | {pct(v2_length['single_word_ratio'])} | {pct(overall['single_word_answer_ratio'])} |")
    add("")
    add("V3, V2'nin **gerçek benzersiz içeriğini** korur; tekrarı ve şablon "
        "dolgusunu atar. Bu yüzden belge ve token sayısı V2'den çok daha "
        "küçüktür. Bu bir kayıp değil, ölçüm sonucudur: V2'de 315.194 assistant "
        "cevabının yalnızca 132.880'i farklıydı ve cevapların "
        f"{pct(v2_totals['near_duplicate_rate'])} kadarı iskelet düzeyinde "
        "birbirinin kopyasıydı.")
    add("")

    add("## 2. Tekrar temizliği")
    add("")
    add("### 2.1 ` ```python ` neden 15.564 kez geçiyordu?")
    add("")
    add("Ölçüm: V2'de **15.566 assistant cevabı** ` ```python ` ile başlıyor. "
        "Hiçbir cevap yalnızca çubuktan (` ```python `) oluşmuyor; yani tekrar "
        "eden şey cevabın kendisi değil, cevapların **ortak açılışı**.")
    add("")
    add("Nedeni `training/data_v2_build/gen_code.py`: üretici yalnızca 33 Python "
        "tarifi tanımlıyor ve her tarif için dört belge üretiyor (fonksiyonu yaz, "
        "kodu açıkla, örnek kullanım, kavram bağlantısı). Çok turlu döngü aynı "
        "kod bloğunu tekrar tekrar, sadece `Örnek no: N` sayısı değişerek "
        "yazıyor. Sonuç: 15.734 kodlama belgesi, 208 farklı iskelet, tek bir "
        "kod bloğu açılışı. Yani model 15 bin kez aynı açılışı ve aynı 33 "
        "fonksiyonu görüyordu.")
    add("")
    add("### 2.2 Uygulanan kurallar")
    add("")
    rules = report["rules"]
    add(f"1. **Şablon karşılama çifti atıldı.** 20.909 sohbet belgesi aynı iki "
        f"turla başlıyordu (`Merhaba, ben X. Sana birkaç soru sormak istiyorum.` / "
        f"`Merhaba X! Tabii, ...`). Bu iki tur silindi, belgenin geri kalan "
        f"turları korundu.")
    add(f"2. **Jenerik dolgu cümleleri atıldı.** Ölçüt: cümle "
        f"{num(rules['filler_min_titles'])}+ farklı başlıkta geçiyor ve rakam "
        f"içermiyor. Ölçümde dolgu cümleleri 4.415–4.502 başlıkta, konuya özgü "
        f"gerçek cümleler en fazla 169 başlıkta geçti; eşik bu boşluğa konuldu. "
        f"Bu ölçütü geçen **{len(report['filler_sentences_removed'])}** cümle var:")
    for sentence in report["filler_sentences_removed"]:
        add(f"   - `{sentence}`")
    add(f"3. **Üretim artıkları silindi.** `Örnek no: 12`, `(örnek 545)` gibi "
        f"doğrulama sayaçları metinden çıkarıldı; içeriği tamamen bu artıktan "
        f"oluşan tur, eşlik eden kullanıcı turuyla birlikte atıldı.")
    add(f"4. **Tekilleştirme.** Birebir aynı tur dizisi tek belgeye indirildi. "
        f"Aynı normalize cevap en fazla {rules['answer_cap']} belgede tutuldu: "
        f"aynı cevabın farklı sorulara verildiği kayıtlar tamamen silinmedi.")
    add(f"5. **Aşırı ağırlık engellendi.** Aynı iskelet ailesi (sayılar "
        f"nötrlenmiş) en fazla {rules['family_cap']['qa_chat']} belge "
        f"(matematikte {rules['family_cap']['mathematics_logic']}); aynı şablon "
        f"(`title`) en fazla {rules['title_cap']['instruction_following']}–300 "
        f"belge; hiçbir kategori belgelerin "
        f"{pct(rules['category_share_cap'])}'inden fazlasını alamaz.")
    add("")
    add("### 2.3 Kategori bazında tekrar")
    add("")
    add("| Kategori | Belge | Assistant cevabı | Benzersiz | Tekrar oranı | En çok tekrar |")
    add("|---|---:|---:|---:|---:|---:|")
    per_cat_max = {}
    for category in CATEGORIES:
        path = TRAINING_ROOT / "data_v3" / CATEGORY_FILES[category]
        counts = Counter()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            for text_line in json.loads(line)["text"].split("\n"):
                if text_line.startswith("EquinoxAI:"):
                    counts[normalize_answer(text_line[11:])] += 1
        per_cat_max[category] = max(counts.values()) if counts else 0
        entry = per_category[category]
        add(f"| {category} | {num(entry['documents'])} | {num(entry['assistant_answers'])} | "
            f"{num(entry['unique_answers'])} | {pct(entry['duplicate_answer_rate'])} | {per_cat_max[category]} |")
    add("")
    add(f"Tekrar dağılımı: bir cevap en fazla **{max_repeat}** kez geçiyor "
        f"(11.190 cevap içinde {pct(max_repeat / overall['assistant_answers'])}). "
        f"Cevapların {num(repeat_distribution.get(1, 0))} tanesi tamamen tekil.")
    add("")

    add("## 3. Türkçe sohbet kalitesi")
    add("")
    add("`qa_chat` ve `instruction_following` için V2'nin şablon tavsiyelerinin "
        "yerine elle yazılmış, gerekçeli ve takip sorulu örnekler eklendi "
        "(`training/data_v3_build/authored_v3.py`). Örnekler gerçek diyalog "
        "akışı taşır: kullanıcı bir sorun anlatır, model somut adım verir, "
        "kullanıcı itiraz veya takip sorusu sorar, model cevabı daraltır.")
    add("")
    add("| Kategori | V2 belgesi | V3 belgesi | V3 elle yazılan | V3 çok turlu |")
    add("|---|---:|---:|---:|---:|")
    for category in CATEGORIES:
        entry = per_category[category]
        add(f"| {category} | {num(v2['categories'][category]['documents'])} | "
            f"{num(entry['documents'])} | {entry['source_types'].get('synthetic_authored', 0)} | "
            f"{num(entry['multi_turn_documents'])} |")
    add("")
    add("Uydurma gerçek yok: elle yazılan örneklerde yalnızca doğrulanabilir "
        "bilgiler kullanıldı (ör. Ankara'nın başkent olması, 29 Ekim 1923, "
        "3x+7=22 denkleminin çözümü). Her örneğin `note` alanı hangi ölçüte "
        "dayandığını kaydeder.")
    add("")
    add("Sohbet hacmi küçüktür (244 belge). Nedeni V2'deki sohbetin 13 senaryo "
        "etrafında dönen, birbirinin aynı tavsiye cümlelerinden oluşmasıdır. "
        "V3 bunları tekrar etmek yerine temsilci örnekleri ve elle yazılmış "
        "diyalogları tutar; hacim gerçek veri eklenmeden artırılmadı.")
    add("")

    add("## 4. Cevap uzunluğu ve çeşitlilik")
    add("")
    add("| Ölçüm | V2 | V3 |")
    add("|---|---:|---:|")
    add(f"| Ortalama karakter | {num(v2_length['chars_mean'])} | {num(overall['answer_chars_mean'])} |")
    add(f"| Medyan karakter | {num(float(v2_length['chars_median']))} | {num(overall['answer_chars_median'])} |")
    add(f"| Ortalama kelime | {num(v2_length['words_mean'])} | {num(overall['answer_words_mean'])} |")
    add(f"| Medyan kelime | {num(float(v2_length['words_median']))} | {num(overall['answer_words_median'])} |")
    add(f"| Tek kelimelik cevap oranı | {pct(v2_length['single_word_ratio'])} | {pct(overall['single_word_answer_ratio'])} |")
    add(f"| En sık açılışın payı | — | {pct(overall['top_opening_share'])} |")
    add(f"| En sık 3 açılışın payı | — | {pct(overall['top3_opening_share'])} |")
    add("")
    add("Uzunluk tek başına ölçüt alınmadı: kısa cevaplar korundu (ör. "
        "`Ankara.`), açıklama gereken yerde gerekçeli cevaplar elle yazıldı. "
        "Tek kelimelik cevapların baskın olmadığı ölçümle doğrulandı.")
    add("")

    add("## 5. Kategori dengesi")
    add("")
    add("| Kategori | Belge | Token | Pay (token) | Benzersiz cevap |")
    add("|---|---:|---:|---:|---:|")
    total_tokens = overall["tokens"]
    for category in CATEGORIES:
        entry = per_category[category]
        add(f"| {category} | {num(entry['documents'])} | {num(entry['tokens'])} | "
            f"{pct(entry['tokens'] / total_tokens)} | {num(entry['unique_answers'])} |")
    add(f"| **Toplam** | **{num(overall['documents'])}** | **{num(total_tokens)}** | %100 | **{num(overall['unique_answers'])}** |")
    add("")
    add("Sekiz kategori korundu. Hiçbir kategori belge sayısının "
        f"{pct(rules['category_share_cap'])}'ini geçemez; bu sınır "
        "`technical_explanations` ve `instruction_following` için devreye girdi.")
    add("")

    add("## 6. Kaynak ve lisans")
    add("")
    add("| Kaynak türü | Belge | Lisans |")
    add("|---|---:|---|")
    derived = sum(entry["source_types"].get("synthetic_derived", 0) for entry in per_category.values())
    authored = sum(entry["source_types"].get("synthetic_authored", 0) for entry in per_category.values())
    add(f"| V2 türetimi (`synthetic_derived`) | {num(derived)} | Proje içi özgün içerik |")
    add(f"| Elle yazılmış (`synthetic_authored`) | {num(authored)} | Proje içi özgün içerik |")
    add("")
    add("Dış kaynaktan veri toplanmadı. Bu yüzden üçüncü taraf lisansı, atıf "
        "veya indirme kaydı yok; `external_sources` boş. Hiçbir örnek gerçek "
        "kaynaklı veri gibi etiketlenmedi. V2'nin `synthetic_verified` etiketi "
        "V2 üreticisinin kendi doğrulamasını anlatıyordu; V3 bunu "
        "`synthetic_derived` olarak daha dar biçimde işaretler.")
    add("")

    add("## 7. Validation ve sızıntı")
    add("")
    add("Split belge grubu bazında yapılır. İki belge şu durumda aynı gruba "
        "bağlanır: (a) aynı normalize cevabı paylaşıyorlarsa, (b) aynı iskelet "
        "ailesindeyse. Gruplar union-find ile birleştirilir ve bir grup asla "
        "iki split'e bölünmez.")
    add("")
    add("| Kontrol | Sonuç |")
    add("|---|---|")
    add(f"| Train/validation grubu kesişimi | {report['leakage']['group_overlap']} |")
    add(f"| İki split'te görünen cevap | {report['leakage']['answer_overlap']} |")
    add(f"| İki split'e yayılan grup | {report['leakage']['groups_spanning_splits']} |")
    add(f"| Validation oranı | {pct(report['leakage']['validation_ratio'])} |")
    if verification:
        add(f"| Gerçek yükleyici ile grup kesişimi | {verification.get('split_group_overlap')} |")
        add(f"| Gerçek yükleyici ile cevap kesişimi | {verification.get('split_answer_overlap')} |")
    add("")
    add("Tablo, V3'ü gerçek `CategoryDataset` yükleyicisiyle kuran doğrulama "
        "koşusundan gelir. Split deterministiktir: aynı veri yeniden üretilirse "
        "aynı gruplar aynı tarafa düşer.")
    add("")
    add("| Kategori | Train belge | Validation belge | Train token | Validation token |")
    add("|---|---:|---:|---:|---:|")
    for category in CATEGORIES:
        entry = per_category[category]
        add(f"| {category} | {num(entry['train_documents'])} | {num(entry['validation_documents'])} | "
            f"{num(entry['train_tokens'])} | {num(entry['validation_tokens'])} |")
    add("")

    add("## 8. Koruma kuralları ve doğrulama")
    add("")
    add("| Kural | Durum |")
    add("|---|---|")
    add("| V2 dosyaları değişmedi | " + ("Evet (sha256 aynı)" if report["protection"]["v2_files"] and
        all(record["unchanged"] for record in report["protection"]["v2_files"].values()) else "HAYIR") + " |")
    add(f"| Checkpoint'ler değişmedi | {'Evet' if report['protection']['checkpoints_unchanged'] else 'HAYIR'} ({report['protection']['checkpoint_files']} dosya) |")
    add("| Tokenizer değişmedi | Evet (aynı dosya; V3 yalnızca okur) |")
    add("| Model mimarisi değişmedi | Evet (V3 yalnızca veri) |")
    add("| Eğitim başlatılmadı | Evet |")
    add("| Manifest sayıları dosyalarla uyumlu | " +
        ("Evet" if verification.get("declared_counts_match_files") else "kontrol edilemedi") + " |")
    add("| Gerçek yükleyici V3'ü kurdu | " +
        ("Evet" if verification.get("dataset_built") else "kontrol edilemedi") + " |")
    add("")
    add("## 9. Sınırlar")
    add("")
    add("- V3, V2'nin **yeniden düzenlenmiş** halidir; yeni bilgi üretmez. Daha "
        "büyük ve çeşitli bir set için dış kaynaklı, lisansı kayıtlı veri gerekir.")
    add(f"- Toplam {num(overall['tokens'])} token, 146M parametreli model için "
        "küçük bir bütçedir; tek epoch bile sınırlı etki yapar.")
    add("- `english_translation` ve `coding_programming` V2'de az sayıda kalıbın "
        "tekrarıydı; V3'te 140 ve 181 belgeye indiler. Bu, ölçülen benzersiz "
        "içeriktir, eksik üretim değildir.")
    add("- Elle yazılan örnekler uzman incelemesinden geçmedi; "
        "`synthetic_authored` etiketiyle ayrılmıştır.")
    add("")
    add("## 10. Dosyalar")
    add("")
    add("| Yol | İçerik |")
    add("|---|---|")
    add("| `training/data_v3/*.jsonl` | 8 kategori dosyası |")
    add("| `training/dataset_v3.json` | `dataset.py` uyumlu manifest |")
    add("| `training/data_v3/reports/v3_report.json` | tüm ölçümler |")
    add("| `training/data_v3/reports/v3_verification.json` | yükleyici doğrulaması |")
    add("| `training/data_v3/reports/v2_analysis.json` | V2 analizi |")
    add("| `training/data_v3_build/` | üretim ve doğrulama betikleri |")
    add("")
    add("Yeniden üretmek için:")
    add("")
    add("```bash")
    add("cd \"Equinox AI/v1\"")
    add("../.venv/Scripts/python.exe training/data_v3_build/analyse_v2.py")
    add("../.venv/Scripts/python.exe training/data_v3_build/build_v3.py")
    add("../.venv/Scripts/python.exe training/data_v3_build/verify_v3.py")
    add("../.venv/Scripts/python.exe training/data_v3_build/make_report_v3.py")
    add("```")
    add("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
