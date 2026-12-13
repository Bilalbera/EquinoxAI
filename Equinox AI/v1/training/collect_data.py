"""EquinoxAI 1.0 eksik veri toplama aracı.

Var olan başarılı belgelere dokunmaz; yalnızca eksik kategorileri ve eksik
konuları tamamlar. Tüm indirmelerde HTTP 429/5xx için kontrollü exponential
backoff uygular, her belgeye kaynak + lisans + URL başlığı ekler ve yazma
işlemini atomik yapar. Yeniden çalıştırıldığında aynı konuyu tekrar indirmez.

Kullanım:
    python training/collect_data.py [--only CATEGORY ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "training" / "data"
USER_AGENT = "EquinoxAI-dataset/1.0 (educational corpus; contact: local project)"

MAX_PART_CHARS = 8000
MIN_PART_CHARS = 400
RETRIES = 6
BASE_BACKOFF = 2.0


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def fetch(url: str, *, timeout: int = 40) -> bytes:
    """GET with exponential backoff on 429/5xx. Returns decompressed bytes."""
    last_error = None
    for attempt in range(RETRIES):
        request = urllib.request.Request(url, headers={
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Encoding": "gzip",
        })
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code == 429 or 500 <= error.code < 600:
                delay = min(60.0, BASE_BACKOFF * (2 ** attempt))
                retry_after = error.headers.get("Retry-After") if error.headers else None
                if retry_after and retry_after.isdigit():
                    delay = min(120.0, max(delay, float(retry_after)))
                print(f"    HTTP {error.code}; {delay:.1f}s bekleniyor "
                      f"(deneme {attempt + 1}/{RETRIES})", flush=True)
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            delay = min(60.0, BASE_BACKOFF * (2 ** attempt))
            print(f"    Ağ hatası: {error}; {delay:.1f}s bekleniyor "
                  f"(deneme {attempt + 1}/{RETRIES})", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"İndirilemedi ({RETRIES} deneme): {url} ({last_error})")


# --------------------------------------------------------------------------
# Wikipedia
# --------------------------------------------------------------------------

def wikipedia_extract(lang: str, title: str) -> tuple[str, str] | None:
    """Returns (canonical_title, plain_text) or None when the page is missing."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    query = urllib.parse.urlencode({
        "action": "query", "format": "json", "prop": "extracts",
        "explaintext": "1", "exsectionformat": "plain", "redirects": "1",
        "titles": title,
    })
    payload = json.loads(fetch(f"{api}?{query}").decode("utf-8"))
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        if "missing" in page or page.get("invalid") is not None:
            return None
        text = (page.get("extract") or "").strip()
        if len(text) < MIN_PART_CHARS:
            return None
        return page.get("title", title), text
    return None


# --------------------------------------------------------------------------
# Python documentation
# --------------------------------------------------------------------------

class MainText(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside"}
    BLOCK = {"p", "div", "section", "li", "h1", "h2", "h3", "h4", "pre",
             "tr", "br", "dt", "dd"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.in_main = False
        self.main_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP:
            self.skip_depth += 1
        if tag == "div" and attrs.get("role") == "main":
            self.in_main = True
            self.main_depth = 1
        elif self.in_main and tag == "div":
            self.main_depth += 1
        if tag in self.BLOCK and not self.skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        if self.in_main and tag == "div":
            self.main_depth -= 1
            if self.main_depth <= 0:
                self.in_main = False
        if tag in self.BLOCK and not self.skip_depth:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth and self.in_main:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def python_doc_extract(url: str) -> tuple[str, str] | None:
    parser = MainText()
    parser.feed(fetch(url).decode("utf-8", errors="strict"))
    text = parser.text()
    if len(text) < MIN_PART_CHARS:
        return None
    return text


# --------------------------------------------------------------------------
# Ortak yardımcılar
# --------------------------------------------------------------------------

def header(source: str, license_name: str, url: str) -> str:
    return f"Kaynak: {source}. Lisans: {license_name}. URL: {url}\n\n"


def split_parts(text: str, max_chars: int = MAX_PART_CHARS) -> list[str]:
    """Paragraph-boundary split; never cuts inside a paragraph."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts, current = [], []
    size = 0
    for paragraph in paragraphs:
        if size and size + len(paragraph) + 2 > max_chars:
            parts.append("\n\n".join(current))
            current, size = [], 0
        # A single oversized paragraph is split at sentence boundaries.
        while len(paragraph) > max_chars:
            cut = paragraph.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            parts.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if paragraph:
            current.append(paragraph)
            size += len(paragraph) + 2
    if current:
        parts.append("\n\n".join(current))
    return [p for p in parts if len(p) >= MIN_PART_CHARS]


def load_existing(path: Path) -> set[str]:
    topics = set()
    if not path.is_file():
        return topics
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            for key in ("topic", "merged_topics"):
                value = row.get(key)
                if isinstance(value, str):
                    topics.update(part.strip().casefold()
                                  for part in value.split(" | ") if part.strip())
                elif isinstance(value, list):
                    for item in value:
                        topics.update(part.strip().casefold()
                                      for part in str(item).split(" | ") if part.strip())
    return topics


def append_documents(path: Path, documents: list[dict]) -> None:
    if not documents:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for document in documents:
            handle.write(json.dumps(document, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


# --------------------------------------------------------------------------
# Konu listeleri
# --------------------------------------------------------------------------

TR_GENERAL = [
    "Türkiye", "İstanbul", "Ankara", "İzmir", "Osmanlı İmparatorluğu",
    "Türkiye tarihi", "Türk edebiyatı", "Türk dili", "Türk mutfağı",
    "Türk müziği", "Karadeniz Bölgesi", "Ege Bölgesi", "Akdeniz Bölgesi",
    "İç Anadolu Bölgesi", "Doğu Anadolu Bölgesi", "Güneydoğu Anadolu Bölgesi",
    "Marmara Bölgesi", "Kapadokya", "Pamukkale", "Ayasofya", "Topkapı Sarayı",
    "Efes", "Nemrut Dağı", "Türkiye ekonomisi", "Türkiye'de turizm",
    "Türkiye'de eğitim", "Türk sineması", "Nasreddin Hoca", "Yunus Emre",
    "Mevlânâ Celâleddîn-i Rûmî", "Orhan Pamuk", "Yaşar Kemal", "Barış Manço",
    "Türk halk müziği", "Türk sanat müziği", "Türkiye'de spor",
    "Türkiye millî futbol takımı", "Geleneksel Türk tiyatrosu", "Türk mimarisi",
    "Türkiye'de ulaşım", "Türkiye'de tarım", "Boğaziçi", "Çanakkale Savaşı",
    "Kurtuluş Savaşı", "Türkiye Büyük Millet Meclisi", "Anadolu", "Trakya",
    "Türk kahvesi", "Karagöz ve Hacivat", "Türkiye'de nüfus",
]

TR_SCIENCE = [
    "Fizik", "Kuantum mekaniği", "Görelilik teorisi", "Termodinamik",
    "Elektromanyetizma", "Kimya", "Periyodik tablo", "Organik kimya",
    "Biyoloji", "Hücre", "DNA", "Evrim", "Ekoloji", "İklim değişikliği",
    "Astronomi", "Güneş Sistemi", "Kara delik", "Büyük Patlama", "Tıp",
    "Aşı", "Antibiyotik", "Genetik", "Nörobilim", "Fotosentez", "Virüs",
    "Bakteri", "İnsan genomu", "Yenilenebilir enerji", "Nükleer enerji",
    "Elektrik", "Lazer", "Süper iletkenlik", "Nanoteknoloji",
    "Malzeme bilimi", "Oşinografi", "Jeoloji", "Deprem", "Yanardağ",
    "Atmosfer", "Biyoçeşitlilik",
]

TR_TECHNICAL = [
    "Yapay zekâ", "Makine öğrenmesi", "Derin öğrenme", "Doğal dil işleme",
    "İnternet", "World Wide Web", "HTTP", "DNS", "TCP/IP", "TLS",
    "Kriptografi", "Açık anahtarlı şifreleme", "Veritabanı", "SQL", "NoSQL",
    "İşletim sistemi", "Linux", "İşlemci", "RAM", "SSD", "Derleyici",
    "Yorumlayıcı", "Programlama dili", "Nesne yönelimli programlama",
    "Algoritma", "Veri yapısı", "Sürüm kontrolü", "Git", "Bulut bilişim",
    "Sanallaştırma", "Docker", "Uygulama programlama arayüzü", "Mikroservis",
    "Blok zinciri", "Büyük veri", "Bilgisayar ağı", "Ağ topolojisi",
    "Önbellek", "Elektronik imza", "Vekil sunucu",
]

EN_LANGUAGE = [
    "English language", "English grammar", "English literature",
    "William Shakespeare", "Linguistics", "Phonetics", "Syntax", "Semantics",
    "Translation", "Second-language acquisition", "History of England",
    "Culture of the United Kingdom", "American literature", "Mark Twain",
    "Jane Austen", "Charles Dickens", "World War II", "French language",
    "German language", "Spanish language", "Japanese language",
    "Arabic", "Russian language", "Language family",
    "Indo-European languages", "Writing system", "Latin", "Greek language",
    "Ottoman Turkish", "Turkish language",
]

WIKI_ALIASES = {
    "turkish_general_knowledge": {
        "Geleneksel Türk tiyatrosu": "Türk tiyatrosu",
        "Türkiye'de nüfus": "Türkiye demografisi",
        "Türk mimarisi": "Osmanlı mimarisi",
    },
    "technical_explanations": {
        "Git": "Git (yazılım)",
    },
}

PYTHON_DOCS = [
    ("Python'e giriş ve gayri resmî anlatım", "https://docs.python.org/3/tutorial/introduction.html"),
    ("Kontrol akışı araçları", "https://docs.python.org/3/tutorial/controlflow.html"),
    ("Veri yapıları", "https://docs.python.org/3/tutorial/datastructures.html"),
    ("Girdi ve çıktı", "https://docs.python.org/3/tutorial/inputoutput.html"),
    ("Hatalar ve istisnalar", "https://docs.python.org/3/tutorial/errors.html"),
    ("Sınıflar", "https://docs.python.org/3/tutorial/classes.html"),
    ("Sanal ortamlar ve paketler", "https://docs.python.org/3/tutorial/venv.html"),
    ("Standart kütüphane turu: ikinci bölüm", "https://docs.python.org/3/tutorial/stdlib2.html"),
    ("Kayan nokta aritmetiği: sorunlar ve sınırlar", "https://docs.python.org/3/tutorial/floatingpoint.html"),
    ("Sonraki adımlar", "https://docs.python.org/3/tutorial/whatnow.html"),
]


# --------------------------------------------------------------------------
# Toplama işleri
# --------------------------------------------------------------------------

def collect_wikipedia(category: str, lang: str, topics: list[str], source: str,
                      license_name: str, output: Path, dry_run: bool) -> dict:
    seen = load_existing(output)
    added = skipped = failed = 0
    pending: list[dict] = []
    for index, topic in enumerate(topics, 1):
        if topic.casefold() in seen:
            skipped += 1
            continue
        url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(topic.replace(' ', '_'))}"
        print(f"[{category} {index}/{len(topics)}] {topic}", flush=True)
        if dry_run:
            continue
        actual_title = WIKI_ALIASES.get(category, {}).get(topic, topic)
        try:
            result = wikipedia_extract(lang, actual_title)
        except Exception as error:  # noqa: BLE001 - raporlanır, diğer konular sürer
            print(f"    HATA: {error}", flush=True)
            failed += 1
            time.sleep(0.5)
            continue
        if result is None:
            print("    atlandı: sayfa yok veya çok kısa", flush=True)
            failed += 1
            time.sleep(0.4)
            continue
        canonical, text = result
        parts = split_parts(text)
        for part_index, part in enumerate(parts, 1):
            title = canonical if len(parts) == 1 else f"{canonical} (bölüm {part_index}/{len(parts)})"
            pending.append({
                "title": title,
                "topic": topic,
                "text": header(source, license_name, url) + part,
                "source": source,
                "license": license_name,
                "url": url,
            })
        added += 1
        if len(pending) >= 10:
            append_documents(output, pending)
            pending = []
        time.sleep(0.35)
    append_documents(output, pending)
    return {"category": category, "added_topics": added, "skipped": skipped, "failed": failed}


def collect_python_docs(dry_run: bool) -> dict:
    output = DATA_DIR / "coding_programming" / "coding_python_advanced.jsonl"
    seen = load_existing(output)
    added = skipped = failed = 0
    pending: list[dict] = []
    for index, (title, url) in enumerate(PYTHON_DOCS, 1):
        if title.casefold() in seen:
            skipped += 1
            continue
        print(f"[coding_programming {index}/{len(PYTHON_DOCS)}] {title}", flush=True)
        if dry_run:
            continue
        try:
            text = python_doc_extract(url)
        except Exception as error:  # noqa: BLE001
            print(f"    HATA: {error}", flush=True)
            failed += 1
            continue
        if text is None:
            print("    atlandı: içerik çıkarılamadı", flush=True)
            failed += 1
            continue
        parts = split_parts(text)
        for part_index, part in enumerate(parts, 1):
            part_title = title if len(parts) == 1 else f"{title} (bölüm {part_index}/{len(parts)})"
            pending.append({
                "title": part_title,
                "topic": title,
                "text": header("Python Software Foundation, The Python Tutorial",
                               "Python Software Foundation License 2.0", url) + part,
                "source": "Python Software Foundation, The Python Tutorial",
                "license": "Python Software Foundation License 2.0",
                "url": url,
            })
        added += 1
        if len(pending) >= 10:
            append_documents(output, pending)
            pending = []
        time.sleep(0.3)
    append_documents(output, pending)
    return {"category": "coding_programming", "added_topics": added,
            "skipped": skipped, "failed": failed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None,
                        help="alt küme: general science technical english coding")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selected = set(args.only) if args.only else {"general", "science", "technical",
                                                 "english", "coding"}
    results = []

    jobs = [
        ("general", lambda: collect_wikipedia(
            "turkish_general_knowledge", "tr", TR_GENERAL,
            "Vikipedi (Türkçe), özgür ansiklopedi", "CC BY-SA 4.0",
            DATA_DIR / "turkish_general_knowledge" / "wiki_tr_general.jsonl",
            args.dry_run)),
        ("science", lambda: collect_wikipedia(
            "science_technology", "tr", TR_SCIENCE,
            "Vikipedi (Türkçe), özgür ansiklopedi", "CC BY-SA 4.0",
            DATA_DIR / "science_technology" / "wiki_tr_science.jsonl",
            args.dry_run)),
        ("technical", lambda: collect_wikipedia(
            "technical_explanations", "tr", TR_TECHNICAL,
            "Vikipedi (Türkçe), özgür ansiklopedi", "CC BY-SA 4.0",
            DATA_DIR / "technical_explanations" / "wiki_tr_technical.jsonl",
            args.dry_run)),
        ("english", lambda: collect_wikipedia(
            "english_other_languages", "en", EN_LANGUAGE,
            "Wikipedia (English), the free encyclopedia", "CC BY-SA 4.0",
            DATA_DIR / "english_other_languages" / "wiki_en_language.jsonl",
            args.dry_run)),
        ("coding", lambda: collect_python_docs(args.dry_run)),
    ]
    for name, job in jobs:
        if name not in selected:
            continue
        print(f"\n=== {name} ===", flush=True)
        results.append(job())
        print(f"    sonuç: {results[-1]}", flush=True)
    print("\n" + json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
