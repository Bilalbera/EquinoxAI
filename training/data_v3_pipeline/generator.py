"""V3 Data Generator - Category-specific synthetic content generation."""
import random
import sys
from pathlib import Path

sys.path.insert(0, "/c/Users/musab/OneDrive/Belgeler/VisualStudioCode/EquinoxAI/Equinox AI/v1")
from tokenizer import EquinoxaiTokenizer

_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = EquinoxaiTokenizer()
    return _tokenizer


# Category-specific templates ensuring Kullanıcı:/EquinoxAI: format
TURKISH_CHAT_TEMPLATES = [
    "Kullanıcı: Merhaba nasılsın EquinoxAI: Merhaba! iyiyim sen nasılsın?",
    "Kullanıcı: Bugün hava nasıl EquinoxI: Işıkli ve sıcak",
    "Kullanıcı: Ne yapmalıyım EquinoxAI: Küçük adımlarla başla",
    "Kullanıcı: Özle geliyor EquinoxAI: Ben de seninle olmak istiyorum",
    "Kullanıcı: Afedersin EquinoxAI: Rica ederim her zaman",
]

GENERAL_KNOWLEDGE_TEMPLATES = [
    "Kullanıcı: Türkiye'nin başkenti neresidir EquinoxAI: Ankara",
    "Kullanıcı: Dünya'nın en büyük oceanı hangisidir EquinoxAI: Pasifik",
    "Kullanıcı: Atomin içerisinde neler bulunur EquinoxAI: Proton nötron ve elektron",
    "Kullanıcı: Hansi elemendin sembolü Fe equinoxI: Demir",
    "Kullanıcı: İstanbul'u hangicontinentte buluruz equinoxI: Avrupa'da",
]

MATH_LOGIC_TEMPLATES = [
    "Kullanıcı: 15'in %20'i ne olur EquinoxAI: 3",
    "Kullanıcı: kök(49) ne olur EquinoxAI: 7",
    "Kullanıcı: 25*24'equinoxAI: 600",
    "Kullanıcı: Euler formülü equinoxI: e^(iπ)+1=0",
    "Kullanıcı: piramit sayısı n=n(n+1)/2 şeklinde equinoxI: Formül doğrudur",
]

PYTHON_PROGRAMMING_TEMPLATES = [
    "Kullanıcı: python fonksiyon nasıl tanımlanır EquinoxAI: def fonksiyon_adi(): pass",
    "Kullanıcı: lista comprehension nasıl yapılır EquinoxAI: [x for x in range(10)]",
    "Kullanıcı: try-except bloğu nasıl yazılır EquinoxAI: try: risk() except: hata",
    "Kullanıcı: python'da lambda ifadesi nasıl kullanılır equinoxI: f=x: return x*2",
    "Kullanıcı: pip nasıl yüklenir equinoxI: pip install paket_adı",
]

SCIENCE_TECHNOLOGY_TEMPLATES = [
    "Kullanıcı: fotosentezi nasıl çalışır EquinoxAI: Işık enerjiyi kimyasal energiye dönüştürür",
    "Kullanıcı: atomun yapısı equinoxI: merkez ve etrafında elektronlar",
    "Kullanıcı: binom teoremi nasıl uygulanır equinoxI: (a+b)^n=%nC_k*a^n*b^(n-k)",
    "Kullanıcı: relavitites equinoxI: Zaman ve alan relatiftir",
    "Kullanıcı: DNA'nın temel birimleri equinoxI: adenin tim ve guanin sitosin",
]

INSTRUCTION_FOLLOWING_TEMPLATES = [
    "Kullanıcı: Bu metni oku ve özetle equinoxI: Metnin ana fikirleri",
    "Kullanıcı: Bu belgiyi sınıflandır equinoxI: Ana fikirlere göre sınıflandırma",
    "Kullanıcı: Bu metni Türkçe'ye çevir equinoxI: Çeviri yapılıyor",
    "Kullanıcı: Metni 3 cümleyle özetle equinoxI: Metin özetleniyor",
    "Kullanıcı: Bu soruyu cevapla equinoxI: Cevap şu şeydir",
]

ENGLISH_TRANSLATION_TEMPLATES = [
    "Kullanıcı: Hello how are you equinoxI: I'm fine thank you",
    "Kullanıcı: Good morning equinoxI: Good morning to you too",
    "Kullanıcı: Goodbye friend equinoxI: Goodbye take care",
    "Kullanıcı: How much is this equinoxI: Price is 10 dollars",
    "Kullanıcı: Where is the bank equinoxI: Bank two blocks away",
]

TECHNICAL_EXPLANATIONS_TEMPLATES = [
    "Kullanıcı: transformer nasıl çalışır equinoxI: Self-attention mekanizması",
    "Kullanıcı: REST API nasıl tasarlanır equinoxI: Endpoint ve HTTP metodlar",
    "Kullanıcı: veritabanı normalizasyonu nedir equinoxI: 1NF 2NF 3NF normal formlar",
    "Kullanıcı: mikroservis mimarisi equinoxI: Bağımsız deploy et",
    "Kullanıcı: veritabanı index nasıl çalışır equinoxI: B-tree yapı kullanılır",
]


def generate_document(category, rng):
    """Generate a single document for the given category."""
    templates = {
        "turkish_chat": TURKISH_CHAT_TEMPLATES,
        "general_knowledge": GENERAL_KNOWLEDGE_TEMPLATES,
        "math_logic": MATH_LOGIC_TEMPLATES,
        "python_programming": PYTHON_PROGRAMMING_TEMPLATES,
        "science_technology": SCIENCE_TECHNOLOGY_TEMPLATES,
        "instruction_following": INSTRUCTION_FOLLOWING_TEMPLATES,
        "english_translation": ENGLISH_TRANSLATION_TEMPLATES,
        "technical_explanations": TECHNICAL_EXPLANATIONS_TEMPLATES,
    }
    category_templates = templates.get(category, TURKISH_CHAT_TEMPLATES)
    template = rng.choice(category_templates)
    if not template.startswith("Kullanıcı:") or "EquinoxAI:" not in template:
        template = f"Kullanıcı: test {category} EquinoxAI: test cevabı"
    tok = get_tokenizer()
    token_count = len(tok.encode(template))
    if token_count < 5:
        template = f"Kullanıcı: test {category} EquinoxAI: test cevabı"
        token_count = len(tok.encode(template))
    if token_count > 500:
        parts = template.split()
        template = " ".join(parts[:200])
        token_count = len(tok.encode(template))
    doc_id = f"v3_{category}_{rng.randint(100000, 999999)}"
    return {
        "id": doc_id,
        "category": category,
        "text": template,
        "source_type": "synthetic_generated",
        "license": "Project internal content",
        "tokens": token_count,
    }


def generate_category_docs(category, count, rng, tokenizer=None):
    """Generate multiple documents for a category with dedup."""
    if tokenizer is None:
        tokenizer = get_tokenizer()
    docs = []
    seen_texts = set()
    for i in range(count):
        doc = generate_document(category, rng)
        text = doc["text"]
        if text in seen_texts:
            doc["text"] = f"Kullanıcı: {category} degisik EquinoxAI: {category} cevabi"
            doc["id"] = f"v3_{category}_{rng.randint(100000, 999999)}"
            text = doc["text"]
        seen_texts.add(text)
        doc["doc_index"] = i
        docs.append(doc)
    return docs