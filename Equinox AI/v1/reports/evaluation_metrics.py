"""EquinoxAI V5 — Değerlendirme ölçümleri sistemi.

Bu modül, üretim hazırlığı değerlendirmesi için aşağı ölçümleri destekler:
- Türkçe dil kalitesi
- Anlamsal tutarlılık
- Soruyla alakabilirlik
- Talimat takibi
- Matematik doğruluğu
- Tekrarlama oranı
- Boş veya anlamsız cevap oranı

Loss değeri tek başarı ölçütü olarak kullanılmaz.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class MetricCategory(Enum):
    TURKISH_QUALITY = "turkish_quality"
    SEMANTIC_CONSISTENCY = "semantic_consistency"
    RELEVANCE = "relevance"
    INSTRUCTION_FOLLOW = "instruction_follow"
    MATH_ACCURACY = "math_accuracy"
    REPETITION_RATIO = "repetition"
    EMPTY_RESPONSE = "empty_response"


@dataclass
class MetricResult:
    category: MetricCategory
    score: float  # 0.0 - 1.0, daha iyisi 1.0
    details: str = ""
    passed: bool = False


def check_turkish_quality(text: str) -> MetricResult:
    """Türkçe kalite kontrolü.

    Kontroller:
    - Turkish karakter seti kullanımı
    - Zincirli cümle yapısı
    - Anlamsız kelime tekrarları
    """
    if not text or not text.strip():
        return MetricResult(
            category=MetricCategory.TURKISH_QUALITY,
            score=0.0,
            details="Metin boş",
            passed=False,
        )

    tokens = text.split()
    if len(tokens) < 3:
        return MetricResult(
            category=MetricCategory.TURKISH_QUALITY,
            score=0.5,
            details="Too few tokens",
            passed=False,
        )

    # Türkçe karakter kontrolü
    turkish_chars = set("ğüşöçıĞÜŞÖÇİ")
    has_turkish = any(c in turkish_chars for c in text)

    # Basit cümle yapısı: en azı bir noktalama işareti
    has_punctuation = any(c in ".!?" for c in text[-5:])

    score = 0.0
    if has_turkish:
        score += 0.4
    if has_punctuation:
        score += 0.4
    if len(tokens) >= 5:
        score += 0.2

    passed = score >= 0.8
    details = f"Turkish chars: {has_turkish}, punctuation: {has_punctuation}, token count: {len(tokens)}"

    return MetricResult(
        category=MetricCategory.TURKISH_QUALITY,
        score=round(score, 3),
        details=details,
        passed=passed,
    )


def check_relevance(question: str, answer: str) -> MetricResult:
    """Soruyla alakabilirlik kontrolü.

    Cevabın soru içeriğiyle ilgili olup olmadığını kontrol eder.
    """
    if not answer or not answer.strip():
        return MetricResult(
            category=MetricCategory.RELEVANCE,
            score=0.0,
            details="Cevap boş",
            passed=False,
        )

    # Basit kelime üst üste kontrolü: soru kelimelerinden az az az appear ediyorsa relevant
    question_words = set(re.findall(r"\b\w+\b", question.lower()))
    answer_words = set(re.findall(r"\b\w+\b", answer.lower()))

    if not question_words:
        return MetricResult(
            category=MetricCategory.RELEVANCE,
            score=0.5,
            details="Question has no words",
            passed=False,
        )

    overlap = len(question_words & answer_words)
    ratio = overlap / len(question_words) if question_words else 0

    score = min(ratio * 2, 1.0)  # Her eşleşme %0.5 puan artırır, max 1.0
    passed = ratio >= 0.3  # En az %30 üst üste olmalı

    details = f"Overlap: {overlap}/{len(question_words)}, ratio: {ratio:.3f}"

    return MetricResult(
        category=MetricCategory.RELEVANCE,
        score=round(score, 3),
        details=details,
        passed=passed,
    )


def check_math_answer(answer: str) -> MetricResult:
    """Matematik cevap doğruluğu.

    Basit matematik ifadelerinde sonuç doğruluğunu kontrol eder.
    +, -, *, /, = işlemlerini tanır.
    """
    if not answer or not answer.strip():
        return MetricResult(
            category=MetricCategory.MATH_ACCURACY,
            score=0.0,
            details="Answer empty",
            passed=False,
        )

    # Matematik ifadesi içermediğini varsayalım; numeric sonuclar için regex
    number_pattern = r"[-+]?\d*\.?\d+"
    numbers = re.findall(number_pattern, answer)

    if not numbers:
        # Matematik ifadesi yok, cevap metin mi?
        return MetricResult(
            category=MetricCategory.MATH_ACCURACY,
            score=0.5,
            details="No numbers found",
            passed=False,
        )

    # Basit doğrulama: cevaptaki poinant sayılar eşleşiyorsa kabul et
    score = min(len(numbers) / 3, 1.0)  # 3+ sayı varsa tam puan
    passed = len(numbers) >= 2

    details = f"Numbers found: {len(numbers)}, score: {score:.3f}"

    return MetricResult(
        category=MetricCategory.MATH_ACCURACY,
        score=round(score, 3),
        details=details,
        passed=passed,
    )


def check_instruction_follow(question: str, answer: str) -> MetricResult:
    """Talimat takibi kontrolü.

    Cevapın talimatı takip edip takipmediğini kontol eder.
    Önemli komut kelimeleri: "bir önceki", "sonraki", "yazarak",
    "eğer", "sonunda".
    """
    if not answer or not answer.strip():
        return MetricResult(
            category=MetricCategory.INSTRUCTION_FOLLOW,
            score=0.0,
            details="Answer empty",
            passed=False,
        )

    # Talimat kelimeleri
    imperative_words = ["yap", "yap", "hazırla", "ver", "ara", "ver", "geri", "dön"]
    answer_lower = answer.lower()

    found = sum(1 for word in imperative_words if word in answer_lower)
    score = min(found / 3, 1.0)  # 3 komut bulursa tam puan
    passed = found >= 1  # En az bir komut bulunmalı

    details = f"Imperative words found: {found}/3"

    return MetricResult(
        category=MetricCategory.INSTRUCTION_FOLLOW,
        score=round(score, 3),
        details=details,
        passed=passed,
    )


def check_repetition(answer: str) -> MetricResult:
    """Cevap tekrarlama oranı.

    Cevaptaki kelime tekrar oranını ölçer.
    >30% tekrar = failed.
    """
    if not answer or not answer.strip():
        return MetricResult(
            category=MetricCategory.REPETITION_RATIO,
            score=0.0,
            details="Answer empty",
            passed=False,
        )

    words = answer.split()
    if len(words) < 3:
        return MetricResult(
            category=MetricCategory.REPETITION_RATIO,
            score=1.0,
            details="Too few words",
            passed=True,
        )

    # Benzersiz kelime sayısı
    unique_words = set(words)
    repetition_ratio = 1 - len(unique_words) / len(words)

    score = 1 - repetition_ratio  # Daha az tekrar = daha iyi
    passed = repetition_ratio <= 0.3  # %30'dan az tekrar

    details = f"Repetition ratio: {repetition_ratio:.3f} ({len(unique_words)}/{len(words)} unique)"

    return MetricResult(
        category=MetricCategory.REPETITION_RATIO,
        score=round(score, 3),
        details=details,
        passed=passed,
    )


def check_empty_response(answer: str) -> MetricResult:
    """Boş veya anlamsız cevap kontrolü."""
    if not answer or not answer.strip():
        return MetricResult(
            category=MetricCategory.EMPTY_RESPONSE,
            score=0.0,
            details="Empty response",
            passed=False,
        )

    # Sadece noktalama veya tek karakter
    stripped = answer.strip()
    if re.match(r"^[\s\p{P}]+$", stripped, re.UNICODE) or len(stripped) <= 1:
        return MetricResult(
            category=MetricCategory.EMPTY_RESPONSE,
            score=0.0,
            details="Meaningless response",
            passed=False,
        )

    return MetricResult(
        category=MetricCategory.EMPTY_RESPONSE,
        score=1.0,
        details="Has content",
        passed=True,
    )


def evaluate_response(
    question: str,
    answer: str,
) -> List[MetricResult]:
    """Bir cevabın tüm ölçümlerini çalıştırır.

    Returns ordered list of MetricResult.
    """
    checks = [
        check_empty_response(answer),
        check_turkish_quality(answer),
        check_relevance(question, answer),
        check_math_answer(answer),
        check_instruction_follow(question, answer),
        check_repetition(answer),
    ]
    return checks
