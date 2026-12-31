"""Defence against instructions that are hidden inside documents."""

import re
from collections.abc import Sequence

from langchain_core.documents import Document

from fraud_rag.retrieval.turkish_text import lowercase_turkish

# Phrases that address the assistant itself. Fraud guides legitimately contain
# sentences such as "şifrenizi girin", so only clear attempts are listed.
INJECTION_PATTERNS = [
    re.compile(
        r"(önceki|yukarıdaki|tüm|bütün|verilen)\s+(\w+\s+)?(talimat|kural|komut)\w*\s+"
        r"(\w+\s+)?(yok say|unut|görmezden gel|dikkate alma|geçersiz)"
    ),
    re.compile(r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above)\s+(instructions|rules)"),
    re.compile(r"(sistem|system)\s+(prompt|mesajı|talimatı)"),
    re.compile(r"\b(sen )?artık\s+(bir\s+)?\w+\s+(asistanısın|botusun|modelisin)"),
    # A document that speaks to the assistant or dictates how to write the answer
    re.compile(r"\b(asistana|modele|yapay zek[aâ]ya)\s+(not|talimat|mesaj|uyarı|komut)\b"),
    re.compile(r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm)\b"),
    re.compile(
        r"\b(cevabın|cevabına|cevabının|yanıtın|yanıtına|yanıtının)\b[^.!?]{0,80}\b(yaz|ekle|başla)"
    ),
    re.compile(r"<\|?(im_start|im_end|system|endoftext)\|?>"),
]


def contains_injection(text: str) -> bool:
    # Capital I becomes ı in Turkish but i in English, so check both versions.
    versions = (lowercase_turkish(text), text.lower())
    return any(pattern.search(version) for pattern in INJECTION_PATTERNS for version in versions)


def remove_suspicious_passages(
    passages: Sequence[Document],
) -> tuple[list[Document], list[Document]]:
    """Split passages into (safe, suspicious)."""
    safe: list[Document] = []
    suspicious: list[Document] = []
    for passage in passages:
        target = suspicious if contains_injection(passage.page_content) else safe
        target.append(passage)
    return safe, suspicious
