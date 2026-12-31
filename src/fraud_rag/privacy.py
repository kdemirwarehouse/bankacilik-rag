"""Masks personal data before it is written to the logs."""

import re

# Masking is deliberately broad: hiding an unrelated number in a log is harmless,
# writing a real card number to a log is not.
PATTERNS = [
    ("[IBAN]", re.compile(r"\bTR\s?\d{2}(?:[\s-]?\d){22}\b", re.IGNORECASE)),
    ("[KART]", re.compile(r"(?<!\d)\d(?:[\s-]?\d){12,18}(?!\d)")),
    ("[TELEFON]", re.compile(r"(?<!\d)(?:\+?90[\s-]?|0)5\d{2}(?:[\s-]?\d){7}(?!\d)")),
    ("[TCKN]", re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")),
    ("[EPOSTA]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
]


def mask_personal_data(text: str) -> str:
    for label, pattern in PATTERNS:
        text = pattern.sub(label, text)
    return text
