"""Turkish-aware tokenisation for keyword search."""

import re

TOKEN = re.compile(r"[a-zçğıöşü0-9]+")
STEM_LENGTH = 6
STOP_WORDS = frozenset(
    """
    acaba ama bir biri bu bunlar bunu çok da daha de diye en gibi hangi hem her için ile ise
    kadar ki kim mi mı mu mü nasıl ne neden nedir nelerdir nerede niçin niye o olan olarak
    olur onlar onu sonra şey şu tüm ve veya ya yani
    """.split()  # noqa: SIM905 - a word list is easier to read than quoted strings
)


def lowercase_turkish(text: str) -> str:
    """str.lower() turns 'I' into 'i' and 'İ' into two characters; Turkish needs ı and i."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    return text.replace("â", "a").replace("î", "i").replace("û", "u")


def tokenize(text: str) -> list[str]:
    """Split into words and cut them to a fixed length.

    Turkish adds suffixes to the end of words (hesap, hesabım, hesaplardan), so
    keeping the first letters is a simple and effective form of stemming.
    """
    words = TOKEN.findall(lowercase_turkish(text))
    return [word[:STEM_LENGTH] for word in words if word not in STOP_WORDS]
