"""Turns raw extracted text into clean paragraphs."""

import re
from collections import Counter
from collections.abc import Sequence

# PDF fonts often map Turkish letters to their Romanian look-alikes.
CHARACTER_FIXES = str.maketrans(
    {"ș": "ş", "Ș": "Ş", "ț": "t", "Ț": "T", "\u00a0": " ", "\u200b": None, "\u00ad": None}
)
# PDFium marks a hyphen at the end of a line with U+FFFE (or U+0002).
BROKEN_WORD = re.compile(r"[\ufffe\u0002]\s*")
HYPHENATED_WORD = re.compile(r"(?<=[a-zçğıöşü])-\n(?=[a-zçğıöşü])")
CONTENTS_LINE = re.compile(r"\.{5,}|(?:\. ){5,}")
PAGE_NUMBER = re.compile(r"^\W*\d{1,3}\W*$")

HEADING_PATTERNS = [
    re.compile(r"^(MADDE|Madde|GEÇİCİ MADDE)\s+\d+"),
    re.compile(r"^(BÖLÜM|KISIM)\b|\b(BÖLÜM|KISIM)$"),
    re.compile(r"^[A-ZÇĞİÖŞÜ]\)\s+[A-ZÇĞİÖŞÜ]"),
    re.compile(r"^\d{1,2}(\.\d{1,2}){0,3}[.)]?\s+[A-ZÇĞİÖŞÜ][^.;:]{3,90}[^.;:,]$"),
    re.compile(r"^[A-ZÇĞİÖŞÜ][^.;:!]{8,80}\?$"),
]
LIST_ITEM = re.compile(r"^([•▪‣*–-]|[a-zçğıöşü]\)|\(\d+\)|\d{1,2}[.)])\s*")
SENTENCE_END = re.compile(r"[.!?:;…”\"]$")
MAX_HEADING_LENGTH = 110
MIN_REPETITIONS = 3


def fix_characters(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(CHARACTER_FIXES)
    text = BROKEN_WORD.sub("", text)
    return HYPHENATED_WORD.sub("", text)


def _line_key(line: str) -> str:
    """Page numbers differ between otherwise identical headers, so drop digits."""
    return re.sub(r"\d+", "", line).strip().casefold()


def find_repeated_lines(pages: Sequence[str], min_share: float = 0.25) -> set[str]:
    """Lines that occur on many pages are running headers or footers."""
    counts = Counter(key for page in pages for key in {_line_key(x) for x in page.split("\n")})
    threshold = max(MIN_REPETITIONS, len(pages) * min_share)
    return {key for key, count in counts.items() if key and count >= threshold}


def is_heading(line: str) -> bool:
    line = line.strip()
    if not 4 <= len(line) <= MAX_HEADING_LENGTH:
        return False
    if any(pattern.search(line) for pattern in HEADING_PATTERNS):
        return True
    letters = [character for character in line if character.isalpha()]
    return len(letters) >= 6 and all(character.isupper() for character in letters)


def merge_wrapped_lines(lines: Sequence[str]) -> str:
    """Join lines that belong to one sentence; keep headings and list items apart."""
    paragraphs: list[str] = []
    can_continue = False
    for line in lines:
        heading = is_heading(line)
        if can_continue and not heading and not LIST_ITEM.match(line):
            paragraphs[-1] += f" {line}"
        else:
            paragraphs.append(line)
        can_continue = not heading and not SENTENCE_END.search(line)
    return "\n".join(paragraphs)


def clean_pages(pages: Sequence[str]) -> list[str]:
    """Clean all pages of one document. The number of pages does not change."""
    fixed = [fix_characters(page) for page in pages]
    repeated = find_repeated_lines(fixed)
    cleaned = []
    for page in fixed:
        lines = [re.sub(r"\s+", " ", line).strip() for line in page.split("\n")]
        kept = [
            line
            for line in lines
            if line
            and _line_key(line) not in repeated
            and not CONTENTS_LINE.search(line)
            and not PAGE_NUMBER.match(line)
        ]
        cleaned.append(merge_wrapped_lines(kept))
    return cleaned
