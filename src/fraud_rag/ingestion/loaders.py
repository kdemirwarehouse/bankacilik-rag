"""Reads PDF and HTML files into clean text, one entry per page."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from bs4 import BeautifulSoup, Tag

from fraud_rag.ingestion.cleaning import clean_pages
from fraud_rag.ingestion.sources import Source

BLOCK_TAGS = ["p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "div"]
NOISE_TAGS = ["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]


class EmptyDocumentError(Exception):
    """The file has no readable text, for example a scanned PDF without OCR."""


@dataclass(frozen=True)
class LoadedDocument:
    source: Source
    content_hash: str
    pages: list[str]
    has_page_numbers: bool


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pdf_pages(path: Path) -> list[str]:
    pdf = pdfium.PdfDocument(path)
    try:
        return [page.get_textpage().get_text_range() for page in pdf]
    finally:
        pdf.close()


def read_html_text(path: Path, content_selector: str | None) -> str:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    root: Tag | None = soup.select_one(content_selector) if content_selector else soup.body
    if root is None:
        raise EmptyDocumentError(f"{path.name}: nothing matches '{content_selector}'")
    for tag in root(NOISE_TAGS):
        tag.decompose()
    # Line breaks in the HTML source have no meaning, only block elements do.
    for string in root.find_all(string=True):
        string.replace_with(" ".join(f" {string} ".split("\n")))
    for tag in root(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.append("\n")
    return root.get_text()


def load_document(source: Source, raw_dir: Path) -> LoadedDocument:
    path = source.file_path(raw_dir)
    if source.format == "pdf":
        raw_pages = read_pdf_pages(path)
    else:
        raw_pages = [read_html_text(path, source.content_selector)]

    pages = clean_pages(raw_pages)
    if not any(pages):
        raise EmptyDocumentError(f"{source.id}: no readable text")
    return LoadedDocument(
        source=source,
        content_hash=hash_file(path),
        pages=pages,
        has_page_numbers=source.format == "pdf",
    )
