"""Splits a document into overlapping chunks that respect headings and sentences."""

import uuid
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fraud_rag.ingestion.cleaning import is_heading
from fraud_rag.ingestion.loaders import LoadedDocument

# Tried in order: paragraph, end of sentence, clause, word.
SEPARATORS = [r"\n", r"(?<=[.!?…])\s+(?=[A-ZÇĞİÖŞÜ\"“(])", r"(?<=[;:,])\s+", r"\s+"]
MIN_CHUNK_LENGTH = 40
CHUNK_NAMESPACE = uuid.UUID("5b0c5f8e-1f0b-4c7e-9d7a-0a6f3f6f5d11")


@dataclass(frozen=True)
class Section:
    heading: str | None
    start: int
    text: str


def join_pages(pages: list[str]) -> tuple[str, list[int]]:
    """Join pages so that sentences can continue on the next page.

    Also returns the start position of every page, used to find page numbers.
    """
    starts: list[int] = []
    text = ""
    for page in pages:
        starts.append(len(text))
        text += page + "\n"
    return text, starts


def split_sections(text: str) -> Iterator[Section]:
    """Start a new section at every heading. The heading is not part of the text."""
    heading: str | None = None
    section_start = position = 0
    for line in text.splitlines(keepends=True):
        if is_heading(line):
            if text[section_start:position].strip():
                yield Section(heading, section_start, text[section_start:position])
            heading, section_start = line.strip(), position + len(line)
        position += len(line)
    if text[section_start:].strip():
        yield Section(heading, section_start, text[section_start:])


def format_pages(first: int, last: int) -> str:
    return str(first) if first == last else f"{first}-{last}"


def chunk_document(document: LoadedDocument, chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        separators=SEPARATORS,
        is_separator_regex=True,
        keep_separator="end",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    source = document.source
    text, page_starts = join_pages(document.pages)
    chunks: list[Document] = []

    for section in split_sections(text):
        for piece in splitter.create_documents([section.text]):
            body = piece.page_content
            if len(body) < MIN_CHUNK_LENGTH:
                continue
            start = section.start + piece.metadata["start_index"]
            first_page = bisect_right(page_starts, start)
            last_page = bisect_right(page_starts, start + len(body) - 1)
            pages = format_pages(first_page, last_page) if document.has_page_numbers else None

            # A chunk on its own does not say what it is about, so the title and
            # the heading are part of the text that is embedded and searched.
            header = " | ".join(part for part in (source.title, section.heading) if part)
            chunk_key = f"{source.id}:{document.content_hash}:{chunk_size}:{len(chunks)}"
            chunks.append(
                Document(
                    page_content=f"{header}\n{body}",
                    metadata={
                        "chunk_id": str(uuid.uuid5(CHUNK_NAMESPACE, chunk_key)),
                        "doc_id": source.id,
                        "content_hash": document.content_hash,
                        "title": source.title,
                        "institution": source.institution,
                        "published": source.published,
                        "url": str(source.url),
                        "pages": pages,
                        "section": section.heading,
                    },
                )
            )
    return chunks
