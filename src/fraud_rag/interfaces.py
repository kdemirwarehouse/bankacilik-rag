"""Contracts between the layers.

Every model or database sits behind one of these protocols, so an
implementation can be replaced without touching the code that uses it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from langchain_core.documents import Document

from fraud_rag.schemas import AnswerDraft


@dataclass(frozen=True)
class SearchFilter:
    """Restricts a search to one institution and/or one document."""

    institution: str | None = None
    doc_id: str | None = None

    def matches(self, document: Document) -> bool:
        metadata = document.metadata
        return (self.institution is None or metadata["institution"] == self.institution) and (
            self.doc_id is None or metadata["doc_id"] == self.doc_id
        )


@dataclass(frozen=True)
class ScoredDocument:
    document: Document
    score: float

    @property
    def chunk_id(self) -> str:
        return str(self.document.metadata["chunk_id"])


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class SearchIndex(Protocol):
    """Anything that returns the best matching chunks for a query."""

    def search(
        self, query: str, limit: int, search_filter: SearchFilter | None = None
    ) -> list[ScoredDocument]: ...


class VectorStore(SearchIndex, Protocol):
    def add(self, chunks: Sequence[Document]) -> None: ...

    def delete_document(self, doc_id: str) -> None: ...

    def document_hashes(self) -> dict[str, str]: ...

    def all_chunks(self) -> list[Document]: ...

    def close(self) -> None: ...


@runtime_checkable
class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class AnswerGenerator(Protocol):
    def generate(self, question: str, passages: Sequence[Document]) -> AnswerDraft: ...
