"""BM25 keyword search, kept in memory and rebuilt from the vector store."""

from collections.abc import Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from fraud_rag.interfaces import ScoredDocument, SearchFilter
from fraud_rag.retrieval.turkish_text import tokenize


class BM25Index:
    def __init__(self, chunks: Sequence[Document]) -> None:
        self._chunks = list(chunks)
        tokens = [tokenize(chunk.page_content) for chunk in self._chunks]
        # BM25Okapi divides by the corpus size, so it cannot be built when empty.
        self._bm25 = BM25Okapi(tokens) if any(tokens) else None

    def search(
        self, query: str, limit: int, search_filter: SearchFilter | None = None
    ) -> list[ScoredDocument]:
        query_tokens = tokenize(query)
        if self._bm25 is None or not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        matches = [
            ScoredDocument(chunk, float(score))
            for chunk, score in zip(self._chunks, scores, strict=True)
            if score > 0 and (search_filter is None or search_filter.matches(chunk))
        ]
        return sorted(matches, key=lambda match: match.score, reverse=True)[:limit]
