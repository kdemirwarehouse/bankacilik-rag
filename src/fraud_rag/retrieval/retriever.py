"""The retrieval flow: vector search, keyword search, fusion, reranking."""

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from fraud_rag.config import RetrievalMode
from fraud_rag.interfaces import Reranker, ScoredDocument, SearchFilter, SearchIndex
from fraud_rag.observability import timed_step
from fraud_rag.retrieval.fusion import reciprocal_rank_fusion

SCORES_KEY = "scores"


class HybridRetriever(BaseRetriever):
    """A LangChain retriever, so it can be used anywhere LangChain expects one.

    The score of every stage is stored in the metadata of the returned chunks.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_index: SearchIndex
    keyword_index: SearchIndex
    reranker: Reranker
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    candidate_count: int = 20
    result_count: int = 5
    rrf_k: int = 60

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        search_filter: SearchFilter | None = None,
        limit: int | None = None,
    ) -> list[Document]:
        scores: dict[str, dict[str, float]] = {}

        with timed_step("vector_search"):
            candidates = self.vector_index.search(query, self.candidate_count, search_filter)
        self._record(scores, "vector", candidates)

        if self.mode is not RetrievalMode.VECTOR:
            with timed_step("keyword_search"):
                keyword_matches = self.keyword_index.search(
                    query, self.candidate_count, search_filter
                )
            self._record(scores, "bm25", keyword_matches)
            fused = reciprocal_rank_fusion([candidates, keyword_matches], self.rrf_k)
            candidates = fused[: self.candidate_count]
            self._record(scores, "rrf", candidates)

        if self.mode is RetrievalMode.HYBRID_RERANK:
            with timed_step("rerank"):
                candidates = self._rerank(query, candidates)
            self._record(scores, "rerank", candidates)

        return [
            Document(
                page_content=match.document.page_content,
                metadata={**match.document.metadata, SCORES_KEY: scores[match.chunk_id]},
            )
            for match in candidates[: limit or self.result_count]
        ]

    def _rerank(self, query: str, candidates: list[ScoredDocument]) -> list[ScoredDocument]:
        texts = [match.document.page_content for match in candidates]
        new_scores = self.reranker.score(query, texts)
        rescored = [
            ScoredDocument(match.document, score)
            for match, score in zip(candidates, new_scores, strict=True)
        ]
        return sorted(rescored, key=lambda match: match.score, reverse=True)

    @staticmethod
    def _record(
        scores: dict[str, dict[str, float]], stage: str, matches: list[ScoredDocument]
    ) -> None:
        for match in matches:
            scores.setdefault(match.chunk_id, {})[stage] = round(match.score, 4)
