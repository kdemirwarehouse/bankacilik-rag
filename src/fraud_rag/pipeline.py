"""The complete question answering flow, including the decision to refuse."""

import logging
import threading
from datetime import date

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException

from fraud_rag.config import RetrievalMode, Settings
from fraud_rag.dates import find_age_notice
from fraud_rag.generation.citations import (
    build_citations,
    keep_supported_claims,
    render_answer,
)
from fraud_rag.generation.safety import remove_suspicious_passages
from fraud_rag.ingestion.service import ingest_documents
from fraud_rag.interfaces import AnswerGenerator, Reranker, SearchFilter, VectorStore
from fraud_rag.observability import collect_timings, timed_step
from fraud_rag.retrieval.keyword_index import BM25Index
from fraud_rag.retrieval.retriever import SCORES_KEY, HybridRetriever
from fraud_rag.schemas import Answer, IngestReport, RetrievedPassage

logger = logging.getLogger(__name__)

REFUSAL_TEXT = "Bilmiyorum. Bu sorunun cevabı elimdeki belgelerde bulunmuyor."


class EmptyIndexError(Exception):
    """No document has been indexed yet."""


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        reranker: Reranker,
        generator: AnswerGenerator,
    ) -> None:
        self._settings = settings
        self._store = store
        self._reranker = reranker
        self._generator = generator
        # Local Qdrant and the GPU models are not safe to use from several threads.
        self._lock = threading.Lock()
        self._load_chunks()

    def _load_chunks(self) -> None:
        self.chunks = self._store.all_chunks()
        self.institutions = sorted({chunk.metadata["institution"] for chunk in self.chunks})
        self._retriever = HybridRetriever(
            vector_index=self._store,
            keyword_index=BM25Index(self.chunks),
            reranker=self._reranker,
            mode=self._settings.retrieval_mode,
            candidate_count=self._settings.candidate_count,
            result_count=self._settings.context_count,
            rrf_k=self._settings.rrf_k,
        )

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def close(self) -> None:
        """Release the lock on the index folder."""
        self._store.close()

    def set_retrieval_mode(self, mode: RetrievalMode) -> None:
        """Used by the evaluation to compare modes without loading the models again."""
        self._settings = self._settings.model_copy(update={"retrieval_mode": mode})
        self._retriever.mode = mode

    def ingest(self) -> IngestReport:
        with self._lock:
            report = ingest_documents(self._settings, self._store)
            self._load_chunks()
        return report

    def ask(self, question: str, search_filter: SearchFilter | None = None) -> Answer:
        if self.chunk_count == 0:
            raise EmptyIndexError
        with self._lock, collect_timings() as timings:
            answer = self._answer(question, search_filter)
        answer.timings_ms = timings
        logger.info(
            "question answered",
            extra={
                "question": question,
                "answered": answer.answered,
                "refusal_reason": answer.refusal_reason,
                "cited_documents": [citation.doc_id for citation in answer.citations],
                "timings_ms": timings,
            },
        )
        return answer

    def retrieve(
        self, question: str, search_filter: SearchFilter | None = None, limit: int | None = None
    ) -> list[Document]:
        return self._retriever.invoke(question, search_filter=search_filter, limit=limit)

    def _answer(self, question: str, search_filter: SearchFilter | None) -> Answer:
        found = self.retrieve(question, search_filter)
        passages, suspicious = remove_suspicious_passages(found)
        if suspicious:
            chunk_ids = [passage.metadata["chunk_id"] for passage in suspicious]
            logger.warning("suspicious passages removed", extra={"chunk_ids": chunk_ids})

        # First gate: nothing relevant was found, so do not ask the model at all.
        if not self._is_relevant(passages):
            return self._refuse(question, passages, "low_relevance")

        try:
            with timed_step("generate"):
                draft = self._generator.generate(question, passages)
        except OutputParserException:
            logger.warning("the model returned an invalid answer")
            return self._refuse(question, passages, "invalid_model_output")

        # Second gate: the model says that the passages do not contain the answer.
        if not draft.answerable:
            return self._refuse(question, passages, "not_in_documents")

        # Third gate: an answer without a valid source is not shown.
        claims = keep_supported_claims(draft, len(passages))
        if not claims:
            return self._refuse(question, passages, "no_valid_citation")

        citations = build_citations(claims, passages)
        return Answer(
            question=question,
            answer=render_answer(claims),
            answered=True,
            notice=find_age_notice(
                [citation.published for citation in citations],
                self._settings.max_source_age_years,
                date.today(),
            ),
            citations=citations,
            passages=_describe(passages),
        )

    def _is_relevant(self, passages: list[Document]) -> bool:
        if self._settings.retrieval_mode is RetrievalMode.HYBRID_RERANK:
            stage, minimum = "rerank", self._settings.min_rerank_score
        else:
            stage, minimum = "vector", self._settings.min_vector_score
        scores = [passage.metadata[SCORES_KEY].get(stage, 0.0) for passage in passages]
        return max(scores, default=0.0) >= minimum

    @staticmethod
    def _refuse(question: str, passages: list[Document], reason: str) -> Answer:
        return Answer(
            question=question,
            answer=REFUSAL_TEXT,
            answered=False,
            refusal_reason=reason,
            passages=_describe(passages),
        )


def _describe(passages: list[Document]) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            number=number,
            doc_id=passage.metadata["doc_id"],
            title=passage.metadata["title"],
            published=passage.metadata["published"],
            pages=passage.metadata["pages"],
            section=passage.metadata["section"],
            text=passage.page_content,
            scores=passage.metadata[SCORES_KEY],
        )
        for number, passage in enumerate(passages, start=1)
    ]
