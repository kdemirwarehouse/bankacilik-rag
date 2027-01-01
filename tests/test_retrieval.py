from collections.abc import Callable

import pytest
from conftest import FakeReranker
from langchain_core.documents import Document

from fraud_rag.config import RetrievalMode
from fraud_rag.interfaces import ScoredDocument, SearchFilter
from fraud_rag.retrieval.fusion import reciprocal_rank_fusion
from fraud_rag.retrieval.keyword_index import BM25Index
from fraud_rag.retrieval.retriever import SCORES_KEY, HybridRetriever
from fraud_rag.retrieval.turkish_text import lowercase_turkish, tokenize
from fraud_rag.retrieval.vector_store import QdrantStore

MakeChunk = Callable[..., Document]


def test_turkish_lowercase() -> None:
    assert lowercase_turkish("IBAN İSTANBUL ŞIK") == "ıban istanbul şık"


def test_suffixes_do_not_prevent_a_match() -> None:
    assert tokenize("dolandırıcılara") == tokenize("DOLANDIRICILIK")
    assert tokenize("Bu nedir ve nasıl?") == []


def test_fusion_prefers_documents_found_by_both_lists(make_chunk: MakeChunk) -> None:
    a, b, c = (ScoredDocument(make_chunk(name), 1.0) for name in "abc")
    fused = reciprocal_rank_fusion([[a, b], [b, c]], k=60)
    assert [match.chunk_id for match in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_fusion_ignores_the_original_scores(make_chunk: MakeChunk) -> None:
    low, high = ScoredDocument(make_chunk("low"), 0.1), ScoredDocument(make_chunk("high"), 99)
    assert reciprocal_rank_fusion([[low, high]])[0].chunk_id == "low"
    assert reciprocal_rank_fusion([[], []]) == []


def test_bm25_ranks_and_filters(make_chunk: MakeChunk) -> None:
    index = BM25Index(
        [
            make_chunk("1", "SİPER platformu dolandırıcılık bilgisi paylaşır"),
            make_chunk("2", "Karekod ile ödeme yapılır", institution="TCMB"),
            make_chunk("3", "Oltalama sahte e-posta ile yapılır"),
        ]
    )
    assert [match.chunk_id for match in index.search("siper nedir", 5)] == ["1"]
    assert index.search("siper", 5, SearchFilter(institution="TCMB")) == []
    assert index.search("nedir", 5) == []


def test_empty_bm25_index_returns_nothing() -> None:
    assert BM25Index([]).search("soru", 5) == []


def test_vector_store_filters_and_deletes(store: QdrantStore, make_chunk: MakeChunk) -> None:
    ids = [f"00000000-0000-0000-0000-00000000000{number}" for number in range(2)]
    store.add(
        [
            make_chunk(ids[0], "oltalama saldırısı", doc_id="a", institution="TBB"),
            make_chunk(ids[1], "oltalama saldırısı", doc_id="b", institution="BDDK"),
        ]
    )
    assert len(store.search("oltalama", 5)) == 2
    found = store.search("oltalama", 5, SearchFilter(institution="BDDK"))
    assert [match.document.metadata["doc_id"] for match in found] == ["b"]
    assert len(store.search("oltalama", 5, SearchFilter(doc_id="a", institution="BDDK"))) == 0

    store.delete_document("a")
    assert store.document_hashes() == {"b": "hash"}


def test_empty_filter_value_matches_nothing_in_both_indexes(
    store: QdrantStore, make_chunk: MakeChunk
) -> None:
    chunks = [make_chunk("00000000-0000-0000-0000-000000000001", "kiralık hesap")]
    store.add(chunks)
    search_filter = SearchFilter(institution="")
    assert store.search("kiralık hesap", 5, search_filter) == []
    assert BM25Index(chunks).search("kiralık hesap", 5, search_filter) == []


def test_adding_the_same_chunk_twice_keeps_one(store: QdrantStore, make_chunk: MakeChunk) -> None:
    chunk = make_chunk("00000000-0000-0000-0000-000000000001")
    store.add([chunk])
    store.add([chunk])
    assert len(store.all_chunks()) == 1


class FixedIndex:
    def __init__(self, *chunks: Document) -> None:
        self._matches = [ScoredDocument(chunk, 0.5) for chunk in chunks]

    def search(self, query: str, limit: int, search_filter: object = None) -> list[ScoredDocument]:
        return self._matches[:limit]


@pytest.mark.parametrize(
    ("mode", "expected", "stages"),
    [
        (RetrievalMode.VECTOR, ["a", "b"], {"vector"}),
        (RetrievalMode.HYBRID, ["b", "a", "c"], {"vector", "bm25", "rrf"}),
        (RetrievalMode.HYBRID_RERANK, ["c", "b", "a"], {"bm25", "rrf", "rerank"}),
    ],
)
def test_retrieval_modes(
    make_chunk: MakeChunk, mode: RetrievalMode, expected: list[str], stages: set[str]
) -> None:
    a = make_chunk("a", "alakasız")
    b = make_chunk("b", "sahte site")
    c = make_chunk("c", "sahte banka sitesi")
    retriever = HybridRetriever(
        vector_index=FixedIndex(a, b),
        keyword_index=FixedIndex(b, c),
        reranker=FakeReranker(),
        mode=mode,
    )
    results = retriever.invoke("sahte banka")
    assert [chunk.metadata["chunk_id"] for chunk in results] == expected
    assert set(results[0].metadata[SCORES_KEY]) >= stages - {"vector"}
    assert len(retriever.invoke("sahte banka", limit=1)) == 1
