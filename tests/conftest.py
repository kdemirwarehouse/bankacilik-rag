"""Shared fakes: the whole pipeline runs without any model or server."""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
import yaml
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from fraud_rag.config import Settings
from fraud_rag.pipeline import RagPipeline
from fraud_rag.retrieval.turkish_text import tokenize
from fraud_rag.retrieval.vector_store import QdrantStore
from fraud_rag.schemas import AnswerDraft, Claim

VECTOR_SIZE = 256

PHISHING_HTML = """
<html><body><nav>Menü</nav><main>
<h2>OLTALAMA SALDIRILARI</h2>
<p>Oltalama, sahte e-posta ve SMS ile şifre çalmayı amaçlayan bir dolandırıcılık yöntemidir.</p>
<h2>KORUNMA YÖNTEMLERİ</h2>
<p>Şifrenizi hiç kimseyle paylaşmayınız ve bilinmeyen bağlantılara tıklamayınız.</p>
</main></body></html>
"""
ACCOUNTS_HTML = """
<html><body><main>
<h2>KİRALIK HESAPLAR</h2>
<p>Kiralık hesap, bir kişinin banka hesabını ücret karşılığında başkasına kullandırmasıdır.</p>
</main></body></html>
"""


class FakeEmbedder:
    """Every word increases one position of the vector, so shared words mean similarity."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * VECTOR_SIZE
        for token in tokenize(text):
            vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % VECTOR_SIZE] += 1.0
        return vector if any(vector) else [1.0] * VECTOR_SIZE

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class FakeReranker:
    """Share of the words of the question that occur in the passage."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = set(tokenize(query))
        return [len(words & set(tokenize(text))) / max(len(words), 1) for text in passages]


class FakeGenerator:
    """Returns a prepared draft and remembers what it was asked."""

    def __init__(self) -> None:
        self.draft = AnswerDraft(answerable=True, claims=[Claim(text="Bir iddia.", sources=[1])])
        self.first_draft: AnswerDraft | None = None  # used for the first call only
        self.error: Exception | None = None
        self.calls: list[tuple[str, list[Document]]] = []

    def generate(self, question: str, passages: Sequence[Document]) -> AnswerDraft:
        self.calls.append((question, list(passages)))
        if self.error:
            raise self.error
        if self.first_draft and len(self.calls) == 1:
            return self.first_draft
        return self.draft


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "phishing.html").write_text(PHISHING_HTML, encoding="utf-8")
    (raw_dir / "accounts.html").write_text(ACCOUNTS_HTML, encoding="utf-8")
    entries = [
        {
            "id": "phishing",
            "title": "Oltalama Rehberi",
            "institution": "TBB",
            "published": "2010-05-28",
        },
        {"id": "accounts", "title": "Hesap Rehberi", "institution": "MASAK"},
    ]
    for entry in entries:
        entry |= {"format": "html", "url": f"https://example.org/{entry['id']}"}
        entry["content_selector"] = "main"
    sources_file = tmp_path / "sources.yaml"
    sources_file.write_text(
        yaml.safe_dump({"sources": entries}, allow_unicode=True), encoding="utf-8"
    )
    return Settings(
        _env_file=None,
        sources_file=sources_file,
        raw_dir=raw_dir,
        index_dir=tmp_path / "index",
        min_rerank_score=0.3,
        min_vector_score=0.2,
    )


@pytest.fixture
def store() -> QdrantStore:
    return QdrantStore(QdrantClient(":memory:"), "test", FakeEmbedder())


@pytest.fixture
def generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def empty_pipeline(settings: Settings, store: QdrantStore, generator: FakeGenerator) -> RagPipeline:
    return RagPipeline(settings, store, FakeReranker(), generator)


@pytest.fixture
def pipeline(empty_pipeline: RagPipeline) -> RagPipeline:
    empty_pipeline.ingest()
    return empty_pipeline


@pytest.fixture
def make_chunk() -> Callable[..., Document]:
    def _make(chunk_id: str, text: str = "metin", **metadata: object) -> Document:
        defaults = {
            "chunk_id": chunk_id,
            "doc_id": "doc",
            "content_hash": "hash",
            "title": "Başlık",
            "institution": "TBB",
            "published": "2024",
            "url": "https://example.org/a.pdf",
            "pages": "3",
            "section": None,
        }
        return Document(page_content=text, metadata=defaults | metadata)

    return _make
