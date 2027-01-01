"""Qdrant in local mode: the database is a folder, no server is needed."""

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from fraud_rag.interfaces import Embedder, ScoredDocument, SearchFilter

SCROLL_PAGE_SIZE = 256


class _LangChainEmbeddings(Embeddings):
    """LangChain accepts only its own base class, so adapt our protocol to it."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.embed_query(text)


def _field_equals(field: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=f"metadata.{field}", match=models.MatchValue(value=value))


def _to_qdrant_filter(search_filter: SearchFilter | None) -> models.Filter | None:
    if search_filter is None:
        return None
    wanted = {"institution": search_filter.institution, "doc_id": search_filter.doc_id}
    conditions = [
        _field_equals(field, value) for field, value in wanted.items() if value is not None
    ]
    return models.Filter(must=list(conditions)) if conditions else None


class QdrantStore:
    def __init__(self, client: QdrantClient, collection_name: str, embedder: Embedder) -> None:
        self._client = client
        self._collection = collection_name
        if not client.collection_exists(collection_name):
            size = len(embedder.embed_query("boyut"))
            client.create_collection(
                collection_name,
                vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            )
        self._store = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=_LangChainEmbeddings(embedder),
        )

    def close(self) -> None:
        self._client.close()

    def add(self, chunks: Sequence[Document]) -> None:
        # Chunk ids depend on the content, so writing the same chunk twice
        # overwrites it instead of creating a copy.
        ids = [chunk.metadata["chunk_id"] for chunk in chunks]
        self._store.add_documents(list(chunks), ids=ids)

    def delete_document(self, doc_id: str) -> None:
        selector = models.Filter(must=[_field_equals("doc_id", doc_id)])
        self._client.delete(self._collection, models.FilterSelector(filter=selector))

    def all_chunks(self) -> list[Document]:
        chunks: list[Document] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=SCROLL_PAGE_SIZE, offset=offset, with_payload=True
            )
            for point in points:
                payload = point.payload or {}
                chunks.append(
                    Document(page_content=payload["page_content"], metadata=payload["metadata"])
                )
            if offset is None:
                return chunks

    def document_hashes(self) -> dict[str, str]:
        return {
            chunk.metadata["doc_id"]: chunk.metadata["content_hash"] for chunk in self.all_chunks()
        }

    def search(
        self, query: str, limit: int, search_filter: SearchFilter | None = None
    ) -> list[ScoredDocument]:
        results = self._store.similarity_search_with_score(
            query, k=limit, filter=_to_qdrant_filter(search_filter)
        )
        return [ScoredDocument(document, float(score)) for document, score in results]
