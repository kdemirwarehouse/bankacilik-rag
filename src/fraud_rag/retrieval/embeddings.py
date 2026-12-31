"""Multilingual embedding model that runs on this machine."""

from langchain_huggingface import HuggingFaceEmbeddings

from fraud_rag.config import Settings
from fraud_rag.device import resolve_device, resolve_dtype


class HuggingFaceEmbedder:
    """Wraps the LangChain integration and adds the prefixes some models expect."""

    def __init__(self, settings: Settings) -> None:
        device = resolve_device(settings.device)
        self._query_prefix = settings.embedding_query_prefix
        self._passage_prefix = settings.embedding_passage_prefix
        self._model = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={
                "device": device,
                "revision": settings.embedding_revision,
                "model_kwargs": {"dtype": resolve_dtype(device)},
            },
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": settings.embedding_batch_size,
            },
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [self._passage_prefix + text for text in texts]
        vectors: list[list[float]] = self._model.embed_documents(prefixed)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector: list[float] = self._model.embed_query(self._query_prefix + text)
        return vector
