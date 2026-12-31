"""Builds the pipeline from the real components. The only place that knows them all."""

from qdrant_client import QdrantClient

from fraud_rag.config import Settings
from fraud_rag.pipeline import RagPipeline


def create_pipeline(settings: Settings) -> RagPipeline:
    # Imported here so that tests and `--help` do not need the model libraries.
    from fraud_rag.generation.generator import ChainAnswerGenerator, create_chat_model
    from fraud_rag.retrieval.embeddings import HuggingFaceEmbedder
    from fraud_rag.retrieval.reranker import CrossEncoderReranker
    from fraud_rag.retrieval.vector_store import QdrantStore

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(settings.index_dir))
    return RagPipeline(
        settings=settings,
        store=QdrantStore(client, settings.collection_name, HuggingFaceEmbedder(settings)),
        reranker=CrossEncoderReranker(settings),
        generator=ChainAnswerGenerator(create_chat_model(settings)),
    )
