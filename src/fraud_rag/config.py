"""Application settings, read from environment variables or a local .env file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalMode(StrEnum):
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_RAG_", env_file=".env", extra="ignore")

    # Storage
    sources_file: Path = Path("data/sources.yaml")
    raw_dir: Path = Path("data/raw")
    index_dir: Path = Path("data/index")
    collection_prefix: str = "fraud"

    # Chunking, measured in characters
    chunk_size: int = Field(default=1200, ge=200, le=4000)
    chunk_overlap: int = Field(default=200, ge=0)

    # Models
    device: str = "auto"
    embedding_model: str = "BAAI/bge-m3"
    embedding_revision: str = "9a0624b896d81da7492a910ffa53731274b6cf3d"  # safetensors
    embedding_query_prefix: str = ""  # e5 models expect "query: "
    embedding_passage_prefix: str = ""  # e5 models expect "passage: "
    embedding_batch_size: int = Field(default=16, ge=1)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    llm_model: str = "qwen2.5:7b"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_context_tokens: int = Field(default=6144, ge=2048)
    llm_max_output_tokens: int = Field(default=600, ge=64)
    llm_timeout_seconds: float = Field(default=120, gt=0)

    # Retrieval
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    candidate_count: int = Field(default=20, ge=1, le=100)
    context_count: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1)

    # Below these scores the question is refused without calling the LLM.
    # Chosen on the dev questions; see docs/EVALUATION.md.
    min_rerank_score: float = Field(default=0.2, ge=0, le=1)
    min_vector_score: float = Field(default=0.6, ge=0, le=1)

    # When the model refuses although the best passage scores at least this much, it is
    # asked once more with only the best passages. None switches the second attempt off.
    # Chosen on the dev questions as well.
    retry_min_rerank_score: float | None = Field(default=0.9, ge=0, le=1)
    retry_passage_count: int = Field(default=1, ge=1, le=5)

    # An answer gets a note when even its newest source is older than this.
    max_source_age_years: int = Field(default=5, ge=1)

    # API
    host: str = "127.0.0.1"
    port: int = 8000
    allowed_hosts: list[str] = ["127.0.0.1", "localhost"]
    max_question_length: int = Field(default=500, ge=10)
    log_level: str = "INFO"

    @model_validator(mode="after")
    def overlap_must_be_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def collection_name(self) -> str:
        """Vectors made with other settings must not be mixed, so they get their own collection."""
        model = self.embedding_model.split("/")[-1].lower()
        return f"{self.collection_prefix}_{model}_{self.chunk_size}_{self.chunk_overlap}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
