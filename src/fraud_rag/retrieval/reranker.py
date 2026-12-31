"""Cross-encoder reranking: reads the question and a passage together."""

from collections.abc import Sequence

from sentence_transformers import CrossEncoder

from fraud_rag.config import Settings
from fraud_rag.device import resolve_device, resolve_dtype

MAX_TOKENS = 1024
BATCH_SIZE = 8


class CrossEncoderReranker:
    def __init__(self, settings: Settings) -> None:
        device = resolve_device(settings.device)
        self._model = CrossEncoder(
            settings.reranker_model,
            revision=settings.reranker_revision,
            device=device,
            max_length=MAX_TOKENS,
            model_kwargs={"dtype": resolve_dtype(device)},
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of every passage between 0 and 1, in the given order."""
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        scores = self._model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
        return [float(score) for score in scores]
