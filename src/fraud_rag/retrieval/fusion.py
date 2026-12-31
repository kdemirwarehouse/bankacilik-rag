"""Reciprocal Rank Fusion: merges ranked lists whose scores are not comparable."""

from collections.abc import Sequence

from fraud_rag.interfaces import ScoredDocument


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredDocument]], k: int = 60
) -> list[ScoredDocument]:
    """Every list gives a chunk 1 / (k + rank) points; the points are added up.

    Only positions matter, so a cosine similarity of 0.7 and a BM25 score of 14
    can be combined without scaling. A larger k makes the top ranks less dominant.
    """
    points: dict[str, float] = {}
    documents: dict[str, ScoredDocument] = {}
    for ranking in rankings:
        for rank, match in enumerate(ranking, start=1):
            points[match.chunk_id] = points.get(match.chunk_id, 0.0) + 1 / (k + rank)
            documents.setdefault(match.chunk_id, match)
    fused = [ScoredDocument(documents[key].document, score) for key, score in points.items()]
    return sorted(fused, key=lambda match: match.score, reverse=True)
