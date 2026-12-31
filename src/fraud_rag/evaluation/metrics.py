"""Metrics for retrieval and for the decision to answer or to refuse."""

import math
from collections.abc import Sequence


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    """Share of questions with a correct chunk among the first k results."""
    return _mean([rank is not None and rank <= k for rank in ranks])


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """1 when the correct chunk is always first, 0.5 when it is always second."""
    return _mean([1 / rank if rank is not None else 0.0 for rank in ranks])


def percentile(values: Sequence[float], share: float) -> float:
    """Nearest-rank percentile; `share` is between 0 and 1."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def rate(outcomes: Sequence[bool]) -> float:
    return _mean(outcomes)


def _mean(values: Sequence[float | bool]) -> float:
    return sum(values) / len(values) if values else 0.0
