"""Structured logging: one JSON object per line, with request id and timings."""

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from fraud_rag.privacy import mask_personal_data

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_timings: ContextVar[dict[str, float] | None] = ContextVar("timings", default=None)

_STANDARD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "taskName",
    "color_message",  # added by uvicorn, a coloured copy of the message
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id.get(),
        }
        entry |= {key: val for key, val in vars(record).items() if key not in _STANDARD_FIELDS}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps({key: _mask(value) for key, value in entry.items()}, ensure_ascii=False)


def _mask(value: object) -> object:
    """Mask every string, also inside lists and dictionaries."""
    if isinstance(value, dict):
        return {str(key): _mask(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_mask(item) for item in value]
    if value is None or isinstance(value, bool | float):
        return value
    masked = mask_personal_data(str(value))
    return value if isinstance(value, int) and masked == str(value) else masked


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    # These libraries log every HTTP request at INFO level.
    for name in ("httpx", "httpcore", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)


@contextmanager
def collect_timings() -> Iterator[dict[str, float]]:
    """Collects the duration of every `timed_step` that runs inside the block."""
    timings: dict[str, float] = {}
    token = _timings.set(timings)
    start = time.perf_counter()
    try:
        yield timings
    finally:
        timings["total"] = _elapsed_ms(start)
        _timings.reset(token)


@contextmanager
def timed_step(name: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings = _timings.get()
        if timings is not None:
            timings[name] = _elapsed_ms(start)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
