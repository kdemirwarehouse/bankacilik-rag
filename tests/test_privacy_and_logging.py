import json
import logging

import pytest

from fraud_rag.observability import JsonFormatter, collect_timings, request_id, timed_step
from fraud_rag.privacy import mask_personal_data


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TCKN 12345678901 olan", "TCKN [TCKN] olan"),
        ("kart 4111 1111 1111 1111 ile", "kart [KART] ile"),
        ("kart 4111-1111-1111-1111.", "kart [KART]."),
        ("TR33 0006 1005 1978 6457 8413 26 hesabı", "[IBAN] hesabı"),
        ("TR330006100519786457841326", "[IBAN]"),
        ("0532 123 45 67 aradı", "[TELEFON] aradı"),
        ("+905321234567 aradı", "[TELEFON] aradı"),
        ("ali@example.com yazdı", "[EPOSTA] yazdı"),
        ("300.000 TL, 2024 yılı, 7/24", "300.000 TL, 2024 yılı, 7/24"),
    ],
)
def test_masking(text: str, expected: str) -> None:
    assert mask_personal_data(text) == expected


def test_log_line_is_json_with_request_id_and_masked_values() -> None:
    record = logging.makeLogRecord({"msg": "question answered", "levelname": "INFO"})
    record.question = "Kartım 4111111111111111 çalındı"
    record.details = {"tckn": "12345678901"}
    token = request_id.set("req-1")
    try:
        line = JsonFormatter().format(record)
    finally:
        request_id.reset(token)
    entry = json.loads(line)
    assert entry["request_id"] == "req-1"
    assert entry["question"] == "Kartım [KART] çalındı"
    assert "12345678901" not in line


def test_timings_are_collected_only_inside_the_block() -> None:
    with timed_step("outside"):
        pass
    with collect_timings() as timings, timed_step("inside"):
        pass
    assert set(timings) == {"inside", "total"}
