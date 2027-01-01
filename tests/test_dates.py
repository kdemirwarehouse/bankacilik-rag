from datetime import date

import pytest

from fraud_rag.dates import find_age_notice, format_date, latest_day

TODAY = date(2026, 6, 15)


def test_incomplete_dates_mean_the_last_possible_day() -> None:
    assert latest_day("2022") == date(2022, 12, 31)
    assert latest_day("2024-02") == date(2024, 2, 29)
    assert latest_day("2024-06-05") == date(2024, 6, 5)


def test_dates_are_shown_in_turkish_notation() -> None:
    assert format_date("2024-06-05") == "05.06.2024"
    assert format_date("2026-10") == "10.2026"
    assert format_date("2022") == "2022"
    assert format_date(None) == "tarih belirtilmemiş"


@pytest.mark.parametrize(
    ("published", "is_old"),
    [
        (["2010-05-28"], True),
        (["2010-05-28", "2024-04-20"], False),  # the newest source counts
        (["2021-06-14", "2011"], True),
        (["2021-06-15"], False),  # exactly five years
        (["2021"], False),
        (["2010-05-28", None], False),  # an undated source may be current
        ([None], False),
        ([], False),
    ],
)
def test_notice_appears_only_when_the_newest_source_is_old(
    published: list[str | None], is_old: bool
) -> None:
    assert (find_age_notice(published, 5, TODAY) is not None) == is_old


def test_notice_names_the_newest_date() -> None:
    notice = find_age_notice(["2010-05-28", "2013-08-27"], 5, TODAY)
    assert notice is not None
    assert "27.08.2013" in notice
