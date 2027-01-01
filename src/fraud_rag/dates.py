"""Publication dates: '2022', '2022-10' or '2022-10-05', depending on the source."""

import calendar
from collections.abc import Sequence
from datetime import date


def latest_day(published: str) -> date:
    """The last day the text can mean, so that a source never looks older than it is."""
    year, *rest = (int(part) for part in published.split("-"))
    month = rest[0] if rest else 12
    day = rest[1] if len(rest) > 1 else calendar.monthrange(year, month)[1]
    return date(year, month, day)


def format_date(published: str | None) -> str:
    """Turkish notation: 05.10.2022, 10.2022 or 2022."""
    return ".".join(reversed(published.split("-"))) if published else "tarih belirtilmemiş"


def find_age_notice(published: Sequence[str | None], max_age_years: int, today: date) -> str | None:
    """A note for answers whose newest source is old.

    A source without a date may be current, so nothing is claimed when there is one.
    """
    dates = [text for text in published if text]
    if not dates or len(dates) < len(published):
        return None
    newest = max(dates, key=latest_day)
    day = latest_day(newest)
    # 29 February has no counterpart in most years; compare the parts instead of dates.
    if (day.year + max_age_years, day.month, day.day) >= (today.year, today.month, today.day):
        return None
    return (
        f"Bu cevabın dayandığı en yeni kaynağın tarihi: {format_date(newest)}. "
        "Bilgi değişmiş olabilir; güncel durumu ilgili kurumdan doğrulayın."
    )
