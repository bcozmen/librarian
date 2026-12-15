import calendar
import json
import re
from datetime import date, datetime, timedelta
from typing import Any

from langchain.tools import tool

from ..utils import resolve_nested_field

_MONTHS = {
    name.casefold(): index
    for index, name in enumerate(calendar.month_name)
    if name
}
_MONTHS.update({
    name.casefold(): index
    for index, name in enumerate(calendar.month_abbr)
    if name
})


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _date_range_json(period: str, start: date, end: date) -> str:
    return json.dumps(
        {
            "period": period,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        },
        indent=2,
    )


def _parse_iso_or_common_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if len(text) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", text):
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


@tool
def resolve_date_range(period: str) -> str:
    """Resolve a quarter, month, or week description into exact ISO date bounds.

    Use this to convert periods like ``"Q1 2024"``, ``"2024-Q1"``,
    ``"February 2024"``, ``"2024-02"``, or ``"week of 2024-02-05"`` into
    inclusive ``YYYY-MM-DD`` start and end dates for Cypher filtering.

    Args:
        period: Period expression such as ``"Q1 2024"``, ``"February 2024"``,
            ``"2024-02"``, ``"2024"``, or ``"week of 2024-02-05"``.
    """
    text = period.strip()
    lowered = text.casefold()

    # Quarter: "Q1 2024", "Q1 of 2024", "quarter 1 2024", "2024-Q1"
    quarter_match = re.match(
        r"^(?:q|quarter\s*)([1-4])\s*(?:of\s+)?(\d{4})$",
        lowered,
    ) or re.match(r"^(\d{4})-?q([1-4])$", lowered)
    if quarter_match:
        groups = quarter_match.groups()
        year, quarter = (
            (int(groups[0]), int(groups[1]))
            if len(groups[0]) == 4
            else (int(groups[1]), int(groups[0]))
        )
        start_month = (quarter - 1) * 3 + 1
        start, _ = _month_bounds(year, start_month)
        _, end = _month_bounds(year, start_month + 2)
        return _date_range_json(period, start, end)

    # ISO month: "2024-02"
    iso_month = re.match(r"^(\d{4})-(\d{1,2})$", lowered)
    if iso_month:
        year, month = int(iso_month.group(1)), int(iso_month.group(2))
        if 1 <= month <= 12:
            return _date_range_json(period, *_month_bounds(year, month))

    # Named month: "February 2024", "Feb of 2024"
    named_month = re.match(r"^([a-z]+)\s+(?:of\s+)?(\d{4})$", lowered)
    if named_month and named_month.group(1) in _MONTHS:
        month = _MONTHS[named_month.group(1)]
        year = int(named_month.group(2))
        return _date_range_json(period, *_month_bounds(year, month))

    # Numbered month: "month 2 of 2024"
    numbered_month = re.match(r"^month\s*(\d{1,2})\s+(?:of\s+)?(\d{4})$", lowered)
    if numbered_month:
        month, year = int(numbered_month.group(1)), int(numbered_month.group(2))
        if 1 <= month <= 12:
            return _date_range_json(period, *_month_bounds(year, month))

    # Week starting on / week of <date>
    week_match = re.match(
        r"^(?:week\s+(?:starting\s+(?:on\s+)?|of\s+))(.+)$",
        lowered,
    )
    if week_match:
        parsed = _parse_iso_or_common_date(week_match.group(1))
        if parsed is not None:
            start = (
                parsed - timedelta(days=parsed.weekday())
                if "of " in lowered and "starting" not in lowered
                else parsed
            )
            return _date_range_json(period, start, start + timedelta(days=6))

    # Full year: "2024"
    if re.match(r"^\d{4}$", lowered):
        year = int(lowered)
        return _date_range_json(period, date(year, 1, 1), date(year, 12, 31))

    return json.dumps({
        "period": period,
        "error": "Unrecognized period format. Try 'Q1 2024', '2024-02', 'February 2024', or 'week of 2024-02-05'.",
    }, indent=2)


@tool
def filter_by_date_range(
    records: list[dict[str, Any]],
    date_field: str = "date",
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Filter record dictionaries by an inclusive ISO date range.

    Args:
        records: List of record dictionaries to filter.
        date_field: Key containing the record's date (supports dot paths like
            ``"properties.date"``). Defaults to ``"date"``.
        start_date: Inclusive lower bound in ``YYYY-MM-DD`` format.
        end_date: Inclusive upper bound in ``YYYY-MM-DD`` format.
    """
    start = _parse_iso_or_common_date(start_date) if start_date else None
    end = _parse_iso_or_common_date(end_date) if end_date else None
    if start_date and start is None:
        return json.dumps({"error": f"Invalid start_date: {start_date}"}, indent=2)
    if end_date and end is None:
        return json.dumps({"error": f"Invalid end_date: {end_date}"}, indent=2)

    matched = []
    unparsed_count = 0
    for record in records:
        parsed = _parse_iso_or_common_date(resolve_nested_field(record, date_field))
        if parsed is None:
            unparsed_count += 1
            continue
        if start and parsed < start:
            continue
        if end and parsed > end:
            continue
        matched.append(record)

    return json.dumps({
        "matched_count": len(matched),
        "total_input": len(records),
        "unparsed_count": unparsed_count,
        "start_date": start.isoformat() if start else None,
        "end_date": end.isoformat() if end else None,
        "records": matched,
    }, indent=2, ensure_ascii=False, default=str)
