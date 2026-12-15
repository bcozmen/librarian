import json
from collections import defaultdict
from typing import Any

from langchain.tools import tool

from ..utils import resolve_nested_field


def _canonical_key(item: Any, *, case_sensitive: bool = True) -> str:
    if isinstance(item, str):
        normalized = item.strip()
        return normalized if case_sensitive else normalized.casefold()
    return json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)


def _dedupe(items: list[Any], *, case_sensitive: bool = True) -> list[Any]:
    seen: set[str] = set()
    unique_items: list[Any] = []
    for item in items:
        key = _canonical_key(item, case_sensitive=case_sensitive)
        if key not in seen:
            seen.add(key)
            unique_items.append(item.strip() if isinstance(item, str) else item)
    return unique_items


@tool
def count_items(
    items: list[Any],
    unique: bool = True,
    case_sensitive: bool = False,
) -> str:
    """Count items in a list deterministically without manual estimation.

    Use this whenever you need an exact count of items (such as names,
    documents, or titles) from a long list instead of counting mentally.

    Args:
        items: The list of items to count.
        unique: Whether to also deduplicate items when reporting the primary
            count. Defaults to True.
        case_sensitive: Whether string deduplication should treat case as
            significant. Defaults to False.
    """
    unique_items = _dedupe(items, case_sensitive=case_sensitive)
    payload = {
        "total_count": len(items),
        "unique_count": len(unique_items),
        "duplicate_count": len(items) - len(unique_items),
        "count": len(unique_items) if unique else len(items),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


@tool
def compare_lists(
    first_list: list[str],
    second_list: list[str],
    case_sensitive: bool = False,
) -> str:
    """Compare two lists to find missing, extra, and overlapping items.

    Use this to verify whether a candidate list matches a retrieved reference
    list (for example, checking for omitted employees) or to find items present
    in one list but absent from another.

    Args:
        first_list: The reference or first list of strings.
        second_list: The candidate or second list of strings.
        case_sensitive: Whether string comparison is case-sensitive. Defaults
            to False.
    """
    first_unique = _dedupe(first_list, case_sensitive=case_sensitive)
    second_unique = _dedupe(second_list, case_sensitive=case_sensitive)

    first_map = {_canonical_key(item, case_sensitive=case_sensitive): item for item in first_unique}
    second_map = {_canonical_key(item, case_sensitive=case_sensitive): item for item in second_unique}

    only_in_first = [item for key, item in first_map.items() if key not in second_map]
    only_in_second = [item for key, item in second_map.items() if key not in first_map]
    in_both_count = sum(1 for key in first_map if key in second_map)

    payload = {
        "first_unique_count": len(first_unique),
        "second_unique_count": len(second_unique),
        "in_both_count": in_both_count,
        "only_in_first": only_in_first,
        "only_in_second": only_in_second,
        "exact_match": not only_in_first and not only_in_second,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


@tool
def group_and_count(
    records: list[dict[str, Any]],
    group_by: str,
    label_field: str | None = None,
) -> str:
    """Group a list of record objects by a field and compute exact group counts.

    Use this instead of manually counting categories when summarizing records
    by a property such as ``job_title``, ``department``, or ``type``.

    Args:
        records: List of record dictionaries to group.
        group_by: Dictionary key to group records by.
        label_field: Optional key to extract a compact value per record in each
            group (for example ``"name"``). If omitted, only counts are returned.
    """
    groups: dict[str, list[Any]] = defaultdict(list)
    for record in records:
        if not isinstance(record, dict):
            continue
        raw_group = record.get(group_by)
        group_name = "(missing)" if raw_group is None or raw_group == "" else str(raw_group)
        if label_field:
            groups[group_name].append(record.get(label_field))
        else:
            groups[group_name].append(record)

    sorted_groups = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    summary = []
    for group_name, items in sorted_groups:
        entry: dict[str, Any] = {
            "group": group_name,
            "count": len(items),
        }
        if label_field:
            entry["items"] = items
        summary.append(entry)

    payload = {
        "group_by": group_by,
        "total_records": sum(len(items) for items in groups.values()),
        "group_count": len(summary),
        "groups": summary,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


@tool
def extract_field(
    records: list[dict[str, Any]],
    field: str,
    unique: bool = True,
    sort_items: bool = False,
) -> str:
    """Extract a single field from a list of record objects cleanly.

    Use this to pull an exact, deduplicated list of values (such as ``name`` or
    ``subject``) from retrieved records without dropping any entries.

    Args:
        records: List of record dictionaries.
        field: Dictionary key to extract from each record (supports nested
            dot-separated keys like ``"properties.name"``).
        unique: Whether to deduplicate extracted values. Defaults to True.
        sort_items: Whether to sort the extracted values alphabetically.
    """
    _MISSING = object()
    extracted: list[Any] = []
    missing_count = 0
    for record in records:
        value = resolve_nested_field(record, field, default=_MISSING)
        if value is _MISSING or value is None or value == "":
            missing_count += 1
            continue
        extracted.append(value)

    values = _dedupe(extracted, case_sensitive=False) if unique else extracted
    if sort_items:
        values = sorted(values, key=lambda v: str(v).casefold())

    payload = {
        "field": field,
        "count": len(values),
        "missing_count": missing_count,
        "values": values,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
