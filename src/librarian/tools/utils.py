import json
from collections.abc import Mapping
from datetime import date, datetime


def normalize_rows(results) -> list:
    """Normalize Neo4j / search results into a list of records."""
    if results is None:
        return []
    if isinstance(results, Mapping):
        return [results]
    return list(results)


def resolve_nested_field(record, field: str, default=None):
    """Traverse dot-separated dictionary keys, returning ``default`` if missing."""
    if not isinstance(record, Mapping):
        return default
    value = record
    for part in field.split("."):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        else:
            return default
    return value


def resolve_top_k(requested, *, default, maximum):
    """Resolve a tool-requested top-k value without exceeding its configured cap."""
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1:
        raise ValueError("maximum top_k must be at least 1")
    if not isinstance(requested, int) or isinstance(requested, bool):
        requested = default
    if not isinstance(requested, int) or isinstance(requested, bool):
        requested = 1
    return max(1, min(requested, maximum))


def _json_safe(value, *, max_string_chars):
    """Convert Neo4j values and nested query results to bounded JSON values."""
    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        if len(value) <= max_string_chars:
            return value
        return value[:max_string_chars] + "… [truncated]"

    if isinstance(value, (date, datetime)):
        return value.isoformat()

    # Neo4j temporal types expose iso_format() rather than isoformat().
    iso_format = getattr(value, "iso_format", None)
    if callable(iso_format):
        return iso_format()

    # A Path must be handled before Node and Relationship because it contains both.
    if hasattr(value, "nodes") and hasattr(value, "relationships"):
        return {
            "nodes": [
                _json_safe(node, max_string_chars=max_string_chars)
                for node in value.nodes
            ],
            "relationships": [
                _json_safe(rel, max_string_chars=max_string_chars)
                for rel in value.relationships
            ],
        }

    # Neo4j Node values are Mapping-like and expose their labels separately.
    if hasattr(value, "labels") and hasattr(value, "items") and not hasattr(value, "type"):
        properties = dict(value.items())
        return {
            "labels": sorted(value.labels),
            "properties": _json_safe(
                properties,
                max_string_chars=max_string_chars,
            ),
        }

    # Keep relationship endpoints identifiable without serializing whole nodes twice.
    if hasattr(value, "type") and hasattr(value, "start_node") and hasattr(value, "end_node"):
        return {
            "type": str(value.type),
            "start_node": _node_reference(value.start_node),
            "end_node": _node_reference(value.end_node),
            "properties": _json_safe(
                dict(value.items()),
                max_string_chars=max_string_chars,
            ),
        }

    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(
                item,
                max_string_chars=max_string_chars,
            )
            for key, item in value.items()
            if str(key).casefold() not in {"embedding", "raw_text"}
        }

    if isinstance(value, (list, tuple, set, frozenset)):
        return [
            _json_safe(item, max_string_chars=max_string_chars)
            for item in value
        ]

    # Neo4j spatial and other driver values are JSON-encoded as readable strings.
    return str(value)


def _node_reference(node):
    """Return a compact, stable reference to a relationship endpoint."""
    properties = dict(node.items())
    identity = {
        key: properties[key]
        for key in ("file_name", "email", "name")
        if key in properties
    }
    return {
        "labels": sorted(node.labels),
        "element_id": getattr(node, "element_id", None),
        "identity": identity,
    }


def build_results_payload(
    results,
    *,
    max_results=10,
    max_string_chars=3000,
    max_output_chars=24000,
) -> dict:
    """Build a bounded JSON-serializable result envelope from Neo4j records."""
    rows = normalize_rows(results)

    selected = []
    for row in rows[:max_results]:
        safe_row = _json_safe(row, max_string_chars=max_string_chars)
        candidate = {
            "results": selected + [safe_row],
            "returned_records": len(selected) + 1,
            "total_records": len(rows),
            "omitted_records": len(rows) - len(selected) - 1,
        }
        if len(json.dumps(candidate, indent=2, ensure_ascii=False)) > max_output_chars:
            break
        selected.append(safe_row)

    return {
        "results": selected,
        "returned_records": len(selected),
        "total_records": len(rows),
        "omitted_records": max(0, len(rows) - len(selected)),
    }


def format_results(
    results,
    *,
    max_results=10,
    max_string_chars=3000,
    max_output_chars=24000,
) -> str:
    """Return Neo4j records as readable JSON, preserving arbitrary query columns.

    Embeddings and raw source text are omitted from all result mappings to keep
    retrieval context useful and compact. Long strings and large result sets are
    bounded, with the omitted count reported in the JSON envelope.
    """
    payload = build_results_payload(
        results,
        max_results=max_results,
        max_string_chars=max_string_chars,
        max_output_chars=max_output_chars,
    )
    return json.dumps(payload, indent=2, ensure_ascii=False)