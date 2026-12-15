import json
from collections.abc import Mapping

from langchain_core.documents import Document

from .utils import format_results, normalize_rows


CANDIDATE_MULTIPLIER = 10
MAX_DOCUMENT_TEXT_CHARS = 5000


def candidate_limit_for(top_k, max_top_k):
    return min(top_k * CANDIDATE_MULTIPLIER, max_top_k * CANDIDATE_MULTIPLIER)


def execute_ranked_search(
    search_fn,
    *,
    query: str,
    result_limit: int,
    max_top_k: int,
    rerank: bool,
    reranker=None,
) -> str:
    """Execute a search function with optional candidate expansion and reranking."""
    use_reranker = bool(rerank) and reranker is not None
    search_limit = (
        candidate_limit_for(result_limit, max_top_k)
        if use_reranker
        else result_limit
    )
    results = search_fn(search_limit)
    if use_reranker:
        results = rerank_search_results(
            results,
            query,
            reranker,
            top_k=result_limit,
            max_top_k=max_top_k,
        )
    return format_results(results, max_results=result_limit)


def rerank_search_results(
    results,
    query,
    reranker,
    *,
    top_k,
    max_top_k,
):
    """Fetch a bounded candidate pool, rerank it, and retain the original rows."""
    rows = normalize_rows(results)
    if not rows:
        return []

    candidate_limit = candidate_limit_for(top_k, max_top_k)
    rows = rows[:candidate_limit]
    documents = [
        Document(
            page_content=_document_text(row),
            metadata={"result_index": index},
        )
        for index, row in enumerate(rows)
    ]
    ranked_documents = reranker.rerank_documents(documents, query, top_k=top_k)

    ranked_rows = []
    for document in ranked_documents:
        row = dict(rows[document.metadata["result_index"]])
        row["reranker_score"] = document.metadata["relevance_score"]
        ranked_rows.append(row)
    return ranked_rows


def _document_text(row):
    node = row.get("node") if isinstance(row, Mapping) else None
    if node is None:
        properties = row
    elif isinstance(node, Mapping):
        properties = node.get("properties", node)
    elif hasattr(node, "items"):
        properties = dict(node.items())
    else:
        properties = {}

    if not isinstance(properties, Mapping):
        properties = {}

    parts = []
    for key in ("file_name", "subject", "date", "body"):
        value = properties.get(key)
        if value is None:
            continue
        text = str(value)
        if key == "body":
            text = text[:MAX_DOCUMENT_TEXT_CHARS]
        if text:
            parts.append(f"{key}: {text}")

    if not parts:
        # Fall back to safe scalar fields for unusual result shapes.
        scalar_fields = {
            str(key): value
            for key, value in properties.items()
            if str(key).casefold() not in {"embedding", "raw_text"}
            and isinstance(value, (str, int, float, bool))
        }
        if scalar_fields:
            parts.append(json.dumps(scalar_fields, ensure_ascii=False))

    return "\n".join(parts) or "(document has no searchable text fields)"
