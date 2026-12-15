import json
import re

from langchain.tools import tool
from .utils import build_results_payload


def bound_cypher_query(query, max_results):
    """Apply a database-side row cap even when the generated query omits LIMIT."""
    if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 1:
        raise ValueError("max_results must be a positive integer")
    query = query.strip().removesuffix(";").strip()
    if not query:
        raise ValueError("query must not be empty")

    limit_tokens = _top_level_limit_tokens(query)
    enforced_limit = max_results + 1
    if limit_tokens:
        if len(limit_tokens) > 1:
            raise ValueError("query must have at most one top-level LIMIT")
        _, end = limit_tokens[0]
        match = re.fullmatch(r"\s+(\d+)\s*", query[end:])
        if not match:
            raise ValueError("top-level LIMIT must use an integer literal")
        requested_limit = int(match.group(1))
        return query[:end] + f" {min(requested_limit, enforced_limit)}"

    return f"{query}\nLIMIT {enforced_limit}"


def _top_level_limit_tokens(query):
    """Find LIMIT keywords outside strings, comments, and nested expressions."""
    tokens = []
    stack = []
    quote = None
    line_comment = False
    block_comment = False
    index = 0

    while index < len(query):
        char = query[index]
        next_char = query[index + 1] if index + 1 < len(query) else ""

        if line_comment:
            if char == "\n":
                line_comment = False
            index += 1
            continue
        if block_comment:
            if char == "*" and next_char == "/":
                block_comment = False
                index += 2
            else:
                index += 1
            continue
        if quote is not None:
            if char == "\\":
                index += 2
            elif char == quote:
                if next_char == quote:
                    index += 2
                else:
                    quote = None
                    index += 1
            else:
                index += 1
            continue

        if char == "/" and next_char == "/":
            line_comment = True
            index += 2
            continue
        if char == "/" and next_char == "*":
            block_comment = True
            index += 2
            continue
        if char in {"'", '"', "`"}:
            quote = char
            index += 1
            continue
        if char in "([{":
            stack.append(char)
            index += 1
            continue
        if char in ")]}" and stack:
            stack.pop()
            index += 1
            continue
        if not stack and (char.isalpha() or char == "_"):
            start = index
            index += 1
            while index < len(query) and (query[index].isalnum() or query[index] == "_"):
                index += 1
            if query[start:index].upper() == "LIMIT":
                tokens.append((start, index))
            continue
        index += 1

    return tokens


def create_query_search_tool(backend, max_results=200):
    if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 1:
        raise ValueError("max_results must be a positive integer")
    max_results = min(max_results, 200)

    @tool
    def cypher_query(query: str) -> str:
        """Query the Neo4j knowledge graph with a read-only Cypher statement.

        Use for people, departments, teams, document types, relationships,
        filtering, and aggregations. Every :Person node currently represents an
        employee; there are no other person categories. The graph contains
        :Person, :Department, :Team, and :Document nodes. Documents may also
        have labels such as
        :Email, :Meeting, :Agenda, :Calendar, or :Re. Common directed edges are
        Person-to-Document (:SENT, :RECEIVED, :ORGANIZED, :ATTENDED),
        Person-to-Department (:BELONGS_TO_DEPARTMENT, :HEADS_DEPARTMENT),
        Person-to-Team (:BELONGS_TO_TEAM), and reply-to-document
        (:REPLIED_TO; the replying document points to the original).

        Bind relationship variables in MATCH or OPTIONAL MATCH before using
        them in RETURN. Pattern expressions in RETURN cannot introduce new
        variables. For example, use
        MATCH (d:Document)
        OPTIONAL MATCH (sender:Person)-[:SENT]->(d)
        RETURN d.file_name, sender.name AS sender
        rather than returning an unbound pattern such as (p)-[:SENT]->(d).
        Use `labels(n)` for node labels, `type(r)` for relationship types (not
        `r.type` or `labels(r)`), `CONTAINS` for substring matching, and
        `date('YYYY-MM-DD')` when comparing `d.date` (which is a Neo4j DATE,
        not a string).

        Only read-only Cypher is supported, and the configured Neo4j database
        must be read-only. The query is capped in Neo4j at 201 rows;
        at most 200 are returned, even if you forget LIMIT. Still add an
        appropriate LIMIT (and use SKIP to page) for intent and ordering. Use an
        aggregate for count-only questions. If query_limit_reached is true, the
        output cap was reached and more matches may exist. Stored embeddings and
        raw_text are always removed from formatted results, including explicitly
        selected fields. Output is also capped at 24,000 characters and long
        strings are truncated. Use fulltext_search or vector_search for document
        retrieval rather than writing a broad graph query.

        Args:
            query: A single read-only Cypher query, such as MATCH/WHERE/RETURN.
        """
        try:
            bounded_query = bound_cypher_query(query, max_results)
            query_results = backend.execute_safe(bounded_query) or []
        except Exception as exc:
            return json.dumps(
                {
                    "status": "error",
                    "failed": True,
                    "message": str(exc),
                },
                indent=2,
                ensure_ascii=False,
            )

        query_limit_reached = len(query_results) >= max_results
        payload = build_results_payload(query_results[:max_results], max_results=max_results)
        payload["query_limit_reached"] = query_limit_reached
        return json.dumps(payload, indent=2, ensure_ascii=False)

    return cypher_query
