import json
import unittest
from datetime import date
from unittest.mock import Mock

from langchain_core.documents import Document
from librarian.tools.fulltext_search import create_fulltext_search_tool
from librarian.tools.query_search import bound_cypher_query, create_query_search_tool
from librarian.tools.vector_search import create_vector_search_tool
from librarian.tools.utils import format_results


class FakeNode:
    def __init__(self, labels, properties, element_id="node-1"):
        self.labels = labels
        self._properties = properties
        self.element_id = element_id

    def items(self):
        return self._properties.items()


class FakeRelationship:
    def __init__(self, start_node, end_node, properties=None):
        self.type = "SENT"
        self.start_node = start_node
        self.end_node = end_node
        self._properties = properties or {}

    def items(self):
        return self._properties.items()


class FormatResultsTests(unittest.TestCase):
    def test_formats_document_search_records_and_omits_heavy_node_fields(self):
        document = FakeNode(
            {"Document", "Email"},
            {
                "file_name": "email-1.eml",
                "subject": "Planning",
                "date": date(2026, 12, 15),
                "body": "Let's meet next week.",
                "raw_text": "original source",
                "embedding": [0.1, 0.2],
            },
        )

        result = json.loads(format_results([{"node": document, "score": 0.9}]))

        self.assertEqual(result["total_records"], 1)
        record = result["results"][0]
        self.assertEqual(record["node"]["labels"], ["Document", "Email"])
        self.assertEqual(record["node"]["properties"]["date"], "2026-12-15")
        self.assertEqual(record["node"]["properties"]["body"], "Let's meet next week.")
        self.assertNotIn("raw_text", record["node"]["properties"])
        self.assertNotIn("embedding", record["node"]["properties"])
        self.assertEqual(record["score"], 0.9)

    def test_preserves_arbitrary_query_columns_and_serializes_relationships(self):
        person = FakeNode({"Person"}, {"name": "Alex", "email": "alex@example.com"})
        document = FakeNode({"Document", "Email"}, {"file_name": "email-1.eml"})
        relationship = FakeRelationship(person, document)

        result = json.loads(format_results([{
            "sender": person,
            "message": document,
            "edge": relationship,
            "count": 1,
        }]))
        row = result["results"][0]

        self.assertEqual(row["sender"]["properties"]["name"], "Alex")
        self.assertEqual(row["message"]["properties"]["file_name"], "email-1.eml")
        self.assertEqual(row["edge"]["type"], "SENT")
        self.assertEqual(row["edge"]["start_node"]["identity"]["email"], "alex@example.com")
        self.assertEqual(row["count"], 1)

    def test_reports_omitted_rows_and_truncates_long_strings(self):
        result = json.loads(format_results(
            [{"text": "abcdefgh"}, {"value": 2}],
            max_results=1,
            max_string_chars=4,
        ))

        self.assertEqual(result["returned_records"], 1)
        self.assertEqual(result["total_records"], 2)
        self.assertEqual(result["omitted_records"], 1)
        self.assertEqual(result["results"][0]["text"], "abcd… [truncated]")

    def test_handles_empty_and_single_mapping_results(self):
        self.assertEqual(json.loads(format_results(None))["results"], [])
        result = json.loads(format_results({"total": 3}))
        self.assertEqual(result["results"], [{"total": 3}])

    def test_omits_heavy_fields_from_all_result_mappings(self):
        result = json.loads(format_results([{
            "body": "Useful content",
            "raw_text": "Do not include this",
            "embedding": [0.1, 0.2],
            "metadata": {"RAW_TEXT": "Also omit this"},
        }]))
        row = result["results"][0]

        self.assertEqual(row["body"], "Useful content")
        self.assertNotIn("raw_text", row)
        self.assertNotIn("embedding", row)
        self.assertNotIn("RAW_TEXT", row["metadata"])

    def test_supports_complete_rosters_larger_than_ten_rows(self):
        class FakeBackend:
            def execute_safe(self, query):
                self.query = query
                return [{"name": f"Employee {index}"} for index in range(120)]

        backend = FakeBackend()
        tool = create_query_search_tool(backend)
        result = json.loads(tool.invoke({"query": "MATCH (p:Person) RETURN p.name AS name"}))

        self.assertEqual(result["returned_records"], 120)
        self.assertEqual(result["total_records"], 120)
        self.assertEqual(result["omitted_records"], 0)
        self.assertFalse(result["query_limit_reached"])
        self.assertEqual(result["results"][-1]["name"], "Employee 119")
        self.assertTrue(backend.query.endswith("LIMIT 201"))

    def test_cypher_limit_is_added_without_rewriting_return_expressions(self):
        raw_query = (
            "MATCH (d:Document) WHERE d.subject CONTAINS 'Milestone' "
            "RETURN d.file_name, d.subject, d.date LIMIT 50;"
        )
        query = bound_cypher_query(raw_query, max_results=200)

        self.assertEqual(query, raw_query[:-1])

    def test_cypher_caps_large_existing_limit_and_preserves_smaller_limit(self):
        capped = bound_cypher_query("MATCH (n) RETURN n LIMIT 500", max_results=200)
        preserved = bound_cypher_query("MATCH (n) RETURN n LIMIT 50", max_results=200)

        self.assertTrue(capped.endswith("LIMIT 201"))
        self.assertTrue(preserved.endswith("LIMIT 50"))

    def test_cypher_limit_scanner_ignores_nested_and_quoted_keywords(self):
        query = bound_cypher_query(
            "CALL { MATCH (n) RETURN n LIMIT 500 } "
            "RETURN 'LIMIT 900' AS note",
            max_results=200,
        )

        self.assertTrue(query.endswith("LIMIT 201"))
        self.assertIn("RETURN 'LIMIT 900' AS note\nLIMIT 201", query)

    def test_cypher_tool_flags_when_database_row_cap_is_reached(self):
        class FakeBackend:
            def execute_safe(self, query):
                self.query = query
                return [{"name": f"Employee {index}"} for index in range(201)]

        backend = FakeBackend()
        tool = create_query_search_tool(backend, max_results=500)
        result = json.loads(tool.invoke({"query": "MATCH (p:Person) RETURN p.name AS name"}))

        self.assertTrue(backend.query.endswith("LIMIT 201"))
        self.assertEqual(result["returned_records"], 200)
        self.assertTrue(result["query_limit_reached"])

    def test_cypher_tool_returns_database_errors_instead_of_raising(self):
        class FakeBackend:
            def execute_safe(self, query):
                raise RuntimeError("Invalid input '}': expected MATCH or RETURN")

        tool = create_query_search_tool(FakeBackend())
        result = json.loads(
            tool.invoke({"query": "CALL {} YIELD node RETURN 0 LIMIT 1"})
        )

        self.assertEqual(result["status"], "error")
        self.assertTrue(result["failed"])
        self.assertIn("Invalid input '}'", result["message"])


    def test_serialized_size_cap_reports_rows_that_do_not_fit(self):
        result_json = format_results(
            [{"name": f"Employee {index}"} for index in range(20)],
            max_results=200,
            max_output_chars=400,
        )
        result = json.loads(result_json)

        self.assertLessEqual(len(result_json), 400)
        self.assertGreater(result["omitted_records"], 0)
        self.assertEqual(
            result["returned_records"] + result["omitted_records"],
            result["total_records"],
        )


class SearchTopKTests(unittest.TestCase):
    def test_fulltext_top_k_defaults_and_clamps_to_maximum(self):
        backend = Mock()
        backend.execute.return_value = [{"name": "match"}]
        tool = create_fulltext_search_tool(backend, limit=7, max_top_k=12)

        tool.invoke({"query": "planning"})
        self.assertEqual(backend.execute.call_args.kwargs["limit"], 7)

        tool.invoke({"query": "planning", "top_k": 100})
        self.assertEqual(backend.execute.call_args.kwargs["limit"], 12)

    def test_vector_search_uses_requested_top_k(self):
        backend = Mock()
        backend.execute.return_value = [{"name": "match"}]
        tool = create_vector_search_tool(
            backend,
            embedding_fn=lambda _query: [[0.1, 0.2]],
            instruction="Find related documents",
            limit=10,
            max_top_k=20,
        )

        tool.invoke({"query": "project planning", "top_k": 4})

        self.assertEqual(backend.execute.call_args.kwargs["limit"], 4)

    def test_nonpositive_search_top_k_is_clamped_to_one(self):
        backend = Mock()
        backend.execute.return_value = []
        tool = create_fulltext_search_tool(backend, limit=10, max_top_k=20)

        tool.invoke({"query": "planning", "top_k": 0})

        self.assertEqual(backend.execute.call_args.kwargs["limit"], 1)

    def test_fulltext_search_skips_reranker_by_default_and_reranks_when_enabled(self):
        class FakeReranker:
            def __init__(self):
                self.calls = 0

            def rerank_documents(self, documents, query, *, top_k):
                self.calls += 1
                self.query = query
                self.candidate_count = len(documents)
                return [
                    Document(
                        page_content=document.page_content,
                        metadata={
                            **document.metadata,
                            "relevance_score": 1.0 - (index * 0.1),
                        },
                    )
                    for index, document in enumerate(reversed(documents[-top_k:]))
                ]

        backend = Mock()
        backend.execute.return_value = [
            {
                "node": {
                    "file_name": f"email-{index}.eml",
                    "subject": f"Subject {index}",
                    "body": f"Message content {index}",
                },
                "score": 1.0 - index * 0.01,
            }
            for index in range(20)
        ]
        reranker = FakeReranker()
        tool = create_fulltext_search_tool(
            backend,
            limit=2,
            max_top_k=5,
            reranker=reranker,
        )

        # Default rerank=False: no reranking, fetches exact top_k
        default_result = json.loads(tool.invoke({"query": "planning", "top_k": 2}))
        self.assertEqual(backend.execute.call_args.kwargs["limit"], 2)
        self.assertEqual(reranker.calls, 0)
        self.assertEqual(default_result["returned_records"], 2)
        self.assertNotIn("reranker_score", default_result["results"][0])

        # Explicit rerank=True: fetches 10x top_k and reranks
        reranked_result = json.loads(
            tool.invoke({"query": "planning", "top_k": 2, "rerank": True})
        )
        self.assertEqual(backend.execute.call_args.kwargs["limit"], 20)
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(reranker.query, "planning")
        self.assertEqual(reranker.candidate_count, 20)
        self.assertEqual(reranked_result["returned_records"], 2)
        self.assertEqual(reranked_result["results"][0]["node"]["file_name"], "email-19.eml")
        self.assertIn("reranker_score", reranked_result["results"][0])

    def test_vector_search_reranks_by_default_and_can_skip_reranker(self):
        class FakeReranker:
            def __init__(self):
                self.calls = 0

            def rerank_documents(self, documents, query, *, top_k):
                self.calls += 1
                self.query = query
                self.candidate_count = len(documents)
                return [
                    Document(
                        page_content=document.page_content,
                        metadata={
                            **document.metadata,
                            "relevance_score": 0.9 - (index * 0.1),
                        },
                    )
                    for index, document in enumerate(reversed(documents[-top_k:]))
                ]

        backend = Mock()
        backend.execute.return_value = [
            {
                "node": {
                    "file_name": f"doc-{index}.txt",
                    "subject": f"Topic {index}",
                    "body": f"Body {index}",
                },
                "score": 0.95 - index * 0.01,
            }
            for index in range(20)
        ]
        reranker = FakeReranker()
        tool = create_vector_search_tool(
            backend,
            embedding_fn=lambda _query: [[0.1, 0.2]],
            instruction="Find related documents",
            limit=2,
            max_top_k=5,
            reranker=reranker,
        )

        # Default rerank=True: fetches 10x top_k and reranks
        reranked_result = json.loads(tool.invoke({"query": "onboarding", "top_k": 2}))
        self.assertEqual(backend.execute.call_args.kwargs["limit"], 20)
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(reranker.query, "onboarding")
        self.assertEqual(reranker.candidate_count, 20)
        self.assertEqual(reranked_result["results"][0]["node"]["file_name"], "doc-19.txt")
        self.assertIn("reranker_score", reranked_result["results"][0])

        # Explicit rerank=False: skips reranker and fetches exact top_k
        raw_result = json.loads(
            tool.invoke({"query": "onboarding", "top_k": 2, "rerank": False})
        )
        self.assertEqual(backend.execute.call_args.kwargs["limit"], 2)
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(raw_result["returned_records"], 2)
        self.assertNotIn("reranker_score", raw_result["results"][0])


class BoundCypherQueryValidationTests(unittest.TestCase):
    def test_rejects_invalid_queries_and_handles_comments(self):
        with self.assertRaises(ValueError):
            bound_cypher_query("   ", max_results=10)
        with self.assertRaises(ValueError):
            bound_cypher_query("MATCH (n) RETURN n", max_results=0)
        with self.assertRaises(ValueError):
            bound_cypher_query("MATCH (n) RETURN n LIMIT $n", max_results=10)
        with self.assertRaises(ValueError):
            bound_cypher_query("MATCH (n) RETURN n LIMIT 5 LIMIT 10", max_results=10)

        commented = bound_cypher_query(
            "/* LIMIT 1 */ // LIMIT 2\nMATCH (n) RETURN n",
            max_results=10,
        )
        self.assertTrue(commented.endswith("LIMIT 11"))


if __name__ == "__main__":
    unittest.main()