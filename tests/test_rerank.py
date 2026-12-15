import json
import unittest

from langchain_core.documents import Document

from librarian.tools.rerank import (
    MAX_DOCUMENT_TEXT_CHARS,
    _document_text,
    candidate_limit_for,
    rerank_search_results,
)


class FakeNode:
    def __init__(self, properties):
        self._properties = properties

    def items(self):
        return self._properties.items()


class FakeReranker:
    def __init__(self):
        self.documents = []

    def rerank_documents(self, documents, query, *, top_k):
        self.documents = documents
        return [
            Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "relevance_score": 0.9 - i * 0.1},
            )
            for i, doc in enumerate(reversed(documents[-top_k:]))
        ]


class RerankHelpersTests(unittest.TestCase):
    def test_candidate_limit_for_caps_by_max_top_k(self):
        self.assertEqual(candidate_limit_for(4, 10), 40)
        self.assertEqual(candidate_limit_for(15, 10), 100)

    def test_rerank_search_results_handles_none_and_single_mapping(self):
        reranker = FakeReranker()
        self.assertEqual(
            rerank_search_results(None, "query", reranker, top_k=5, max_top_k=10),
            [],
        )

        ranked = rerank_search_results(
            {"file_name": "note.txt", "body": "Important content"},
            "query",
            reranker,
            top_k=5,
            max_top_k=10,
        )
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["file_name"], "note.txt")
        self.assertEqual(ranked[0]["reranker_score"], 0.9)

    def test_document_text_supports_node_objects_and_truncates_long_body(self):
        long_body = "x" * (MAX_DOCUMENT_TEXT_CHARS + 200)
        node = FakeNode({"file_name": "a.eml", "subject": "Hi", "body": long_body})
        text = _document_text({"node": node})

        self.assertIn("file_name: a.eml", text)
        self.assertIn("subject: Hi", text)
        body_line = [line for line in text.splitlines() if line.startswith("body: ")][0]
        self.assertEqual(len(body_line), len("body: ") + MAX_DOCUMENT_TEXT_CHARS)

    def test_document_text_falls_back_to_safe_scalars_and_omits_heavy_fields(self):
        text = _document_text(
            {
                "node": {
                    "properties": {
                        "title": "Org Chart",
                        "count": 12,
                        "embedding": [0.1, 0.2],
                        "raw_text": "very long raw source",
                    }
                }
            }
        )
        parsed = json.loads(text)
        self.assertEqual(parsed, {"title": "Org Chart", "count": 12})
        self.assertEqual(_document_text({}), "(document has no searchable text fields)")


if __name__ == "__main__":
    unittest.main()
