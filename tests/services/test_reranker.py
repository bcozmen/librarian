import unittest
from unittest.mock import Mock, patch

import requests
from langchain_core.documents import Document

from librarian.config import Config
from librarian.services.reranker import Reranker


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.url = "http://reranker.test/"
        self.config_patcher = patch.object(Config, "RERANKER_URL", self.url)
        self.config_patcher.start()
        self.addCleanup(self.config_patcher.stop)

    @staticmethod
    def response(payload):
        response = Mock()
        response.json.return_value = payload
        return response

    @patch("librarian.services.reranker.requests.get")
    def test_initialization_discovers_model_and_keeps_top_n(self, get):
        get.return_value = self.response({"data": [{"id": "rerank-model"}]})

        reranker = Reranker(top_n=3)

        self.assertEqual(reranker.url, "http://reranker.test")
        self.assertEqual(reranker.model, "rerank-model")
        self.assertEqual(reranker.top_n, 3)
        get.assert_called_once_with(f"{self.url}v1/models", timeout=20)

    @patch("librarian.services.reranker.requests.get")
    def test_initialization_fails_when_server_has_no_models(self, get):
        get.return_value = self.response({"data": []})

        with self.assertRaisesRegex(RuntimeError, "No models found"):
            Reranker()

    @patch("librarian.services.reranker.requests.post")
    @patch("librarian.services.reranker.requests.get")
    def test_compress_empty_documents_skips_rerank_request(self, get, post):
        get.return_value = self.response({"data": [{"id": "rerank-model"}]})
        reranker = Reranker()

        self.assertEqual(reranker.compress_documents([], "query"), [])
        post.assert_not_called()

    @patch("librarian.services.reranker.requests.post")
    @patch("librarian.services.reranker.requests.get")
    def test_compress_sorts_by_score_limits_results_and_preserves_metadata(self, get, post):
        get.return_value = self.response({"data": [{"id": "rerank-model"}]})
        post.return_value = self.response(
            {
                "results": [
                    {"index": 0, "relevance_score": 0.2},
                    {"index": 2, "relevance_score": 0.95},
                    {"index": 1, "relevance_score": 0.6},
                ]
            }
        )
        documents = [
            Document(page_content="low", metadata={"source": "a"}),
            Document(page_content="middle", metadata={"source": "b"}),
            Document(page_content="high", metadata={"source": "c"}),
        ]
        reranker = Reranker(top_n=2)

        ranked = reranker.compress_documents(documents, "find relevant")

        self.assertEqual([doc.page_content for doc in ranked], ["high", "middle"])
        self.assertEqual(
            [doc.metadata for doc in ranked],
            [
                {"source": "c", "relevance_score": 0.95},
                {"source": "b", "relevance_score": 0.6},
            ],
        )
        post.assert_called_once_with(
            "http://reranker.test/v1/rerank",
            json={
                "model": "rerank-model",
                "query": "find relevant",
                "documents": ["low", "middle", "high"],
                "top_n": 3,
            },
            timeout=60,
        )

    @patch("librarian.services.reranker.requests.post")
    @patch("librarian.services.reranker.requests.get")
    def test_rerank_scores_are_returned_in_original_document_order(self, get, post):
        get.return_value = self.response({"data": [{"id": "rerank-model"}]})
        post.return_value = self.response(
            {
                "results": [
                    {"index": 1, "relevance_score": 0.8},
                    {"index": 0, "relevance_score": 0.1},
                ]
            }
        )
        reranker = Reranker()
        documents = [Document(page_content="first"), Document(page_content="second")]

        self.assertEqual(reranker._rerank("query", documents), [0.1, 0.8])

    @patch("librarian.services.reranker.requests.post")
    @patch("librarian.services.reranker.requests.get")
    def test_rerank_documents_honors_a_smaller_per_call_top_k(self, get, post):
        get.return_value = self.response({"data": [{"id": "rerank-model"}]})
        post.return_value = self.response({
            "results": [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.8},
                {"index": 2, "relevance_score": 0.5},
            ]
        })
        reranker = Reranker(top_k=5)
        documents = [Document(page_content=str(index)) for index in range(3)]

        ranked = reranker.rerank_documents(documents, "query", top_k=2)

        self.assertEqual([document.page_content for document in ranked], ["1", "2"])

    @patch("librarian.services.reranker.requests.post")
    @patch("librarian.services.reranker.requests.get")
    def test_reranker_http_errors_are_propagated(self, get, post):
        get.return_value = self.response({"data": [{"id": "rerank-model"}]})
        post.return_value.raise_for_status.side_effect = requests.HTTPError("failed")
        reranker = Reranker()

        with self.assertRaises(requests.HTTPError):
            reranker.compress_documents([Document(page_content="passage")], "query")


if __name__ == "__main__":
    unittest.main()
