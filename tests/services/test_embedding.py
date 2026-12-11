import unittest
from unittest.mock import Mock, patch

import requests

from librarian.config import Config
from librarian.services.embedding import Embedding


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.url = "http://embedding.test"
        self.config_patcher = patch.object(Config, "EMBEDDING_URL", self.url)
        self.config_patcher.start()
        self.addCleanup(self.config_patcher.stop)

    @staticmethod
    def response(payload):
        response = Mock()
        response.json.return_value = payload
        return response

    @patch("librarian.services.embedding.requests.get")
    def test_initialization_discovers_first_model(self, get):
        get.return_value = self.response(
            {"data": [{"id": "embedding-model"}, {"id": "ignored-model"}]}
        )

        embedding = Embedding()

        self.assertEqual(embedding.url, self.url)
        self.assertEqual(embedding.model, "embedding-model")
        get.assert_called_once_with(f"{self.url}/v1/models", timeout=20)

    @patch("librarian.services.embedding.requests.get")
    def test_initialization_fails_when_server_has_no_models(self, get):
        get.return_value = self.response({"data": []})

        with self.assertRaisesRegex(RuntimeError, "No models found"):
            Embedding()

    @patch("librarian.services.embedding.requests.get")
    def test_model_discovery_http_errors_are_propagated(self, get):
        get.return_value.raise_for_status.side_effect = requests.HTTPError("failed")

        with self.assertRaises(requests.HTTPError):
            Embedding()

    @patch("librarian.services.embedding.requests.post")
    @patch("librarian.services.embedding.requests.get")
    def test_embed_documents_preserves_input_order(self, get, post):
        get.return_value = self.response({"data": [{"id": "embedding-model"}]})
        post.return_value = self.response(
            {
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            }
        )
        embedding = Embedding()

        vectors = embedding.embed_documents(["first", "second"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        post.assert_called_once_with(
            f"{self.url}/v1/embeddings",
            json={
                "model": "embedding-model",
                "input": ["first", "second"],
                "encoding_format": "float",
            },
            timeout=60,
        )

    @patch("librarian.services.embedding.requests.post")
    @patch("librarian.services.embedding.requests.get")
    def test_embed_documents_accepts_a_single_string(self, get, post):
        get.return_value = self.response({"data": [{"id": "embedding-model"}]})
        post.return_value = self.response(
            {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
        )
        embedding = Embedding()

        self.assertEqual(embedding.embed_documents("one passage"), [[0.1, 0.2]])
        self.assertEqual(post.call_args.kwargs["json"]["input"], ["one passage"])

    @patch("librarian.services.embedding.requests.post")
    @patch("librarian.services.embedding.requests.get")
    def test_embed_query_adds_instruction(self, get, post):
        get.return_value = self.response({"data": [{"id": "embedding-model"}]})
        post.return_value = self.response(
            {"data": [{"index": 0, "embedding": [0.3, 0.4]}]}
        )
        instruction = "Find passages that answer the query."
        embedding = Embedding(instruction=instruction)

        vectors = embedding.embed_query("What is Python?")

        self.assertEqual(vectors, [[0.3, 0.4]])
        self.assertEqual(
            post.call_args.kwargs["json"]["input"],
            [f"Instruct: {instruction}\nQuery: What is Python?"],
        )

    @patch("librarian.services.embedding.requests.post")
    @patch("librarian.services.embedding.requests.get")
    def test_embed_query_supports_multiple_queries(self, get, post):
        get.return_value = self.response({"data": [{"id": "embedding-model"}]})
        post.return_value = self.response(
            {
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ]
            }
        )
        embedding = Embedding()

        vectors = embedding.embed_query(["first?", "second?"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(
            post.call_args.kwargs["json"]["input"],
            [
                "Instruct: Given a question, retrieve passages that answer the question.\nQuery: first?",
                "Instruct: Given a question, retrieve passages that answer the question.\nQuery: second?",
            ],
        )

    @patch("librarian.services.embedding.requests.post")
    @patch("librarian.services.embedding.requests.get")
    def test_embedding_http_errors_are_propagated(self, get, post):
        get.return_value = self.response({"data": [{"id": "embedding-model"}]})
        post.return_value.raise_for_status.side_effect = requests.HTTPError("failed")
        embedding = Embedding()

        with self.assertRaises(requests.HTTPError):
            embedding.embed_documents(["passage"])


if __name__ == "__main__":
    unittest.main()