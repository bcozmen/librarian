import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from librarian.config import Config
from librarian.services.backend import get_backend
from librarian.services.llm import get_llm
from librarian.services.utils import build_v1_url, get_model_name


class ServiceUtilsTests(unittest.TestCase):
    def test_build_v1_url_normalizes_trailing_slashes_and_v1_prefix(self):
        self.assertEqual(build_v1_url("http://host:8005", "models"), "http://host:8005/v1/models")
        self.assertEqual(build_v1_url("http://host:8005/", "/embeddings"), "http://host:8005/v1/embeddings")
        self.assertEqual(build_v1_url("http://host:8005/v1", "rerank"), "http://host:8005/v1/rerank")
        self.assertEqual(build_v1_url("http://host:8005/v1/", "models"), "http://host:8005/v1/models")

    def test_build_v1_url_rejects_missing_base_url(self):
        with self.assertRaises(ValueError):
            build_v1_url(None, "models")
        with self.assertRaises(ValueError):
            build_v1_url("   ", "models")

    @patch("librarian.services.utils.requests.get")
    def test_get_model_name_handles_existing_v1_and_errors(self, get):
        ok_response = Mock()
        ok_response.json.return_value = {"data": [{"id": "qwen4"}]}
        get.return_value = ok_response

        self.assertEqual(get_model_name("http://llm.test/v1"), "qwen4")
        get.assert_called_once_with("http://llm.test/v1/models", timeout=20)

        empty_response = Mock()
        empty_response.json.return_value = {"data": []}
        get.return_value = empty_response
        with self.assertRaisesRegex(RuntimeError, "No models found"):
            get_model_name("http://llm.test")

        err_response = Mock()
        err_response.raise_for_status.side_effect = requests.HTTPError("boom")
        get.return_value = err_response
        with self.assertRaises(requests.HTTPError):
            get_model_name("http://llm.test")


class ServiceFactoryTests(unittest.TestCase):
    @patch("librarian.services.llm.ChatOpenAI")
    @patch("librarian.services.llm.get_model_name", return_value="qwen4-35b")
    def test_get_llm_configures_chat_openai(self, get_model, chat_openai):
        with patch.object(Config, "LLM_URL", "http://llm.test/v1"):
            llm = get_llm()

        get_model.assert_called_once_with("http://llm.test/v1")
        chat_openai.assert_called_once()
        kwargs = chat_openai.call_args.kwargs
        self.assertEqual(kwargs["model"], "qwen4-35b")
        self.assertEqual(kwargs["base_url"], "http://llm.test/v1")
        self.assertEqual(kwargs["api_key"], "EMPTY")
        self.assertTrue(kwargs["stream_usage"])
        self.assertIs(llm, chat_openai.return_value)

    @patch("librarian.services.backend.LangChainBackend")
    @patch("librarian.services.backend.Neo4jBackend")
    def test_get_backend_builds_cypher_and_prompt_backends(self, neo4j_cls, lc_cls):
        with (
            patch.object(Config, "NEO4J_URI", "bolt://neo4j:7687"),
            patch.object(Config, "NEO4J_USERNAME", "neo4j"),
            patch.object(Config, "NEO4J_PASSWORD", "secret"),
            patch.object(Config, "NEO4J_DATABASE", "neo4j"),
            patch.object(Config, "QUERY_DIRECTORY", "/tmp/queries"),
        ):
            cypher_backend, prompt_backend = get_backend()

        neo4j_cls.assert_called_once_with(
            uri="bolt://neo4j:7687",
            username="neo4j",
            password="secret",
            database="neo4j",
            query_registry_path=str(Path("/tmp/queries") / "cypher"),
        )
        lc_cls.assert_called_once_with(
            query_registry_path=str(Path("/tmp/queries") / "prompt"),
        )
        self.assertIs(cypher_backend, neo4j_cls.return_value)
        self.assertIs(prompt_backend, lc_cls.return_value)

    def test_get_backend_requires_query_directory(self):
        with patch.object(Config, "QUERY_DIRECTORY", None):
            with self.assertRaisesRegex(ValueError, "QUERY_DIRECTORY"):
                get_backend()


if __name__ == "__main__":
    unittest.main()
