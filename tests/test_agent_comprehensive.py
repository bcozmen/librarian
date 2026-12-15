import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage

from librarian.agent import Librarian
from librarian.reporting import (
    build_run_stats,
    print_response,
    print_tool_event,
    record_model_call,
    text_from_content,
    tool_output_summary,
)


class LibrarianInitAndAskTests(unittest.TestCase):
    def test_init_rejects_invalid_positive_int_parameters(self):
        for kwargs in [
            {"top_k": 0},
            {"top_k": -1},
            {"top_k": True},
            {"top_k": 1.5},
            {"max_research_calls": 0},
            {"max_default_calls": False},
            {"max_top_k": "10"},
        ]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Librarian(**kwargs)

    @patch("librarian.agent.create_agent")
    @patch("librarian.agent.Reranker")
    @patch("librarian.agent.Embedding")
    @patch("librarian.agent.get_llm")
    @patch("librarian.agent.get_backend")
    def test_init_clamps_top_k_and_wires_tools_and_middleware(
        self, get_backend, get_llm, embedding_cls, reranker_cls, create_agent
    ):
        cypher_backend = MagicMock()
        prompt_backend = MagicMock()
        prompt_backend.execute.return_value = "system prompt"
        get_backend.return_value = (cypher_backend, prompt_backend)

        librarian = Librarian(top_k=100, max_top_k=25, max_research_calls=5, max_default_calls=30)

        self.assertEqual(librarian.top_k, 25)
        self.assertEqual(librarian.max_top_k, 25)
        reranker_cls.assert_called_once_with(top_k=25)
        create_agent.assert_called_once()
        self.assertEqual(len(librarian.tools), 10)  # 3 search + 7 default tools

    def test_ask_rejects_stream_with_return_tool_calls(self):
        librarian = object.__new__(Librarian)
        with self.assertRaisesRegex(ValueError, "return_tool_calls"):
            librarian.ask("hello", stream=True, return_tool_calls=True)

    def test_ask_non_streaming_returns_state_and_extracted_tool_calls(self):
        librarian = object.__new__(Librarian)
        librarian.agent = MagicMock()
        librarian.agent.invoke.return_value = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "tc-1", "name": "cypher_query", "args": {"query": "MATCH (n) RETURN n"}}],
                ),
                ToolMessage(content="{}", tool_call_id="tc-1", name="cypher_query"),
                AIMessage(content="Done."),
            ]
        }

        response, tool_calls = librarian.ask("who?", return_tool_calls=True)
        self.assertEqual(response["messages"][-1].content, "Done.")
        self.assertEqual(
            tool_calls,
            [
                {
                    "tool_call_id": "tc-1",
                    "tool_name": "cypher_query",
                    "arguments": {"query": "MATCH (n) RETURN n"},
                }
            ],
        )


class ReportingHelpersTests(unittest.TestCase):
    def test_text_from_content_handles_strings_and_blocks(self):
        self.assertEqual(text_from_content("hello"), "hello")
        self.assertEqual(
            text_from_content(["a", {"type": "text", "text": "b"}, {"type": "thinking", "text": "hidden"}]),
            "ab",
        )
        self.assertEqual(text_from_content(123), "")

    def test_model_call_usage_snapshots_and_build_run_stats(self):
        calls = []
        record_model_call(calls, "call-1", {"prompt_tokens": 10, "completion_tokens": 4})
        record_model_call(calls, "call-1", {"input_tokens": 10, "output_tokens": 6})
        record_model_call(calls, "call-2", {"input_tokens": 5, "output_tokens": 2})

        stats = build_run_stats(calls, elapsed_seconds=2.0)
        self.assertEqual(stats["input_tokens"], 15)
        self.assertEqual(stats["output_tokens"], 8)
        self.assertEqual(stats["total_tokens"], 23)
        self.assertEqual(stats["model_calls"], [
            {"input_tokens": 10, "output_tokens": 6, "total_tokens": 16},
            {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        ])
        self.assertEqual(stats["output_tokens_per_second"], 4.0)

        zero_elapsed = build_run_stats([{"input_tokens": None, "output_tokens": 5, "total_tokens": None}], elapsed_seconds=0.0)
        self.assertIsNone(zero_elapsed["output_tokens_per_second"])

    def test_print_tool_event_and_tool_output_summary_variants(self):
        tool_names = {}
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            print_tool_event(
                {
                    "event": "tool-started",
                    "tool_call_id": "1",
                    "tool_name": "fulltext_search",
                    "input": {"query": "x" * 1300},
                },
                tool_names,
            )
            print_tool_event({"event": "tool-output-delta", "tool_call_id": "1"}, tool_names)
            print_tool_event(
                {"event": "tool-error", "tool_call_id": "1", "message": "timeout"},
                tool_names,
            )

        err_text = stderr.getvalue()
        self.assertIn("[tool:start] fulltext_search", err_text)
        self.assertIn("… [truncated]", err_text)
        self.assertIn("[tool:progress] fulltext_search", err_text)
        self.assertIn("[tool:error] fulltext_search: timeout", err_text)

        self.assertIn("4 characters", tool_output_summary("text"))
        self.assertIn("structured output hidden", tool_output_summary('{"ok": true}'))
        self.assertIn("2 content blocks", tool_output_summary(["a", "b"]))

    def test_print_response_formats_steps(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            print_response(
                {
                    "messages": [
                        AIMessage(
                            content="Checking",
                            tool_calls=[{"id": "1", "name": "count_items", "args": {"items": [1]}}],
                        ),
                        ToolMessage(content='{"count": 1}', tool_call_id="1", name="count_items"),
                    ]
                }
            )
        out = stdout.getvalue()
        self.assertIn("STEP 0", out)
        self.assertIn("Tool: count_items", out)
        self.assertIn("TOOL NAME: count_items", out)


if __name__ == "__main__":
    unittest.main()
