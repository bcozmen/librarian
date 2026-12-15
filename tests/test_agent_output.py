import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from langchain_core.messages import AIMessageChunk, ToolMessage

from librarian.agent import Librarian


class FakeAgent:
    def stream(self, _input, stream_mode):
        if stream_mode == ["values", "tools"]:
            state = {"messages": ["final-state"]}
            yield "values", state
            yield "tools", {
                "event": "tool-started",
                "tool_call_id": "call-2",
                "tool_name": "cypher_query",
                "input": {"query": "MATCH ... RETURN ... LIMIT 10"},
            }
            return

        if stream_mode == ["messages", "tools"]:
            yield "messages", (
                AIMessageChunk(
                    content="The answer ",
                    usage_metadata={
                        "input_tokens": 12,
                        "output_tokens": 2,
                        "total_tokens": 14,
                    },
                ),
                {"langgraph_node": "model", "langgraph_step": 1},
            )
            yield "tools", {
                "event": "tool-started",
                "tool_call_id": "call-1",
                "tool_name": "vector_search",
                "input": {"query": "test question"},
            }
            yield "tools", {
                "event": "tool-finished",
                "tool_call_id": "call-1",
                "output": ToolMessage(
                    content=(
                        '{"results":[{"body":"private document text"}],'
                        '"returned_records":1,"total_records":1,"omitted_records":0}'
                    ),
                    tool_call_id="call-1",
                ),
            }
            yield "messages", (
                AIMessageChunk(
                    content="is 42.",
                    usage_metadata={
                        "input_tokens": 12,
                        "output_tokens": 5,
                        "total_tokens": 17,
                    },
                ),
                {"langgraph_node": "model", "langgraph_step": 1},
            )
            return

        assert stream_mode == "messages"
        yield AIMessageChunk(
            content="The answer ",
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 2,
                "total_tokens": 14,
            },
        ), {"langgraph_node": "model", "langgraph_step": 1}
        yield ToolMessage(content="retrieval payload", tool_call_id="call-1"), {
            "langgraph_node": "tools"
        }
        yield AIMessageChunk(
            content="is 42.",
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
            },
        ), {"langgraph_node": "model", "langgraph_step": 1}


class AskOutputTests(unittest.TestCase):
    def make_librarian(self):
        librarian = object.__new__(Librarian)
        librarian.agent = FakeAgent()
        librarian.last_run_stats = None
        return librarian

    def test_output_prints_stream_and_stats_but_returns_only_answer(self):
        librarian = self.make_librarian()
        output = io.StringIO()

        with redirect_stdout(output):
            answer = librarian.ask("question", stream=True, output=True)

        printed = output.getvalue()
        self.assertEqual(answer, "The answer is 42.")
        self.assertIn("The answer is 42.", printed)
        self.assertNotIn("retrieval payload", printed)
        self.assertIn("Input tokens: 12", printed)
        self.assertIn("Output tokens: 5", printed)
        self.assertIn("Total tokens: 17", printed)
        self.assertIn("Model calls: 1", printed)
        self.assertIn("Call 1: input 12, output 5, total 17", printed)
        self.assertGreater(librarian.last_run_stats["elapsed_seconds"], 0)
        self.assertGreater(librarian.last_run_stats["output_tokens_per_second"], 0)

    def test_stream_flag_without_output_returns_only_assistant_text(self):
        librarian = self.make_librarian()

        answer_chunks = list(librarian.ask("question", stream=True))

        self.assertEqual(answer_chunks, ["The answer ", "is 42."])

    def test_show_steps_prints_tool_trace_without_result_contents(self):
        librarian = self.make_librarian()
        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            answer = librarian.ask("question", stream=True, output=True, show_steps=True)

        self.assertEqual(answer, "The answer is 42.")
        self.assertIn("vector_search", stderr.getvalue())
        self.assertIn("test question", stderr.getvalue())
        self.assertIn("1 records returned", stderr.getvalue())
        self.assertNotIn("private document text", stderr.getvalue())
        self.assertIn("The answer is 42.", stdout.getvalue())

    def test_output_can_return_tool_calls_without_printing_them(self):
        librarian = self.make_librarian()
        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            answer, tool_calls = librarian.ask(
                "question", output=True, return_tool_calls=True
            )

        self.assertEqual(answer, "The answer is 42.")
        self.assertEqual(
            tool_calls,
            [
                {
                    "tool_call_id": "call-1",
                    "tool_name": "vector_search",
                    "arguments": {"query": "test question"},
                }
            ],
        )
        self.assertNotIn("vector_search", stdout.getvalue())
        self.assertNotIn("vector_search", stderr.getvalue())

    def test_show_steps_without_streaming_preserves_agent_state_return(self):
        librarian = self.make_librarian()
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            result = librarian.ask("question", show_steps=True)

        self.assertEqual(result, {"messages": ["final-state"]})
        self.assertIn("cypher_query", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()