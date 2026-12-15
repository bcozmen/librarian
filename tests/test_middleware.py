import unittest

from langchain_core.messages import AIMessage, ToolMessage

from librarian.middleware import ToolGroupCallLimitMiddleware


class ToolGroupCallLimitMiddlewareTests(unittest.TestCase):
    def test_tracks_search_and_default_budgets_independently(self):
        search_limiter = ToolGroupCallLimitMiddleware(
            group_name="search",
            tool_names={"fulltext_search", "vector_search", "cypher_query"},
            run_limit=2,
            exit_behavior="continue",
            limit_message="Search limit reached.",
        )
        default_limiter = ToolGroupCallLimitMiddleware(
            group_name="default",
            tool_names={"count_items", "calculate"},
            run_limit=5,
            exit_behavior="continue",
        )

        # Turn 1: 2 search calls + 1 default call -> all allowed
        state = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "s1", "name": "fulltext_search", "args": {"query": "a"}},
                        {"id": "s2", "name": "vector_search", "args": {"query": "b"}},
                        {"id": "d1", "name": "count_items", "args": {"items": ["x"]}},
                    ],
                )
            ]
        }

        res_search_1 = search_limiter.after_model(state, runtime=None)
        self.assertNotIn("messages", res_search_1)
        state.update(res_search_1)

        res_default_1 = default_limiter.after_model(state, runtime=None)
        self.assertNotIn("messages", res_default_1)
        state.update(res_default_1)

        self.assertEqual(state["run_tool_call_count"], {"search": 2, "default": 1})

        # Turn 2: 1 more search call (exceeds limit=2) + 1 more default call (within limit=5)
        state["messages"].append(
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "s3", "name": "cypher_query", "args": {"query": "MATCH (n) RETURN n"}},
                    {"id": "d2", "name": "calculate", "args": {"expression": "1 + 1"}},
                ],
            )
        )

        res_search_2 = search_limiter.after_model(state, runtime=None)
        self.assertIn("messages", res_search_2)
        self.assertEqual(len(res_search_2["messages"]), 1)
        self.assertIsInstance(res_search_2["messages"][0], ToolMessage)
        self.assertEqual(res_search_2["messages"][0].tool_call_id, "s3")
        self.assertEqual(res_search_2["messages"][0].status, "error")
        self.assertEqual(res_search_2["messages"][0].content, "Search limit reached.")
        state["run_tool_call_count"] = res_search_2["run_tool_call_count"]

        res_default_2 = default_limiter.after_model(state, runtime=None)
        self.assertNotIn("messages", res_default_2)
        self.assertEqual(res_default_2["run_tool_call_count"]["default"], 2)

    def test_distinct_middleware_names_allow_multiple_instances(self):
        search_limiter = ToolGroupCallLimitMiddleware(
            group_name="search",
            tool_names={"fulltext_search"},
            run_limit=10,
        )
        default_limiter = ToolGroupCallLimitMiddleware(
            group_name="default",
            tool_names={"count_items"},
            run_limit=100,
        )

        self.assertNotEqual(search_limiter.name, default_limiter.name)
        self.assertEqual(search_limiter.name, "ToolGroupCallLimitMiddleware[search]")
        self.assertEqual(default_limiter.name, "ToolGroupCallLimitMiddleware[default]")


if __name__ == "__main__":
    unittest.main()
