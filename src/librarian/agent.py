import time

from langchain.agents import create_agent

from librarian.middleware import ToolGroupCallLimitMiddleware
from librarian.reporting import (
    build_run_stats,
    extract_tool_calls,
    format_run_stats,
    print_response as _print_response,
    print_tool_event,
    record_model_call,
    record_tool_call,
    text_from_content,
)
from librarian.services import Embedding, Reranker, get_backend, get_llm
from librarian.tools import (
    DEFAULT_TOOLS,
    create_fulltext_search_tool,
    create_query_search_tool,
    create_vector_search_tool,
)


def _require_positive_int(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class Librarian:
    def __init__(self, top_k=10, max_research_calls=20, max_default_calls=100, max_top_k=50):
        _require_positive_int(top_k, "top_k")
        _require_positive_int(max_research_calls, "max_research_calls")
        _require_positive_int(max_default_calls, "max_default_calls")
        _require_positive_int(max_top_k, "max_top_k")

        self.max_top_k = max_top_k
        self.top_k = min(top_k, self.max_top_k)
        self.max_research_calls = max_research_calls
        self.max_default_calls = max_default_calls

        self.backend, self.prompt_backend = get_backend()
        self.llm = get_llm()
        self.embedding = Embedding()
        self.reranker = Reranker(top_k=self.max_top_k)
        self.last_run_stats = None
        self._init_tools()
        self._init_agent()

    def ask(
        self,
        query,
        stream=False,
        output=False,
        show_steps=False,
        return_tool_calls=False,
    ):
        """Ask a question.

        With ``stream=True``, return an iterator of answer text. With
        ``output=True``, stream text to stdout, print run statistics, save them
        to ``last_run_stats``, and return the complete answer string by default.
        ``show_steps=True`` prints tool names, arguments, and result summaries
        to stderr; it does not expose private model reasoning or full tool output.
        ``return_tool_calls=True`` returns a ``(result, tool_calls)`` tuple,
        where each tool call contains its name, arguments, and call ID. Tool
        calls are returned as data and are not printed unless ``show_steps`` is
        also enabled.
        """
        if output:
            return self._ask_with_output(
                query,
                show_steps=show_steps,
                return_tool_calls=return_tool_calls,
            )

        if stream:
            if return_tool_calls:
                raise ValueError("return_tool_calls cannot be used with stream=True")
            return self.stream(query, show_steps=show_steps)

        response = (
            self._invoke_with_steps(query)
            if show_steps
            else self.agent.invoke(self._input_for(query))
        )

        if return_tool_calls:
            return response, extract_tool_calls(response)
        return response

    def stream(self, query, show_steps=False):
        """Yield generated answer text as it arrives from the agent."""
        for text, _usage, _call_id in self._stream_events(query, show_steps=show_steps):
            if text:
                yield text

    def _stream_events(self, query, show_steps=False, tool_calls=None):
        """Yield assistant text and any usage metadata from message streaming."""
        include_tool_events = show_steps or tool_calls is not None
        stream_mode = ["messages", "tools"] if include_tool_events else "messages"
        tool_names = {}
        events = self.agent.stream(self._input_for(query), stream_mode=stream_mode)
        for event in events:
            if include_tool_events:
                mode, payload = event
                if mode == "tools":
                    if show_steps:
                        print_tool_event(payload, tool_names)
                    if tool_calls is not None:
                        record_tool_call(payload, tool_calls)
                    continue
                if mode != "messages":
                    continue
                message_chunk, metadata = payload
            else:
                message_chunk, metadata = event

            if getattr(message_chunk, "type", None) not in {"ai", "AIMessageChunk"}:
                continue

            usage = getattr(message_chunk, "usage_metadata", None)
            if not usage:
                response_metadata = getattr(message_chunk, "response_metadata", None) or {}
                usage = response_metadata.get("token_usage") or response_metadata.get("usage")

            response_metadata = getattr(message_chunk, "response_metadata", None) or {}
            call_id = (
                metadata.get("langgraph_step")
                if isinstance(metadata, dict)
                else None
            )
            if call_id is None:
                call_id = getattr(message_chunk, "id", None) or response_metadata.get("id")

            yield text_from_content(message_chunk.content), usage, call_id

    def _invoke_with_steps(self, query):
        """Run without answer streaming while printing tool activity."""
        tool_names = {}
        response = None
        for mode, payload in self.agent.stream(
            self._input_for(query), stream_mode=["values", "tools"]
        ):
            if mode == "tools":
                print_tool_event(payload, tool_names)
            elif mode == "values":
                response = payload
        return response

    def _ask_with_output(self, query, show_steps=False, return_tool_calls=False):
        started_at = time.perf_counter()
        answer_parts = []
        model_calls = []
        tool_calls = [] if return_tool_calls else None

        for text, usage, call_id in self._stream_events(
            query, show_steps=show_steps, tool_calls=tool_calls
        ):
            if text:
                print(text, end="", flush=True)
                answer_parts.append(text)
            record_model_call(model_calls, call_id, usage)

        elapsed_seconds = time.perf_counter() - started_at
        answer = "".join(answer_parts)
        print()

        self.last_run_stats = build_run_stats(model_calls, elapsed_seconds)
        self._print_run_stats()
        if return_tool_calls:
            return answer, tool_calls
        return answer

    def _get_run_stats(self):
        return format_run_stats(self.last_run_stats)

    def _print_run_stats(self):
        print(f"\n{self._get_run_stats()}", end="")

    @staticmethod
    def _input_for(query):
        return {"messages": [{"role": "user", "content": query}]}

    def print_response(self, response):
        _print_response(response)

    def _init_tools(self):
        self.fulltext_search_tool = create_fulltext_search_tool(
            self.backend,
            limit=self.top_k,
            max_top_k=self.max_top_k,
            reranker=self.reranker,
        )
        self.query_search_tool = create_query_search_tool(self.backend)
        self.vector_search_tool = create_vector_search_tool(
            self.backend,
            embedding_fn=self.embedding.embed_query,
            instruction="Find documents that are semantically similar to the query.",
            limit=self.top_k,
            max_top_k=self.max_top_k,
            reranker=self.reranker,
        )

        self.tools = [
            self.fulltext_search_tool,
            self.vector_search_tool,
            self.query_search_tool,
            *DEFAULT_TOOLS,
        ]

    def _init_agent(self):
        search_tool_names = {
            self.fulltext_search_tool.name,
            self.vector_search_tool.name,
            self.query_search_tool.name,
        }
        default_tool_names = {tool.name for tool in DEFAULT_TOOLS}

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            middleware=[
                ToolGroupCallLimitMiddleware(
                    group_name="search",
                    tool_names=search_tool_names,
                    run_limit=self.max_research_calls,
                    exit_behavior="continue",
                    limit_message=(
                        "Search tool call limit exceeded. Answer with the evidence "
                        "already retrieved or use default utility tools if needed."
                    ),
                ),
                ToolGroupCallLimitMiddleware(
                    group_name="default",
                    tool_names=default_tool_names,
                    run_limit=self.max_default_calls,
                    exit_behavior="continue",
                ),
            ],
            system_prompt=self.prompt_backend.execute("system", identifiers={}),
        )

