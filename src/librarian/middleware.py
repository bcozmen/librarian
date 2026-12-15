from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain.agents.middleware.tool_call_limit import (
    ExitBehavior,
    ToolCallLimitMiddleware,
    ToolCallLimitState,
)
from langchain.agents.middleware.types import ContextT, ResponseT
from langchain_core.messages import ToolCall, ToolMessage
from langgraph.runtime import Runtime
from typing_extensions import override


class ToolGroupCallLimitMiddleware(ToolCallLimitMiddleware[ResponseT, ContextT]):
    """Enforce a shared call budget across a named group of tools."""

    def __init__(
        self,
        *,
        group_name: str,
        tool_names: Iterable[str],
        thread_limit: int | None = None,
        run_limit: int | None = None,
        exit_behavior: ExitBehavior = "continue",
        limit_message: str | None = None,
    ) -> None:
        super().__init__(
            tool_name=group_name,
            thread_limit=thread_limit,
            run_limit=run_limit,
            exit_behavior=exit_behavior,
        )
        self.group_name = group_name
        self.tool_names = frozenset(tool_names)
        self.limit_message = limit_message

    @override
    def _matches_tool_filter(self, tool_call: ToolCall) -> bool:
        return tool_call["name"] in self.tool_names

    @override
    def after_model(
        self,
        state: ToolCallLimitState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, Any] | None:
        result = super().after_model(state, runtime)
        if result and "messages" in result:
            messages = []
            for message in result["messages"]:
                if isinstance(message, ToolMessage) and message.status == "error":
                    content = self.limit_message or (
                        f"Tool call limit exceeded for {self.group_name} tools. "
                        f"Do not call '{message.name}' again."
                    )
                    messages.append(
                        ToolMessage(
                            content=content,
                            tool_call_id=message.tool_call_id,
                            name=message.name,
                            status="error",
                        )
                    )
                else:
                    messages.append(message)
            result["messages"] = messages
        return result
