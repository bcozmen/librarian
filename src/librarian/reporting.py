import json
import sys


def print_tool_event(event: dict, tool_names: dict) -> None:
    """Print a concise tool lifecycle update to stderr without exposing raw results."""
    event_type = event.get("event")
    tool_call_id = event.get("tool_call_id", "unknown")

    if event_type == "tool-started":
        tool_name = event.get("tool_name", "unknown tool")
        tool_names[tool_call_id] = tool_name
        arguments = json.dumps(event.get("input", {}), ensure_ascii=False, default=str)
        if len(arguments) > 1200:
            arguments = arguments[:1200] + "… [truncated]"
        print(f"\n[tool:start] {tool_name} {arguments}", file=sys.stderr, flush=True)
    elif event_type == "tool-finished":
        tool_name = tool_names.pop(tool_call_id, "tool")
        summary = tool_output_summary(event.get("output"))
        print(f"[tool:done] {tool_name}: {summary}", file=sys.stderr, flush=True)
    elif event_type == "tool-error":
        tool_name = tool_names.pop(tool_call_id, "tool")
        error = str(event.get("message", "unknown error"))[:500]
        print(f"[tool:error] {tool_name}: {error}", file=sys.stderr, flush=True)
    elif event_type == "tool-output-delta":
        tool_name = tool_names.get(tool_call_id, "tool")
        print(f"[tool:progress] {tool_name}", file=sys.stderr, flush=True)


def tool_output_summary(output) -> str:
    """Summarize tool output metadata without leaking document contents."""
    content = getattr(output, "content", output)
    if isinstance(content, str):
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            return f"completed ({len(content)} characters; output hidden)"

        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            returned = payload.get("returned_records", len(payload["results"]))
            total = payload.get("total_records", returned)
            omitted = payload.get("omitted_records", max(0, total - returned))
            return f"{returned} records returned, {total} total, {omitted} omitted"
        return "completed (structured output hidden)"

    if isinstance(content, list):
        return f"completed (structured output hidden; {len(content)} content blocks)"
    return f"completed (output hidden; {type(content).__name__})"


def text_from_content(content) -> str:
    """Extract plain assistant text from string or block-list message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text:
                    parts.append(text)
        return "".join(parts)
    return ""


def record_tool_call(event: dict, tool_calls: list[dict]) -> None:
    """Append a started tool-call event to ``tool_calls``."""
    if event.get("event") != "tool-started":
        return
    tool_calls.append(
        {
            "tool_call_id": event.get("tool_call_id"),
            "tool_name": event.get("tool_name", "unknown tool"),
            "arguments": event.get("input", {}),
        }
    )


def extract_tool_calls(response: dict) -> list[dict]:
    """Extract all tool calls from a completed agent state response."""
    tool_calls = []
    for message in response.get("messages", []):
        calls = (
            message.get("tool_calls", [])
            if isinstance(message, dict)
            else getattr(message, "tool_calls", [])
        )
        for call in calls or []:
            if isinstance(call, dict):
                tool_calls.append(
                    {
                        "tool_call_id": call.get("id"),
                        "tool_name": call.get("name", "unknown tool"),
                        "arguments": call.get("args", {}),
                    }
                )
    return tool_calls


def record_model_call(model_calls: list[dict], call_id, usage) -> None:
    """Record usage once per model call, replacing repeated usage snapshots."""
    if call_id is None and not isinstance(usage, dict):
        return
    call_id = str(call_id) if call_id is not None else f"unidentified-{len(model_calls) + 1}"
    call = next((item for item in model_calls if item["_call_id"] == call_id), None)
    if call is None:
        call = {
            "_call_id": call_id,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }
        model_calls.append(call)

    if not isinstance(usage, dict):
        return

    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
    }
    for output_key, input_keys in aliases.items():
        for input_key in input_keys:
            value = usage.get(input_key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # Some streaming servers repeat cumulative usage on successive chunks.
                call[output_key] = value
                break


def build_run_stats(model_calls: list[dict], elapsed_seconds: float) -> dict:
    """Finalize run statistics by summing each model call exactly once."""
    calls = []
    for call in model_calls:
        clean_call = {key: value for key, value in call.items() if key != "_call_id"}
        if clean_call["total_tokens"] is None:
            input_tokens = clean_call["input_tokens"]
            output_tokens = clean_call["output_tokens"]
            if input_tokens is not None and output_tokens is not None:
                clean_call["total_tokens"] = input_tokens + output_tokens
        calls.append(clean_call)

    totals = {
        key: sum(call[key] for call in calls if call[key] is not None)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    for key in totals:
        if not any(call[key] is not None for call in calls):
            totals[key] = None

    output_tokens = totals["output_tokens"]
    return {
        "input_tokens": totals["input_tokens"],
        "output_tokens": output_tokens,
        "total_tokens": totals["total_tokens"],
        "model_calls": calls,
        "elapsed_seconds": elapsed_seconds,
        "output_tokens_per_second": (
            output_tokens / elapsed_seconds
            if output_tokens is not None and elapsed_seconds > 0
            else None
        ),
    }


def format_run_stats(stats: dict | None) -> str:
    """Format run statistics for terminal output."""
    stats = stats or {}

    def display(value, suffix=""):
        if value is None:
            return "unavailable"
        if isinstance(value, float):
            return f"{value:.2f}{suffix}"
        return f"{value}{suffix}"

    return (
        "\n".join(
            [
                "--- Run statistics ---",
                f"Elapsed: {display(stats.get('elapsed_seconds'), ' s')}",
                f"Input tokens: {display(stats.get('input_tokens'))}",
                f"Output tokens: {display(stats.get('output_tokens'))}",
                f"Total tokens: {display(stats.get('total_tokens'))}",
                f"Model calls: {len(stats.get('model_calls', []))}",
                *[
                    f"  Call {index}: input {display(call.get('input_tokens'))}, "
                    f"output {display(call.get('output_tokens'))}, "
                    f"total {display(call.get('total_tokens'))}"
                    for index, call in enumerate(stats.get('model_calls', []), start=1)
                ],
                "End-to-end output tokens/second: "
                f"{display(stats.get('output_tokens_per_second'))}",
            ]
        )
        + "\n"
    )


def print_response(response: dict) -> None:
    """Pretty-print all messages in a completed agent response."""
    for i, message in enumerate(response["messages"]):
        print(f"\n{'=' * 60}")
        print(f"STEP {i}")
        print(f"{'=' * 60}")
        print("TYPE:", type(message).__name__)
        print("CONTENT:", message.content)

        if hasattr(message, "tool_calls") and message.tool_calls:
            print("\nTOOL CALLS:")
            for tool_call in message.tool_calls:
                print("Tool:", tool_call["name"])
                print("Arguments:", tool_call["args"])

        if hasattr(message, "name"):
            print("\nTOOL NAME:", message.name)
