from langchain_openai import ChatOpenAI

from librarian.config import Config
from librarian.services import get_model_name


def get_llm() -> ChatOpenAI:
    """Initialize and return a ChatOpenAI instance."""
    url = Config.LLM_URL
    model_name = get_model_name(url)

    return ChatOpenAI(
        model=model_name,
        base_url=url,
        api_key="EMPTY",
        temperature=1.0,
        stream_usage=True,
        extra_body={
            "chat_template_kwargs": {
                "reasoning_effort": "high",
            }
        },
        max_tokens=60000,
    )
