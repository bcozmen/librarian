import requests


def build_v1_url(base_url: str | None, endpoint: str) -> str:
    """Build an OpenAI-compatible /v1 endpoint URL from a configured base URL."""
    if not base_url or not base_url.strip():
        raise ValueError("Service base URL must be configured")
    normalized = base_url.strip().rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = f"{normalized}/v1"
    return f"{normalized}/{endpoint.lstrip('/')}"


def get_model_name(model_url: str | None) -> str:
    """Retrieve the model name from the specified server."""
    response = requests.get(build_v1_url(model_url, "models"), timeout=20)
    response.raise_for_status()

    models = response.json().get("data", [])
    if not models:
        raise RuntimeError(f"No models found on the server at {model_url}.")

    return models[0]["id"]