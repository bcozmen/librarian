import requests

from librarian.config import Config
from librarian.services import build_v1_url, get_model_name
from langchain_core.embeddings import Embeddings


class Embedding(Embeddings):
    def __init__(self, instruction="Given a question, retrieve passages that answer the question."):
        self.url = Config.EMBEDDING_URL
        self.model = get_model_name(self.url)
        self.instruction = instruction

    def embed_documents(self, texts: list[str] | str) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]
        return self._embed(texts)

    def embed_query(self, texts: list[str] | str) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]

        instructed_queries = [
            f"Instruct: {self.instruction}\nQuery: {text}"
            for text in texts
        ]
        return self._embed(instructed_queries)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            build_v1_url(self.url, "embeddings"),
            json={
                "model": self.model,
                "input": texts,
                "encoding_format": "float",
            },
            timeout=60,
        )
        response.raise_for_status()

        data = sorted(response.json()["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in data]
