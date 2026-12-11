import os
import requests

from librarian.config import Config

from langchain_core.embeddings import Embeddings


class Embedding(Embeddings):
    def __init__(self, instruction="Given a question, retrieve passages that answer the question."):
        self.url = Config.EMBEDDING_URL
        self.model = self._get_model_name()
        self.instruction = instruction

    def embed_documents(self, texts: list[str] | str) -> list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]
        return self._embed(texts)

    def embed_query(self, texts: list[str] | str) -> list[float]:
        if isinstance(texts, str):
            texts = [texts]

        instructed_queries = [
            f"Instruct: {self.instruction}\nQuery: {text}"
            for text in texts
        ]
        return self._embed(instructed_queries)

    def _embed(self, texts):
        response = requests.post(
            f"{self.url.rstrip('/')}/v1/embeddings",
            json={
                "model": self.model,
                "input": texts,
                "encoding_format": "float"
            },
            timeout=60
        )

        response.raise_for_status()

        data = response.json()["data"]
        # Preserve the original input order
        data.sort(key=lambda x: x["index"])

        return [item["embedding"] for item in data]

    def _get_model_name(self) -> str:
        response = requests.get(f"{self.url}/v1/models", timeout=20)
        response.raise_for_status()

        models = response.json().get("data", [])
        if not models:
            raise RuntimeError("No models found on the embedding server.")
        return models[0]["id"]