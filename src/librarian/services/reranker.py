import os
import requests

from librarian.config import Config

from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from pydantic import Field


class Reranker(BaseDocumentCompressor):
    url: str = Field(default="")
    model: str = Field(default="")
    top_n: int = Field(default=5)

    def __init__(self, top_n=5):
        url = Config.RERANKER_URL
        model = self._get_model_name(url)

        super().__init__(url=url.rstrip("/"), model=model, top_n=top_n)

    def compress_documents(self, documents: list[Document], query: str, callbacks=None) -> list[Document]:
        if not documents:
            return []

        scores = self._rerank(query, documents)

        ranked_documents = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [
            Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "relevance_score": score
                }
            )
            for doc, score in ranked_documents[:self.top_n]
        ]

    def _rerank(self, query: str, documents: list[Document]) -> list[float]:
        response = requests.post(
            f"{self.url}/v1/rerank",
            json={
                "model": self.model,
                "query": query,
                "documents": [
                    doc.page_content for doc in documents
                ],
                "top_n": len(documents)
            },
            timeout=60
        )
        response.raise_for_status()
        results = response.json()["results"]

        # Preserve the original document order when returning scores
        scores = [0.0] * len(documents)
        for result in results:
            scores[result["index"]] = result["relevance_score"]

        return scores

    @staticmethod
    def _get_model_name(url: str) -> str:
        response = requests.get(f"{url.rstrip('/')}/v1/models", timeout=20)
        response.raise_for_status()
        models = response.json().get("data", [])

        if not models:
            raise RuntimeError("No models found on the reranker server.")

        return models[0]["id"]
