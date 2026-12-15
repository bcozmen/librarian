import requests

from librarian.config import Config
from librarian.services import build_v1_url, get_model_name
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from pydantic import Field


class Reranker(BaseDocumentCompressor):
    url: str = Field(default="")
    model: str = Field(default="")
    top_k: int = Field(default=5)

    def __init__(self, top_k=5, *, top_n=None):
        if top_n is not None:
            top_k = top_n
        url = (Config.RERANKER_URL or "").strip().rstrip("/")
        model = get_model_name(url)

        super().__init__(url=url, model=model, top_k=top_k)

    @property
    def top_n(self):
        """Backward-compatible alias for the configured result depth."""
        return self.top_k

    def compress_documents(self, documents: list[Document], query: str, callbacks=None) -> list[Document]:
        return self.rerank_documents(documents, query, top_k=self.top_k)

    def rerank_documents(
        self,
        documents: list[Document],
        query: str,
        *,
        top_k: int,
    ) -> list[Document]:
        if not documents:
            return []

        scores = self._rerank(query, documents)
        result_limit = max(1, min(top_k, self.top_k))

        ranked_documents = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [
            Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "relevance_score": score,
                },
            )
            for doc, score in ranked_documents[:result_limit]
        ]

    def _rerank(self, query: str, documents: list[Document]) -> list[float]:
        response = requests.post(
            build_v1_url(self.url, "rerank"),
            json={
                "model": self.model,
                "query": query,
                "documents": [doc.page_content for doc in documents],
                "top_n": len(documents),
            },
            timeout=60,
        )
        response.raise_for_status()

        scores = [0.0] * len(documents)
        for result in response.json()["results"]:
            scores[result["index"]] = result["relevance_score"]
        return scores