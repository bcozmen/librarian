from langchain.tools import tool
from .rerank import execute_ranked_search
from .utils import resolve_top_k


def create_vector_search_tool(
    backend,
    embedding_fn,
    instruction,
    limit=10,
    max_top_k=50,
    reranker=None,
):
    default_top_k = resolve_top_k(limit, default=10, maximum=max_top_k)

    @tool
    def vector_search(
        query: str,
        top_k: int | None = None,
        rerank: bool = True,
    ) -> str:
        """Find documents by semantic similarity to the user's question.

        Prefer this for paraphrases, concepts, themes, and questions whose
        answer may use different wording from the query. It searches embedded
        :Document nodes and is not reliable for exact identifiers or exhaustive
        graph relationships; use fulltext_search for exact terms and cypher_query
        for structured relationships. Results include document metadata, labels,
        body text, and a similarity score. Some :Document nodes, such as Calendar
        documents, may not have embeddings and therefore are not returned.
        By default (``rerank=True``), up to 10x ``top_k`` candidates are reranked
        when a reranker is configured; set ``rerank=False`` to return raw
        embedding similarity order. ``top_k`` controls the final number of
        results and is bounded by the configured maximum.

        Args:
            query: A natural-language question or concise semantic description.
            top_k: Optional number of documents to return; defaults to the
                configured search depth and is capped by the tool's maximum.
            rerank: Whether to rerank up to 10x ``top_k`` semantic candidates.
                Defaults to True.
        """
        result_limit = resolve_top_k(top_k, default=default_top_k, maximum=max_top_k)
        instructed_query = f"Instruct: {instruction}\n\nQuery: {query}"
        query_embedding = embedding_fn(instructed_query)[0]

        return execute_ranked_search(
            lambda search_limit: backend.execute(
                "search.vector",
                identifiers={"index_name": "document_embeddings"},
                query_embedding=query_embedding,
                limit=search_limit,
            ),
            query=query,
            result_limit=result_limit,
            max_top_k=max_top_k,
            rerank=rerank,
            reranker=reranker,
        )

    return vector_search
