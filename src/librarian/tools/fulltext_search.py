from langchain.tools import tool
from .rerank import execute_ranked_search
from .utils import resolve_top_k


def create_fulltext_search_tool(backend, limit=10, max_top_k=50, reranker=None):
    default_top_k = resolve_top_k(limit, default=10, maximum=max_top_k)

    @tool
    def fulltext_search(
        query: str,
        top_k: int | None = None,
        rerank: bool = False,
    ) -> str:
        """Find documents with indexed full-text keyword matching.

        Prefer this for exact names, phrases, identifiers, subject terms, and
        distinctive words. Fuzzy term matching is supported by appending `~` to
        a term (no space), for example `Micheal~`; use `term~1` to request a
        tighter edit-distance match. It is lexical search, not semantic
        similarity; use vector_search when the question is phrased conceptually.
        Results include document metadata, labels, matching body text, and a
        relevance score. Keep ``rerank=False`` (default) for exact keyword,
        quoted-phrase, or fuzzy lookups; set ``rerank=True`` for broad
        multi-keyword queries where semantic reranking of up to 10x ``top_k``
        candidates helps. ``top_k`` controls the final number of results and is
        bounded by the configured maximum.

        Args:
            query: The keywords or phrase to look for in indexed documents.
            top_k: Optional number of documents to return; defaults to the
                configured search depth and is capped by the tool's maximum.
            rerank: Whether to rerank up to 10x ``top_k`` lexical candidates.
                Defaults to False.
        """
        result_limit = resolve_top_k(top_k, default=default_top_k, maximum=max_top_k)
        return execute_ranked_search(
            lambda search_limit: backend.execute(
                "search.fulltext",
                identifiers={"index_name": "document_fulltext"},
                search_query=query,
                limit=search_limit,
            ),
            query=query,
            result_limit=result_limit,
            max_top_k=max_top_k,
            rerank=rerank,
            reranker=reranker,
        )

    return fulltext_search
