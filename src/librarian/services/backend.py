from pathlib import Path

from qcypher import LangChainBackend, Neo4jBackend

from librarian.config import Config


def get_backend() -> tuple[Neo4jBackend, LangChainBackend]:
    """Initialize and return the Neo4j and LangChain prompt backends."""
    if not Config.QUERY_DIRECTORY:
        raise ValueError("QUERY_DIRECTORY must be configured")

    query_dir = Path(Config.QUERY_DIRECTORY)
    cypher_backend = Neo4jBackend(
        uri=Config.NEO4J_URI,
        username=Config.NEO4J_USERNAME,
        password=Config.NEO4J_PASSWORD,
        database=Config.NEO4J_DATABASE,
        query_registry_path=str(query_dir / "cypher"),
    )
    langchain_backend = LangChainBackend(
        query_registry_path=str(query_dir / "prompt"),
    )
    return cypher_backend, langchain_backend