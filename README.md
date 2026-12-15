# Librarian

Librarian is Basidex’s retrieval-augmented generation (RAG) system. It searches the knowledge graph and its indexed documents, then uses a language model to answer questions using the retrieved evidence.

## Architecture

`Librarian` is an LLM-driven agent with access to three complementary retrieval tools:

- **Full-text search** finds documents by keywords, names, phrases, and identifiers.
- **Vector search** embeds a question and retrieves semantically similar documents from Neo4j’s vector index.
- **Graph search** runs read-only Cypher queries to retrieve structured entities, relationships, and aggregates.

For document searches, candidate results can be sent through a reranker to improve their order. The agent uses the retrieved records as evidence when composing its answer. The overall flow is:

```text
Question → agent selects retrieval tool(s) → Neo4j search → optional reranking → evidence-grounded answer
```

The graph-query tool is limited to read-only Cypher. Configure the Neo4j credentials used by Librarian with read-only access.

## Usage

The package exports `Librarian` from `librarian`. Its `ask` method accepts a natural-language question. Use `output=True` to print the streamed answer and return it as a string:

```python
from librarian import Librarian

search = Librarian()
answer = search.ask("What do the documents say about the project?", output=True)
```

Without `output=True`, `ask` returns the agent’s response state. The API also supports streaming, tool-call capture, and optional tool-activity output.

## Configuration

Configuration is loaded from `.env.<APP_ENV>`; `APP_ENV` defaults to `dev`, so `.env.dev` is used by default. Set the following values in the runtime environment:

| Variable | Purpose |
| --- | --- |
| `LLM_URL` | OpenAI-compatible chat-completion service. |
| `EMBEDDING_URL` | OpenAI-compatible embedding service. |
| `RERANKER_URL` | Reranking service. |
| `NEO4J_URI` | Neo4j connection URI. |
| `NEO4J_USERNAME` / `NEO4J_PASSWORD` | Neo4j credentials. |
| `NEO4J_DATABASE` | Neo4j database name. |
| `QUERY_DIRECTORY` | Directory containing the `cypher/` and `prompt/` query resources. |

The configured service URLs should expose the model-discovery and inference endpoints expected by the application. Query resources are maintained under `src/librarian/queries/`.

## Project layout

- `src/librarian/agent.py` — agent orchestration and the public `Librarian` API.
- `src/librarian/tools/` — full-text, vector, graph-query, and utility tools.
- `src/librarian/services/` — Neo4j, language-model, embedding, and reranking clients.
- `src/librarian/queries/` — system prompts and registered Cypher queries.
- `tests/` — unit and service tests.

Librarian is designed to work with the database populated by Clerk. Its runtime also depends on the shared `qcypher` query backend and the configured model services.
