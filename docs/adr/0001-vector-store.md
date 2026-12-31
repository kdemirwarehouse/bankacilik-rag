# 0001: Qdrant in local mode as the vector store

**Status:** accepted

## Context
The index holds roughly a thousand chunks and runs on one machine. It needs
filtering by institution and document, and must work without an account.

## Decision
Use Qdrant in local mode, where the database is a folder. Access goes through
the `VectorStore` protocol and the LangChain integration.

## Consequences
- No server to install. Moving to a Qdrant server only changes how the client is
  created in `factory.py`.
- Local mode locks its folder, so only one process can use it. The user
  interface therefore talks to the API instead of opening the index.
- Local mode compares the query with every vector. This is fast for thousands of
  chunks, not for millions.

## Alternatives
FAISS has no built-in metadata filters or payload storage. pgvector needs a
running PostgreSQL server.
