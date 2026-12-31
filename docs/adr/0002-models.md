# 0002: Local open models

**Status:** accepted

## Context
Everything has to run on a laptop with 8 GB of GPU memory, in Turkish, without
API keys.

## Decision
| Role | Model | Licence |
| --- | --- | --- |
| Embedding | BAAI/bge-m3 | MIT |
| Reranker | BAAI/bge-reranker-v2-m3 | Apache 2.0 |
| Answers | Qwen2.5-7B-Instruct, 4-bit, through Ollama | Apache 2.0 |

Embedding and reranking use half precision on the GPU, so that all three models
fit into GPU memory together.

## Consequences
- bge-m3 needs no query or passage prefix. The settings
  `embedding_query_prefix` and `embedding_passage_prefix` exist for models that
  do, such as multilingual-e5.
- A 7B model follows the citation format well but sometimes picks a less relevant
  detail from the passages. The refusal gates reduce this risk but do not remove it.
- Changing the embedding model requires a new index.
