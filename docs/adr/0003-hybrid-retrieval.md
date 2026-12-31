# 0003: Hybrid retrieval with explicit fusion and reranking

**Status:** accepted

## Context
Vector search finds paraphrases but can miss exact terms such as "SİPER" or
"MADDE 34". Keyword search does the opposite.

## Decision
Take 20 candidates from vector search and 20 from BM25, merge them with
Reciprocal Rank Fusion, and rerank the best 20 with a cross-encoder. The flow is
written in `HybridRetriever`, a LangChain `BaseRetriever`, rather than hidden
inside a prebuilt chain.

BM25 uses a small Turkish tokenizer: correct lower-casing of I and İ, stop words,
and words cut to six letters as a simple form of stemming.

## Consequences
- RRF uses only ranks, so the two score scales need no calibration.
- Every stage writes its score into the metadata, which makes results explainable.
- The BM25 index is kept in memory and rebuilt at start-up and after ingestion.
- Reranking is the slowest retrieval step. `retrieval_mode` can switch it off.
