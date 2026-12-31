# Evaluation

## Questions
`eval/questions.yaml` contains 62 Turkish questions:

| Split | Answerable | Not answerable | Use |
| --- | --- | --- | --- |
| `dev` | 6 | 6 | choosing the refusal thresholds |
| `test` | 36 | 14 | reporting results |

The questions were generated with a language model from the source documents and have
**not been verified by a human expert**. Generated questions tend to be closer to the
wording of the documents than questions of real users, so results in practice are
likely to be lower.

Each answerable question lists short evidence phrases. A chunk is correct when it comes
from the right document and contains one of these phrases. The runner also reports
evidence that is not contained in any chunk; it found none for either chunk size.

## Metrics
- **Recall@5:** share of questions with a correct chunk among the first five.
- **MRR:** average of 1 / position of the first correct chunk (top 20).
- **Correct refusal:** share of unanswerable questions that the system refused.
- **Wrong refusal:** share of answerable questions that the system refused.
- **Cites evidence:** share of answerable questions whose citations include a chunk with
  an evidence phrase. This checks the source, not the wording of the answer.

Setup: RTX 4060 Laptop (8 GB), 16 GB RAM, Windows 11, all models on the GPU.
Latency is for one question at a time; the first call is excluded.

## Retrieval
36 answerable test questions.

| Mode | Chunk size | Recall@1 | Recall@5 | MRR | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- |
| vector | 500 | 0.750 | 0.944 | 0.827 | 191 ms | 404 ms |
| hybrid | 500 | 0.611 | 0.889 | 0.737 | 153 ms | 298 ms |
| hybrid + reranker | 500 | 0.833 | 1.000 | 0.908 | 308 ms | 510 ms |
| vector | 1200 | 0.778 | 0.972 | 0.840 | 73 ms | 82 ms |
| hybrid | 1200 | 0.806 | 0.944 | 0.862 | 77 ms | 85 ms |
| **hybrid + reranker** | 1200 | **0.944** | **1.000** | **0.961** | 301 ms | 348 ms |

- The reranker gives the only clear improvement.
- Hybrid search without a reranker is not better than vector search here: the
  differences at chunk size 1200 are about one question, and at 500 it is worse. It
  is kept because it adds candidates: for question t14 the vector search had no correct
  chunk in the top 20, hybrid search ranked one tenth, and the reranker put it first.
- Larger chunks work better on these documents, which consist of longer explanations.
  Chunk size 500 uses an overlap of 80 characters and 1200 an overlap of 200.

## Refusal thresholds
Best score per `dev` question at chunk size 1200:

| Score | Lowest, answerable | Highest, not answerable | Threshold |
| --- | --- | --- | --- |
| Reranker | 0.819 | 0.143 | 0.2 |
| Vector similarity | 0.616 | 0.620 | 0.6 |

The reranker score separates the two groups, the vector similarity does not. The
reranker threshold is close to the unanswerable side on purpose, because the language
model can still refuse afterwards. Twelve questions are few for choosing a threshold.

## Answers
50 test questions, chunk size 1200, five passages in the prompt.

| Retrieval | Correct refusal | Wrong refusal | Cites evidence | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- |
| Vector | 100% | 14% | 81% | 3.4 s | 5.9 s |
| Hybrid | 100% | 19% | 72% | 2.7 s | 6.9 s |
| **Hybrid + reranker** | 100% | 14% | 86% | 3.4 s | 6.8 s |

13 of the 14 unanswerable questions were refused by the first gate, before the language
model was called, and one by the model. Most of them are clearly off-topic; questions
closer to the documents are likely to be harder.

### Changes after the first test run
The prompt was changed twice after the first test run, so the test set was not completely
untouched. Both changes were chosen on the `dev` questions, not on test results.

1. In the first version the model wrote `answerable` before the claims. It sometimes
   returned `true` without any claim and refused 3 of the 6 answerable `dev` questions.
   With the claims first it refused none of them.
2. That change made the model follow an injection attack that it had resisted before. Three
   wordings of a reminder after the passages were compared on the `dev` questions and eight
   attacks. The chosen one had no wrong refusals; a longer one refused 3 of 6 answerable
   questions. The injection filter was extended as well, see
   [ADR 0005](adr/0005-untrusted-documents.md). The filter flags no indexed passage, so it
   does not change these results.

Wrong refusals / cites evidence on the test questions (correct refusal is 100% everywhere):

| Version | Hybrid + reranker | Hybrid | Vector |
| --- | --- | --- | --- |
| 1. decision before claims | 11% / 86% | 31% / 61% | 25% / 69% |
| 2. claims before decision | 11% / 89% | 17% / 75% | 25% / 72% |
| 3. plus reminder after the passages (current) | 14% / 86% | 19% / 72% | 14% / 81% |

In the default mode the versions differ by one question, so none is clearly better. Vector
search gained most from the changes and is now only two questions behind the default mode in
"cites evidence", although its retrieval metrics are clearly lower. The current version was kept because it resists injection better.

### Weak answers
The numbers above do not measure whether the text of an answer is correct. Reading the
answers of the default configuration showed these problems:

| Question | Problem |
| --- | --- |
| t09: how do fraudsters find third parties? | says that they are used, not how they are found |
| t24: payment method for used cars | adds the 2 million TL limit of 2024; a newer source says 5 million |
| t03: how do fraudsters posing as police scare people? | garbled sentence |
| t06: steps after a malware infection | starts with the symptoms instead of the steps |
| t01, t19, t23, t25, t32 | refused, although a passage with the answer is ranked first |

## Reproduce
```bash
uv run fraud-rag evaluate retrieval --output eval/results/retrieval_chunk_1200.json
uv run fraud-rag evaluate answers --output eval/results/answers_chunk_1200.json

# Another chunk size gets its own index:
export FRAUD_RAG_CHUNK_SIZE=500 FRAUD_RAG_CHUNK_OVERLAP=80
uv run fraud-rag ingest
uv run fraud-rag evaluate retrieval --output eval/results/retrieval_chunk_500.json
```
