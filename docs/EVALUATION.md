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
| Vector | 100% | 25% | 72% | 2.2 s | 5.7 s |
| Hybrid | 100% | 17% | 75% | 2.9 s | 6.3 s |
| **Hybrid + reranker** | 100% | 11% | 89% | 3.0 s | 6.8 s |

13 of the 14 unanswerable questions were refused by the first gate, before the language
model was called, and one by the model. Most of them are clearly off-topic; questions
closer to the documents are likely to be harder.

### One change after the first test run
In the first version the model wrote `answerable` before the claims. It sometimes returned
`answerable: true` with an empty list of claims, and it refused 3 of the 6 answerable `dev`
questions. Now the claims come first. That reduced wrong refusals on `dev` from 3 to 0, so
the change was kept. The problem was noticed in the output of the first test run, so the
test set was not completely untouched. Results of the first version:

| Retrieval | Correct refusal | Wrong refusal | Cites evidence | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- |
| Vector | 100% | 25% | 69% | 2.3 s | 6.3 s |
| Hybrid | 100% | 31% | 61% | 2.4 s | 7.5 s |
| **Hybrid + reranker** | 100% | 11% | 86% | 3.0 s | 7.7 s |

With the reranker the number of wrong refusals on the test set did not change: three
questions were fixed (t23, t27, t35) and three others are now refused (t10, t31, t32).
Hybrid search without a
reranker improved clearly, vector search only by one question.

### Weak answers
The numbers above do not measure whether the text of an answer is correct. Reading the
answers of the default configuration showed these problems:

| Question | Problem |
| --- | --- |
| t19: which fake address imitated the BDDK website? | quotes the real address; counted as "cites evidence" |
| t09: how do fraudsters find third parties? | says that they are used, not how they are found |
| t03: how do fraudsters posing as police scare people? | garbled sentence |
| t17: pretexts used against pensioners | mixes in pretexts from other documents |
| t32: days without SMS codes after a SIM change | refused, although the passage is ranked first |

## Reproduce
```bash
uv run fraud-rag evaluate retrieval --output eval/results/retrieval_chunk_1200.json
uv run fraud-rag evaluate answers --output eval/results/answers_chunk_1200.json

# Another chunk size gets its own index:
export FRAUD_RAG_CHUNK_SIZE=500 FRAUD_RAG_CHUNK_OVERLAP=80
uv run fraud-rag ingest
uv run fraud-rag evaluate retrieval --output eval/results/retrieval_chunk_500.json
```
