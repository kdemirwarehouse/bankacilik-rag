# Evaluation

## Questions
`eval/questions.yaml` contains 94 Turkish questions:

| Split | Answerable | Not answerable | Use |
| --- | --- | --- | --- |
| `dev` | 18 | 16 | choosing thresholds and prompts, trying ideas |
| `test` | 36 | 24 | reporting results |

The questions were generated with a language model from the source documents and have
**not been verified by a human expert**. Generated questions tend to be closer to the
wording of the documents than questions of real users, so results in practice are
likely to be lower.

Ten unanswerable questions in each split are hard: they are close to the topic of a document
that does not contain the answer, for example "How many institutions are members of FAST?".
They were added in version 0.2.0, together with 12 answerable `dev` questions.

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
- **Expected facts:** every answerable question lists one to five facts, such as a number, a
  date or a name, that a correct answer has to mention. The metric is the average share of
  facts found in the answer; a refusal counts as zero. *All facts* is the share of questions
  with every fact. The facts were written from the documents, before the changes below.

The expected facts are compared as text, with a few accepted spellings. This finds missing
information but not every wrong sentence: on the `dev` questions, "No, banks are not required to
keep their primary systems abroad" passed because it starts with the expected "no".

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
Best score per question, for the 12 `dev` questions of version 0.1.0 at chunk size 1200:

| Score | Lowest, answerable | Highest, not answerable | Threshold |
| --- | --- | --- | --- |
| Reranker | 0.819 | 0.143 | 0.2 |
| Vector similarity | 0.616 | 0.620 | 0.6 |

The reranker score separates the two groups, the vector similarity does not. The
reranker threshold is close to the unanswerable side on purpose, because the language
model can still refuse afterwards. Twelve questions are few for choosing a threshold.

The harder questions show the limit of this gate. Of the ten hard `dev` questions it stops
three; the others score between 0.33 and 0.98, higher than some answerable questions (lowest:
0.55). No threshold separates these groups, so the decision is left to the language model.


## Answers
60 test questions, chunk size 1200, five passages in the prompt. Version 0.2.0, measured on
2027-01-01:

| Retrieval | Refused, easy | Refused, hard | Wrong refusals | Cites evidence | Expected facts | All facts | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vector | 14/14 | 8/10 | 7/36 | 28/36 | 70% | 24/36 | 2.6 s | 5.9 s |
| Hybrid | 14/14 | 9/10 | 9/36 | 25/36 | 57% | 19/36 | 1.8 s | 7.2 s |
| **Hybrid + reranker** | 14/14 | 9/10 | 2/36 | 34/36 | 81% | 28/36 | 3.4 s | 6.4 s |

- *Refused, easy / hard*: unanswerable questions that were refused, out of 14 and 10.
- In the default mode the first gate stops 18 of the 24 unanswerable questions: 13 of the 14
  easy ones, but only 5 of the 10 hard ones. The language model has to refuse the others.
- The remaining wrong answer shows the risk: asked how many institutions are members of FAST,
  the system says four. The source says that four banks had joined another service.
- The reranker mode is the best one in every column about answerable questions. Hybrid search
  without the reranker refuses most often and mentions the fewest facts.
- Ollama keeps every prompt in main memory (14 GB after about 250 questions), so in this run the
  model was unloaded after every 12 questions.

### Runs differ
The model does not give the same answers in every run, although the temperature is 0 and the
seed is fixed. The questions above were run twice with the same prompt and models. The first
run took place before the changes of version 0.2.0, none of which affects how answers are generated:

| Retrieval | Refused, easy | Refused, hard | Wrong refusals | Cites evidence | Expected facts | All facts | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vector | 14/14 | 7/10 | 6/36 | 29/36 | 73% | 25/36 | 3.1 s | 5.9 s |
| Hybrid | 14/14 | 9/10 | 7/36 | 27/36 | 67% | 23/36 | 2.3 s | 6.4 s |
| **Hybrid + reranker** | 14/14 | 7/10 | 2/36 | 34/36 | 80% | 27/36 | 3.6 s | 6.3 s |

Between the two runs, two of the 60 decisions changed in each mode. On the 50 questions
of version 0.1.0 the default mode wrongly refused 5 of 36 questions when they were first
measured and 2 of 36 in both later runs, with unchanged prompt and models. **The lower number is
therefore not an improvement of the system**, and differences of up to three questions between two
configurations mean little.

### Changes in version 0.1.0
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

Wrong refusals / cites evidence on the test questions of version 0.1.0 (36 answerable, 14
unanswerable; correct refusal is 100% everywhere):

| Version | Hybrid + reranker | Hybrid | Vector |
| --- | --- | --- | --- |
| 1. decision before claims | 11% / 86% | 31% / 61% | 25% / 69% |
| 2. claims before decision | 11% / 89% | 17% / 75% | 25% / 72% |
| 3. plus reminder after the passages (still in use) | 14% / 86% | 19% / 72% | 14% / 81% |

In the default mode the versions differ by one question, which is less than the difference
between two runs of the same version (see below), so none is clearly better. The last version
was kept because it resists injection better.

### Rejected: a second attempt after a refusal
The model sometimes refuses although the passage with the answer is ranked first. The idea:
when it refuses and the reranker score is high, ask once more with the best passages only.
Three versions were tried on the `dev` questions:

| Second attempt with | Wrong refusals avoided | Correct refusals lost |
| --- | --- | --- |
| one or two of the best passages | 2 | 1 |
| the best passage; every number has to occur in the source | 1 | 1 |
| the best passage and a stricter instruction | 1 | 0 |

With a single passage the model is more willing to answer, also when the answer is missing.
Asked how many people attended a workshop, it counted the listed institutions. Asked for the
names of four banks, it replied that there are four banks. The strict instruction stopped this, but
the one question it rescued is answered without a second attempt in some runs. A gain of this size
does not justify another model call, so the second attempt is not part of the system. Every
version used only `dev` questions; none was run on the test questions.

### Weak answers
Answers of the default configuration in the last run. "Found" tells whether the expected
facts reveal the problem.

| Question | Problem | Found |
| --- | --- | --- |
| t19: which address imitates the BDDK website? | gives the **real** address of BDDK with a valid citation | yes |
| t09: how do fraudsters find third parties? | says that they are used, not how they are found | yes |
| t03: how do fraudsters posing as police scare people? | garbled sentence without the method | yes |
| t06: steps after a malware infection | starts with the symptoms instead of the steps | partly |
| t24: payment method for used cars | adds the 2 million TL limit of 2024; a newer source says 5 million | no |
| t01, t32 | refused, although a passage with the answer is ranked first | yes |

## Reproduce
```bash
uv run fraud-rag evaluate retrieval --output eval/results/retrieval_chunk_1200.json
uv run fraud-rag evaluate answers --output eval/results/answers_chunk_1200.json
uv run fraud-rag evaluate answers --split dev --mode hybrid_rerank

# Another chunk size gets its own index:
export FRAUD_RAG_CHUNK_SIZE=500 FRAUD_RAG_CHUNK_OVERLAP=80
uv run fraud-rag ingest
uv run fraud-rag evaluate retrieval --output eval/results/retrieval_chunk_500.json
```

| File in `eval/results` | Content |
| --- | --- |
| `answers_chunk_1200.json` | answers of version 0.2.0, last run |
| `answers_first_run.json` | the same questions, first run |
| `answers_v0.1.0.json` | 50 questions, version 0.1.0 |
| `answers_claims_first.json`, `answers_decision_first.json` | earlier prompts of version 0.1.0 |
| `retrieval_chunk_*.json` | retrieval for both chunk sizes |
