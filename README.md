# Banking Fraud RAG

[![CI](https://github.com/kdemirwarehouse/banking-fraud-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/banking-fraud-rag/actions/workflows/ci.yml)

![Answer with dated sources and passage scores](docs/images/answer.png)

Answers questions in Turkish about banking fraud, using only 20 official publications of
Turkish authorities and the banks association. Every sentence cites its source with page and
publication date, and the system says "Bilmiyorum" (I don't know) when the documents do not
contain the answer. All models run locally: no API keys, and questions never leave the machine.

## Results at a glance

Default configuration, measured on 60 test questions (36 with an answer in the documents, 24 without):

| | |
| --- | --- |
| Passage with the answer among the first five | 36 of 36 |
| Questions without an answer that were refused | 23 of 24 (21 of 24 in an earlier run) |
| Questions with an answer that were wrongly refused | 2 of 36 |
| Expected facts that appear in the answers | 81% |

## Example

The first question is "Which promises do fake bank advertisements on social media make?", the
second one asks for a soup recipe. The output is unedited:

```text
$ fraud-rag ask "Sosyal medyadaki sahte banka reklamlarında hangi vaatler kullanılıyor?"
Sosyal medyadaki sahte banka reklamlarında kredi kartı ücret iadesi vaat ediliyor. [1]
Sahte kampanyalarda kredi kartı puan kazanma vaat ediliyor. [1]
Hediye çekilişlere katılım vaat ediliyor. [1]
Sahte banka kampanyalarına katılım vaat ediliyor. [1]
Sahte kampanyalarda kolay kredi kullanımı vaat ediliyor. [1]
Not: Bu cevabın dayandığı en yeni kaynağın tarihi: 21.01.2019. Bilgi değişmiş olabilir; güncel durumu ilgili kurumdan doğrulayın.
  [1] BDDK Basın Açıklaması 21/01/2019: Sosyal Medyada Sahte Banka Reklamları (BDDK, 21.01.2019, s. 1)

$ fraud-rag ask "Mercimek çorbası nasıl yapılır?"
Bilmiyorum. Bu sorunun cevabı elimdeki belgelerde bulunmuyor.
```

The note ("Not") warns that the newest source of the answer is more than five years old.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        A[PDF / HTML] --> B[Clean] --> C[Chunk by heading] --> D[bge-m3 embeddings] --> E[(Qdrant)]
        C --> F[(BM25)]
    end
    subgraph Answering
        Q[Question] --> V[Vector top 20] & K[BM25 top 20]
        V & K --> R[RRF] --> X[Cross-encoder] --> G1{Relevant?}
        G1 -- yes --> L[Qwen2.5-7B] --> G2{Answerable and<br/>validly cited?}
        G2 -- yes --> O[Answer with sources]
        G1 -- no --> N[Bilmiyorum]
        G2 -- no --> N
    end
    E -.-> V
    F -.-> K
```

LangChain provides the document type, text splitter, embedding and Qdrant
integrations, prompt template and the generation chain. Rank fusion, reranking,
citation checks and the refusal decision are explicit code in this repository.

| Path | Content |
| --- | --- |
| `src/fraud_rag/ingestion` | download, text extraction, cleaning, chunking |
| `src/fraud_rag/retrieval` | embeddings, Qdrant, BM25, fusion, reranker |
| `src/fraud_rag/generation` | prompt, LLM chain, citations, injection filter |
| `src/fraud_rag/pipeline.py` | the complete flow and the refusal gates |
| `src/fraud_rag/evaluation` | metrics and evaluation runner |
| `docs/adr` | architecture decision records |

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com),
about 15 GB of free disk space. A GPU with 8 GB of memory is recommended.

```bash
uv sync --extra models --extra ui
ollama pull qwen2.5:7b

uv run fraud-rag download      # fetch the source documents
uv run fraud-rag ingest        # build the index; downloads the models on first use
uv run fraud-rag ask "Dolandırıcılar neden polis gibi davranıyor?"
```

API and user interface:

```bash
uv run fraud-rag serve                            # http://127.0.0.1:8000/docs
uv run streamlit run src/fraud_rag/ui/app.py      # http://127.0.0.1:8501
```

| Endpoint | Purpose |
| --- | --- |
| `POST /ask` | answer a question, optionally filtered by `institution` or `doc_id` |
| `POST /ingest` | index new and changed files in the data folder |
| `GET /health` | status and number of indexed chunks |

Settings are environment variables; see `.env.example` and `src/fraud_rag/config.py`.

### Docker

```bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:7b
docker compose exec api fraud-rag download
curl -X POST http://127.0.0.1:8000/ingest
```

The containers use the CPU, so answers are slow. The image has been built and its command
line runs as a non-root user; **the complete stack with models has not been tested yet**.

## Results

Measured on 60 test questions: 36 with an answer in the documents and 24 without. Ten of
the 24 are hard: close to the topic of a document that does not contain the answer.
**The questions were generated with a language model and have not been verified by a
human expert.** Details and per-question output: [docs/EVALUATION.md](docs/EVALUATION.md).

Retrieval on the 36 answerable questions:

| Retrieval | Chunk size | Recall@5 | MRR | Median latency |
| --- | --- | --- | --- | --- |
| Vector | 500 | 0.944 | 0.827 | 191 ms |
| Hybrid (BM25 + vector) | 500 | 0.889 | 0.737 | 153 ms |
| Hybrid + reranker | 500 | 1.000 | 0.908 | 308 ms |
| Vector | 1200 | 0.972 | 0.840 | 73 ms |
| Hybrid (BM25 + vector) | 1200 | 0.944 | 0.862 | 77 ms |
| **Hybrid + reranker** (default) | 1200 | **1.000** | **0.961** | 301 ms |

Complete answers, chunk size 1200:

| Retrieval | Refused, easy | Refused, hard | Wrong refusals | Cites evidence | Expected facts | All facts | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vector | 14/14 | 8/10 | 7/36 | 28/36 | 70% | 24/36 | 2.6 s | 5.9 s |
| Hybrid | 14/14 | 9/10 | 9/36 | 25/36 | 57% | 19/36 | 1.8 s | 7.2 s |
| **Hybrid + reranker** | 14/14 | 9/10 | 2/36 | 34/36 | 81% | 28/36 | 3.4 s | 6.4 s |

- *Refused*: unanswerable questions that were refused. *Wrong refusals*: answerable
  questions that were refused. *Cites evidence*: the answer cites a passage that contains
  the expected information.
- *Expected facts*: average share of the facts, such as a number, date or name, that a correct
  answer has to mention and that were found in the answer. *All facts*: questions with every fact.
- The reranker brings the only clear improvement in retrieval, and its mode also gives the best
  answers. Hybrid search alone is not better than vector search on these questions.
- The model does not answer exactly the same in every run. Two runs differed in 2 of 60 decisions
  per mode, so small differences between rows mean little.

## Design decisions

| Decision | Reason | Record |
| --- | --- | --- |
| Qdrant in local mode | metadata filters without running a server | [0001](docs/adr/0001-vector-store.md) |
| Local open models | no API keys, fits into 8 GB of GPU memory | [0002](docs/adr/0002-models.md) |
| Hybrid search, then a reranker | keyword search adds candidates, the reranker sorts them | [0003](docs/adr/0003-hybrid-retrieval.md) |
| Refusal decided in code | a wrong answer is worse than no answer | [0004](docs/adr/0004-refusal-and-citations.md) |
| Documents are untrusted input | a passage can contain instructions for the model | [0005](docs/adr/0005-untrusted-documents.md) |

## Limitations

- **An answer can be wrong or incomplete although its citation is valid.** Asked which address
  imitated the BDDK website, the system gives the real address. Asked how fraudsters find third
  parties to withdraw money, it cites the right passage but leaves out the answer (fake job
  offers). In another answer it quotes a payment limit from a 2024 press release that a newer
  document contradicts.
- **It sometimes refuses although the answer is there.** It does not answer for how many days
  a bank may not use SMS codes after a SIM change, although the passage with "90 days" is
  ranked first. A second attempt with fewer passages was tried and
  [rejected](docs/EVALUATION.md#rejected-a-second-attempt-after-a-refusal).
- The expected facts are compared as text. They find missing information, not every wrong sentence.
- Answers of the small local model are sometimes clumsy or repetitive Turkish.
- The evaluation set is small: one question changes a result by 3 to 10 points.
- A valid citation shows which passage was used, not that the sentence is correct.
- Some sources are more than ten years old, and two disagree on a payment limit. An answer gets a
  note when its newest source is older than five years, but not when a source has no date.
- The API has no authentication and handles one question at a time. It listens on
  `127.0.0.1` by default and should stay there.
- This is not legal or financial advice. If you are a victim of fraud, contact your bank
  and the police.

## Next steps

- Have a person with domain knowledge check the questions and the expected facts.
- Check with an entailment model whether a cited passage really supports the sentence.
- Measure questions of real users, which are worded less like the documents.
- Test the complete Docker stack with models.

## Security

- Passages that address the assistant are removed before generation, and the prompt
  treats document text as data. This lowers the risk of prompt injection but does not
  remove it. See [ADR 0005](docs/adr/0005-untrusted-documents.md).
- Question length is limited, and `/ingest` accepts no paths or uploads.
- IBAN, card, phone, identity numbers and e-mail addresses are masked in the logs.

## Development

```bash
uv sync
uv run pre-commit install
uv run pytest --cov            # fast tests with fake models
uv run pytest -m models        # end-to-end tests; needs Ollama and an index
```

## Licence

The code is under the [MIT licence](LICENSE). The documents belong to their publishers
and are not part of this repository; see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
