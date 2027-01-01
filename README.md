# Banking Fraud RAG

[![CI](https://github.com/kdemirwarehouse/banking-fraud-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/kdemirwarehouse/banking-fraud-rag/actions/workflows/ci.yml)

Question answering in Turkish over 20 official Turkish publications about banking
fraud, with a focus on social engineering and authorised payment scams.

- Every answer cites its source document and page.
- The system says "Bilmiyorum" (I don't know) when the documents do not contain the answer.
- Everything runs locally. No API keys, and questions never leave the machine.

## Example

```text
$ uv run fraud-rag ask "SİPER hangi kurumla birlikte geliştirildi?"
Güvenlik Katmanlama Servisi (SİPER) Bankalararası Kart Merkezi (BKM) iş birliğiyle yerli ve
milli kaynaklarla geliştirilmiştir. [1][2][3]
  [1] Güvenlik Katman Servisi (SİPER) Basın Duyurusu (2022-50) (TCMB)
  ...

$ uv run fraud-rag ask "Mercimek çorbası nasıl yapılır?"
Bilmiyorum. Bu sorunun cevabı elimdeki belgelerde bulunmuyor.
```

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

Measured on 50 test questions: 36 with an answer in the documents and 14 without.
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

| Retrieval | Correct refusal | Wrong refusal | Cites evidence | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- |
| Vector | 100% | 14% | 81% | 3.4 s | 5.9 s |
| Hybrid | 100% | 19% | 72% | 2.7 s | 6.9 s |
| **Hybrid + reranker** | 100% | 14% | 86% | 3.4 s | 6.8 s |

- *Correct refusal*: unanswerable questions that were refused. *Wrong refusal*: answerable
  questions that were refused. *Cites evidence*: the answer cites a passage that contains
  the expected information.
- The reranker brings the only clear improvement in retrieval. Hybrid search alone is not
  better than vector search on these questions.
- In complete answers the gain is small: vector search and the default mode refuse equally
  often, and the default cites the evidence for two more questions.
- No metric here checks the wording of an answer. See the limitations.

## Limitations

- **An answer can be wrong or incomplete although its citation is valid.** Asked how
  fraudsters find third parties to withdraw money, the system cites the right passage but
  leaves out the answer (fake job offers). In another answer it quotes a payment limit from
  a 2024 press release that a newer document contradicts.
- **It sometimes refuses although the answer is there.** It does not answer for how many days
  a bank may not use SMS codes after a SIM change, although the passage with "90 days" is
  ranked first.
- Answers of the small local model are sometimes clumsy or repetitive Turkish.
- The evaluation set is small: one question changes a result by 2 to 7 points.
- A valid citation shows which passage was used, not that the sentence is correct.
- Some sources are more than ten years old, and two disagree on a payment limit.
- The API has no authentication and handles one question at a time. It listens on
  `127.0.0.1` by default and should stay there.
- This is not legal or financial advice. If you are a victim of fraud, contact your bank
  and the police.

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
