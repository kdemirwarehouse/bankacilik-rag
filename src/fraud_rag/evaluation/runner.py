"""Runs the evaluation and prints Markdown tables."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fraud_rag.config import RetrievalMode, Settings
from fraud_rag.evaluation.dataset import (
    EvaluationQuestion,
    find_missing_evidence,
    load_questions,
)
from fraud_rag.evaluation.metrics import mean, mean_reciprocal_rank, percentile, rate, recall_at
from fraud_rag.factory import create_pipeline
from fraud_rag.observability import collect_timings
from fraud_rag.pipeline import RagPipeline
from fraud_rag.retrieval.retriever import SCORES_KEY

RANK_LIMIT = 20
Row = dict[str, Any]


def run_evaluation(settings: Settings, arguments: argparse.Namespace) -> None:
    questions = load_questions(arguments.dataset, arguments.split)
    modes = arguments.mode or list(RetrievalMode)
    evaluate = evaluate_retrieval if arguments.target == "retrieval" else evaluate_answers

    pipeline = create_pipeline(settings)
    pipeline.retrieve("ısınma sorusu")  # the first call is slow and would distort the latency
    summaries: list[Row] = []
    results: list[Row] = []
    for mode in modes:
        pipeline.set_retrieval_mode(RetrievalMode(mode))
        summary, details = evaluate(pipeline, questions)
        row = {"mode": str(mode), "chunk_size": settings.chunk_size, **summary}
        summaries.append(row)
        results.append({"summary": row, "details": details})

    pipeline.close()
    print(to_markdown(summaries))
    if arguments.output:
        save_results(arguments.output, results)


def evaluate_retrieval(
    pipeline: RagPipeline, questions: Sequence[EvaluationQuestion]
) -> tuple[Row, list[Row]]:
    missing = find_missing_evidence(questions, pipeline.chunks)
    details: list[Row] = []
    for question in questions:
        with collect_timings() as timings:
            results = pipeline.retrieve(question.question, limit=RANK_LIMIT)
        hits = (rank for rank, chunk in enumerate(results, start=1) if question.is_hit(chunk))
        details.append(
            {
                "id": question.id,
                "answerable": question.answerable,
                "rank": next(hits, None),
                "top_scores": results[0].metadata[SCORES_KEY] if results else {},
                "latency_ms": timings["total"],
            }
        )

    ranks = [detail["rank"] for detail in details if detail["answerable"]]
    latencies = [detail["latency_ms"] for detail in details]
    summary = {
        "questions": len(ranks),
        "recall@1": round(recall_at(ranks, 1), 3),
        "recall@5": round(recall_at(ranks, 5), 3),
        "mrr": round(mean_reciprocal_rank(ranks), 3),
        "latency_p50_ms": round(percentile(latencies, 0.5)),
        "latency_p95_ms": round(percentile(latencies, 0.95)),
        "evidence_not_in_any_chunk": len(missing),
    }
    return summary, details


def evaluate_answers(
    pipeline: RagPipeline, questions: Sequence[EvaluationQuestion]
) -> tuple[Row, list[Row]]:
    details: list[Row] = []
    for question in questions:
        answer = pipeline.ask(question.question)
        cited = {citation.number for citation in answer.citations}
        cited_texts = [passage for passage in answer.passages if passage.number in cited]
        details.append(
            {
                "id": question.id,
                "question": question.question,
                "answerable": question.answerable,
                "answered": answer.answered,
                "refusal_reason": answer.refusal_reason,
                "retried": answer.retried,
                "cites_evidence": any(question.is_hit_text(p.doc_id, p.text) for p in cited_texts),
                "fact_coverage": question.fact_coverage(answer.answer) if answer.answered else 0.0,
                "answer": answer.answer,
                "citations": [f"{c.doc_id} p.{c.pages}" for c in answer.citations],
                "latency_ms": answer.timings_ms["total"],
            }
        )

    answerable = [detail for detail in details if detail["answerable"]]
    unanswerable = [detail for detail in details if not detail["answerable"]]
    latencies = [detail["latency_ms"] for detail in details]
    summary = {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "correct_refusal": round(rate([not d["answered"] for d in unanswerable]), 3),
        "wrong_refusal": round(rate([not d["answered"] for d in answerable]), 3),
        "cites_evidence": round(rate([d["cites_evidence"] for d in answerable]), 3),
        "fact_coverage": round(mean([d["fact_coverage"] for d in answerable]), 3),
        "all_facts": round(rate([d["fact_coverage"] == 1 for d in answerable]), 3),
        "latency_p50_ms": round(percentile(latencies, 0.5)),
        "latency_p95_ms": round(percentile(latencies, 0.95)),
    }
    return summary, details


def to_markdown(rows: Sequence[Row]) -> str:
    columns = list(rows[0])
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    lines += ["| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows]
    return "\n".join(lines)


def save_results(path: Path, results: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
