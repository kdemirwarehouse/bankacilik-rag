from pathlib import Path

import pytest

from fraud_rag.evaluation.dataset import EvaluationQuestion, Evidence, load_questions
from fraud_rag.evaluation.metrics import mean_reciprocal_rank, percentile, recall_at
from fraud_rag.evaluation.runner import evaluate_answers, evaluate_retrieval, to_markdown
from fraud_rag.pipeline import RagPipeline

DATASET = Path("eval/questions.yaml")


def test_metrics() -> None:
    ranks = [1, 2, None, 10]
    assert recall_at(ranks, 5) == 0.5
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 0.1) / 4)
    assert percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert percentile([5, 1, 3, 2, 4], 0.95) == 5
    assert recall_at([], 5) == percentile([], 0.5) == 0


def test_dataset_is_large_enough_and_ids_are_unique() -> None:
    test = load_questions(DATASET, "test")
    dev = load_questions(DATASET, "dev")
    assert len(test) >= 40
    assert sum(not question.answerable for question in test) >= 10
    ids = [question.id for question in test + dev]
    assert len(ids) == len(set(ids))


def test_evaluation_runs_on_the_pipeline(pipeline: RagPipeline) -> None:
    questions = [
        EvaluationQuestion(
            id="a",
            split="test",
            question="Oltalama dolandırıcılık yöntemi",
            evidence=[Evidence(doc="phishing", text="SAHTE  e-posta ve SMS")],
        ),
        EvaluationQuestion(id="b", split="test", question="Mercimek çorbası", evidence=[]),
    ]
    summary, details = evaluate_retrieval(pipeline, questions)
    assert (summary["recall@5"], summary["mrr"]) == (1, 1)
    assert [detail["rank"] for detail in details] == [1, None]

    summary, _ = evaluate_answers(pipeline, questions)
    assert summary["correct_refusal"] == 1
    assert summary["wrong_refusal"] == 0
    assert summary["cites_evidence"] == 1
    assert to_markdown([summary]).startswith("| answerable |")
