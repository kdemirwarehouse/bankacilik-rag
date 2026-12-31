"""Evaluation questions and the rule that decides whether a chunk is a hit."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from langchain_core.documents import Document
from pydantic import BaseModel

from fraud_rag.retrieval.turkish_text import lowercase_turkish


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", lowercase_turkish(text)).strip()


class Evidence(BaseModel):
    doc: str
    text: str

    def is_in(self, doc_id: str, text: str) -> bool:
        """Compares text, not chunk ids, so any chunk size can be evaluated."""
        return doc_id == self.doc and normalize(self.text) in normalize(text)


class EvaluationQuestion(BaseModel):
    id: str
    split: Literal["dev", "test"]
    question: str
    evidence: list[Evidence]

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)

    def is_hit(self, chunk: Document) -> bool:
        return self.is_hit_text(chunk.metadata["doc_id"], chunk.page_content)

    def is_hit_text(self, doc_id: str, text: str) -> bool:
        return any(evidence.is_in(doc_id, text) for evidence in self.evidence)


def load_questions(path: Path, split: str) -> list[EvaluationQuestion]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    questions = [EvaluationQuestion.model_validate(entry) for entry in entries]
    return [question for question in questions if question.split == split]


def find_missing_evidence(
    questions: Sequence[EvaluationQuestion], chunks: Sequence[Document]
) -> list[str]:
    """Questions whose evidence is in no chunk; these would always count as a miss."""
    return [
        question.id
        for question in questions
        if question.answerable and not any(question.is_hit(chunk) for chunk in chunks)
    ]
