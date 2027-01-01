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
    # Each fact is a list of accepted spellings
    expected_facts: list[list[str]] = []

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)

    def is_hit(self, chunk: Document) -> bool:
        return self.is_hit_text(chunk.metadata["doc_id"], chunk.page_content)

    def is_hit_text(self, doc_id: str, text: str) -> bool:
        return any(evidence.is_in(doc_id, text) for evidence in self.evidence)

    def fact_coverage(self, answer: str) -> float:
        """Share of the expected facts that the answer mentions."""
        found = [any(_mentions(answer, fact) for fact in facts) for facts in self.expected_facts]
        return sum(found) / len(found) if found else 0.0


def _mentions(text: str, fact: str) -> bool:
    """Turkish adds suffixes, so a fact has to match the start of a word, not all of it."""
    return re.search(rf"(?<!\w){re.escape(normalize(fact))}", normalize(text)) is not None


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
