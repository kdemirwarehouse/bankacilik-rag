"""Data shapes shared by the pipeline, the API and the user interface."""

from pydantic import BaseModel, Field


class Claim(BaseModel):
    """One statement of the answer together with the passages that support it."""

    text: str = Field(description="Tek bir iddia içeren, tam ve Türkçe bir cümle")
    sources: list[int] = Field(description="İddiayı destekleyen kaynakların numaraları")


class AnswerDraft(BaseModel):
    """What the language model has to return. The schema makes citations mandatory.

    The model writes the fields in this order. Claims come first, so that it decides
    whether the question is answerable after collecting the evidence, not before.
    """

    claims: list[Claim] = Field(description="Cevabı oluşturan iddialar; cevap yoksa boş liste")
    answerable: bool = Field(description="İddialar soruyu gerçekten cevaplıyor mu")


class Citation(BaseModel):
    number: int
    doc_id: str
    title: str
    institution: str
    published: str | None
    url: str
    pages: str | None
    section: str | None


class RetrievedPassage(BaseModel):
    """A passage that was given to the language model, with the score of every stage."""

    number: int
    doc_id: str
    title: str
    published: str | None
    pages: str | None
    section: str | None
    text: str
    scores: dict[str, float]


class Answer(BaseModel):
    question: str
    answer: str
    answered: bool
    refusal_reason: str | None = None
    # True when the model refused first and was asked again with fewer passages
    retried: bool = False
    # Warns that even the newest cited source is old
    notice: str | None = None
    citations: list[Citation] = []
    passages: list[RetrievedPassage] = []
    timings_ms: dict[str, float] = {}


class IngestReport(BaseModel):
    added: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []
    duplicates: list[str] = []
    missing: list[str] = []
    failed: dict[str, str] = {}
    chunk_count: int = 0
