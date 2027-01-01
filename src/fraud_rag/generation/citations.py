"""Checks the citations of a draft and renders the final answer text."""

import re
from collections.abc import Sequence

from langchain_core.documents import Document

from fraud_rag.schemas import AnswerDraft, Citation, Claim

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def keep_supported_claims(draft: AnswerDraft, passage_count: int) -> list[Claim]:
    """Drop invented source numbers, then drop claims that have no source left."""
    supported = []
    for claim in draft.claims:
        numbers = sorted({n for n in claim.sources if 1 <= n <= passage_count})
        if numbers and claim.text.strip():
            supported.append(Claim(text=claim.text.strip(), sources=numbers))
    return supported


def keep_claims_with_known_numbers(
    claims: Sequence[Claim], question: str, passages: Sequence[Document]
) -> list[Claim]:
    """Drop claims with a number that is neither in their sources nor in the question."""
    kept = []
    for claim in claims:
        cited = [passages[number - 1] for number in claim.sources]
        known = [question, *(passage.page_content for passage in cited)]
        known += [passage.metadata.get("published") or "" for passage in cited]
        if set(NUMBER.findall(claim.text)) <= set(NUMBER.findall(" ".join(known))):
            kept.append(claim)
    return kept


def render_answer(claims: Sequence[Claim]) -> str:
    lines = []
    for claim in claims:
        markers = "".join(f"[{number}]" for number in claim.sources)
        lines.append(f"{claim.text} {markers}")
    return "\n".join(lines)


def build_citations(claims: Sequence[Claim], passages: Sequence[Document]) -> list[Citation]:
    used = sorted({number for claim in claims for number in claim.sources})
    citations = []
    for number in used:
        metadata = passages[number - 1].metadata
        citations.append(
            Citation(
                number=number,
                doc_id=metadata["doc_id"],
                title=metadata["title"],
                institution=metadata["institution"],
                published=metadata["published"],
                url=link_to_page(metadata["url"], metadata["pages"]),
                pages=metadata["pages"],
                section=metadata["section"],
            )
        )
    return citations


def link_to_page(url: str, pages: str | None) -> str:
    """PDF viewers in browsers open the page given after '#page='."""
    return f"{url}#page={pages.split('-')[0]}" if pages else url
