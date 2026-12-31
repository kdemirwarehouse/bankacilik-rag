import pytest

from fraud_rag.ingestion.chunking import chunk_document, join_pages, split_sections
from fraud_rag.ingestion.loaders import LoadedDocument
from fraud_rag.ingestion.sources import Source


def make_document(pages: list[str], has_page_numbers: bool = True) -> LoadedDocument:
    source = Source(
        id="guide", title="Rehber", institution="TBB", format="pdf", url="https://example.org/a.pdf"
    )
    return LoadedDocument(source, "hash", pages, has_page_numbers)


def body(text: str) -> str:
    return text.split("\n", 1)[1]


def test_sections_start_at_headings() -> None:
    sections = list(split_sections("Önsöz metni.\nBİRİNCİ BÖLÜM\nMetin.\nİKİNCİ BÖLÜM\nSon.\n"))
    assert [section.heading for section in sections] == [None, "BİRİNCİ BÖLÜM", "İKİNCİ BÖLÜM"]


def test_chunks_respect_the_size_limit_and_end_with_a_sentence() -> None:
    sentences = " ".join(f"Bu {number}. örnek cümle burada sona erer." for number in range(60))
    chunks = chunk_document(make_document([sentences]), chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 3
    for chunk in chunks:
        assert len(body(chunk.page_content)) <= 300
        assert body(chunk.page_content).endswith(".")


def test_neighbouring_chunks_overlap() -> None:
    sentences = " ".join(f"Cümle numarası {number} burada biter." for number in range(40))
    chunks = chunk_document(make_document([sentences]), chunk_size=300, chunk_overlap=100)
    first, second = body(chunks[0].page_content), body(chunks[1].page_content)
    assert second[:30] in first


def test_page_numbers_follow_the_text() -> None:
    first = "Birinci sayfadaki cümle yeterince uzun bir metindir."
    second = "İkinci sayfadaki cümle de yeterince uzun bir metindir."
    chunks = chunk_document(make_document([first, second]), chunk_size=200, chunk_overlap=20)
    assert [chunk.metadata["pages"] for chunk in chunks] == ["1-2"]

    chunks = chunk_document(make_document(["", first, f"SON BÖLÜM\n{second}"]), 200, 20)
    assert [chunk.metadata["pages"] for chunk in chunks] == ["2", "3"]


def test_html_documents_have_no_page_numbers() -> None:
    text = "Bu metin bir internet sayfasından alınmıştır ve uzundur."
    chunks = chunk_document(make_document([text], has_page_numbers=False), 200, 20)
    assert chunks[0].metadata["pages"] is None


def test_title_and_heading_are_part_of_the_searchable_text() -> None:
    text = "KORUNMA YÖNTEMLERİ\nŞifrenizi hiç kimseyle paylaşmayınız ve saklayınız."
    chunk = chunk_document(make_document([text]), 200, 20)[0]
    assert chunk.page_content.startswith("Rehber | KORUNMA YÖNTEMLERİ\n")
    assert chunk.metadata["section"] == "KORUNMA YÖNTEMLERİ"


def test_chunk_ids_are_stable_and_unique() -> None:
    text = " ".join(f"Cümle numarası {number} burada biter." for number in range(40))
    first = [c.metadata["chunk_id"] for c in chunk_document(make_document([text]), 300, 50)]
    second = [c.metadata["chunk_id"] for c in chunk_document(make_document([text]), 300, 50)]
    assert first == second
    assert len(set(first)) == len(first)


@pytest.mark.parametrize("pages", [["ab", "cd"], ["", "abc"]])
def test_join_pages_reports_where_each_page_starts(pages: list[str]) -> None:
    text, starts = join_pages(pages)
    assert [text[start:].split("\n")[0] for start in starts] == pages
