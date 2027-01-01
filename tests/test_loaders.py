from pathlib import Path

import pypdfium2 as pdfium
import pytest
from pydantic import ValidationError

from fraud_rag.ingestion.loaders import EmptyDocumentError, load_document
from fraud_rag.ingestion.sources import Source, load_sources


def make_source(**changes: object) -> Source:
    values = {
        "id": "page",
        "title": "Sayfa",
        "institution": "TBB",
        "format": "html",
        "url": "https://example.org",
        "content_selector": "main",
    }
    return Source.model_validate(values | changes)


def test_html_keeps_only_the_selected_content(tmp_path: Path) -> None:
    html = "<nav>Menü</nav><main><script>x()</script><p>Birinci\nsatır.</p><p>İkinci.</p></main>"
    (tmp_path / "page.html").write_text(html, encoding="utf-8")
    document = load_document(make_source(), tmp_path)
    assert document.pages == ["Birinci satır.\nİkinci."]
    assert not document.has_page_numbers


def test_missing_selector_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "page.html").write_text("<p>metin</p>", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(make_source(), tmp_path)


def test_pdf_without_text_is_an_error(tmp_path: Path) -> None:
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    pdf.save(tmp_path / "scan.pdf")
    source = make_source(id="scan", format="pdf", content_selector=None)
    with pytest.raises(EmptyDocumentError):
        load_document(source, tmp_path)


def test_project_source_list_is_valid() -> None:
    sources = load_sources(Path("data/sources.yaml"))
    assert 10 <= len(sources) <= 20
    assert all(source.url.scheme == "https" for source in sources)


def test_duplicate_source_ids_are_rejected(tmp_path: Path) -> None:
    entry = "{id: a, title: A, institution: TBB, format: pdf, url: 'https://example.org'}"
    path = tmp_path / "sources.yaml"
    path.write_text(f"sources: [{entry}, {entry}]", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_sources(path)


@pytest.mark.parametrize("published", ["ekim 2022", "2022-13", "2022-02-30", ""])
def test_invalid_publication_date_is_rejected(published: str) -> None:
    with pytest.raises(ValidationError):
        make_source(published=published)
