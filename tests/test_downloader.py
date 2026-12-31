from pathlib import Path

import httpx
import pytest

from fraud_rag.ingestion import downloader
from fraud_rag.ingestion.downloader import DownloadError, download_all, download_source
from fraud_rag.ingestion.sources import Source

PDF = b"%PDF-1.7 content"


def make_source(url: str = "https://example.org/files/guide.pdf") -> Source:
    return Source(id="guide", title="Rehber", institution="TBB", format="pdf", url=url)


def make_client(robots: httpx.Response, document: httpx.Response) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return robots if request.url.path == "/robots.txt" else document

    return httpx.Client(transport=httpx.MockTransport(handler))


def robots_file(text: str) -> httpx.Response:
    return httpx.Response(200, text=text, headers={"content-type": "text/plain"})


def test_file_is_saved(tmp_path: Path) -> None:
    client = make_client(httpx.Response(404), httpx.Response(200, content=PDF))
    path = download_source(client, make_source(), tmp_path)
    assert path.read_bytes() == PDF


def test_robots_txt_is_respected(tmp_path: Path) -> None:
    client = make_client(
        robots_file("User-agent: *\nDisallow: /files/"), httpx.Response(200, content=PDF)
    )
    with pytest.raises(DownloadError, match=r"robots\.txt"):
        download_source(client, make_source(), tmp_path)


def test_error_page_is_not_saved_as_pdf(tmp_path: Path) -> None:
    client = make_client(httpx.Response(404), httpx.Response(200, text="<html>hata</html>"))
    with pytest.raises(DownloadError, match="did not return"):
        download_source(client, make_source(), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_large_files_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloader, "MAX_FILE_BYTES", 5)
    client = make_client(httpx.Response(404), httpx.Response(200, content=PDF))
    with pytest.raises(DownloadError, match="larger"):
        download_source(client, make_source(), tmp_path)


def test_existing_files_are_skipped_and_failures_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> None:
        raise httpx.ConnectError("no network")

    monkeypatch.setattr(downloader, "DELAY_SECONDS", 0)
    monkeypatch.setattr(downloader, "download_source", fail)
    assert download_all([make_source()], tmp_path) == {"guide": "no network"}

    (tmp_path / "guide.pdf").write_bytes(PDF)
    assert download_all([make_source()], tmp_path) == {}
