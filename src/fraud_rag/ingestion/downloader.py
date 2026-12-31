"""Downloads the source documents politely: robots.txt, one request at a time."""

import logging
import ssl
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
import truststore

from fraud_rag.ingestion.sources import Source

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; fraud-rag-corpus/1.0)"
MAX_FILE_BYTES = 50 * 1024 * 1024
DELAY_SECONDS = 1.0


class DownloadError(Exception):
    pass


def fetch_robots(client: httpx.Client, url: str) -> RobotFileParser:
    """A missing robots.txt means that everything is allowed."""
    parts = urlsplit(url)
    parser = RobotFileParser()
    response = client.get(f"{parts.scheme}://{parts.netloc}/robots.txt")
    is_robots_file = response.status_code == 200 and "text/plain" in response.headers.get(
        "content-type", ""
    )
    parser.parse(response.text.splitlines() if is_robots_file else [])
    return parser


def check_content(source: Source, content: bytes) -> None:
    looks_like_pdf = content.startswith(b"%PDF")
    if looks_like_pdf != (source.format == "pdf"):
        raise DownloadError(f"{source.id}: the server did not return a {source.format} file")


def download_source(client: httpx.Client, source: Source, raw_dir: Path) -> Path:
    url = str(source.url)
    if not fetch_robots(client, url).can_fetch(USER_AGENT, url):
        raise DownloadError(f"{source.id}: robots.txt does not allow this address")

    content = bytearray()
    with client.stream("GET", url) as response:
        response.raise_for_status()
        for part in response.iter_bytes():
            content.extend(part)
            if len(content) > MAX_FILE_BYTES:
                raise DownloadError(f"{source.id}: file is larger than the limit")
    check_content(source, bytes(content))

    target = source.file_path(raw_dir)
    target.write_bytes(content)
    return target


def download_all(sources: list[Source], raw_dir: Path, *, force: bool = False) -> dict[str, str]:
    """Download missing files. Returns the failures as {source id: reason}."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    failures: dict[str, str] = {}
    # Some of these servers do not send their full certificate chain. The operating
    # system can complete the chain, so certificates are still verified.
    ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, verify=ssl_context, timeout=60, follow_redirects=True
    ) as client:
        for source in sources:
            if source.file_path(raw_dir).exists() and not force:
                continue
            try:
                download_source(client, source, raw_dir)
                logger.info("source downloaded", extra={"source_id": source.id})
            except (httpx.HTTPError, DownloadError) as error:
                failures[source.id] = str(error)
                logger.warning("download failed", extra={"source_id": source.id})
            time.sleep(DELAY_SECONDS)
    return failures
