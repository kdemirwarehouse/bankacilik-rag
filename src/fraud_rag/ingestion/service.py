"""Keeps the vector store in step with the files in the raw data folder."""

import logging

from fraud_rag.config import Settings
from fraud_rag.ingestion.chunking import chunk_document
from fraud_rag.ingestion.loaders import hash_file, load_document
from fraud_rag.ingestion.sources import load_sources
from fraud_rag.interfaces import VectorStore
from fraud_rag.schemas import IngestReport

logger = logging.getLogger(__name__)


def ingest_documents(settings: Settings, store: VectorStore) -> IngestReport:
    """Index new and changed documents; skip those that are already indexed.

    A document is recognised by the hash of its file, not by its name.
    """
    report = IngestReport()
    indexed = store.document_hashes()

    for source in load_sources(settings.sources_file):
        path = source.file_path(settings.raw_dir)
        if not path.exists():
            report.missing.append(source.id)
            continue

        content_hash = hash_file(path)
        if indexed.get(source.id) == content_hash:
            report.unchanged.append(source.id)
            continue
        if content_hash in indexed.values():
            report.duplicates.append(source.id)
            continue

        try:
            document = load_document(source, settings.raw_dir)
            chunks = chunk_document(document, settings.chunk_size, settings.chunk_overlap)
        except Exception as error:  # one broken file must not stop the others
            logger.exception("document could not be read", extra={"doc_id": source.id})
            report.failed[source.id] = type(error).__name__
            continue

        is_update = source.id in indexed
        if is_update:
            store.delete_document(source.id)
        store.add(chunks)
        indexed[source.id] = content_hash
        (report.updated if is_update else report.added).append(source.id)
        logger.info("document indexed", extra={"doc_id": source.id, "chunks": len(chunks)})

    report.chunk_count = len(store.all_chunks())
    return report
