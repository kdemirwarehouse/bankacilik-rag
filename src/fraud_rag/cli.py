"""Command line entry point: download, ingest, ask, serve, evaluate."""

import argparse
import sys
from pathlib import Path

from fraud_rag.config import RetrievalMode, get_settings
from fraud_rag.dates import format_date
from fraud_rag.observability import configure_logging


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="fraud-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download the source documents")
    download.add_argument("--force", action="store_true", help="download existing files again")
    commands.add_parser("ingest", help="index the downloaded documents")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    commands.add_parser("serve", help="start the HTTP API")

    evaluate = commands.add_parser("evaluate", help="measure retrieval or answers")
    evaluate.add_argument("target", choices=["retrieval", "answers"])
    evaluate.add_argument("--split", choices=["dev", "test"], default="test")
    evaluate.add_argument("--mode", choices=list(RetrievalMode), action="append")
    evaluate.add_argument("--dataset", type=Path, default=Path("eval/questions.yaml"))
    evaluate.add_argument("--output", type=Path, help="write the results to this JSON file")
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    settings = get_settings()
    configure_logging(settings.log_level)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if arguments.command == "download":
        from fraud_rag.ingestion.downloader import download_all
        from fraud_rag.ingestion.sources import load_sources

        sources = load_sources(settings.sources_file)
        failures = download_all(sources, settings.raw_dir, force=arguments.force)
        print(f"{len(sources) - len(failures)} of {len(sources)} documents are available")
        for source_id, reason in failures.items():
            print(f"  failed: {source_id}: {reason}")
        sys.exit(1 if failures else 0)

    if arguments.command == "serve":
        import uvicorn

        from fraud_rag.api import create_app

        uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_config=None)
        return

    from fraud_rag.factory import create_pipeline

    if arguments.command == "evaluate":
        from fraud_rag.evaluation.runner import run_evaluation

        run_evaluation(settings, arguments)
        return

    pipeline = create_pipeline(settings)
    if arguments.command == "ingest":
        print(pipeline.ingest().model_dump_json(indent=2))
    else:
        answer = pipeline.ask(arguments.question)
        print(answer.answer)
        if answer.notice:
            print(f"Not: {answer.notice}")
        for citation in answer.citations:
            pages = f", s. {citation.pages}" if citation.pages else ""
            details = f"{citation.institution}, {format_date(citation.published)}{pages}"
            print(f"  [{citation.number}] {citation.title} ({details})")
    pipeline.close()


if __name__ == "__main__":
    main()
