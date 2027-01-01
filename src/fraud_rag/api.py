"""HTTP API: /ask, /ingest and /health."""

import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from ollama import ResponseError
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from fraud_rag import __version__
from fraud_rag.config import Settings, get_settings
from fraud_rag.interfaces import SearchFilter
from fraud_rag.observability import configure_logging, request_id
from fraud_rag.pipeline import EmptyIndexError, RagPipeline
from fraud_rag.schemas import Answer, IngestReport

logger = logging.getLogger(__name__)

CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]+")
VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
MIN_QUESTION_LENGTH = 3


def clean_question(question: str) -> str:
    return CONTROL_CHARACTERS.sub(" ", question).strip()


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, AfterValidator(clean_question)]
    institution: str | None = Field(default=None, max_length=100)
    doc_id: str | None = Field(default=None, max_length=100)


class HealthResponse(BaseModel):
    status: str
    chunk_count: int
    institutions: list[str]


class QuestionLengthError(Exception):
    pass


def error_response(status: int, code: str, message: str) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "request_id": request_id.get()}}
    return JSONResponse(body, status_code=status)


def get_pipeline(request: Request) -> RagPipeline:
    pipeline: RagPipeline = request.app.state.pipeline
    return pipeline


Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]


def create_app(settings: Settings | None = None, pipeline: RagPipeline | None = None) -> FastAPI:
    """Tests pass their own pipeline; otherwise the real models are loaded at start-up."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        if pipeline is None:
            from fraud_rag.factory import create_pipeline

            app.state.pipeline = create_pipeline(settings)
        yield
        app.state.pipeline.close()

    app = FastAPI(title="Banking Fraud RAG", version=__version__, lifespan=lifespan)
    app.state.pipeline = pipeline
    # Stops other websites from reaching the local API through DNS rebinding.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    _add_error_handlers(app)

    @app.middleware("http")
    async def add_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        given = request.headers.get("X-Request-ID", "")
        current = given if VALID_REQUEST_ID.match(given) else uuid.uuid4().hex
        token = request_id.set(current)
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("unexpected error")
            response = error_response(500, "internal_error", "Beklenmeyen bir hata oluştu.")
        finally:
            request_id.reset(token)
        response.headers["X-Request-ID"] = current
        return response

    @app.get("/health")
    def health(pipeline: Pipeline) -> HealthResponse:
        return HealthResponse(
            status="ok" if pipeline.chunk_count else "empty_index",
            chunk_count=pipeline.chunk_count,
            institutions=pipeline.institutions,
        )

    @app.post("/ask")
    def ask(body: AskRequest, pipeline: Pipeline) -> Answer:
        if not MIN_QUESTION_LENGTH <= len(body.question) <= settings.max_question_length:
            raise QuestionLengthError
        search_filter = SearchFilter(institution=body.institution, doc_id=body.doc_id)
        return pipeline.ask(body.question, search_filter)

    @app.post("/ingest")
    def ingest(pipeline: Pipeline) -> IngestReport:
        """Index the local data folder. Takes no path, so nothing else can be read."""
        return pipeline.ingest()

    def _length_error(_: Request, __: Exception) -> JSONResponse:
        message = (
            f"Soru {MIN_QUESTION_LENGTH} ile {settings.max_question_length} karakter "
            "arasında olmalı."
        )
        return error_response(422, "invalid_question_length", message)

    app.add_exception_handler(QuestionLengthError, _length_error)
    return app


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        # Name the fields but do not repeat the submitted values.
        fields = sorted({".".join(str(part) for part in item["loc"]) for item in error.errors()})
        return error_response(422, "invalid_request", f"Geçersiz alanlar: {', '.join(fields)}")

    @app.exception_handler(EmptyIndexError)
    async def empty_index(_: Request, __: EmptyIndexError) -> JSONResponse:
        return error_response(409, "empty_index", "Önce /ingest ile belgeleri yükleyin.")

    async def model_unavailable(_: Request, error: Exception) -> JSONResponse:
        logger.error("language model unavailable", extra={"error": type(error).__name__})
        return error_response(503, "model_unavailable", "Dil modeline ulaşılamıyor.")

    for error_type in (ConnectionError, httpx.HTTPError, ResponseError):
        app.add_exception_handler(error_type, model_unavailable)
