"""Turns a question and its passages into a structured answer with the local model."""

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama

from fraud_rag.config import Settings
from fraud_rag.generation.prompt import ANSWER_PROMPT, format_passages
from fraud_rag.schemas import AnswerDraft


def create_chat_model(settings: Settings) -> BaseChatModel:
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_url,
        temperature=0,
        seed=0,
        num_ctx=settings.llm_context_tokens,
        num_predict=settings.llm_max_output_tokens,
        # Ollama only lets the model produce text that fits this JSON schema.
        format=AnswerDraft.model_json_schema(),
        client_kwargs={"timeout": settings.llm_timeout_seconds},
    )


def build_answer_chain(chat_model: BaseChatModel) -> Runnable[dict[str, Any], AnswerDraft]:
    """LCEL chain: format the passages, fill the prompt, call the model, parse the JSON."""
    add_context = RunnablePassthrough.assign(
        context=RunnableLambda(lambda inputs: format_passages(inputs["passages"]))
    )
    parser = PydanticOutputParser(pydantic_object=AnswerDraft)
    return add_context | ANSWER_PROMPT | chat_model | parser


class ChainAnswerGenerator:
    def __init__(self, chat_model: BaseChatModel) -> None:
        self._chain = build_answer_chain(chat_model)

    def generate(self, question: str, passages: Sequence[Document]) -> AnswerDraft:
        return self._chain.invoke({"question": question, "passages": list(passages)})
