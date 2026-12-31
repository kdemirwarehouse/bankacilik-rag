import pytest
from langsmith.utils import tracing_is_enabled
from pydantic import ValidationError

from fraud_rag.config import Settings


def make_settings(**values: object) -> Settings:
    return Settings(_env_file=None, **values)


def test_server_listens_on_localhost_by_default() -> None:
    assert make_settings().host == "127.0.0.1"


def test_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        make_settings(chunk_size=300, chunk_overlap=300)


def test_index_settings_change_the_collection() -> None:
    default = make_settings()
    assert default.collection_name == "fraud_bge-m3_1200_200"
    assert make_settings(chunk_size=500).collection_name != default.collection_name
    other_model = make_settings(embedding_model="intfloat/multilingual-e5-base")
    assert other_model.collection_name != default.collection_name


def test_external_tracing_is_disabled() -> None:
    assert not tracing_is_enabled()
