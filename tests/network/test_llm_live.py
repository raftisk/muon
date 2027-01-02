"""Live checks of direct calls over the connection in `.env`.

Run once per model with
`MUON_EXTRACTION_MODEL=... uv run pytest -m network tests/network/test_llm_live.py`.
A test skips when a settings group it needs is missing.
"""

import pytest
from openai import omit
from pydantic import BaseModel, ValidationError

from muon.config import EmbeddingSettings, ExtractionSettings, LLMSettings
from muon.llm import create_client

pytestmark = pytest.mark.network

QUESTION = "What is the capital of France? Answer with the city name only."
EMBEDDING_INPUTS = ["Diglett lives underground.", "Meowth loves shiny coins."]


class CountryCapital(BaseModel):
    country: str
    capital: str


def describe_missing(error: ValidationError) -> str:
    return ", ".join(str(detail["loc"][0]) for detail in error.errors())


@pytest.fixture
def connection() -> LLMSettings:
    try:
        return LLMSettings()
    except ValidationError as error:
        pytest.skip(f"MUON_LLM_* settings missing: {describe_missing(error)}")


@pytest.fixture
def extraction_settings() -> ExtractionSettings:
    try:
        return ExtractionSettings()
    except ValidationError as error:
        pytest.skip(f"MUON_EXTRACTION_* settings missing: {describe_missing(error)}")


@pytest.fixture
def embedding_settings() -> EmbeddingSettings:
    try:
        return EmbeddingSettings()
    except ValidationError as error:
        pytest.skip(f"MUON_EMBEDDING_* settings missing: {describe_missing(error)}")


async def test_live_chat_text(
    connection: LLMSettings, extraction_settings: ExtractionSettings
) -> None:
    async with create_client(connection) as client:
        completion = await client.chat.completions.create(
            model=extraction_settings.model, messages=[{"role": "user", "content": QUESTION}]
        )

    assert completion.choices[0].message.content


async def test_live_chat_structured(
    connection: LLMSettings, extraction_settings: ExtractionSettings
) -> None:
    async with create_client(connection) as client:
        completion = await client.chat.completions.parse(
            model=extraction_settings.model,
            messages=[{"role": "user", "content": QUESTION}],
            response_format=CountryCapital,
        )

    parsed = completion.choices[0].message.parsed
    assert parsed is not None
    assert parsed.capital == "Paris"


async def test_live_embeddings(
    connection: LLMSettings, embedding_settings: EmbeddingSettings
) -> None:
    dimensions = embedding_settings.dimensions
    async with create_client(connection) as client:
        response = await client.embeddings.create(
            model=embedding_settings.model,
            input=EMBEDDING_INPUTS,
            dimensions=omit if dimensions is None else dimensions,
        )

    assert [item.index for item in response.data] == [0, 1]
    if dimensions is not None:
        assert all(len(item.embedding) == dimensions for item in response.data)
