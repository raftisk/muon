"""The check every page type runs on its serialized output."""

from collections.abc import Mapping
from typing import Any

TEXT_CHUNK = "https://w3id.org/muon/core#TextChunk"


def assert_chunk_order(output: Mapping[str, Any]) -> None:
    """Assert that `chunk_order` holds each chunk id of `chunk_batch` once."""
    ids = [node["id"] for node in output["chunk_batch"]["nodes"] if node["class_iri"] == TEXT_CHUNK]
    assert ids
    assert sorted(output["chunk_order"]) == sorted(ids)
