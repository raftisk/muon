"""The texts of parsed pages, per subject and in page order."""

import json
from pathlib import Path
from typing import Any

import pytest

from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord
from muon.ingestion.bulbapedia.batching import DESCRIBES, HELD_ITEM, ITEM, SECTION, TEXT
from muon.ingestion.bulbapedia.species.run import ParseRunError
from muon.ingestion.bulbapedia.texts import read_page_texts

CORE = "https://w3id.org/muon/core#"
PKMN = "https://w3id.org/muon/pkmn#"
CHUNK = CORE + "TextChunk"
GENERATION = NodeRecord(class_iri=PKMN + "Generation", id="generation-ii", name="Generation II")
BERRY = NodeRecord(class_iri=HELD_ITEM, id="berry", name="Berry", properties={PKMN + "cost": 20})
NUT = NodeRecord(class_iri=ITEM, id="nut", name="Nut")


def build_chunk(chunk_id: str, section: str) -> NodeRecord:
    return NodeRecord(
        class_iri=CHUNK,
        id=chunk_id,
        name=chunk_id,
        properties={SECTION: section, TEXT: f"text of {chunk_id}"},
    )


def build_page(**changes: Any) -> dict[str, Any]:
    """A page with 2 subjects whose chunk ids sort against the page order."""
    batch = GraphBatch(
        universe="pkmn",
        scope=frozenset({HELD_ITEM, ITEM}),
        nodes=(BERRY, NUT, GENERATION),
        edges=(
            EdgeRecord(
                property_iri=PKMN + "introducedIn", start=BERRY.node_ref, end=GENERATION.node_ref
            ),
        ),
    )
    chunks = (
        build_chunk("a", "Effect > In battle"),
        build_chunk("b", "Effect"),
        build_chunk("c", "Effect"),
    )
    subject = NodeRecord(class_iri=ITEM, id="berry", name="Berry")
    ends = {"a": subject, "b": NUT, "c": subject}
    chunk_batch = GraphBatch(
        universe="pkmn",
        scope=frozenset({CHUNK}),
        nodes=(*chunks, subject, NUT),
        edges=tuple(
            EdgeRecord(property_iri=DESCRIBES, start=chunk.node_ref, end=ends[chunk.id].node_ref)
            for chunk in chunks
        ),
    )
    page = {
        "batch": batch.model_dump(mode="json"),
        "chunk_batch": chunk_batch.model_dump(mode="json"),
        "chunk_order": ["c", "b", "a"],
    }
    return {**page, **changes}


def write_page(data_dir: Path, page: dict[str, Any]) -> None:
    folder = data_dir / "bulbapedia" / "parsed" / "item"
    folder.mkdir(parents=True)
    (folder / "1.json").write_text(json.dumps(page), encoding="utf-8")


def test_texts_follow_the_page_order_per_subject(tmp_path: Path) -> None:
    write_page(tmp_path, build_page())

    berry, nut = read_page_texts(tmp_path, "item")

    assert [section.text for section in berry.sections] == ["text of c", "text of a"]
    assert berry.sections[1].path == ("Effect", "In battle")
    assert [section.text for section in nut.sections] == ["text of b"]


def test_a_subject_keeps_its_own_class_and_its_facts(tmp_path: Path) -> None:
    write_page(tmp_path, build_page())

    berry, nut = read_page_texts(tmp_path, "item")

    assert berry.subject == NodeRecord(class_iri=HELD_ITEM, id="berry", name="Berry")
    cost, introduced = berry.facts
    assert (cost.property_iri, cost.value, cost.target) == (PKMN + "cost", 20, None)
    assert introduced.target == GENERATION
    assert nut.facts == ()


def test_an_unknown_page_type_lists_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ParseRunError, match="unknown page type 'nope'; known: ability"):
        read_page_texts(tmp_path, "nope")


def test_a_missing_output_raises(tmp_path: Path) -> None:
    with pytest.raises(ParseRunError, match="no parse output"):
        read_page_texts(tmp_path, "item")


def test_an_output_with_no_chunk_order_asks_for_a_parse(tmp_path: Path) -> None:
    write_page(tmp_path, build_page(chunk_order=None))

    with pytest.raises(ParseRunError, match="run `muon parse bulbapedia item` again"):
        read_page_texts(tmp_path, "item")
