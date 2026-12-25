"""The texts of the parsed pages of a type, per subject and in page order, for extraction."""

from collections.abc import Mapping
from pathlib import Path

from muon.ingestion.batch import GraphBatch, NodeRecord
from muon.ingestion.bulbapedia.batching import DESCRIBES, SECTION, TEXT
from muon.ingestion.bulbapedia.references import (
    OUTPUT_BATCH_KEYS,
    PARSED_DIR,
    ParsedBatchFile,
    read_owner_batch,
    read_parsed_pages,
)
from muon.ingestion.bulbapedia.species.run import ParseRunError
from muon.ingestion.bulbapedia.wikitext import PATH_SEPARATOR
from muon.ingestion.llm_extraction.job import SubjectFact, SubjectText, TextSection


def read_page_texts(data_dir: Path, page_type: str) -> tuple[SubjectText, ...]:
    """Return 1 text per owner node that a chunk describes, in file order.

    Raises `ParseRunError` for an unknown page type, a missing or unreadable output and an
    output with no chunk order.
    """
    batch_key = OUTPUT_BATCH_KEYS.get(page_type)
    if batch_key is None:
        known = ", ".join(sorted(OUTPUT_BATCH_KEYS))
        raise ParseRunError(f"unknown page type {page_type!r}; known: {known}")
    texts: list[SubjectText] = []
    for path, output in read_parsed_pages(data_dir / PARSED_DIR / page_type):
        batch = read_owner_batch(path, output, batch_key)
        sections = read_sections(path, output, page_type)
        # The id alone names the subject: an item chunk points at Item and its owner can
        # be a HeldItem.
        texts.extend(
            SubjectText(
                subject=build_name_stub(node),
                facts=read_facts(node, batch),
                sections=sections[node.id],
            )
            for node in batch.owner_nodes
            if node.id in sections
        )
    return tuple(texts)


def read_sections(
    path: Path, output: ParsedBatchFile, page_type: str
) -> Mapping[str, tuple[TextSection, ...]]:
    """Return the chunks of a page by the id of the node they describe, in page order."""
    if output.chunk_batch is None or output.chunk_order is None:
        raise ParseRunError(
            f"parse output {path} has no chunk order; run `muon parse bulbapedia {page_type}` again"
        )
    chunks = {node.id: node for node in output.chunk_batch.owner_nodes}
    subjects = {
        edge.start.id: edge.end.id
        for edge in output.chunk_batch.edges
        if edge.property_iri == DESCRIBES
    }
    sections: dict[str, tuple[TextSection, ...]] = {}
    for chunk_id in output.chunk_order:
        properties = chunks[chunk_id].properties
        section = TextSection(
            path=tuple(str(properties[SECTION]).split(PATH_SEPARATOR)), text=str(properties[TEXT])
        )
        subject_id = subjects[chunk_id]
        sections[subject_id] = (*sections.get(subject_id, ()), section)
    return sections


def read_facts(node: NodeRecord, batch: GraphBatch) -> tuple[SubjectFact, ...]:
    targets = {target.node_ref: target for target in batch.nodes}
    return (
        *(SubjectFact(property_iri=iri, value=value) for iri, value in node.properties.items()),
        *(
            SubjectFact(property_iri=edge.property_iri, target=build_name_stub(targets[edge.end]))
            for edge in batch.edges
            if edge.start == node.node_ref
        ),
    )


def build_name_stub(node: NodeRecord) -> NodeRecord:
    return NodeRecord(class_iri=node.class_iri, id=node.id, name=node.name)
