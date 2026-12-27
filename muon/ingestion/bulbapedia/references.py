"""The names a drafted record can link to: the owner nodes of every parse output and the
A-Box, with no graph read."""

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from muon.ingestion.batch import GraphBatch, NodeRecord, NodeRef, build_node_id
from muon.ingestion.bulbapedia.batching import ALIASES, UNIVERSE
from muon.ingestion.bulbapedia.runs import OUTPUT_SUFFIX
from muon.ingestion.bulbapedia.species.run import PAGE_OUTPUT_DIR, ParseRunError
from muon.ingestion.seed import read_abox
from muon.ontology.model import OntologyModel, load_ontology_model

PARSED_DIR = Path("bulbapedia") / "parsed"
# The batch of each page output that holds the owner records of its subjects.
OUTPUT_BATCH_KEYS = {
    PAGE_OUTPUT_DIR: "species_batch",
    "item": "batch",
    "move": "batch",
    "ability": "batch",
    "location": "batch",
}


class ParsedBatchFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    batch: GraphBatch | None = None
    species_batch: GraphBatch | None = None
    chunk_batch: GraphBatch | None = None
    chunk_order: tuple[str, ...] | None = None


class ParsedReferenceIndex:
    """Looks a name up by the id it would build, by node name and by alias."""

    def __init__(self, nodes: Sequence[NodeRecord], model: OntologyModel) -> None:
        self.model = model
        keyed: dict[str, dict[NodeRef, NodeRecord]] = {}
        for node in nodes:
            stub = NodeRecord(class_iri=node.class_iri, id=node.id, name=node.name)
            for key in list_keys(node):
                keyed.setdefault(key, {})[node.node_ref] = stub
        self.nodes_by_key = {key: tuple(found.values()) for key, found in keyed.items()}

    def resolve(self, class_iris: frozenset[str], name: str) -> tuple[NodeRecord, ...]:
        """Return a name-only stub per node of `class_iris`, or a subclass, that `name`
        may refer to. A node whose id matches wins over nodes matched by name or alias."""
        key = build_node_id(name)
        matches = tuple(
            node
            for node in self.nodes_by_key.get(key, ())
            if self.is_of_class(node.class_iri, class_iris)
        )
        by_id = tuple(node for node in matches if node.id == key)
        return by_id or matches

    def is_of_class(self, class_iri: str, class_iris: frozenset[str]) -> bool:
        return bool(({class_iri} | self.model.ancestors.get(class_iri, frozenset())) & class_iris)


def list_keys(node: NodeRecord) -> Iterable[str]:
    aliases = node.properties.get(ALIASES, ())
    names = (node.name, *aliases) if isinstance(aliases, tuple) else (node.name,)
    return {node.id, *(build_node_id(name) for name in names)} - {""}


def read_parsed_pages(folder: Path) -> Iterator[tuple[Path, ParsedBatchFile]]:
    """Yield every page output of a folder in path order.

    Raises `ParseRunError` when there is none or a file is unreadable.
    """
    paths = sorted(folder.glob(f"*{OUTPUT_SUFFIX}"))
    if not paths:
        raise ParseRunError(f"no parse output in {folder}; run `muon parse bulbapedia` first")
    for path in paths:
        try:
            yield path, ParsedBatchFile.model_validate_json(path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            raise ParseRunError(f"cannot read parse output {path}: {error}") from error


def read_owner_batch(path: Path, output: ParsedBatchFile, batch_key: str) -> GraphBatch:
    batch: GraphBatch | None = getattr(output, batch_key)
    if batch is None:
        raise ParseRunError(f"cannot read parse output {path}: no {batch_key}")
    return batch


def read_owner_nodes(folder: Path, batch_key: str) -> list[NodeRecord]:
    return [
        node
        for path, output in read_parsed_pages(folder)
        for node in read_owner_batch(path, output, batch_key).owner_nodes
    ]


def build_reference_index(data_dir: Path, ontology_dir: Path) -> ParsedReferenceIndex:
    """Index the owner nodes of the stored parse outputs and the A-Box.

    Raises `ParseRunError` when a page type has no output or a file is unreadable.
    """
    model = load_ontology_model(ontology_dir, UNIVERSE)
    nodes = list(read_abox(model, ontology_dir).nodes)
    for folder_name, batch_key in OUTPUT_BATCH_KEYS.items():
        nodes.extend(read_owner_nodes(data_dir / PARSED_DIR / folder_name, batch_key))
    return ParsedReferenceIndex(nodes, model)
