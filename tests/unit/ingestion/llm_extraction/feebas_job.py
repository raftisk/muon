"""A test job over the pkmn ontology: the Feebas evolution residue."""

from collections.abc import Sequence

from muon.ingestion.batch import GraphBatch, NodeRecord, NodeRef, build_node_id
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    MappedDraft,
    ResolvedRecord,
    SliceSpec,
    TextSection,
    VersionTerms,
)
from muon.ingestion.policy import WritePolicy

PKMN = "https://w3id.org/muon/pkmn#"
CORE = "https://w3id.org/muon/core#"
EVOLUTION = PKMN + "Evolution"
SPECIES = PKMN + "PokemonSpecies"
ITEM = PKMN + "Item"
BERRY = PKMN + "Berry"
SUBCLASSES = {ITEM: frozenset({BERRY})}
EVO_TRIGGER = PKMN + "evoTrigger"
MIN_LEVEL = PKMN + "minLevel"
CONDITION = PKMN + "condition"
FROM_SPECIES = PKMN + "fromSpecies"
TO_SPECIES = PKMN + "toSpecies"
REQUIRES = PKMN + "requires"
ROLE = PKMN + "role"
INTRODUCED_IN = PKMN + "introducedIn"
LAST_VALID_IN = PKMN + "lastValidIn"
EXTRACTED_BY = CORE + "extractedBy"

JOB_NAME = "feebas-evolution"
ITEM_KEY = "2610:evolution:1"
PAIR_FIRST_GENERATION_ID = "generation-iii"
GENERATION_NUMBERS = {
    "generation-i": 1,
    "generation-ii": 2,
    "generation-iii": 3,
    "generation-iv": 4,
    "generation-v": 5,
    "generation-vi": 6,
    "generation-vii": 7,
    "generation-viii": 8,
    "generation-ix": 9,
}
RESIDUE_TEXT = (
    "Feebas evolves into Milotic when leveled up with high Beauty. Starting from "
    "Generation V, Feebas will also evolve when traded while holding a Prism Scale."
)


class DictReferenceIndex:
    def __init__(self, nodes: Sequence[NodeRecord]) -> None:
        self.nodes = tuple(nodes)

    def resolve(self, class_iris: frozenset[str], name: str) -> tuple[NodeRecord, ...]:
        node_id = build_node_id(name)
        classes = class_iris.union(*(SUBCLASSES.get(iri, frozenset()) for iri in class_iris))
        return tuple(
            node for node in self.nodes if node.class_iri in classes and node.id == node_id
        )


def build_stub(class_iri: str, name: str) -> NodeRecord:
    return NodeRecord(class_iri=class_iri, id=build_node_id(name), name=name)


def build_text_item(key: str, owner: NodeRef, text: str) -> InputItem:
    """Return an input with 1 section and no inherited fact."""
    section = TextSection(path=("Evolution",), text=text)
    return InputItem(
        key=key, owner=owner, name=owner.id.capitalize(), inherited=(), sections=(section,)
    )


class FeebasJob:
    name = JOB_NAME
    universe = "pkmn"
    slice_spec = SliceSpec(
        classes=(
            ClassSlice(
                class_iri=EVOLUTION,
                datatype_properties=(EVO_TRIGGER, MIN_LEVEL, CONDITION),
                edges=(
                    EdgeSlice(property_iri=FROM_SPECIES),
                    EdgeSlice(property_iri=TO_SPECIES),
                    EdgeSlice(property_iri=REQUIRES, edge_properties=(ROLE,)),
                    EdgeSlice(property_iri=INTRODUCED_IN),
                    EdgeSlice(property_iri=LAST_VALID_IN),
                ),
            ),
        )
    )
    policy = WritePolicy(
        job=JOB_NAME,
        owned_classes=frozenset({EVOLUTION}),
        owner_properties=frozenset({EVO_TRIGGER, MIN_LEVEL, CONDITION, EXTRACTED_BY}),
        required_owner_properties=frozenset({EXTRACTED_BY}),
        edge_properties=frozenset(
            {FROM_SPECIES, TO_SPECIES, REQUIRES, INTRODUCED_IN, LAST_VALID_IN}
        ),
    )
    expected_output_tokens = 500
    versions: VersionTerms | None = None
    detail_fields: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.reference_index = DictReferenceIndex(
            (
                build_stub(SPECIES, "Feebas"),
                build_stub(SPECIES, "Milotic"),
                build_stub(ITEM, "Prism Scale"),
            )
        )
        self.items = (
            build_text_item(ITEM_KEY, NodeRef(class_iri=SPECIES, id="feebas"), RESIDUE_TEXT),
        )

    def load_items(self) -> tuple[InputItem, ...]:
        return self.items

    def build_id(self, item: InputItem, record: ResolvedRecord) -> str:
        targets = {link.property_iri: link.target.id for link in record.links}
        pair = f"{targets.get(FROM_SPECIES, '')}:{targets.get(TO_SPECIES, '')}"
        generation = targets.get(INTRODUCED_IN)
        if generation is None or generation == PAIR_FIRST_GENERATION_ID:
            return pair
        return f"{pair}:gen{GENERATION_NUMBERS[generation]}"

    def build_batch(self, item: InputItem, mapped: MappedDraft) -> GraphBatch | None:
        if not mapped.records:
            return None
        return GraphBatch(
            universe=self.universe,
            scope=self.policy.owned_classes,
            nodes=(*(record.node for record in mapped.records), *mapped.stubs),
            edges=tuple(edge for record in mapped.records for edge in record.edges),
        )
