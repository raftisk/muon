"""A test job over the pkmn ontology: the Feebas evolution residue."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from muon.config import DEFAULT_ONTOLOGY_DIR, PROJECT_ROOT
from muon.ingestion.batch import GraphBatch, NodeRecord, NodeRef, build_node_id
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    JobContext,
    MappedDraft,
    ResolvedRecord,
    SliceSpec,
)
from muon.ingestion.policy import WritePolicy

PKMN = "https://muon.dev/ns/pkmn#"
CORE = "https://muon.dev/ns/core#"
EVOLUTION = PKMN + "Evolution"
SPECIES = PKMN + "PokemonSpecies"
ITEM = PKMN + "Item"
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

PROMPTS_DIR = Path(__file__).parent / "prompts"
JOB_NAME = "feebas_evolution"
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
        return tuple(
            node for node in self.nodes if node.class_iri in class_iris and node.id == node_id
        )


def build_stub(class_iri: str, name: str) -> NodeRecord:
    return NodeRecord(class_iri=class_iri, id=build_node_id(name), name=name)


class FeebasJob:
    name = JOB_NAME
    universe = "pkmn"
    prompt_version = "v1"
    slice_spec = SliceSpec(
        classes=(
            ClassSlice(
                class_iri=EVOLUTION,
                datatype_properties=(EVO_TRIGGER, MIN_LEVEL, CONDITION),
                edges=(
                    EdgeSlice(property_iri=FROM_SPECIES),
                    EdgeSlice(property_iri=TO_SPECIES),
                    EdgeSlice(property_iri=REQUIRES, edge_properties=(ROLE,), is_list=True),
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
        claim_rules=(),
    )
    instructions_path = PROMPTS_DIR / "instructions.md"
    item_template_path = PROMPTS_DIR / "item.md"
    rule_rows = "R1: 1 record per evolution method."
    stays_in_text_rows: Mapping[str, str] = {
        "F1": "A condition that no term holds and that no other species shares."
    }
    expected_output_tokens = 500

    def __init__(self, context: JobContext | None = None) -> None:
        self.context = context or JobContext(
            ontology_dir=DEFAULT_ONTOLOGY_DIR, data_dir=PROJECT_ROOT / "data"
        )
        self.reference_index = DictReferenceIndex(
            (
                build_stub(SPECIES, "Feebas"),
                build_stub(SPECIES, "Milotic"),
                build_stub(ITEM, "Prism Scale"),
            )
        )
        self.items = (
            InputItem(
                key=ITEM_KEY,
                owner=NodeRef(class_iri=SPECIES, id="feebas"),
                fields={"pokemon": "Feebas", "text": RESIDUE_TEXT},
            ),
        )

    def load_items(self) -> tuple[InputItem, ...]:
        return self.items

    def build_id(self, record: ResolvedRecord) -> str:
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
