"""A toy ability effect job and the gold text of its 2 owners."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.batch import (
    EdgeRecord,
    GraphBatch,
    NodeRecord,
    NodeRef,
    PropertyValue,
)
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    SliceSpec,
    compute_input_hash,
)
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY, ExtractionState
from muon.ingestion.llm_extraction.slice import SchemaSlice, build_slice, load_slice_sources
from muon.ingestion.llm_extraction.store import Artifact, CallMode, write_artifact
from tests.unit.ingestion.llm_extraction.feebas_job import PKMN, FeebasJob

ABILITY = PKMN + "Ability"
ABILITY_EFFECT = PKMN + "AbilityEffect"
ABILITY_JOB_NAME = "ability-effect"

EFFECT_PROPERTIES = (
    "probability",
    "statStages",
    "statMultiplier",
    "powerMultiplier",
    "damageMultiplier",
    "hpChange",
    "hpBelowThreshold",
    "hpBasis",
    "target",
    "trigger",
    "isOverworld",
    "isProtectable",
)
EFFECT_LIST_EDGES = (
    "inflictsCondition",
    "blocksCondition",
    "immuneTo",
    "setsField",
    "setsType",
    "affectsStat",
    "blocksStatDrop",
    "restoresStat",
    "curesCondition",
)
ROLE_EDGE = "requires"
EFFECT_SINGLE_EDGES = ("introducedIn", "lastValidIn")

ABILITY_SLICE_SPEC = SliceSpec(
    classes=(
        ClassSlice(
            class_iri=ABILITY_EFFECT,
            datatype_properties=tuple(PKMN + name for name in EFFECT_PROPERTIES),
            edges=(
                *(EdgeSlice(property_iri=PKMN + name, is_list=True) for name in EFFECT_LIST_EDGES),
                EdgeSlice(
                    property_iri=PKMN + ROLE_EDGE, edge_properties=(PKMN + "role",), is_list=True
                ),
                *(EdgeSlice(property_iri=PKMN + name) for name in EFFECT_SINGLE_EDGES),
            ),
        ),
    )
)

BLAZE_GOLD = """\
scope_fields = ["introducedIn", "lastValidIn"]

[[owner]]
id = "blaze"
note = "Generations III and IV raise the move's power. From V a stat is raised."

[[owner.record]]
class = "AbilityEffect"
powerMultiplier = 1.5
hpBelowThreshold = 0.3333
trigger = "on_attack"
requires = [{ id = "fire", role = "move" }]
introducedIn = "generation-iii"
lastValidIn = "generation-iv"

[[owner.record]]
class = "AbilityEffect"
statMultiplier = 1.5
affectsStat = ["attack", "special-attack"]
hpBelowThreshold = 0.3333
trigger = "on_attack"
target = "self"
optional = ["target"]
requires = [{ id = "fire", role = "move" }]
introducedIn = "generation-v"

[[owner]]
id = "technician"
note = "No filter for move power 60 or less, so no record is right."
"""

FEEBAS_GOLD = """\
scope_fields = ["introducedIn", "lastValidIn"]

[[owner]]
id = "feebas"

[[owner.record]]
class = "Evolution"
fromSpecies = "feebas"
toSpecies = "milotic"
evoTrigger = "trade"
requires = [{ id = "prism-scale", role = "hold" }]
condition = "while holding it"
introducedIn = "generation-v"
"""


def build_ability_item(owner_id: str, text: str | None = None) -> InputItem:
    return InputItem(
        key=f"{owner_id}:effect:1",
        owner=NodeRef(class_iri=ABILITY, id=owner_id),
        fields={"pokemon": owner_id, "text": text or f"note {owner_id}"},
    )


class AbilityJob(FeebasJob):
    """The toy job with the slice and inputs of ability effects."""

    name = ABILITY_JOB_NAME
    slice_spec = ABILITY_SLICE_SPEC

    def __init__(self) -> None:
        super().__init__()
        self.items = (build_ability_item("blaze"), build_ability_item("technician"))


def build_ability_slice() -> SchemaSlice:
    job = AbilityJob()
    return build_slice(job.slice_spec, load_slice_sources(DEFAULT_ONTOLOGY_DIR, job.universe))


def write_gold(folder: Path, text: str) -> Path:
    path = folder / "gold.toml"
    path.write_text(text, encoding="utf-8")
    return path


def build_effect_batch(
    records: Sequence[Mapping[str, object]], class_iri: str = ABILITY_EFFECT
) -> GraphBatch:
    """Return a batch of 1 owned node per record.

    A record maps a local name to a property value, or to a list of targets for an edge. A
    target is `(class local name, id)` with an optional dict of edge properties.
    """
    nodes: list[NodeRecord] = []
    stubs: dict[NodeRef, NodeRecord] = {}
    edges: list[EdgeRecord] = []
    for number, record in enumerate(records, start=1):
        node_id = f"drafted-{number}"
        start = NodeRef(class_iri=class_iri, id=node_id)
        properties: dict[str, PropertyValue] = {EXTRACTED_BY: "stamp"}
        for name, value in record.items():
            if not isinstance(value, list):
                properties[PKMN + name] = value
                continue
            for target_class, target_id, *values in value:
                stub = NodeRecord(class_iri=PKMN + target_class, id=target_id, name=target_id)
                stubs[stub.node_ref] = stub
                edges.append(
                    EdgeRecord(
                        property_iri=PKMN + name,
                        start=start,
                        end=stub.node_ref,
                        properties=values[0] if values else {},
                    )
                )
        nodes.append(
            NodeRecord(class_iri=class_iri, id=node_id, name=node_id, properties=properties)
        )
    return GraphBatch(
        universe="pkmn",
        scope=frozenset({class_iri}),
        nodes=(*nodes, *stubs.values()),
        edges=tuple(edges),
    )


def store_answer(
    folder: Path,
    item: InputItem,
    batch: GraphBatch | None,
    state: ExtractionState = ExtractionState.EXTRACTED,
) -> None:
    write_artifact(
        folder,
        Artifact(
            key=item.key,
            owner=item.owner,
            input_hash=compute_input_hash(item),
            job=ABILITY_JOB_NAME,
            prompt_hash="a" * 64,
            model="test-model",
            mode=CallMode.DIRECT,
            messages=(),
            batch=batch,
            state=state,
        ),
    )
