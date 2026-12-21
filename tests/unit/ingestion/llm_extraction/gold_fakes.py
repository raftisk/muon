"""A toy ability effect job and the gold text of its 2 owners."""

from pathlib import Path

from muon.config import DEFAULT_ONTOLOGY_DIR
from muon.ingestion.batch import NodeRef
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    SliceSpec,
)
from muon.ingestion.llm_extraction.slice import SchemaSlice, build_slice, load_slice_sources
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
    "hpThreshold",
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
    "triggeredBy",
)
EFFECT_SINGLE_EDGES = ("introducedIn", "lastValidIn")

ABILITY_SLICE_SPEC = SliceSpec(
    classes=(
        ClassSlice(
            class_iri=ABILITY_EFFECT,
            datatype_properties=tuple(PKMN + name for name in EFFECT_PROPERTIES),
            edges=(
                *(EdgeSlice(property_iri=PKMN + name, is_list=True) for name in EFFECT_LIST_EDGES),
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
hpThreshold = 0.3333
trigger = "on_attack"
triggeredBy = ["fire"]
introducedIn = "generation-iii"
lastValidIn = "generation-iv"

[[owner.record]]
class = "AbilityEffect"
statMultiplier = 1.5
affectsStat = ["attack", "special-attack"]
hpThreshold = 0.3333
trigger = "on_attack"
target = "self"
optional = ["target"]
triggeredBy = ["fire"]
introducedIn = "generation-v"

[[owner]]
id = "technician"
note = "No filter for move power 60 or less, so no record is right."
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
