"""Every committed gold set, checked offline against the T-Box, the A-Box and the shapes."""

import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR
from muon.ingestion.batch import EdgeRecord, GraphBatch, NodeRecord, NodeRef
from muon.ingestion.llm_extraction.gold import (
    ALTERNATIVE_KEY,
    CLASS_KEY,
    RECORD_KEYS,
    TARGET_ID_KEY,
    GoldOwner,
    load_gold_set,
)
from muon.ingestion.llm_extraction.job import ClassSlice, EdgeSlice, SliceSpec
from muon.ingestion.llm_extraction.slice import (
    SchemaSlice,
    SliceSources,
    build_slice,
    load_slice_sources,
)
from muon.plugins import read_manifest
from muon.validation.checks import check_abox_stubs, check_edge_typing, check_iris
from muon.validation.projection import build_projection_rules, project_batch
from muon.validation.report import Violation
from muon.validation.shapes import run_shapes, select_shapes
from tests.unit.ingestion.llm_extraction.feebas_job import (
    DictReferenceIndex,
    FeebasJob,
    build_stub,
)

GOLD_PATHS = sorted(DEFAULT_UNIVERSES_DIR.glob("*/gold/*.toml"))
NAMED_ABILITIES = (
    "Clear Body",
    "Hyper Cutter",
    "White Smoke",
    "Full Metal Body",
    "Oblivious",
    "Own Tempo",
    "Inner Focus",
    "Scrappy",
    "Guard Dog",
    "Plus",
    "Minus",
)
NAMED_TARGETS = (
    ("PokemonSpecies", "Grubbin"),
    ("PokemonSpecies", "Charjabug"),
    ("Item", "Iron Ball"),
    ("Item", "Punching Glove"),
    ("Move", "Thousand Arrows"),
    ("Move", "Rototiller"),
    ("Move", "Magnetic Flux"),
    ("Move", "Gear Up"),
    ("Move", "Struggle"),
    ("Move", "Beat Up"),
    ("Move", "Rest"),
    ("Item", "Flame Orb"),
    ("Item", "Toxic Orb"),
    *(("Ability", name) for name in NAMED_ABILITIES),
)


class FileJob(FeebasJob):
    """Stands in for the job of a gold file: only its reference index is read."""

    def __init__(self, namespace: str) -> None:
        super().__init__()
        self.reference_index = DictReferenceIndex(
            [build_stub(namespace + class_name, name) for class_name, name in NAMED_TARGETS]
        )


def build_file_slice(path: Path, sources: SliceSources, namespace: str) -> SchemaSlice:
    """Return a slice of the classes and fields the file uses. An unknown term fails here."""
    content = tomllib.loads(path.read_text(encoding="utf-8"))
    fields: dict[str, dict[str, Any]] = {}
    for owner in content["owner"]:
        for record in owner.get("record", ()):
            names = fields.setdefault(record[CLASS_KEY], {})
            for form in (record, *record.get(ALTERNATIVE_KEY, ())):
                for name, value in form.items():
                    if name not in RECORD_KEYS:
                        names.setdefault(name, value)
    for names in fields.values():
        # A job fills every scope field, also one that no record of the file uses.
        for name in content["scope_fields"]:
            names.setdefault(name, "")
    classes = tuple(
        build_class_slice(namespace, class_name, names, sources)
        for class_name, names in fields.items()
    )
    return build_slice(SliceSpec(classes=classes), sources)


def build_class_slice(
    namespace: str, class_name: str, fields: Mapping[str, Any], sources: SliceSources
) -> ClassSlice:
    edges = []
    properties = []
    for name, value in fields.items():
        iri = namespace + name
        if iri not in sources.model.object_properties:
            properties.append(iri)
            continue
        entries = value if isinstance(value, list) else [value]
        edge_names = {
            key
            for entry in entries
            if isinstance(entry, dict)
            for key in entry
            if key not in (TARGET_ID_KEY, CLASS_KEY)
        }
        edges.append(
            EdgeSlice(
                property_iri=iri,
                edge_properties=tuple(namespace + key for key in sorted(edge_names)),
            )
        )
    return ClassSlice(
        class_iri=namespace + class_name,
        datatype_properties=tuple(properties),
        edges=tuple(edges),
    )


def build_owner_batch(universe: str, owner: GoldOwner) -> GraphBatch:
    """Return the gold records of 1 owner as the batch a job would write."""
    nodes: list[NodeRecord] = []
    stubs: dict[NodeRef, NodeRecord] = {}
    edges: list[EdgeRecord] = []
    forms = [form for record in owner.records for form in record.forms]
    for number, record in enumerate(forms, start=1):
        node_id = f"{owner.id}:gold-{number}"
        start = NodeRef(class_iri=record.class_iri, id=node_id)
        properties = {}
        for fact in (*(gold.fact for gold in record.facts), *record.scope_facts):
            if fact.target is None:
                properties[fact.term_iri] = fact.value
                continue
            stubs[fact.target] = NodeRecord(
                class_iri=fact.target.class_iri, id=fact.target.id, name=fact.target.id
            )
            edges.append(
                EdgeRecord(
                    property_iri=fact.term_iri,
                    start=start,
                    end=fact.target,
                    properties=fact.properties,
                )
            )
        nodes.append(
            NodeRecord(class_iri=record.class_iri, id=node_id, name=node_id, properties=properties)
        )
    return GraphBatch(
        universe=universe,
        scope=frozenset(node.class_iri for node in nodes),
        nodes=(*nodes, *stubs.values()),
        edges=tuple(edges),
    )


def check_owner(universe: str, owner: GoldOwner, sources: SliceSources) -> list[Violation]:
    manifest = read_manifest(DEFAULT_UNIVERSES_DIR / universe)
    batch = build_owner_batch(universe, owner)
    rules = build_projection_rules(manifest, sources.abox)
    shapes = select_shapes(sources.shapes, batch.scope, sources.model, manifest.shapes_namespace)
    return [
        *check_iris(batch, sources.model),
        *check_edge_typing(batch, sources.model),
        *check_abox_stubs(batch, sources.abox),
        *run_shapes(project_batch(batch, sources.model, rules), shapes, sources.tbox),
    ]


def check_gold_file(path: Path) -> list[str]:
    """Return 1 line per violation, with the owner and the rule."""
    universe = path.parent.parent.name
    sources = load_slice_sources(DEFAULT_ONTOLOGY_DIR, universe)
    namespace = read_manifest(DEFAULT_UNIVERSES_DIR / universe).namespace
    slice_ = build_file_slice(path, sources, namespace)
    gold = load_gold_set(path, FileJob(namespace), slice_)
    assert gold is not None
    return [
        f"owner {owner.id!r}: {violation.rule_id} {violation.message}"
        for owner in gold.owners
        if owner.records
        for violation in check_owner(universe, owner, sources)
    ]


def list_owner_ids(path: Path) -> Sequence[str]:
    return [owner["id"] for owner in tomllib.loads(path.read_text(encoding="utf-8"))["owner"]]


@pytest.mark.parametrize("path", GOLD_PATHS, ids=lambda path: path.stem)
def test_a_gold_file_passes_the_checks(path: Path) -> None:
    assert check_gold_file(path) == []


def test_the_pkmn_files_hold_their_owners() -> None:
    folder = DEFAULT_UNIVERSES_DIR / "pkmn" / "gold"

    abilities = list_owner_ids(folder / "ability-effect.toml")

    assert abilities == [
        "blaze",
        "intimidate",
        "volt-absorb",
        "hustle",
        "technician",
        "aerilate",
        "drizzle",
        "trace",
        "illusion",
        "thick-fat",
        "sand-veil",
        "natural-cure",
        "moxie",
        "unseen-fist",
        "poison-heal",
        "levitate",
        "poison-point",
        "plus",
        "steadfast",
        "multiscale",
        "flower-veil",
        "own-tempo",
        "overgrow",
    ]
    assert list_owner_ids(folder / "move-effect.toml") == [
        "thunder",
        "hyper-beam",
        "explosion",
        "curse",
        "flamethrower",
        "giga-drain",
        "synthesis",
        "destiny-bond",
        "protect",
        "u-turn",
        "knock-off",
        "weather-ball",
        "metronome",
        "earthquake",
        "high-jump-kick",
        "cut",
        "tri-attack",
        "wake-up-slap",
        "low-kick",
        "tackle",
        "shell-smash",
        "rapid-spin",
        "toxic",
        "growth",
        "body-slam",
        "outrage",
    ]
    assert list_owner_ids(folder / "species-evolution.toml") == ["grubbin"]


@pytest.mark.parametrize("name", ["ability-effect", "move-effect"])
def test_an_effect_file_expects_an_unmodelled_fact(name: str) -> None:
    path = DEFAULT_UNIVERSES_DIR / "pkmn" / "gold" / f"{name}.toml"
    owners = tomllib.loads(path.read_text(encoding="utf-8"))["owner"]

    assert any(owner.get("has_unmodelled", False) for owner in owners)


def test_a_record_with_2_multipliers_breaks_a_shape(tmp_path: Path) -> None:
    source = (DEFAULT_UNIVERSES_DIR / "pkmn" / "gold" / "ability-effect.toml").read_text("utf-8")
    broken = source.replace("powerMultiplier = 1.5", "powerMultiplier = 1.5\nstatMultiplier = 2")
    path = tmp_path / "pkmn" / "gold" / "ability-effect.toml"
    path.parent.mkdir(parents=True)
    path.write_text(broken, encoding="utf-8")

    violations = check_gold_file(path)

    assert any(line.startswith("owner 'blaze': E4 ") for line in violations)
