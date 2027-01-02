"""A job built from an entry of a universe manifest, with no code of its own."""

import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR
from muon.ingestion.batch import NodeRecord
from muon.ingestion.bulbapedia.references import PARSED_DIR, build_reference_index
from muon.ingestion.bulbapedia.species.run import ParseRunError
from muon.ingestion.llm_extraction.configured import (
    ConfiguredJob,
    JobInputs,
    build_job,
)
from muon.ingestion.llm_extraction.gold import load_gold_set
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    JobError,
    ReferenceIndex,
    SliceSpec,
    SubjectFact,
    SubjectText,
    TextSection,
    VersionTerms,
)
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.prompt import build_system_message
from muon.ingestion.llm_extraction.run import PreparedJob, prepare_job, run_direct
from muon.ingestion.llm_extraction.slice import (
    SliceError,
    SliceSources,
    TargetKind,
    build_slice,
    load_slice_sources,
)
from muon.ingestion.llm_extraction.store import Artifact, read_artifact
from muon.ingestion.policy import check_policy
from muon.plugins import (
    ExtractionEntry,
    ExtractionNotes,
    UniverseManifest,
    read_extraction_notes,
    read_manifest,
)
from muon.validation.projection import build_projection_rules, project_batch
from muon.validation.shapes import run_shapes, select_shapes
from tests.unit.ingestion.llm_extraction.feebas_job import DictReferenceIndex, build_stub
from tests.unit.ingestion.llm_extraction.run_fakes import (
    FakeProvider,
    build_answer,
    build_client,
    build_context,
)
from tests.unit.ingestion.llm_extraction.test_gold_files import NAMED_TARGETS

DATA_DIR = Path(__file__).resolve().parents[4] / "data"
UNIVERSE = "runes"
NS = "https://w3id.org/muon/runes#"
SHAPES_NS = "https://w3id.org/muon/runes-shapes#"
# Prompt and schema of a pkmn entry. The limit guards against growth nobody noticed.
MAX_PROMPT_CHARS = 28_500
PREFIXES = f"""\
@prefix r: <{NS}> .
@prefix rs: <{SHAPES_NS}> .
@prefix mo: <https://w3id.org/muon/core#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
TBOX = (
    PREFIXES
    + """
<https://w3id.org/muon/runes> a owl:Ontology ; owl:imports <https://w3id.org/muon/core> .
r:Rune a owl:Class ; rdfs:subClassOf mo:Object ;
    rdfs:label "Rune"@en ; skos:definition "A carved stone."@en .
r:Boon a owl:Class ; rdfs:subClassOf mo:Concept ;
    rdfs:label "Boon"@en ; skos:definition "A good a rune does."@en .
r:Curse a owl:Class ; rdfs:subClassOf mo:Concept ;
    rdfs:label "Curse"@en ; skos:definition "A harm a rune does."@en .
r:Age a owl:Class ; rdfs:subClassOf mo:Concept ;
    rdfs:label "Age"@en ; skos:definition "A period."@en .
r:grants a owl:ObjectProperty ; rdfs:domain r:Rune ;
    rdfs:range [ a owl:Class ; owl:unionOf ( r:Boon r:Curse ) ] ;
    rdfs:label "grants"@en ; skos:definition "What a rune does."@en .
r:knownSince a owl:ObjectProperty ; rdfs:range r:Age ;
    rdfs:label "known since"@en ; skos:definition "The first age."@en .
r:luck a owl:DatatypeProperty ; rdfs:domain r:Boon ; rdfs:range xsd:integer ;
    rdfs:label "luck"@en ; skos:definition "Luck gained."@en ;
    skos:scopeNote "For readers of luck."@en .
r:pain a owl:DatatypeProperty ; rdfs:domain r:Curse ; rdfs:range xsd:integer ;
    rdfs:label "pain"@en ; skos:definition "Pain caused."@en .
r:weight a owl:DatatypeProperty ; rdfs:domain r:Rune ; rdfs:range xsd:integer ;
    rdfs:label "weight"@en ; skos:definition "Weight in grams."@en ;
    skos:scopeNote "For readers of weight."@en .
r:pairsWith a owl:ObjectProperty ; rdfs:domain r:Boon ; rdfs:range r:Rune ;
    rdfs:label "pairs with"@en ; skos:definition "A second rune."@en .
r:heldIn a owl:ObjectProperty ; rdfs:domain r:Boon ; rdfs:range r:Age ;
    rdfs:label "held in"@en ; skos:definition "An age a boon holds in."@en .
"""
)
ABOX = (
    PREFIXES
    + """
r:first-age a r:Age ; rdfs:label "First Age"@en .
r:second-age a r:Age ; rdfs:label "Second Age"@en .
"""
)
SHAPES = (
    PREFIXES
    + """
rs:B1_Luck a sh:NodeShape ; sh:name "B1" ; sh:severity sh:Violation ;
    sh:message "A boon has 1 luck from 1 to 9."@en ;
    rs:scope r:Boon ; sh:targetClass r:Boon ;
    sh:property [ sh:path r:luck ; sh:name "B1" ; sh:severity sh:Violation ;
        sh:message "A boon has 1 luck from 1 to 9."@en ;
        sh:minCount 1 ; sh:maxCount 1 ; sh:minInclusive 1 ; sh:maxInclusive 9 ] .
rs:B2_Since a sh:NodeShape ; sh:name "B2" ; sh:severity sh:Violation ;
    sh:message "A boon or a curse has 1 knownSince."@en ;
    rs:scope r:Boon , r:Curse ; sh:targetClass r:Boon , r:Curse ;
    sh:property [ sh:path r:knownSince ; sh:name "B2" ; sh:severity sh:Violation ;
        sh:message "A boon or a curse has 1 knownSince."@en ;
        sh:minCount 1 ; sh:maxCount 1 ] .
"""
)
ENTRY = ExtractionEntry(
    name="rune-power",
    source="wiki",
    pages="rune",
    sections=("Powers",),
    skip_sections=("Rumours",),
    link="grants",
    inherit=("knownSince",),
    classes={"Boon": ("luck", "knownSince"), "Curse": ("pain", "knownSince")},
)
MANIFEST = UniverseManifest(
    prefix=UNIVERSE,
    name="Runes",
    notes="notes.md",
    namespace=NS,
    shapes_namespace=SHAPES_NS,
    extraction=(ENTRY,),
)
FIRST_AGE = NodeRecord(class_iri=NS + "Age", id="first-age", name="First Age")
ANSWER = {
    "Boon": [
        {"quote": "It gives 3 luck.", "luck": 3, "knownSince": None, "description": "gives 3 luck"},
        {
            "quote": "It gives 50 luck.",
            "luck": 50,
            "knownSince": None,
            "description": "gives 50 luck",
        },
    ],
    "Curse": [
        {
            "quote": "It hurts since the Second Age.",
            "pain": 2,
            "knownSince": "second-age",
            "description": "causes 2 pain",
        }
    ],
    "unmodelled": [],
    "proposals": [],
}


def build_text(rune_id: str = "fehu", *paths: tuple[str, ...]) -> SubjectText:
    return SubjectText(
        subject=NodeRecord(class_iri=NS + "Rune", id=rune_id, name=rune_id.title()),
        facts=(
            SubjectFact(property_iri=NS + "weight", value=12),
            SubjectFact(property_iri=NS + "knownSince", target=FIRST_AGE),
        ),
        sections=tuple(
            TextSection(path=path, text=f"text of {path[-1]}")
            for path in paths
            or (("Powers",), ("Powers", "Rumours"), ("History",), ("Powers", "Luck"))
        ),
    )


def write_ontology(root: Path, tbox: str = TBOX, shapes: str = SHAPES) -> Path:
    shutil.copytree(DEFAULT_ONTOLOGY_DIR / "core", root / "core")
    for folder, name, text in (
        ("universes", f"{UNIVERSE}.ttl", tbox),
        ("individuals", f"{UNIVERSE}.ttl", ABOX),
        ("shapes", f"{UNIVERSE}.shacl.ttl", shapes),
    ):
        (root / folder).mkdir()
        (root / folder / name).write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> SliceSources:
    return load_slice_sources(write_ontology(tmp_path_factory.mktemp("runes")), UNIVERSE)


NOTES = {"luck": "Points, not percent.", "weight": "Without the box."}


def build_rune_job(
    sources: SliceSources,
    *texts: SubjectText,
    notes: Mapping[str, str] = NOTES,
    class_notes: Mapping[str, Mapping[str, str]] | None = None,
    **changes: Any,
) -> ConfiguredJob:
    entry = ExtractionEntry.model_validate({**ENTRY.model_dump(), **changes})
    extraction_notes = ExtractionNotes.model_validate(
        {"notes": notes, "class_notes": class_notes or {}}
    )
    inputs = JobInputs(texts or (build_text(),), notes=extraction_notes)
    return build_job(entry, MANIFEST, sources, inputs)


async def run_rune_job(sources: SliceSources, folder: Path) -> tuple[PreparedJob, Artifact]:
    job = build_rune_job(sources)
    prepared = prepare_job(job, sources, MANIFEST)
    provider = FakeProvider(answers={"": build_answer(json.dumps(ANSWER))})
    async with build_client(provider) as client:
        await run_direct(build_context(client, folder, prepared), job.load_items())
    artifact = read_artifact(folder, "fehu")
    assert artifact is not None
    return prepared, artifact


PAIRED_TBOX = (
    TBOX
    + """
r:sort a owl:DatatypeProperty ; rdfs:range xsd:string ;
    rdfs:label "sort"@en ; skos:definition "How runes pair."@en .
"""
)
PAIRED_SHAPES = (
    SHAPES
    + """
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
rs:P1_Sort a sh:NodeShape ;
    sh:or (
        [ sh:property [ sh:path r:sort ; sh:in ( "above" "below" ) ] ;
          sh:property [ sh:path rdf:object ; sh:class r:Rune ] ]
        [ sh:property [ sh:path r:sort ; sh:in ( "during" ) ] ;
          sh:property [ sh:path rdf:object ; sh:class r:Age ] ]
    ) .
"""
)


def build_paired_spec(*values: str) -> SliceSpec:
    edge = EdgeSlice(
        property_iri=NS + "pairsWith",
        edge_properties=(NS + "sort",),
        property_values={NS + "sort": values},
    )
    return SliceSpec(classes=(ClassSlice(class_iri=NS + "Boon", edges=(edge,)),))


@pytest.fixture(scope="module")
def paired_sources(tmp_path_factory: pytest.TempPathFactory) -> SliceSources:
    root = write_ontology(tmp_path_factory.mktemp("paired"), PAIRED_TBOX, PAIRED_SHAPES)
    return load_slice_sources(root, UNIVERSE)


def test_the_shapes_of_any_universe_give_groups(paired_sources: SliceSources) -> None:
    tbox_ranges = paired_sources.model.ranges
    ranges = {**tbox_ranges, NS + "pairsWith": frozenset({NS + "Rune", NS + "Age"})}
    model = replace(paired_sources.model, ranges=ranges)

    (edge,) = (
        build_slice(build_paired_spec(), replace(paired_sources, model=model)).classes[0].edges
    )

    assert [(group.values, group.targets.kind) for group in edge.groups] == [
        (("above", "below"), TargetKind.NAME),
        (("during",), TargetKind.ABOX),
    ]


@pytest.mark.parametrize("value", ["beside", "during"])
def test_a_value_with_no_target_raises(paired_sources: SliceSources, value: str) -> None:
    with pytest.raises(SliceError, match=value):
        build_slice(build_paired_spec("above", value), paired_sources)


LINKED_CLASSES = {"Boon": ("luck", "knownSince", "pairsWith")}


def build_linked_job(
    sources: SliceSources, *values: str, build_index: Callable[[], ReferenceIndex] | None
) -> ConfiguredJob:
    entry = ENTRY.model_copy(
        update={
            "classes": LINKED_CLASSES,
            "edge_values": {"pairsWith": {"sort": values}},
            "skip_unknown": ("pairsWith",),
        }
    )
    return build_job(entry, MANIFEST, sources, JobInputs((build_text(),), build_index))


def test_an_entry_gives_an_edge_its_values_and_a_lookup(paired_sources: SliceSources) -> None:
    index = DictReferenceIndex(())

    job = build_linked_job(paired_sources, "above", build_index=lambda: index)

    (edge,) = [
        edge for edge in job.slice_spec.classes[0].edges if edge.property_iri == NS + "pairsWith"
    ]
    assert edge.property_values == {NS + "sort": ("above",)}
    assert edge.edge_properties == (NS + "sort",)
    assert edge.can_skip_unknown
    assert job.reference_index is index


def test_a_value_the_shapes_lack_names_the_entry(paired_sources: SliceSources) -> None:
    with pytest.raises(SliceError, match="'rune-power'.*pairsWith.*beside"):
        build_linked_job(paired_sources, "beside", build_index=None)


def fail_to_build() -> ReferenceIndex:
    raise AssertionError("an entry with no named target needs no lookup")


def test_the_detail_fields_of_an_entry_are_read(sources: SliceSources) -> None:
    entry = ENTRY.model_copy(update={"detail_fields": ("luck",)})

    job = build_job(entry, MANIFEST, sources, JobInputs((build_text(),), fail_to_build))

    assert job.detail_fields == (NS + "luck",)


def test_a_lookup_is_built_only_for_a_named_target(sources: SliceSources) -> None:
    build_job(ENTRY, MANIFEST, sources, JobInputs((build_text(),), fail_to_build))


def test_a_missing_parse_output_stops_the_job(paired_sources: SliceSources, tmp_path: Path) -> None:
    build_index = partial(build_reference_index, tmp_path, DEFAULT_ONTOLOGY_DIR)

    with pytest.raises(ParseRunError, match=str(tmp_path)):
        build_linked_job(paired_sources, "above", build_index=build_index)


def test_an_input_holds_the_wanted_sections_and_inherited_facts(sources: SliceSources) -> None:
    (item,) = build_rune_job(sources).load_items()

    assert [section.path for section in item.sections] == [("Powers",), ("Powers", "Luck")]
    assert [fact.property_iri for fact in item.inherited] == [NS + "knownSince"]


def test_the_first_version_of_the_subject_is_read_and_is_no_field(sources: SliceSources) -> None:
    job = build_rune_job(
        sources,
        classes={"Boon": ("luck", "heldIn")},
        inherit=(),
        versions={"field": "heldIn", "since": "knownSince"},
    )

    (item,) = job.load_items()
    assert [fact.property_iri for fact in item.inherited] == [NS + "knownSince"]
    assert job.versions == VersionTerms(field=NS + "heldIn", since=NS + "knownSince")


def test_a_subject_with_no_wanted_text_gives_no_input(sources: SliceSources) -> None:
    job = build_rune_job(sources, build_text(), build_text("uruz", ("History",)))

    assert [item.key for item in job.load_items()] == ["fehu"]


async def test_an_entry_gives_a_valid_batch(sources: SliceSources, tmp_path: Path) -> None:
    prepared, artifact = await run_rune_job(sources, tmp_path)

    assert artifact.state is ExtractionState.PARTIAL
    assert [note.field for note in artifact.notes] == ["B1"]
    batch = artifact.batch
    assert batch is not None
    assert check_policy(batch, prepared.job.policy) == ()
    shapes = select_shapes(sources.shapes, batch.scope, sources.model, SHAPES_NS)
    rules = build_projection_rules(MANIFEST, sources.abox)
    projected = project_batch(batch, sources.model, rules)
    assert run_shapes(projected, shapes, sources.tbox) == ()

    boon, curse = batch.owner_nodes
    ends = {(edge.start.id, edge.property_iri): edge.end.id for edge in batch.edges}
    assert ends[(boon.id, NS + "knownSince")] == "first-age"
    assert ends[(curse.id, NS + "knownSince")] == "second-age"
    links = [edge for edge in batch.edges if edge.property_iri == NS + "grants"]
    assert [(edge.start.id, edge.end.id) for edge in links] == [
        ("fehu", boon.id),
        ("fehu", curse.id),
    ]


async def test_a_record_id_is_stable(sources: SliceSources, tmp_path: Path) -> None:
    _, first = await run_rune_job(sources, tmp_path / "first")
    _, second = await run_rune_job(sources, tmp_path / "second")

    assert first.batch is not None
    assert first.batch == second.batch
    for node in first.batch.owner_nodes:
        subject_id, _, digest = node.id.partition(":")
        assert subject_id == "fehu"
        assert len(digest) == 8


@pytest.mark.parametrize(
    ("changes", "cause"),
    [
        ({"link": "nope"}, "no term 'nope'"),
        ({"link": "luck"}, "link 'luck' is not an edge"),
        ({"classes": {"Boom": ("luck",)}}, "no term 'Boom'"),
        ({"classes": {"Boon": ("lack",)}}, "no term 'lack'"),
        ({"classes": {"Boon": ("pairsWith", "knownSince")}}, "'pairsWith' takes names"),
        ({"versions": {"field": "knownSince", "since": "nope"}}, "no term 'nope'"),
        ({"versions": {"field": "luck", "since": "knownSince"}}, "'luck' is not an edge"),
        ({"versions": {"field": "pairsWith", "since": "knownSince"}}, "a field of no class"),
        ({"inherit": ("weight",)}, "'weight' is a field of no class"),
        ({"sections": ("Power",)}, "top section 'Power'"),
        ({"skip_sections": ("Rumors",)}, "skipped section 'Rumors'"),
    ],
)
def test_a_broken_entry_raises(sources: SliceSources, changes: dict[str, Any], cause: str) -> None:
    with pytest.raises(JobError, match=cause) as caught:
        build_rune_job(sources, **changes)

    assert "'rune-power'" in str(caught.value)


def test_2_subjects_with_1_id_raise(sources: SliceSources) -> None:
    with pytest.raises(JobError, match="2 subjects have the id 'fehu'"):
        build_rune_job(sources, build_text(), build_text())


def label_rune_prompt(sources: SliceSources, notes: Mapping[str, str] = NOTES) -> str:
    return prepare_job(build_rune_job(sources, notes=notes), sources, MANIFEST).prompt_label


@pytest.mark.parametrize(("name", "is_changed"), [("luck", True), ("weight", False)])
def test_only_a_note_of_an_entry_term_changes_the_prompt(
    sources: SliceSources, name: str, is_changed: bool
) -> None:
    changed = {**NOTES, name: "Another note."}

    assert (label_rune_prompt(sources) != label_rune_prompt(sources, changed)) is is_changed


def test_a_scope_note_of_the_ontology_leaves_the_prompt_as_it_is(
    sources: SliceSources, tmp_path: Path
) -> None:
    tbox = TBOX.replace("For readers of luck.", "Another text.")
    changed = load_slice_sources(write_ontology(tmp_path / "ontology", tbox), UNIVERSE)

    assert label_rune_prompt(sources) == label_rune_prompt(changed)


def test_a_note_for_an_unknown_term_stops_the_job(sources: SliceSources) -> None:
    with pytest.raises(JobError, match="no term 'lack'"):
        build_rune_job(sources, notes={"lack": "Text."})


def read_since_notes(job: ConfiguredJob, sources: SliceSources) -> dict[str, str]:
    """Return what each class of the job shows for the edge that both have."""
    return {
        class_term.name: edge.note
        for class_term in build_slice(job.slice_spec, sources).classes
        for edge in class_term.edges
        if edge.iri == NS + "knownSince"
    }


@pytest.mark.parametrize(
    ("notes", "other_note"),
    [({"knownSince": "Any age."}, "Any age."), ({}, "The first age.")],
    ids=["shared-note", "definition"],
)
def test_a_class_note_goes_before_the_shared_one_in_its_class_only(
    sources: SliceSources, notes: dict[str, str], other_note: str
) -> None:
    class_notes = {"Boon": {"knownSince": "The age of the boon."}}

    job = build_rune_job(sources, notes=notes, class_notes=class_notes)

    assert read_since_notes(job, sources) == {"Boon": "The age of the boon.", "Curse": other_note}


def test_a_note_of_a_class_the_entry_lacks_leaves_the_prompt_as_it_is(
    sources: SliceSources,
) -> None:
    job = build_rune_job(sources, class_notes={"Rune": {"luck": "Another note."}})

    label = prepare_job(job, sources, MANIFEST).prompt_label
    assert label == label_rune_prompt(sources)


@pytest.mark.parametrize(
    ("class_notes", "cause"),
    [
        ({"Boom": {"luck": "Text."}}, "no term 'Boom'"),
        ({"luck": {"luck": "Text."}}, "'luck', which is no class"),
        ({"Boon": {"lack": "Text."}}, "no term 'lack'"),
        ({"Rune": {"lack": "Text."}}, "no term 'lack'"),
    ],
    ids=["unknown-class", "property-as-class", "unknown-term", "term-of-an-unused-class"],
)
def test_a_class_note_with_a_wrong_name_stops_the_job(
    sources: SliceSources, class_notes: dict[str, dict[str, str]], cause: str
) -> None:
    with pytest.raises(JobError, match=cause):
        build_rune_job(sources, class_notes=class_notes)


# The class of the subjects of each pkmn entry.
PKMN_ENTRIES = {"ability-effect": "Ability", "move-effect": "Move"}


def check_pkmn_entry(name: str, index: ReferenceIndex) -> None:
    """Build the job of a pkmn entry, load its gold set and limit the prompt size."""
    folder = DEFAULT_UNIVERSES_DIR / "pkmn"
    manifest = read_manifest(folder)
    (entry,) = (entry for entry in manifest.extraction if entry.name == name)
    pkmn = load_slice_sources(DEFAULT_ONTOLOGY_DIR, "pkmn")
    subject = NodeRecord(
        class_iri=manifest.namespace + PKMN_ENTRIES[name], id="static", name="Static"
    )
    paths = (("Effect",), *(("Effect", title) for title in entry.skip_sections))
    text = SubjectText(
        subject=subject,
        facts=(),
        sections=tuple(TextSection(path=path, text="text") for path in paths),
    )

    notes = read_extraction_notes(folder, manifest)
    inputs = JobInputs((text,), lambda: index, notes)
    job = build_job(entry, manifest, pkmn, inputs)
    prepared = prepare_job(job, pkmn, manifest)

    gold_slice = build_slice(job.slice_spec, pkmn)
    assert load_gold_set(folder / "gold" / f"{entry.name}.toml", job, gold_slice) is not None
    system_message = build_system_message(prepared.slice_text)
    schema_text = json.dumps(prepared.schema, ensure_ascii=False)
    assert len(system_message) + len(schema_text) < MAX_PROMPT_CHARS


def test_every_pkmn_entry_is_checked() -> None:
    manifest = read_manifest(DEFAULT_UNIVERSES_DIR / "pkmn")

    assert {entry.name for entry in manifest.extraction} == set(PKMN_ENTRIES)


@pytest.mark.parametrize("name", PKMN_ENTRIES)
def test_a_pkmn_entry_fits_the_ontology_and_its_gold_set(name: str) -> None:
    namespace = read_manifest(DEFAULT_UNIVERSES_DIR / "pkmn").namespace
    index = DictReferenceIndex(
        [build_stub(namespace + class_name, target) for class_name, target in NAMED_TARGETS]
    )

    check_pkmn_entry(name, index)


@pytest.mark.skipif(not (DATA_DIR / PARSED_DIR).is_dir(), reason="needs the parse output")
@pytest.mark.parametrize("name", PKMN_ENTRIES)
def test_a_pkmn_gold_set_loads_with_the_real_lookup(name: str) -> None:
    check_pkmn_entry(name, build_reference_index(DATA_DIR, DEFAULT_ONTOLOGY_DIR))
