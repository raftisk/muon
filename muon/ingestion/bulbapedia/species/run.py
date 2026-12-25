"""A parse run over the pinned species pages: extracts, 4 batches, residue, report and files.

`parse_species_pages` reads the page cache only. It parses every pinned page, because the
species index that resolves evolution references needs all of them, and keeps the outputs
and report entries of the requested titles. A page that breaks a rule fails alone and the
run goes on; an override that matches nothing and an unknown `--title` stop the run before
anything is written. Output files are byte-identical across runs: sets are sorted, JSON
keys are sorted and the report holds no time.

A page gives 4 batches, even when the evolution, chunk or encounter batch is empty. The species
batch and the evolution batch come first and are independent of the chunk batch, which needs the
species index of the whole run to resolve the species a chunk mentions.

The encounters of a page are read against the location pins and become its encounter
batch. A full run also writes the
location candidate file, the title list of the next Special:Export of location pages.
"""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from muon.files import write_text_atomically
from muon.ingestion.batch import GraphBatch, NodeRef, build_node_id
from muon.ingestion.bulbapedia.batching import (
    ASPECT,
    GENERATION,
    INTRODUCED_IN,
    UNIVERSE,
    AboxIndex,
    BatchBuildError,
    ChunkBuildError,
    build_abox_index,
    list_chunk_ids,
    resolve_abox,
)
from muon.ingestion.bulbapedia.fetch import PAGE_TYPES
from muon.ingestion.bulbapedia.locations.identity import (
    LOCATION_INFOBOXES,
    LocationIndex,
    build_location_index,
    list_candidate_titles,
)
from muon.ingestion.bulbapedia.pages import Page, PagePin, PageStore
from muon.ingestion.bulbapedia.runs import (
    OUTPUT_SUFFIX,
    BatchCounts,
    PageResult,
    PageStatus,
    ReportModel,
    TemplateCount,
    build_result,
    count_batches,
    count_nonzero,
    dump_json,
    find_unpinned_titles,
    rank_templates,
    serialize_batch,
    write_page_files,
)
from muon.ingestion.bulbapedia.species.batches import (
    CONDITION,
    POKEMON_SPECIES,
    VERSION,
    ChunkBuild,
    ChunkInputs,
    Coverage,
    EvolutionBuild,
    SpeciesIndex,
    build_change_id,
    build_chunk_batch,
    build_encounter_batch,
    build_evolution_batch,
    build_species_batch,
    build_species_index,
    is_covered_fact,
    resolve_species,
)
from muon.ingestion.bulbapedia.species.encounters import (
    CoarseGap,
    EncounterInputs,
    EncounterReading,
    EncounterReport,
    build_encounter_report,
    check_version_rows,
    read_encounters,
)
from muon.ingestion.bulbapedia.species.evolution import (
    MEGA_KIND,
    pick_mega_stone,
    read_mega_stones,
)
from muon.ingestion.bulbapedia.species.extract import (
    FormCandidateResult,
    NoteKind,
    PageNote,
    PageParseError,
    ResidueKind,
    SpeciesPageExtract,
)
from muon.ingestion.bulbapedia.species.forms import check_override_titles, rank_mega_forms
from muon.ingestion.bulbapedia.species.page import parse_species_page, read_infobox
from muon.ingestion.bulbapedia.wikitext import split_sections
from muon.ingestion.seed import read_abox
from muon.ontology.model import load_ontology_model

PAGE_TYPE = "species"
LOCATION_PAGE_TYPE = "location"
PAGE_OUTPUT_DIR = "species"
REPORT_FILE_NAME = "species-report.json"
CANDIDATE_FILE_NAME = "encounter-location-candidates.txt"
LINE_BREAK = "\n"
SHARE_DIGITS = 4
NO_INFOBOX_REASON = "no Pokémon Infobox"
RESIDUE_ID_TEMPLATE = "{page_id}:{kind}:{number}"


class ParseRunError(Exception):
    """A run that cannot start: a title that is not pinned, or an input file of another
    parse run that is missing or unreadable."""


class ResidueItem(ReportModel):
    """A residue item with the identity feature 7 reads it by."""

    id: str
    page_title: str
    revision_id: int
    kind: ResidueKind
    section_path: str
    form_ids: tuple[str, ...]
    wikitext: str
    text: str


class ReportNote(ReportModel):
    page_title: str
    kind: NoteKind
    section_path: str
    detail: str


class FormCandidateEntry(ReportModel):
    page_title: str
    candidate: FormCandidateResult


class UnownedPair(ReportModel):
    """An evolution a page shows for a species of another page, which that page did not emit."""

    page_title: str
    evolution_id: str


class ParseReport(ReportModel):
    pages: tuple[PageResult, ...]
    pages_parsed: int
    pages_skipped: int
    pages_failed: int
    species_counts: BatchCounts
    evolution_counts: BatchCounts
    chunk_counts: BatchCounts
    chunks_per_aspect: Mapping[str, int]
    dropped_templates: tuple[TemplateCount, ...]
    removed_tables_total: int
    removed_tables_per_page: Mapping[str, int]
    math_formulas_total: int
    math_formulas_per_page: Mapping[str, int]
    pages_without_chunks: tuple[str, ...]
    form_candidates: tuple[FormCandidateEntry, ...]
    overrides_applied: tuple[ReportNote, ...]
    notes: tuple[ReportNote, ...]
    unowned_evolution_pairs: tuple[UnownedPair, ...]
    pages_without_learnset: tuple[str, ...]
    evolutions_total: int
    evolutions_structured: int
    evolution_rule_share: float
    mega_forms_with_stone: int
    mega_form_changes: int
    abox_stub_misses: int
    evolution_species_stub_misses: int
    residue: tuple[ResidueItem, ...]
    encounters: EncounterReport


@dataclass(frozen=True)
class ParseRequest:
    titles: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageOutput:
    page: Page
    extract: SpeciesPageExtract
    species_batch: GraphBatch
    evolution_batch: GraphBatch
    chunk_batch: GraphBatch
    encounter_batch: GraphBatch
    notes: tuple[PageNote, ...]
    residue: tuple[ResidueItem, ...]
    encounters: EncounterReading


@dataclass(frozen=True)
class PageBatches:
    species: GraphBatch
    evolution: EvolutionBuild
    chunks: ChunkBuild
    encounters: EncounterReading
    encounter_batch: GraphBatch


@dataclass(frozen=True)
class ParseRun:
    """The outputs and report of the requested pages, and the location candidate titles of
    all of them."""

    outputs: tuple[PageOutput, ...]
    report: ParseReport
    candidate_titles: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunInputs:
    """`item_dir` holds the page outputs of the item parse. `coverage_path` is the coverage
    file of the location parse; `None`, or a missing file, keeps every coarse encounter."""

    request: ParseRequest
    store: PageStore
    ontology_dir: Path
    item_dir: Path
    coverage_path: Path | None = None


@dataclass(frozen=True)
class ParsedPages:
    """The pages of a run by title: extracts, and the result of every page that has none."""

    extracts: Mapping[str, SpeciesPageExtract]
    results: Mapping[str, PageResult]


def build_residue_items(extract: SpeciesPageExtract) -> tuple[ResidueItem, ...]:
    """Number the residue of a page per kind in page order: `{page id}:{kind}:{n}`."""
    counts: Counter[ResidueKind] = Counter()
    items: list[ResidueItem] = []
    for residue in extract.residue:
        counts[residue.kind] += 1
        items.append(
            ResidueItem(
                id=RESIDUE_ID_TEMPLATE.format(
                    page_id=extract.page_id, kind=residue.kind.value, number=counts[residue.kind]
                ),
                page_title=extract.title,
                revision_id=extract.revision_id,
                kind=residue.kind,
                section_path=residue.section_path,
                form_ids=residue.form_ids,
                wikitext=residue.wikitext,
                text=residue.text,
            )
        )
    return tuple(items)


def check_request(request: ParseRequest, pins: Iterable[PagePin]) -> None:
    """Stop a run before it writes anything: unknown titles and stale overrides."""
    pinned = {pin.title for pin in pins}
    unknown = find_unpinned_titles(request.titles, pinned)
    if unknown:
        raise ParseRunError(f"Titles that are not pinned: {unknown}")
    check_override_titles(pinned)


def parse_pages(pages: Iterable[Page]) -> ParsedPages:
    """Parse every page. A page without an infobox is skipped and a page that breaks a rule
    fails; an `OverrideError` is not caught, since it stops the run."""
    extracts: dict[str, SpeciesPageExtract] = {}
    results: dict[str, PageResult] = {}
    for page in pages:
        try:
            extract = parse_species_page(page)
        except PageParseError as error:
            results[page.title] = build_result(page, PageStatus.FAILED, str(error))
            continue
        if extract is None:
            results[page.title] = build_result(page, PageStatus.SKIPPED, NO_INFOBOX_REASON)
        else:
            extracts[page.title] = extract
    return ParsedPages(extracts, results)


class ItemOutputFile(BaseModel):
    """The part of an item page output that holds its owner records and their edges."""

    model_config = ConfigDict(frozen=True)

    batch: GraphBatch


def read_item_batch(path: Path) -> GraphBatch:
    try:
        return ItemOutputFile.model_validate_json(path.read_text("utf-8")).batch
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise ParseRunError(f"cannot read item parse output {path}: {error}") from error


def read_item_debuts(item_dir: Path, abox: AboxIndex) -> dict[str, int]:
    """Map each item id of the item parse outputs to the number of its debut generation.

    Raises `ParseRunError` for a directory with no page output, a file that is no item page
    output and a generation the A-Box lacks.
    """
    paths = sorted(item_dir.glob(f"*{OUTPUT_SUFFIX}"))
    if not paths:
        raise ParseRunError(
            f"no item parse output in {item_dir}; run `muon parse bulbapedia item` first"
        )
    numbers = {
        abox.ids[(GENERATION, label)]: number for label, number in abox.generation_numbers.items()
    }
    debuts: dict[str, int] = {}
    for path in paths:
        batch = read_item_batch(path)
        owners = {node.node_ref for node in batch.owner_nodes}
        for edge in batch.edges:
            if edge.property_iri != INTRODUCED_IN or edge.start not in owners:
                continue
            if edge.end.id not in numbers:
                raise ParseRunError(
                    f"cannot read item parse output {path}: unknown generation {edge.end.id!r}"
                )
            debuts[edge.start.id] = numbers[edge.end.id]
    return debuts


def build_species_batches(
    extracts: Mapping[str, SpeciesPageExtract],
    abox: AboxIndex,
    item_debuts: Mapping[str, int],
) -> tuple[dict[str, GraphBatch], dict[str, str]]:
    """Build pass 1 for every page. Returns the batches and the reason of each failed page."""
    batches: dict[str, GraphBatch] = {}
    failures: dict[str, str] = {}
    for title, extract in extracts.items():
        try:
            batches[title] = build_species_batch(extract, abox, item_debuts)
        except BatchBuildError as error:
            failures[title] = str(error)
    return batches, failures


def build_chunk_batches(
    extracts: Mapping[str, SpeciesPageExtract],
    pages: Mapping[str, Page],
    shared: tuple[AboxIndex, SpeciesIndex],
) -> tuple[dict[str, ChunkBuild], dict[str, str]]:
    """Build pass 3 for every page. Returns the builds and the reason of each failed page."""
    abox, index = shared
    builds: dict[str, ChunkBuild] = {}
    failures: dict[str, str] = {}
    for title, extract in extracts.items():
        try:
            builds[title] = build_chunk_batch(
                extract, ChunkInputs(abox, index, pages[title].permalink)
            )
        except ChunkBuildError as error:
            failures[title] = str(error)
    return builds, failures


def find_unowned_pairs(
    extracts: Mapping[str, SpeciesPageExtract],
    builds: Mapping[str, EvolutionBuild],
    index: SpeciesIndex,
) -> tuple[UnownedPair, ...]:
    """Find the evolutions a page shows for another page's species that no page emitted."""
    emitted = {node.id for build in builds.values() for node in build.batch.owner_nodes}
    unowned: set[tuple[str, str]] = set()
    for title, extract in extracts.items():
        own_ids = {form.id for form in extract.forms}
        for fact in extract.evolutions:
            source = resolve_species(index, fact.source)
            target = resolve_species(index, fact.target)
            if source is None or target is None or source[0] in own_ids:
                continue
            evolution_id = build_change_id(source[0], target[0])
            if evolution_id not in emitted:
                unowned.add((title, evolution_id))
    return tuple(UnownedPair(page_title=t, evolution_id=i) for t, i in sorted(unowned))


def count_mega_forms_with_stone(page: Page, extract: SpeciesPageExtract) -> int:
    """Count the Mega form nodes of a page that the infobox gives a stone."""
    infobox = read_infobox(split_sections(page.wikitext)[0])
    if infobox is None:
        return 0
    stones = read_mega_stones(infobox)
    ranks = rank_mega_forms(extract.candidates)
    node_indices = {form.form_index for form in extract.forms if not form.is_default}
    return sum(
        pick_mega_stone(stones, rank) is not None
        for index, rank in ranks.items()
        if index in node_indices
    )


@dataclass(frozen=True)
class ReportContext:
    """What the report needs from the whole run, not only from the requested pages."""

    seed_refs: frozenset[NodeRef]
    owner_refs: frozenset[NodeRef]
    unowned: tuple[UnownedPair, ...]
    covered_skipped: Mapping[str, int] = field(default_factory=dict)
    coarse_without_detail: tuple[CoarseGap, ...] = ()


def count_stub_misses(outputs: Iterable[PageOutput], context: ReportContext) -> tuple[int, int]:
    """Count the A-Box stubs that match no seed node and the species stubs of evolution
    batches that match no species owner of the run."""
    abox_classes = {ref.class_iri for ref in context.seed_refs}
    abox_misses = 0
    species_misses = 0
    for output in outputs:
        abox_misses += sum(
            stub.class_iri in abox_classes and stub.node_ref not in context.seed_refs
            for stub in output.species_batch.stub_nodes
        )
        species_misses += sum(
            stub.node_ref not in context.owner_refs
            for stub in output.evolution_batch.stub_nodes
            if stub.class_iri == POKEMON_SPECIES
        )
    return abox_misses, species_misses


def count_dropped_templates(outputs: Iterable[PageOutput]) -> tuple[TemplateCount, ...]:
    """Sum the templates left out of chunk text over the pages, most used first."""
    totals: Counter[str] = Counter()
    for output in outputs:
        totals.update(output.extract.dropped_templates)
    return rank_templates(totals)


def count_per_page(
    outputs: Iterable[PageOutput], read_count: Callable[[SpeciesPageExtract], int]
) -> dict[str, int]:
    """Map each page title whose extract gives a nonzero count to that count."""
    return count_nonzero((o.extract.title, read_count(o.extract)) for o in outputs)


def count_chunks_per_aspect(chunk_batches: Iterable[GraphBatch]) -> dict[str, int]:
    aspects: Counter[str] = Counter()
    for batch in chunk_batches:
        aspects.update(str(node.properties[ASPECT]) for node in batch.owner_nodes)
    return dict(aspects)


def to_report_notes(title: str, notes: Iterable[PageNote]) -> list[ReportNote]:
    return [
        ReportNote(
            page_title=title, kind=note.kind, section_path=note.section_path, detail=note.detail
        )
        for note in notes
    ]


def build_report(
    outputs: tuple[PageOutput, ...], results: tuple[PageResult, ...], context: ReportContext
) -> ParseReport:
    """Collect the outcomes, notes, residue and counts of the requested pages."""
    notes = [n for o in outputs for n in to_report_notes(o.extract.title, o.notes)]
    abox_misses, species_misses = count_stub_misses(outputs, context)
    evolution_batches = [o.evolution_batch for o in outputs]
    chunk_batches = [o.chunk_batch for o in outputs]
    evolutions = [node for batch in evolution_batches for node in batch.owner_nodes]
    structured = sum(CONDITION not in node.properties for node in evolutions)
    tables = count_per_page(outputs, lambda extract: extract.removed_tables)
    formulas = count_per_page(outputs, lambda extract: extract.math_formulas)
    return ParseReport(
        pages=results,
        pages_parsed=sum(r.status is PageStatus.PARSED for r in results),
        pages_skipped=sum(r.status is PageStatus.SKIPPED for r in results),
        pages_failed=sum(r.status is PageStatus.FAILED for r in results),
        species_counts=count_batches(o.species_batch for o in outputs),
        evolution_counts=count_batches(evolution_batches),
        chunk_counts=count_batches(chunk_batches),
        chunks_per_aspect=count_chunks_per_aspect(chunk_batches),
        dropped_templates=count_dropped_templates(outputs),
        removed_tables_total=sum(tables.values()),
        removed_tables_per_page=tables,
        math_formulas_total=sum(formulas.values()),
        math_formulas_per_page=formulas,
        pages_without_chunks=tuple(
            o.extract.title for o in outputs if not o.chunk_batch.owner_nodes
        ),
        form_candidates=tuple(
            FormCandidateEntry(page_title=o.extract.title, candidate=candidate)
            for o in outputs
            for candidate in o.extract.candidates
        ),
        overrides_applied=tuple(n for n in notes if n.kind is NoteKind.OVERRIDE_APPLIED),
        notes=tuple(n for n in notes if n.kind is not NoteKind.OVERRIDE_APPLIED),
        unowned_evolution_pairs=context.unowned,
        pages_without_learnset=tuple(
            o.extract.title
            for o in outputs
            if any(n.kind is NoteKind.MISSING_LEARNSET for n in o.notes)
        ),
        evolutions_total=len(evolutions),
        evolutions_structured=structured,
        evolution_rule_share=(
            round(structured / len(evolutions), SHARE_DIGITS) if evolutions else 0.0
        ),
        mega_forms_with_stone=sum(count_mega_forms_with_stone(o.page, o.extract) for o in outputs),
        mega_form_changes=sum(
            change.form_kind == MEGA_KIND for o in outputs for change in o.extract.form_changes
        ),
        abox_stub_misses=abox_misses,
        evolution_species_stub_misses=species_misses,
        residue=tuple(item for o in outputs for item in o.residue),
        encounters=build_encounter_report(
            [o.encounters for o in outputs],
            [o.encounter_batch for o in outputs],
            context.covered_skipped,
            context.coarse_without_detail,
        ),
    )


def build_output(page: Page, extract: SpeciesPageExtract, batches: PageBatches) -> PageOutput:
    return PageOutput(
        page=page,
        extract=extract,
        species_batch=batches.species,
        evolution_batch=batches.evolution.batch,
        chunk_batch=batches.chunks.batch,
        encounter_batch=batches.encounter_batch,
        notes=(*extract.notes, *batches.evolution.notes, *batches.chunks.notes),
        residue=build_residue_items(extract),
        encounters=batches.encounters,
    )


def read_location_index(store: PageStore) -> LocationIndex:
    """Index the location pins against the titles every other page type pins."""
    manifest = store.read_manifest()
    pages = [
        store.read_page(LOCATION_PAGE_TYPE, pin) for pin in manifest.list_pins(LOCATION_PAGE_TYPE)
    ]
    foreign = [
        pin.title
        for page_type in PAGE_TYPES
        if page_type != LOCATION_PAGE_TYPE
        for pin in manifest.list_pins(page_type)
    ]
    return build_location_index(pages, foreign, LOCATION_INFOBOXES)


class CoverageRowFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    location_id: str
    version_id: str
    kind: str
    species_ids: tuple[str, ...]


def read_coverage(path: Path | None) -> Coverage | None:
    """Read the coverage file of the location parse. A missing file, or no path, gives `None`
    and the run behaves as before the location pages existed."""
    if path is None or not path.exists():
        return None
    try:
        rows = [CoverageRowFile.model_validate(row) for row in json.loads(path.read_text("utf-8"))]
    except (json.JSONDecodeError, ValidationError) as error:
        raise ParseRunError(f"cannot read coverage file {path}: {error}") from error
    return Coverage({(r.location_id, r.version_id, r.kind): frozenset(r.species_ids) for r in rows})


def find_coverage_effects(
    encounters: Mapping[str, EncounterReading],
    abox: AboxIndex,
    coverage: Coverage | None,
) -> tuple[Mapping[str, int], tuple[CoarseGap, ...]]:
    """Count the coarse facts a covered place and version drops, per kind, and list those whose
    species has no detailed Encounter there."""
    skipped: Counter[str] = Counter()
    gaps: list[CoarseGap] = []
    for reading in encounters.values():
        for fact in reading.facts:
            if coverage is None or not is_covered_fact(fact, abox, coverage):
                continue
            skipped[fact.kind] += 1
            version = resolve_abox(abox, VERSION, fact.version)
            key = (build_node_id(fact.location_title), version.id, fact.kind)
            species = coverage.species_by_pair[key]
            if fact.species_id not in species:
                gaps.append(
                    CoarseGap(
                        species_id=fact.species_id,
                        location=fact.location_title,
                        version=fact.version,
                        kind=fact.kind,
                    )
                )
    return dict(sorted(skipped.items())), tuple(sorted(gaps, key=lambda g: tuple(vars(g).values())))


def read_page_encounters(
    outputs: Iterable[tuple[Page, SpeciesPageExtract]], inputs: EncounterInputs
) -> dict[str, EncounterReading]:
    return {page.title: read_encounters(page, extract, inputs) for page, extract in outputs}


def parse_species_pages(inputs: RunInputs) -> ParseRun:
    """Parse the pinned species pages and build the 4 batches of each.

    Raises `ParseRunError` for a title that is not pinned or item parse outputs that are
    missing or unreadable, `OverrideError` for an override that matches nothing and
    `EncounterTableError` for an encounter table version the A-Box lacks, all before any
    page is parsed. The caller writes the outputs with `write_outputs`.
    """
    pins = inputs.store.read_manifest().list_pins(PAGE_TYPE)
    check_request(inputs.request, pins)
    model = load_ontology_model(inputs.ontology_dir, UNIVERSE)
    seed = read_abox(model, inputs.ontology_dir)
    versions = frozenset(node.name for node in seed.nodes if node.class_iri == VERSION)
    check_version_rows(versions)
    abox = build_abox_index(seed)
    item_debuts = read_item_debuts(inputs.item_dir, abox)
    requested = set(inputs.request.titles) or {pin.title for pin in pins}
    pages = {pin.title: inputs.store.read_page(PAGE_TYPE, pin) for pin in pins}
    parsed = parse_pages(pages.values())
    locations = read_location_index(inputs.store)
    species_batches, failures = build_species_batches(parsed.extracts, abox, item_debuts)
    extracts = {title: parsed.extracts[title] for title in species_batches}
    index = build_species_index(extracts.values(), abox)
    builds = {
        title: build_evolution_batch(extract, abox, index, item_debuts)
        for title, extract in extracts.items()
    }
    chunk_builds, chunk_failures = build_chunk_batches(extracts, pages, (abox, index))
    results = {**parsed.results}
    for title, page in pages.items():
        if title in failures or title in chunk_failures:
            reason = failures.get(title) or chunk_failures[title]
            results[title] = build_result(page, PageStatus.FAILED, reason)
        elif title in extracts:
            results[title] = build_result(page, PageStatus.PARSED)
    context = ReportContext(
        seed_refs=frozenset(node.node_ref for node in seed.nodes),
        owner_refs=frozenset(
            node.node_ref
            for batch in species_batches.values()
            for node in batch.owner_nodes
            if node.class_iri == POKEMON_SPECIES
        ),
        unowned=tuple(
            pair
            for pair in find_unowned_pairs(extracts, builds, index)
            if pair.page_title in requested
        ),
    )
    kept = [
        title
        for title in pages
        if title in requested and title in extracts and title not in chunk_failures
    ]
    encounters = read_page_encounters(
        ((pages[title], extracts[title]) for title in kept), EncounterInputs(locations, versions)
    )
    coverage = read_coverage(inputs.coverage_path)
    covered_skipped, coarse_without_detail = find_coverage_effects(encounters, abox, coverage)
    context = replace(
        context, covered_skipped=covered_skipped, coarse_without_detail=coarse_without_detail
    )
    outputs = tuple(
        build_output(
            pages[title],
            extracts[title],
            PageBatches(
                species_batches[title],
                builds[title],
                chunk_builds[title],
                encounters[title],
                build_encounter_batch(extracts[title], encounters[title].facts, abox, coverage),
            ),
        )
        for title in kept
    )
    ordered_results = tuple(results[title] for title in pages if title in requested)
    unknown = (t for reading in encounters.values() for t in reading.counts.unknown_location)
    return ParseRun(
        outputs,
        build_report(outputs, ordered_results, context),
        list_candidate_titles(locations, unknown),
    )


def serialize_output(output: PageOutput) -> str:
    return dump_json(
        {
            "title": output.page.title,
            "page_id": output.page.page_id,
            "revision_id": output.page.revision_id,
            "extract": output.extract.model_dump(mode="json"),
            "species_batch": serialize_batch(output.species_batch),
            "evolution_batch": serialize_batch(output.evolution_batch),
            "chunk_batch": serialize_batch(output.chunk_batch),
            "chunk_order": list_chunk_ids(output.extract.chunks, output.chunk_batch),
            "encounter_batch": serialize_batch(output.encounter_batch),
            "residue": [item.model_dump(mode="json") for item in output.residue],
        }
    )


def serialize_report(report: ParseReport) -> str:
    return dump_json(report.model_dump(mode="json"))


def write_outputs(run: ParseRun, root: Path, is_full_run: bool) -> None:
    """Write the page outputs and the report under `root`, atomically. A full run also
    deletes the output files of every page it produced no output for, and writes the
    location candidate file: a `--title` run sees only some pages, and an export of a
    partial list would replace the location pins with a partial set."""
    files = (
        (f"{output.page.page_id}{OUTPUT_SUFFIX}", serialize_output(output))
        for output in run.outputs
    )
    write_page_files(root / PAGE_OUTPUT_DIR, files, is_full_run)
    write_text_atomically(root / REPORT_FILE_NAME, serialize_report(run.report))
    if is_full_run:
        candidates = "".join(f"{title}{LINE_BREAK}" for title in run.candidate_titles)
        write_text_atomically(root / CANDIDATE_FILE_NAME, candidates)
