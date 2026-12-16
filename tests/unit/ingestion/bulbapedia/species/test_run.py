import json
from pathlib import Path

import pytest

from muon.ingestion.bulbapedia import batching
from muon.ingestion.bulbapedia.batching import build_abox_index
from muon.ingestion.bulbapedia.pages import Page, PageStore, compute_sha1
from muon.ingestion.bulbapedia.runs import PageStatus
from muon.ingestion.bulbapedia.species import encounters, forms, run
from muon.ingestion.bulbapedia.species.batches import ENCOUNTER, ENCOUNTER_SCOPE, POKEMON_SPECIES
from muon.ingestion.bulbapedia.species.encounters import (
    EncounterCounts,
    EncounterReading,
    EncounterTableError,
)
from muon.ingestion.bulbapedia.species.extract import EncounterFact, NoteKind, ResidueKind
from muon.ingestion.bulbapedia.species.forms import OverrideError, PageOverride
from muon.ingestion.bulbapedia.species.run import (
    CANDIDATE_FILE_NAME,
    LOCATION_PAGE_TYPE,
    PAGE_OUTPUT_DIR,
    REPORT_FILE_NAME,
    ParseRequest,
    ParseRunError,
    RunInputs,
    find_coverage_effects,
    parse_species_pages,
    read_coverage,
    read_item_debuts,
    write_outputs,
)
from muon.ingestion.seed import read_abox
from muon.ontology.model import load_ontology_model
from tests.unit.ingestion.bulbapedia.species.claim_summary import (
    CHUNK_ANCHOR_PATTERNS,
    EVOLUTION_ANCHOR_PATTERNS,
    claims_by_anchor,
)
from tests.unit.ingestion.bulbapedia.species.synthetic_pages import (
    ALPHA,
    BETA,
    DELTA,
    GAMMA,
    ONTOLOGY_DIR,
    TIMESTAMP,
    build_store,
    default_wikitexts,
    run_parse,
    species_wikitext,
    write_item_outputs,
)

pytestmark = pytest.mark.usefixtures("no_overrides")


def test_every_pinned_page_gets_a_result(store: PageStore) -> None:
    run = run_parse(store)

    statuses = {result.title: result.status for result in run.report.pages}
    assert statuses == {
        ALPHA: PageStatus.PARSED,
        BETA: PageStatus.PARSED,
        GAMMA: PageStatus.FAILED,
        DELTA: PageStatus.SKIPPED,
    }
    assert (run.report.pages_parsed, run.report.pages_skipped, run.report.pages_failed) == (2, 1, 1)
    assert [output.page.title for output in run.outputs] == [ALPHA, BETA]


def test_a_failed_page_names_the_value_and_a_skipped_page_says_why(store: PageStore) -> None:
    run = run_parse(store)
    reasons = {result.title: result.reason for result in run.report.pages}

    assert "Imaginary" in (reasons[GAMMA] or "")
    assert GAMMA in (reasons[GAMMA] or "")
    assert reasons[DELTA] == "no Pokémon Infobox"
    assert reasons[ALPHA] is None


def test_a_page_that_breaks_a_parse_rule_fails_alone(tmp_path: Path) -> None:
    wikitexts = default_wikitexts()
    wikitexts[GAMMA] = species_wikitext("Gamma", 3).replace("gendercode=127", "gendercode=100")
    store = build_store(tmp_path / "data", wikitexts)

    run = run_parse(store)

    failed = [r for r in run.report.pages if r.status is PageStatus.FAILED]
    assert [r.title for r in failed] == [GAMMA]
    assert "gendercode" in (failed[0].reason or "")
    assert [output.page.title for output in run.outputs] == [ALPHA, BETA]


def test_the_evolution_batch_resolves_species_of_other_pages(store: PageStore) -> None:
    run = run_parse(store)
    alpha = next(o for o in run.outputs if o.page.title == ALPHA)
    beta = next(o for o in run.outputs if o.page.title == BETA)

    assert [n.id for n in alpha.evolution_batch.owner_nodes] == ["alpha:beta"]
    assert not beta.evolution_batch.owner_nodes
    assert claims_by_anchor(beta.evolution_batch) == {"beta": EVOLUTION_ANCHOR_PATTERNS}
    assert run.report.evolution_species_stub_misses == 0
    assert run.report.abox_stub_misses == 0
    assert (run.report.evolutions_total, run.report.evolutions_structured) == (1, 1)
    assert run.report.evolution_rule_share == 1.0
    assert run.report.unowned_evolution_pairs == ()


def test_a_title_run_keeps_the_requested_page_and_still_indexes_every_page(
    store: PageStore,
) -> None:
    run = run_parse(store, ALPHA)

    assert [o.page.title for o in run.outputs] == [ALPHA]
    assert [r.title for r in run.report.pages] == [ALPHA]
    assert run.outputs[0].evolution_batch.owner_nodes
    assert run.report.evolution_species_stub_misses == 0


def test_an_unpinned_title_stops_the_run_before_any_page_is_read(
    tmp_path: Path, store: PageStore
) -> None:
    with pytest.raises(ParseRunError, match="Ghost"):
        run_parse(store, "Ghost (Pokémon)")

    assert not (tmp_path / "parsed").exists()


@pytest.mark.parametrize("is_created", [False, True], ids=["missing", "empty"])
def test_a_run_without_item_outputs_stops_and_names_the_directory(
    tmp_path: Path, store: PageStore, is_created: bool
) -> None:
    item_dir = tmp_path / "no-items"
    if is_created:
        item_dir.mkdir()
    inputs = RunInputs(ParseRequest(), store, ONTOLOGY_DIR, item_dir)

    with pytest.raises(ParseRunError, match="no-items"):
        parse_species_pages(inputs)


def test_item_debuts_come_from_the_owner_records(tmp_path: Path) -> None:
    abox = build_abox_index(read_abox(load_ontology_model(ONTOLOGY_DIR, "pkmn"), ONTOLOGY_DIR))

    debuts = read_item_debuts(write_item_outputs(tmp_path / "item"), abox)

    assert debuts == {"charizardite-x": 6}


@pytest.mark.parametrize("content", ["{", '{"batch": {"universe": "pkmn"}}'])
def test_a_broken_item_output_stops_the_run_and_names_the_file(
    tmp_path: Path, content: str
) -> None:
    abox = build_abox_index(read_abox(load_ontology_model(ONTOLOGY_DIR, "pkmn"), ONTOLOGY_DIR))
    (tmp_path / "broken.json").write_text(content, encoding="utf-8")

    with pytest.raises(ParseRunError, match="broken.json"):
        read_item_debuts(tmp_path, abox)


def test_a_stale_override_stops_the_run(store: PageStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(forms, "FORM_OVERRIDES", {"Ghost (Pokémon)": PageOverride()})

    with pytest.raises(OverrideError, match="Ghost"):
        run_parse(store)


def test_residue_items_are_numbered_per_kind_in_page_order(store: PageStore) -> None:
    run = run_parse(store)

    alpha = next(o for o in run.outputs if o.page.title == ALPHA)
    assert [(r.id, r.kind) for r in alpha.residue] == [("101:evolution:1", ResidueKind.EVOLUTION)]
    item = alpha.residue[0]
    assert (item.page_title, item.revision_id) == (ALPHA, 1010)
    assert "Evobox/Setup" in item.wikitext
    assert [r.id for r in run.report.residue] == ["101:evolution:1"]


def test_the_report_lists_notes_candidates_and_pages_without_a_learnset(
    tmp_path: Path,
) -> None:
    wikitexts = default_wikitexts()
    wikitexts[BETA] = species_wikitext("Beta", 2).replace("learnlist/level9", "learnlist/levelZA")
    store = build_store(tmp_path / "data", wikitexts)

    run = run_parse(store)

    assert run.report.pages_without_learnset == (BETA,)
    assert [(n.page_title, n.kind) for n in run.report.notes] == [(BETA, NoteKind.MISSING_LEARNSET)]
    assert [(e.page_title, e.candidate.form_id) for e in run.report.form_candidates] == [
        (ALPHA, "alpha"),
        (BETA, "beta"),
    ]


def test_the_report_counts_batches_by_class_and_property(store: PageStore) -> None:
    run = run_parse(store)

    species = run.report.species_counts
    assert species.owner_nodes == {"PokemonSpecies": 2, "LearnsetEntry": 2}
    assert species.stubs["Type"] == 2  # 1 Ground stub in each page batch
    assert species.edges["hasType"] == 2
    assert run.report.evolution_counts.owner_nodes == {"Evolution": 1}


def test_an_evolution_a_page_shows_for_another_species_is_unowned_when_nobody_emits_it(
    tmp_path: Path,
) -> None:
    wikitexts = default_wikitexts()
    wikitexts[ALPHA] = species_wikitext("Alpha", 1)
    store = build_store(tmp_path / "data", wikitexts)

    run = run_parse(store)

    assert [(p.page_title, p.evolution_id) for p in run.report.unowned_evolution_pairs] == [
        (BETA, "alpha:beta")
    ]


def test_mega_forms_with_a_stone_are_counted_next_to_their_form_changes(tmp_path: Path) -> None:
    mega_infobox = (
        "|form2=Mega Alpha\n|image2=0001Alpha-Mega.png\n|form2type1=Ground\n"
        "|abilitym=Tough Claws\n|mega=Alphanite\n"
    )
    wikitext = species_wikitext("Alpha", 1).replace("|name=Alpha\n", f"|name=Alpha\n{mega_infobox}")
    store = build_store(tmp_path / "data", {ALPHA: wikitext})

    run = run_parse(store)

    assert (run.report.mega_forms_with_stone, run.report.mega_form_changes) == (1, 1)


def test_outputs_are_written_with_sorted_keys_and_sorted_scope(
    tmp_path: Path, store: PageStore
) -> None:
    root = tmp_path / "parsed"
    write_outputs(run_parse(store), root, is_full_run=True)

    text = (root / PAGE_OUTPUT_DIR / "101.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert text == json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    assert data["title"] == ALPHA
    assert data["species_batch"]["scope"] == sorted(data["species_batch"]["scope"])
    assert data["evolution_batch"]["scope"] == ["https://muon.dev/ns/pkmn#Evolution"]
    assert data["residue"][0]["id"] == "101:evolution:1"
    beta = json.loads((root / PAGE_OUTPUT_DIR / "102.json").read_text())
    assert beta["evolution_batch"]["scope"] == ["https://muon.dev/ns/pkmn#Evolution"]
    assert [node["id"] for node in beta["evolution_batch"]["nodes"]] == ["beta"]
    assert len(beta["evolution_batch"]["claims"]) == len(EVOLUTION_ANCHOR_PATTERNS)
    report = json.loads((root / REPORT_FILE_NAME).read_text(encoding="utf-8"))
    assert report["pages_failed"] == 1


def test_only_the_parsed_pages_get_an_output_file(tmp_path: Path, store: PageStore) -> None:
    root = tmp_path / "parsed"
    write_outputs(run_parse(store), root, is_full_run=True)

    assert sorted(path.name for path in (root / PAGE_OUTPUT_DIR).iterdir()) == [
        "101.json",
        "102.json",
    ]


def test_a_second_run_writes_identical_files(tmp_path: Path, store: PageStore) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    write_outputs(run_parse(store), first, is_full_run=True)
    write_outputs(run_parse(store), second, is_full_run=True)

    files = sorted(path.relative_to(first) for path in first.rglob("*.json"))
    assert files
    for relative in files:
        assert (first / relative).read_bytes() == (second / relative).read_bytes()


def test_a_title_run_writes_one_output_and_keeps_the_others(
    tmp_path: Path, store: PageStore
) -> None:
    root = tmp_path / "parsed"
    write_outputs(run_parse(store), root, is_full_run=True)
    beta_before = (root / PAGE_OUTPUT_DIR / "102.json").read_bytes()
    (root / PAGE_OUTPUT_DIR / "101.json").unlink()

    write_outputs(run_parse(store, ALPHA), root, is_full_run=False)

    assert (root / PAGE_OUTPUT_DIR / "101.json").exists()
    assert (root / PAGE_OUTPUT_DIR / "102.json").read_bytes() == beta_before
    report = json.loads((root / REPORT_FILE_NAME).read_text(encoding="utf-8"))
    assert [page["title"] for page in report["pages"]] == [ALPHA]


def test_a_full_run_deletes_the_outputs_of_pages_it_made_none_for(
    tmp_path: Path, store: PageStore
) -> None:
    root = tmp_path / "parsed"
    output_dir = root / PAGE_OUTPUT_DIR
    output_dir.mkdir(parents=True)
    (output_dir / "999.json").write_text("{}", encoding="utf-8")

    write_outputs(run_parse(store), root, is_full_run=True)

    assert not (output_dir / "999.json").exists()
    assert (output_dir / "101.json").exists()


def test_a_title_run_does_not_delete_other_outputs(tmp_path: Path, store: PageStore) -> None:
    root = tmp_path / "parsed"
    output_dir = root / PAGE_OUTPUT_DIR
    output_dir.mkdir(parents=True)
    (output_dir / "999.json").write_text("{}", encoding="utf-8")

    write_outputs(run_parse(store, ALPHA), root, is_full_run=False)

    assert (output_dir / "999.json").exists()


TRIVIA = (
    "==Trivia==\n* Alpha meets {{p|Beta}} and {{p|Nobody}} near {{roundy|x}}{{bulbanews|BW}}.\n"
)
POKEDEX = (
    "==Game data==\n===Pokédex entries===\n{{Dex/Entry1|v=Gold|entry=First text.}}\n"
    "{{Dex/Entry1|v=Silver|entry=Second text.}}\n"
)


def chunk_wikitexts(tmp_path: Path, **extras: str) -> PageStore:
    wikitexts = default_wikitexts()
    for name, extra in extras.items():
        title = {"alpha": ALPHA, "beta": BETA}[name]
        wikitexts[title] = wikitexts[title] + extra
    return build_store(tmp_path / "data", wikitexts)


def test_a_page_with_chunk_sections_gets_chunks_and_one_without_gets_anchors_and_claims(
    tmp_path: Path,
) -> None:
    run = run_parse(chunk_wikitexts(tmp_path, alpha=TRIVIA))

    alpha = next(o for o in run.outputs if o.page.title == ALPHA)
    beta = next(o for o in run.outputs if o.page.title == BETA)
    (chunk,) = alpha.chunk_batch.owner_nodes
    digest = batching.hash_chunk_text(str(chunk.properties[batching.TEXT]))
    assert chunk.id == f"bulbapedia:pokemonspecies:alpha:trivia:{digest}"
    assert "beta" in {n.id for n in alpha.chunk_batch.stub_nodes}
    assert not beta.chunk_batch.owner_nodes
    assert [n.id for n in beta.chunk_batch.stub_nodes] == ["beta"]
    assert claims_by_anchor(beta.chunk_batch) == {"beta": CHUNK_ANCHOR_PATTERNS}
    assert run.report.pages_without_chunks == (BETA,)


def test_the_report_counts_chunks_per_class_aspect_and_dropped_template(tmp_path: Path) -> None:
    trivia_beta = (
        "==Trivia==\n* One {{roundy|x}}.\n* Two {{bulbanews|BW}} {{zeta}} {{zeta}} {{zeta}}.\n"
    )
    run = run_parse(chunk_wikitexts(tmp_path, alpha=TRIVIA + POKEDEX, beta=trivia_beta))

    report = run.report
    assert report.chunk_counts.owner_nodes == {"TextChunk": 5}
    assert report.chunk_counts.edges["describes"] == 5
    assert report.chunk_counts.edges["fromWork"] == 2
    assert report.chunks_per_aspect == {"trivia": 3, "pokedex": 2}
    assert report.chunk_counts.claims == {"describes": 2, "fromWork": 5, "mentionedIn": 5}
    assert [(t.name, t.count) for t in report.dropped_templates] == [
        ("zeta", 3),
        ("bulbanews", 2),
        ("evobox-2", 2),
        ("roundy", 2),
        ("evobox/setup", 1),
    ]


def test_dropped_templates_are_sorted_by_count_then_name(tmp_path: Path) -> None:
    run = run_parse(chunk_wikitexts(tmp_path, alpha=TRIVIA))

    assert [(t.name, t.count) for t in run.report.dropped_templates] == [
        ("evobox-2", 2),
        ("bulbanews", 1),
        ("evobox/setup", 1),
        ("roundy", 1),
    ]


def test_chunk_notes_reach_the_report(tmp_path: Path) -> None:
    run = run_parse(chunk_wikitexts(tmp_path, alpha=TRIVIA))

    notes = [(n.page_title, n.kind, n.detail) for n in run.report.notes]
    assert notes == [(ALPHA, NoteKind.UNRESOLVED_MENTION, "{{p|Nobody}} names no species")]


def test_a_chunk_id_collision_fails_only_its_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(batching, "hash_chunk_text", lambda text: "deadbeef")
    run = run_parse(chunk_wikitexts(tmp_path, alpha=POKEDEX))

    failed = [r for r in run.report.pages if r.status is PageStatus.FAILED]
    assert [r.title for r in failed if r.title == ALPHA] == [ALPHA]
    reason = next(r.reason for r in failed if r.title == ALPHA) or ""
    assert "First text." in reason
    assert "Second text." in reason
    assert [o.page.title for o in run.outputs] == [BETA]


def test_the_chunk_batch_is_written_and_a_second_run_is_identical(tmp_path: Path) -> None:
    store = chunk_wikitexts(tmp_path, alpha=TRIVIA + POKEDEX)
    first, second = tmp_path / "first", tmp_path / "second"
    write_outputs(run_parse(store), first, is_full_run=True)
    write_outputs(run_parse(store), second, is_full_run=True)

    data = json.loads((first / PAGE_OUTPUT_DIR / "101.json").read_text(encoding="utf-8"))
    assert data["chunk_batch"]["scope"] == ["https://muon.dev/ns/core#TextChunk"]
    assert data["extract"]["chunks"]
    assert data["extract"]["dropped_templates"] == {
        "bulbanews": 1,
        "evobox-2": 1,
        "evobox/setup": 1,
        "roundy": 1,
    }
    beta = json.loads((first / PAGE_OUTPUT_DIR / "102.json").read_text())
    assert [node["id"] for node in beta["chunk_batch"]["nodes"]] == ["beta"]
    assert len(beta["chunk_batch"]["claims"]) == len(CHUNK_ANCHOR_PATTERNS)
    for relative in sorted(path.relative_to(first) for path in first.rglob("*.json")):
        assert (first / relative).read_bytes() == (second / relative).read_bytes()


def test_the_report_counts_the_claims_of_each_pass_by_property(store: PageStore) -> None:
    report = run_parse(store).report

    assert report.species_counts.claims == {
        name: 2
        for name in (
            "canLearn",
            "hasAbility",
            "hasType",
            "inEggGroup",
            "introducedIn",
            "yieldsEv",
            "hasLearnsetEntry",
            "hasForm",
            "fromSpecies",
            "viaMachine",
        )
    }
    assert report.evolution_counts.claims == {
        "evolvesTo": 2,
        "fromSpecies": 2,
        "introducedIn": 1,
        "lastValidIn": 1,
        "requires": 1,
    }
    assert report.chunk_counts.claims == {"describes": 2}


GAME_LOCATIONS = (
    "\n===Game locations===\n"
    "{{Availability/Entry1|v=Red|area=[[Cave]], [[Beta (Pokémon)|Beta]], [[Lake]] ({{m|Surf}})}}\n"
)
LOCATION_INFOBOX = "location infobox"


def build_encounter_store(root: Path, location_titles: tuple[str, ...] = ()) -> PageStore:
    wikitexts = default_wikitexts()
    wikitexts[ALPHA] += GAME_LOCATIONS
    store = build_store(root, wikitexts)
    pages = [
        Page(
            title=title,
            page_id=900 + number,
            revision_id=900 + number,
            timestamp=TIMESTAMP,
            sha1=compute_sha1(f"{{{{Location infobox|name={title}}}}}"),
            page_type=LOCATION_PAGE_TYPE,
            wikitext=f"{{{{Location infobox|name={title}}}}}",
        )
        for number, title in enumerate(location_titles)
    ]
    for page in pages:
        store.write_page(page)
    manifest = store.read_manifest().replace_pins(LOCATION_PAGE_TYPE, [p.pin for p in pages])
    store.write_manifest(manifest)
    return store


def test_with_no_location_pins_every_candidate_is_unknown(tmp_path: Path) -> None:
    parse = run_parse(build_encounter_store(tmp_path / "data"))

    report = parse.report.encounters
    assert report.facts == 0
    assert report.unknown_location == {"Cave": 1, "Lake": 1}
    assert report.not_a_location == {"Beta (Pokémon)": 1}
    assert parse.candidate_titles == ("Cave", "Lake")
    assert parse.report.species_counts.owner_nodes


def test_a_full_run_writes_the_candidate_file_and_a_title_run_does_not(tmp_path: Path) -> None:
    store = build_encounter_store(tmp_path / "data")
    root = tmp_path / "parsed"

    write_outputs(run_parse(store, ALPHA), root, is_full_run=False)
    assert not (root / CANDIDATE_FILE_NAME).exists()

    write_outputs(run_parse(store), root, is_full_run=True)
    assert (root / CANDIDATE_FILE_NAME).read_text(encoding="utf-8") == "Cave\nLake\n"


def test_pinned_locations_give_facts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "LOCATION_INFOBOXES", frozenset({LOCATION_INFOBOX}))

    parse = run_parse(build_encounter_store(tmp_path / "data", ("Cave", "Lake")))

    alpha = next(o for o in parse.outputs if o.page.title == ALPHA)
    assert [(f.location_title, f.method) for f in alpha.encounters.facts] == [
        ("Cave", "surf"),
        ("Lake", "surf"),
    ]
    assert parse.candidate_titles == ("Cave", "Lake")


def test_a_table_version_outside_the_abox_stops_the_run(
    tmp_path: Path, store: PageStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(encounters, "VERSION_ROWS", {"Pinball DLC": ("Pinball",)})

    with pytest.raises(EncounterTableError, match="Pinball"):
        run_parse(store)

    assert not (tmp_path / "parsed").exists()


def test_every_parsed_page_has_an_encounter_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "LOCATION_INFOBOXES", frozenset({LOCATION_INFOBOX}))
    parse = run_parse(build_encounter_store(tmp_path / "data", ("Cave", "Lake")))

    assert [o.page.title for o in parse.outputs] == [ALPHA, BETA]
    for output in parse.outputs:
        assert output.encounter_batch.scope == ENCOUNTER_SCOPE
    root = tmp_path / "parsed"
    write_outputs(parse, root, is_full_run=True)
    alpha = json.loads((root / PAGE_OUTPUT_DIR / "101.json").read_text(encoding="utf-8"))
    owners = [n["id"] for n in alpha["encounter_batch"]["nodes"] if n["class_iri"] == ENCOUNTER]
    assert owners == ["alpha:cave:red:surf", "alpha:lake:red:surf"]


def test_a_page_without_game_locations_gives_anchors_and_claims_only(tmp_path: Path) -> None:
    parse = run_parse(build_encounter_store(tmp_path / "data", ("Cave", "Lake")))

    beta = next(o for o in parse.outputs if o.page.title == BETA)
    assert beta.encounter_batch.owner_nodes == ()
    assert beta.encounter_batch.edges == ()
    assert {node.class_iri for node in beta.encounter_batch.nodes} == {POKEMON_SPECIES}
    assert beta.encounter_batch.claims


def build_coverage_file(path: Path) -> Path:
    path.write_text(
        '[{"location_id": "vermilion-city", "version_id": "heartgold", "kind": "wild", '
        '"species_ids": ["beta"]}]'
    )
    return path


def test_no_coverage_path_or_a_missing_file_gives_no_coverage(tmp_path: Path) -> None:
    assert read_coverage(None) is None
    assert read_coverage(tmp_path / "missing.json") is None


def test_the_coverage_file_gives_the_species_of_each_place_and_version(tmp_path: Path) -> None:
    coverage = read_coverage(build_coverage_file(tmp_path / "coverage.json"))

    assert coverage is not None
    assert coverage.species_by_pair == {
        ("vermilion-city", "heartgold", "wild"): frozenset({"beta"})
    }


def test_a_broken_coverage_file_stops_the_run(tmp_path: Path) -> None:
    path = tmp_path / "coverage.json"
    path.write_text('[{"location_id": 1}]')

    with pytest.raises(ParseRunError, match="coverage"):
        read_coverage(path)


def test_covered_facts_are_counted_per_kind_and_a_species_with_no_detail_is_listed(
    tmp_path: Path,
) -> None:
    coverage = read_coverage(build_coverage_file(tmp_path / "coverage.json"))
    abox = build_abox_index(read_abox(load_ontology_model(ONTOLOGY_DIR, "pkmn"), ONTOLOGY_DIR))
    facts = tuple(
        EncounterFact(
            species_id=species,
            location_title="Vermilion City",
            version="HeartGold",
            method=None,
            kind="wild",
        )
        for species in ("beta", "alpha")
    )
    uncovered = EncounterFact(
        species_id="alpha",
        location_title="Pallet Town",
        version="HeartGold",
        method=None,
        kind="wild",
    )
    reading = EncounterReading(facts=(*facts, uncovered), counts=EncounterCounts())

    skipped, gaps = find_coverage_effects({"Alpha": reading}, abox, coverage)

    assert skipped == {"wild": 2}
    assert [(g.species_id, g.location, g.version) for g in gaps] == [
        ("alpha", "Vermilion City", "HeartGold")
    ]
    assert find_coverage_effects({"Alpha": reading}, abox, None) == ({}, ())
