from pathlib import Path

import pytest

from muon.config import DEFAULT_ONTOLOGY_DIR, DEFAULT_UNIVERSES_DIR
from muon.plugins import (
    MANIFEST_FILE_NAME,
    UniverseError,
    UniverseRegistry,
    VersionFields,
    discover_universes,
    read_corrected_records,
    read_extraction_notes,
    read_manifest,
    read_rejected_records,
)
from tests.fixtures.toy_ontology import (
    ALT_UNIVERSE,
    TOY_UNIVERSE,
    add_alt_universe_t_box,
    copy_toy_ontology,
)
from tests.fixtures.toy_plugin import TOY_NAME, TOY_NOTES_TEXT, write_toy_plugin


@pytest.fixture
def ontology_dir(tmp_path: Path) -> Path:
    return copy_toy_ontology(tmp_path / "ontology")


@pytest.fixture
def universes_dir(tmp_path: Path) -> Path:
    path = tmp_path / "universes"
    path.mkdir()
    return path


def test_valid_plugin_is_discovered(universes_dir: Path, ontology_dir: Path) -> None:
    folder = write_toy_plugin(universes_dir)

    registry = discover_universes(universes_dir, ontology_dir)

    plugin = registry.get(TOY_UNIVERSE)
    assert registry.list_prefixes() == (TOY_UNIVERSE,)
    assert plugin.name == TOY_NAME
    assert plugin.notes_path == folder / "notes.md"
    assert plugin.notes_text == TOY_NOTES_TEXT
    assert plugin.ontology_paths[-1] == ontology_dir / "universes" / f"{TOY_UNIVERSE}.ttl"


def test_unknown_prefix_lists_the_known_ones(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir)
    registry = discover_universes(universes_dir, ontology_dir)

    with pytest.raises(UniverseError, match=f"Unknown universe 'nope'; known: {TOY_UNIVERSE}"):
        registry.get("nope")


def test_empty_registry_says_none_is_known() -> None:
    with pytest.raises(UniverseError, match="known: none"):
        UniverseRegistry({}).get("pkmn")


def test_prefix_that_differs_from_the_folder_name_raises(
    universes_dir: Path, ontology_dir: Path
) -> None:
    write_toy_plugin(universes_dir, folder_name="muonalt")

    with pytest.raises(UniverseError, match="differs from the folder name 'muonalt'"):
        discover_universes(universes_dir, ontology_dir)


def test_prefix_that_fails_the_pattern_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, prefix="Bad-Prefix")

    with pytest.raises(UniverseError, match="Invalid prefix 'Bad-Prefix'"):
        discover_universes(universes_dir, ontology_dir)


def test_extra_manifest_key_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, description="not allowed")

    with pytest.raises(UniverseError, match="description"):
        discover_universes(universes_dir, ontology_dir)


def test_missing_notes_file_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, notes="missing.md")

    with pytest.raises(UniverseError, match="Missing notes file .*missing.md"):
        discover_universes(universes_dir, ontology_dir)


def test_notes_path_outside_the_folder_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, notes="../outside.md")

    with pytest.raises(UniverseError, match="leaves the plugin folder"):
        discover_universes(universes_dir, ontology_dir)


def test_evals_is_optional_and_resolved_against_the_folder(
    universes_dir: Path, ontology_dir: Path
) -> None:
    add_alt_universe_t_box(ontology_dir)
    write_toy_plugin(universes_dir)
    folder = write_toy_plugin(
        universes_dir,
        prefix=ALT_UNIVERSE,
        evals={"general": "evals/general.toml", "extra-set": "extra.toml"},
    )
    (folder / "evals").mkdir()
    (folder / "evals" / "general.toml").write_text("", encoding="utf-8")
    (folder / "extra.toml").write_text("", encoding="utf-8")

    registry = discover_universes(universes_dir, ontology_dir)

    assert registry.get(TOY_UNIVERSE).eval_paths == {}
    assert registry.get(ALT_UNIVERSE).eval_paths == {
        "general": folder / "evals" / "general.toml",
        "extra-set": folder / "extra.toml",
    }


@pytest.mark.parametrize("set_name", ["General", "1st", "has_underscore", ""])
def test_a_bad_eval_set_name_raises(universes_dir: Path, ontology_dir: Path, set_name: str) -> None:
    write_toy_plugin(universes_dir, evals={set_name: "evals.toml"})

    with pytest.raises(UniverseError, match="eval set name"):
        discover_universes(universes_dir, ontology_dir)


def test_missing_evals_file_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, evals={"general": "missing.toml"})

    with pytest.raises(UniverseError, match="Missing evals file .*missing.toml"):
        discover_universes(universes_dir, ontology_dir)


def test_evals_path_outside_the_folder_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, evals={"general": "../outside.toml"})

    with pytest.raises(UniverseError, match="Evals path .*leaves the plugin folder"):
        discover_universes(universes_dir, ontology_dir)


def test_missing_t_box_raises(universes_dir: Path, ontology_dir: Path) -> None:
    (ontology_dir / "universes" / f"{TOY_UNIVERSE}.ttl").unlink()
    write_toy_plugin(universes_dir)

    with pytest.raises(UniverseError, match="no usable T-Box"):
        discover_universes(universes_dir, ontology_dir)


def test_folder_without_manifest_raises(universes_dir: Path, ontology_dir: Path) -> None:
    (universes_dir / "empty").mkdir()

    with pytest.raises(UniverseError, match=f"empty has no {MANIFEST_FILE_NAME}"):
        discover_universes(universes_dir, ontology_dir)


def test_pycache_hidden_folders_and_plain_files_are_skipped(
    universes_dir: Path, ontology_dir: Path
) -> None:
    write_toy_plugin(universes_dir)
    (universes_dir / "__pycache__").mkdir()
    (universes_dir / ".hidden").mkdir()
    (universes_dir / "__init__.py").write_text("")

    registry = discover_universes(universes_dir, ontology_dir)

    assert registry.list_prefixes() == (TOY_UNIVERSE,)


def test_invalid_toml_names_the_file(universes_dir: Path, ontology_dir: Path) -> None:
    folder = write_toy_plugin(universes_dir)
    (folder / MANIFEST_FILE_NAME).write_text("prefix = ", encoding="utf-8")

    with pytest.raises(UniverseError, match="Invalid TOML in .*universe.toml"):
        discover_universes(universes_dir, ontology_dir)


def test_missing_universes_folder_raises(tmp_path: Path, ontology_dir: Path) -> None:
    with pytest.raises(UniverseError, match="does not exist"):
        discover_universes(tmp_path / "nowhere", ontology_dir)


def test_attribution_is_optional_and_read(universes_dir: Path, ontology_dir: Path) -> None:
    add_alt_universe_t_box(ontology_dir)
    write_toy_plugin(universes_dir)
    write_toy_plugin(universes_dir, prefix=ALT_UNIVERSE, attribution="Credit line")

    registry = discover_universes(universes_dir, ontology_dir)

    assert registry.get(TOY_UNIVERSE).manifest.attribution is None
    assert registry.get(ALT_UNIVERSE).manifest.attribution == "Credit line"


@pytest.mark.parametrize("field", ["namespace", "shapes_namespace"])
def test_namespace_without_a_terminator_raises(
    universes_dir: Path, ontology_dir: Path, field: str
) -> None:
    write_toy_plugin(universes_dir, **{field: "https://w3id.org/muon/muontoy"})

    with pytest.raises(UniverseError, match="must end with"):
        discover_universes(universes_dir, ontology_dir)


def test_projection_defaults_to_empty(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir)

    registry = discover_universes(universes_dir, ontology_dir)

    assert registry.get(TOY_UNIVERSE).manifest.projection == ()


def test_pkmn_plugin_loads_its_namespaces_and_projection() -> None:
    manifest = discover_universes(DEFAULT_UNIVERSES_DIR, DEFAULT_ONTOLOGY_DIR).get("pkmn").manifest

    assert manifest.namespace == "https://w3id.org/muon/pkmn#"
    assert manifest.shapes_namespace == "https://w3id.org/muon/pkmn-shapes#"
    assert len(manifest.projection) == 1
    entry = manifest.projection[0]
    assert (entry.property, entry.edge_property) == ("hasType", "slot")
    assert entry.values == {"1": "primaryType", "2": "secondaryType"}


def test_key_classes_default_to_empty(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir)

    registry = discover_universes(universes_dir, ontology_dir)

    assert registry.get(TOY_UNIVERSE).manifest.key_classes == ()


def test_key_classes_are_read(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, key_classes=["ToyGadget"])

    registry = discover_universes(universes_dir, ontology_dir)

    assert registry.get(TOY_UNIVERSE).manifest.key_classes == ("ToyGadget",)


@pytest.mark.parametrize("name", ["toyGadget", "Toy Gadget", "Toy-Gadget", ""])
def test_key_class_that_fails_the_pattern_raises(
    universes_dir: Path, ontology_dir: Path, name: str
) -> None:
    write_toy_plugin(universes_dir, key_classes=[name])

    with pytest.raises(UniverseError, match="does not match"):
        discover_universes(universes_dir, ontology_dir)


def test_repeated_key_class_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, key_classes=["ToyGadget", "ToyGadget"])

    with pytest.raises(UniverseError, match="repeat: ToyGadget"):
        discover_universes(universes_dir, ontology_dir)


@pytest.mark.parametrize(
    ("line", "cause"),
    [
        ('skip_name_lookup = ["toyGadget"]', "does not match"),
        ('skip_name_lookup = ["ToyGadget", "ToyGadget"]', "repeat: ToyGadget"),
    ],
)
def test_a_bad_skipped_class_raises(
    universes_dir: Path, ontology_dir: Path, line: str, cause: str
) -> None:
    folder = write_toy_plugin(universes_dir)
    manifest = folder / MANIFEST_FILE_NAME
    manifest.write_text(f"{line}\n{manifest.read_text(encoding='utf-8')}", encoding="utf-8")

    with pytest.raises(UniverseError, match=cause):
        discover_universes(universes_dir, ontology_dir)


def test_pkmn_plugin_keeps_its_effects_out_of_the_name_lookup() -> None:
    manifest = discover_universes(DEFAULT_UNIVERSES_DIR, DEFAULT_ONTOLOGY_DIR).get("pkmn").manifest

    assert manifest.skip_name_lookup == ("AbilityEffect", "MoveEffect", "ItemEffect")


def test_pkmn_plugin_names_its_key_classes() -> None:
    manifest = discover_universes(DEFAULT_UNIVERSES_DIR, DEFAULT_ONTOLOGY_DIR).get("pkmn").manifest

    assert manifest.key_classes == ("Item", "Location")


def test_artifact_properties_are_read_from_the_manifest(
    universes_dir: Path, ontology_dir: Path
) -> None:
    write_toy_plugin(universes_dir, extra_toml='[artifact.properties]\nToyWidget = ["serial"]')

    plugin = discover_universes(universes_dir, ontology_dir).get(TOY_UNIVERSE)

    assert plugin.manifest.artifact.properties == {"ToyWidget": ("serial",)}


def test_no_artifact_table_gives_an_empty_mapping(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir)

    plugin = discover_universes(universes_dir, ontology_dir).get(TOY_UNIVERSE)

    assert plugin.manifest.artifact.properties == {}


def test_a_lowercase_artifact_class_name_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, extra_toml='[artifact.properties]\ntoyWidget = ["serial"]')

    with pytest.raises(UniverseError, match="artifact class 'toyWidget'"):
        discover_universes(universes_dir, ontology_dir)


def test_a_repeated_artifact_property_raises(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(
        universes_dir, extra_toml='[artifact.properties]\nToyWidget = ["serial", "serial"]'
    )

    with pytest.raises(UniverseError, match="'ToyWidget' repeat: serial"):
        discover_universes(universes_dir, ontology_dir)


EXTRACTION_TOML = """
[[extraction]]
name = "gadget-part"
source = "wiki"
pages = "gadget"
sections = ["Parts"]
link = "pairsWith"

[extraction.classes]
ToyWidget = ["weight"]
"""


def test_extraction_entries_are_read(universes_dir: Path, ontology_dir: Path) -> None:
    write_toy_plugin(universes_dir, extra_toml=EXTRACTION_TOML)

    manifest = discover_universes(universes_dir, ontology_dir).get(TOY_UNIVERSE).manifest

    (entry,) = manifest.extraction
    assert entry.name == "gadget-part"
    assert entry.classes == {"ToyWidget": ("weight",)}
    assert (entry.skip_sections, entry.inherit, entry.versions) == ((), (), None)


def test_the_versions_of_an_entry_are_read(universes_dir: Path, ontology_dir: Path) -> None:
    toml = EXTRACTION_TOML.replace(
        'link = "pairsWith"', 'link = "pairsWith"\nversions = { field = "heldIn", since = "since" }'
    )
    write_toy_plugin(universes_dir, extra_toml=toml)

    manifest = discover_universes(universes_dir, ontology_dir).get(TOY_UNIVERSE).manifest

    (entry,) = manifest.extraction
    assert entry.versions == VersionFields(field="heldIn", since="since")


@pytest.mark.parametrize(
    ("toml", "cause"),
    [
        (EXTRACTION_TOML + EXTRACTION_TOML, "extraction names repeat: gadget-part"),
        (EXTRACTION_TOML.replace("gadget-part", "Gadget Part"), "extraction name"),
        (EXTRACTION_TOML.replace("ToyWidget", "toyWidget"), "extraction class"),
        (EXTRACTION_TOML.replace('["weight"]', "[]"), "has no field"),
        (EXTRACTION_TOML.replace('["weight"]', '["weight", "weight"]'), "repeat: weight"),
        (EXTRACTION_TOML.replace('["Parts"]', "[]"), "sections"),
        (EXTRACTION_TOML.replace('ToyWidget = ["weight"]', ""), "classes"),
        (EXTRACTION_TOML.replace("link =", "extra = 1\nlink ="), "extra"),
        (EXTRACTION_TOML.replace("link =", 'skip_unknown = ["gear"]\nlink ='), "no class lists"),
        (
            EXTRACTION_TOML.replace("link =", 'skip_unknown = ["weight", "weight"]\nlink ='),
            "repeat: weight",
        ),
        (
            EXTRACTION_TOML.replace("link =", 'detail_fields = ["gear"]\nlink ='),
            "detail fields that no class lists: gear",
        ),
        (
            EXTRACTION_TOML.replace("link =", 'detail_fields = ["weight", "weight"]\nlink ='),
            "repeat: weight",
        ),
        (EXTRACTION_TOML + '[extraction.edge_values]\ngear = { sort = ["a"] }', "no class lists"),
        (EXTRACTION_TOML + "[extraction.edge_values]\nweight = {}", "is empty"),
        (EXTRACTION_TOML + "[extraction.edge_values]\nweight = { sort = [] }", "has no value"),
        (
            EXTRACTION_TOML + '[extraction.edge_values]\nweight = { sort = ["a", "a"] }',
            "repeat: a",
        ),
    ],
)
def test_a_bad_extraction_entry_raises(
    universes_dir: Path, ontology_dir: Path, toml: str, cause: str
) -> None:
    write_toy_plugin(universes_dir, extra_toml=toml)

    with pytest.raises(UniverseError, match=cause):
        discover_universes(universes_dir, ontology_dir)


EXTRACTION_NOTES_TOML = """
[notes]
weight = "In grams."

[class_notes.ToyWidget]
weight = "Without the box."
"""


def write_extraction_notes(universes_dir: Path, text: str) -> Path:
    folder = write_toy_plugin(universes_dir, extraction_notes="extraction.toml")
    (folder / "extraction.toml").write_text(text, encoding="utf-8")
    return folder


def test_shared_and_class_notes_are_read(universes_dir: Path) -> None:
    folder = write_extraction_notes(universes_dir, EXTRACTION_NOTES_TOML)

    notes = read_extraction_notes(folder, read_manifest(folder))

    assert notes.notes == {"weight": "In grams."}
    assert notes.class_notes == {"ToyWidget": {"weight": "Without the box."}}


def test_a_plugin_with_no_notes_file_has_no_extraction_note(universes_dir: Path) -> None:
    folder = write_toy_plugin(universes_dir)

    notes = read_extraction_notes(folder, read_manifest(folder))

    assert (notes.notes, notes.class_notes) == ({}, {})


def test_a_class_note_outside_a_class_table_raises(universes_dir: Path) -> None:
    text = EXTRACTION_NOTES_TOML.replace("[class_notes.ToyWidget]", "[class_notes]")
    folder = write_extraction_notes(universes_dir, text)

    with pytest.raises(UniverseError, match="Invalid extraction notes .*extraction.toml"):
        read_extraction_notes(folder, read_manifest(folder))


REJECTED_TOML = """
[[record]]
id = "gadget-1:0a1b2c3d"
reason = "The text states the opposite."
"""


def write_rejected(folder: Path, text: str) -> Path:
    path = folder / "rejected" / "gadget-part.toml"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_rejected_records_are_read_by_id(tmp_path: Path) -> None:
    write_rejected(tmp_path, REJECTED_TOML)

    records = read_rejected_records(tmp_path, "gadget-part")

    assert records == {"gadget-1:0a1b2c3d": "The text states the opposite."}


def test_no_rejected_file_means_no_rejected_record(tmp_path: Path) -> None:
    assert read_rejected_records(tmp_path, "gadget-part") == {}


@pytest.mark.parametrize(
    ("text", "cause"),
    [
        (REJECTED_TOML.replace('reason = "The text states the opposite."', ""), "reason"),
        (REJECTED_TOML.replace("The text states the opposite.", " "), "reason"),
        (REJECTED_TOML.replace("gadget-1:0a1b2c3d", ""), "id"),
        (REJECTED_TOML + REJECTED_TOML, "record ids repeat: gadget-1:0a1b2c3d"),
        ("not toml [", "Invalid TOML"),
    ],
)
def test_a_bad_rejected_file_raises_with_its_path(tmp_path: Path, text: str, cause: str) -> None:
    path = write_rejected(tmp_path, text)

    with pytest.raises(UniverseError, match=cause) as raised:
        read_rejected_records(tmp_path, "gadget-part")

    assert str(path) in str(raised.value)


CORRECTED_TOML = """
[[record]]
key = "gadget-1"
class = "ToyWidget"
reason = "The text names a later version."

[record.fields]
quote = "since version 2"
wheelCount = 4
"""


def write_corrected(folder: Path, text: str) -> Path:
    path = folder / "corrected" / "gadget-part.toml"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_corrected_records_are_read_with_their_fields(tmp_path: Path) -> None:
    write_corrected(tmp_path, CORRECTED_TOML)

    (record,) = read_corrected_records(tmp_path, "gadget-part")

    assert (record.key, record.class_name) == ("gadget-1", "ToyWidget")
    assert record.fields == {"quote": "since version 2", "wheelCount": 4}


def test_no_corrected_file_means_no_corrected_record(tmp_path: Path) -> None:
    assert read_corrected_records(tmp_path, "gadget-part") == ()


@pytest.mark.parametrize(
    ("text", "cause"),
    [
        (CORRECTED_TOML.replace('reason = "The text names a later version."', ""), "reason"),
        (CORRECTED_TOML.replace('key = "gadget-1"', ""), "key"),
        ("not toml [", "Invalid TOML"),
    ],
)
def test_a_bad_corrected_file_raises_with_its_path(tmp_path: Path, text: str, cause: str) -> None:
    path = write_corrected(tmp_path, text)

    with pytest.raises(UniverseError, match=cause) as raised:
        read_corrected_records(tmp_path, "gadget-part")

    assert str(path) in str(raised.value)
