import re
import tomllib
from pathlib import Path

import pytest
from rdflib import OWL, RDF, SKOS, URIRef

from muon.ontology.model import load_tbox
from muon.plugins import read_extraction_notes, read_manifest

REPO_ROOT = Path(__file__).resolve().parents[3]
ONTOLOGY_DIR = REPO_ROOT / "ontology"
PLUGIN_DIR = REPO_ROOT / "muon" / "universes" / "pkmn"
TERM_TYPES = (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)


def test_every_term_has_a_definition() -> None:
    tbox = load_tbox(ONTOLOGY_DIR, "pkmn")
    terms = {
        term
        for term_type in TERM_TYPES
        for term in tbox.subjects(RDF.type, term_type)
        if isinstance(term, URIRef)
    }

    undefined = sorted(str(term) for term in terms if tbox.value(term, SKOS.definition) is None)

    assert undefined == []


def read_shown_notes(entry_name: str) -> list[str]:
    """Return the notes that the prompt of a pkmn entry shows."""
    manifest = read_manifest(PLUGIN_DIR)
    notes = read_extraction_notes(PLUGIN_DIR, manifest)
    (entry,) = (entry for entry in manifest.extraction if entry.name == entry_name)
    edge_properties = {name for values in entry.edge_values.values() for name in values}
    return [
        note
        for class_name, fields in entry.classes.items()
        for term, note in {**notes.notes, **notes.class_notes.get(class_name, {})}.items()
        if term in {class_name, *fields, *edge_properties}
    ]


@pytest.mark.parametrize("entry_name", ["ability-effect", "move-effect"])
def test_no_extraction_note_names_a_gold_owner(entry_name: str) -> None:
    notes = read_shown_notes(entry_name)
    gold_path = PLUGIN_DIR / "gold" / f"{entry_name}.toml"
    gold = tomllib.loads(gold_path.read_text(encoding="utf-8"))
    names = [owner["id"].replace("-", " ") for owner in gold["owner"]]
    pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, names))})\b", re.IGNORECASE)

    assert notes
    assert [note for note in notes if pattern.search(note.replace("-", " "))] == []
