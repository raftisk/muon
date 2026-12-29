import re
import tomllib
from pathlib import Path

from rdflib import OWL, RDF, SKOS, URIRef

from muon.ontology.model import load_tbox

REPO_ROOT = Path(__file__).resolve().parents[3]
ONTOLOGY_DIR = REPO_ROOT / "ontology"
GOLD_PATH = REPO_ROOT / "muon" / "universes" / "pkmn" / "gold" / "ability-effect.toml"
NOTES_PATH = REPO_ROOT / "muon" / "universes" / "pkmn" / "extraction_notes.toml"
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


def test_no_extraction_note_names_a_gold_owner() -> None:
    notes = list(tomllib.loads(NOTES_PATH.read_text(encoding="utf-8"))["notes"].values())
    gold = tomllib.loads(GOLD_PATH.read_text(encoding="utf-8"))
    names = [owner["id"].replace("-", " ") for owner in gold["owner"]]
    pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, names))})\b", re.IGNORECASE)

    assert notes
    assert [note for note in notes if pattern.search(note.replace("-", " "))] == []
