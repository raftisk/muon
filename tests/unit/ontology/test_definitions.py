import re
import tomllib
from pathlib import Path

from rdflib import OWL, RDF, SKOS, Literal, URIRef

from muon.ontology.model import load_tbox

REPO_ROOT = Path(__file__).resolve().parents[3]
ONTOLOGY_DIR = REPO_ROOT / "ontology"
GOLD_PATH = REPO_ROOT / "muon" / "universes" / "pkmn" / "gold" / "ability-effect.toml"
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


def test_every_scope_note_is_english_and_names_no_gold_owner() -> None:
    tbox = load_tbox(ONTOLOGY_DIR, "pkmn")
    notes = list(tbox.objects(None, SKOS.scopeNote))
    gold = tomllib.loads(GOLD_PATH.read_text(encoding="utf-8"))
    names = [owner["id"].replace("-", " ") for owner in gold["owner"]]
    pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, names))})\b", re.IGNORECASE)

    assert notes
    assert all(isinstance(note, Literal) and note.language == "en" for note in notes)
    assert [note for note in notes if pattern.search(str(note).replace("-", " "))] == []
