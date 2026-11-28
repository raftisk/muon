from pathlib import Path

from rdflib import OWL, RDF, SKOS, URIRef

from muon.ontology.model import load_tbox

ONTOLOGY_DIR = Path(__file__).resolve().parents[3] / "ontology"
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
