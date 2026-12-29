import re
from pathlib import Path

import pytest
from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef

from muon.ontology.model import load_tbox

ONTOLOGY_DIR = Path(__file__).resolve().parents[3] / "ontology"
TERM_TYPES = (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
ENGLISH = "en"
CAMEL_CASE_PATTERN = re.compile(r"[a-z][A-Z]")
CAPITALIZED_WORDS = frozenset({"HP", "PP", "EV", "URL", "Pokédex"})  # allowed in a property label


@pytest.fixture(scope="module")
def tbox() -> Graph:
    return load_tbox(ONTOLOGY_DIR, "pkmn")


@pytest.fixture(scope="module")
def terms(tbox: Graph) -> list[URIRef]:
    return [term for term_type in TERM_TYPES for term in select_terms(tbox, term_type)]


def select_terms(tbox: Graph, term_type: URIRef) -> list[URIRef]:
    return [term for term in tbox.subjects(RDF.type, term_type) if isinstance(term, URIRef)]


def test_every_term_has_1_english_label(tbox: Graph, terms: list[URIRef]) -> None:
    labels = {term: list(tbox.objects(term, RDFS.label)) for term in terms}

    assert terms
    assert [
        str(term)
        for term, found in labels.items()
        if len(found) != 1 or not isinstance(found[0], Literal) or found[0].language != ENGLISH
    ] == []


def test_no_label_is_in_camel_case(tbox: Graph, terms: list[URIRef]) -> None:
    labels = [str(label) for term in terms for label in tbox.objects(term, RDFS.label)]

    assert [label for label in labels if CAMEL_CASE_PATTERN.search(label)] == []


def test_class_labels_are_in_title_case(tbox: Graph) -> None:
    labels = [str(tbox.value(term, RDFS.label)) for term in select_terms(tbox, OWL.Class)]

    assert [label for label in labels if not all(word[0].isupper() for word in label.split())] == []


def test_property_labels_are_lowercase(tbox: Graph) -> None:
    properties = select_terms(tbox, OWL.ObjectProperty) + select_terms(tbox, OWL.DatatypeProperty)
    words = [word for term in properties for word in str(tbox.value(term, RDFS.label)).split()]

    assert [word for word in words if not word.islower() and word not in CAPITALIZED_WORDS] == []


def test_no_comment_is_empty(tbox: Graph) -> None:
    empty = [
        str(term) for term, text in tbox.subject_objects(RDFS.comment) if not str(text).strip()
    ]

    assert empty == []
