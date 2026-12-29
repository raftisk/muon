import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from rdflib import OWL, RDF, RDFS, Graph, URIRef

from muon.ontology.model import CORE_NAMESPACE
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology
from widoco import build

TOY_VERSION = "1.2.0"
TOY_IRI = f"https://w3id.org/muon/{TOY_UNIVERSE}"
TOY_TITLE = "Toys & <games>"
TOY_HEADER = f"""<{TOY_IRI}> a owl:Ontology ;
    <http://purl.org/dc/terms/title> "{TOY_TITLE}"@en ;
    <http://purl.org/dc/terms/description> "A toy universe."@en ;
    <http://purl.org/dc/terms/creator> "A. Toymaker" ;
    <http://purl.org/dc/terms/created> "2026-01-01"^^xsd:date ;
    <http://purl.org/dc/terms/modified> "2026-01-02"^^xsd:date ;
    <http://purl.org/dc/terms/license> <https://creativecommons.org/licenses/by/4.0/> ;
    owl:versionInfo "{TOY_VERSION}" ;
    owl:versionIRI <{TOY_IRI}/{TOY_VERSION}> ;
    <http://purl.org/vocab/vann/preferredNamespacePrefix> "{TOY_UNIVERSE}" ;
    <http://purl.org/vocab/vann/preferredNamespaceUri> "{TOY_IRI}#" ;
    <http://purl.org/ontology/bibo/status> <http://purl.org/ontology/bibo/status/draft> ;
"""
JAR = Path("widoco.jar")
WIDOCO_LOG = "log of the tool"


def edit_toy(ontology_dir: Path, old: str, new: str) -> None:
    path = ontology_dir / "universes" / f"{TOY_UNIVERSE}.ttl"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


@pytest.fixture
def ontology_dir(tmp_path: Path) -> Path:
    """The real core and the toy universe with a full header and a shapes file."""
    copied = copy_toy_ontology(tmp_path / "ontology")
    edit_toy(copied, f"<{TOY_IRI}> a owl:Ontology ;\n", TOY_HEADER)
    shapes = (copied / "universes" / f"{TOY_UNIVERSE}.ttl").read_text(encoding="utf-8")
    (copied / "shapes").mkdir()
    (copied / "shapes" / f"{TOY_UNIVERSE}.shacl.ttl").write_text(shapes, encoding="utf-8")
    return copied


def write_widoco_files(source: Path, target: Path) -> None:
    for name in build.WIDOCO_OUTPUT_FILES:
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{name} of {source.stem}{build.DOWNLOAD_FIELD}", encoding="utf-8")
    shutil.copyfile(source, target / "ontology.ttl")


@pytest.fixture
def commands(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the WIDOCO process with one that writes its files. Returns the commands run."""
    recorded: list[list[str]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(command)
        source = Path(command[command.index("-ontFile") + 1])
        write_widoco_files(source, Path(command[command.index("-outFolder") + 1]))
        return subprocess.CompletedProcess(command, 0, stdout=WIDOCO_LOG)

    monkeypatch.setattr(subprocess, "run", run)
    return recorded


def list_files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_the_core_comes_first_and_then_each_universe(ontology_dir: Path) -> None:
    pages = build.list_pages(ontology_dir)

    assert [page.slug for page in pages] == ["core", TOY_UNIVERSE]
    assert (pages[1].title, pages[1].version) == (TOY_TITLE, TOY_VERSION)


def test_a_page_holds_the_individuals_and_not_the_core(ontology_dir: Path) -> None:
    graph = build.build_page_graph(ontology_dir, TOY_UNIVERSE)

    assert (URIRef(f"{TOY_IRI}#red"), RDF.type, URIRef(f"{TOY_IRI}#ToyColor")) in graph
    assert (URIRef("https://w3id.org/muon/core#Object"), RDF.type, OWL.Class) not in graph


def test_every_term_is_defined_by_its_ontology(ontology_dir: Path) -> None:
    graph = build.build_page_graph(ontology_dir, TOY_UNIVERSE)

    defined = dict(graph.subject_objects(RDFS.isDefinedBy))
    assert {str(term).removeprefix(f"{TOY_IRI}#") for term in defined} >= {"ToyGadget", "red"}
    assert all(str(term).startswith(f"{TOY_IRI}#") for term in defined)
    assert set(defined.values()) == {URIRef(TOY_IRI)}


def test_an_empty_graph_lacks_every_header_field() -> None:
    assert build.check_header(Graph()) == tuple(build.HEADER_FIELDS)


def test_a_missing_header_field_stops_the_build_before_widoco(
    ontology_dir: Path, tmp_path: Path, commands: list[list[str]]
) -> None:
    edit_toy(ontology_dir, f'"{TOY_VERSION}"', '" "')

    with pytest.raises(build.SiteBuildError, match=f"^{TOY_UNIVERSE}: .* owl:versionInfo$"):
        build.build_site(ontology_dir, JAR, tmp_path / "site")
    assert commands == []


def test_a_shapes_file_needs_a_full_header(ontology_dir: Path) -> None:
    path = ontology_dir / "shapes" / f"{TOY_UNIVERSE}.shacl.ttl"
    path.write_text("@prefix : <urn:x#> .\n:a :b :c .\n", encoding="utf-8")

    with pytest.raises(build.SiteBuildError, match=f"^{TOY_UNIVERSE}-shapes: "):
        build.list_shapes(ontology_dir)


def test_a_broken_ttl_is_named(ontology_dir: Path) -> None:
    edit_toy(ontology_dir, "@prefix owl:", "@prefix owl")

    with pytest.raises(build.SiteBuildError, match=f"{TOY_UNIVERSE}.ttl"):
        build.list_pages(ontology_dir)


def test_the_landing_page_links_every_ontology(ontology_dir: Path) -> None:
    html = build.render_landing_page(build.list_pages(ontology_dir))

    assert '<a href="core/">' in html
    assert f'<a href="{TOY_UNIVERSE}/">Toys &amp; &lt;games&gt;</a>, version {TOY_VERSION}' in html
    assert "unofficial fan project" in html
    assert "<script" not in html


def test_run_widoco_copies_its_index(tmp_path: Path, commands: list[list[str]]) -> None:
    source = tmp_path / "toy.ttl"
    source.write_text("", encoding="utf-8")

    build.run_widoco(JAR, source, tmp_path / "page")

    assert (tmp_path / "page" / "index.html").read_text().startswith("index-en.html of toy")
    assert commands[0][:3] == ["java", "-jar", str(JAR)]
    assert commands[0][-len(build.WIDOCO_FLAGS) :] == list(build.WIDOCO_FLAGS)


def test_a_universe_is_built_with_the_core_page(
    ontology_dir: Path, tmp_path: Path, commands: list[list[str]]
) -> None:
    build.build_site(ontology_dir, JAR, tmp_path / "site")

    core, universe = commands
    assert build.IMPORT_FLAG not in core
    import_dir = universe[universe.index(build.IMPORT_FLAG) + 1]
    assert import_dir == core[core.index("-outFolder") + 1]


@pytest.mark.usefixtures("commands")
def test_an_ignored_import_stops_the_build(
    ontology_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = subprocess.run

    def run_without_core(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        completed: subprocess.CompletedProcess[str] = run(command, **options)
        if build.IMPORT_FLAG in command:
            path = Path(command[command.index("-outFolder") + 1]) / "ontology.ttl"
            graph = Graph().parse(path)
            graph.add((URIRef(f"{CORE_NAMESPACE}partOf"), RDF.type, OWL.AnnotationProperty))
            graph.serialize(path, format="turtle")
        return completed

    monkeypatch.setattr(subprocess, "run", run_without_core)

    with pytest.raises(build.SiteBuildError, match=f"^{TOY_UNIVERSE}: .* the core .*#partOf$"):
        build.build_site(ontology_dir, JAR, tmp_path / "site")


@pytest.mark.usefixtures("commands")
def test_both_index_files_show_the_prefix(ontology_dir: Path, tmp_path: Path) -> None:
    build.build_site(ontology_dir, JAR, tmp_path / "site")

    for name in ("index.html", "index-en.html"):
        text = (tmp_path / "site" / TOY_UNIVERSE / name).read_text(encoding="utf-8")
        assert f"<dt>Preferred prefix:</dt>\n<dd>{TOY_UNIVERSE}</dd>" in text


def test_a_page_with_no_place_for_the_prefix_is_an_error(
    ontology_dir: Path, tmp_path: Path
) -> None:
    page = build.build_page(ontology_dir, TOY_UNIVERSE)
    (tmp_path / "index-en.html").write_text("<dl></dl>", encoding="utf-8")

    with pytest.raises(build.SiteBuildError, match=f"^{TOY_UNIVERSE}: index-en.html"):
        build.add_prefix(tmp_path, page)


@pytest.mark.parametrize(("code", "cause"), [(1, "exited with code 1"), (0, "wrote no index-en")])
def test_a_failed_widoco_run_shows_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, cause: str
) -> None:
    completed = subprocess.CompletedProcess([], code, stdout=WIDOCO_LOG)
    monkeypatch.setattr(subprocess, "run", lambda *arguments, **options: completed)

    with pytest.raises(build.SiteBuildError, match=f"^toy: WIDOCO {cause}") as raised:
        build.run_widoco(JAR, tmp_path / "toy.ttl", tmp_path / "page")
    assert WIDOCO_LOG in str(raised.value)


def test_a_missing_java_is_a_build_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(build.SiteBuildError, match="^toy: cannot run WIDOCO"):
        build.run_widoco(JAR, tmp_path / "toy.ttl", tmp_path / "page")


@pytest.mark.usefixtures("commands")
def test_the_site_layout(ontology_dir: Path, tmp_path: Path) -> None:
    site = tmp_path / "site"
    (site / TOY_UNIVERSE).mkdir(parents=True)
    (site / TOY_UNIVERSE / "stale.html").touch()

    build.build_site(ontology_dir, JAR, site)

    files = list_files(site)
    assert {
        "index.html",
        "core/index.html",
        f"{TOY_UNIVERSE}/index.html",
        f"{TOY_UNIVERSE}/{TOY_VERSION}/index.html",
        f"{TOY_UNIVERSE}/{TOY_VERSION}/ontology.ttl",
        f"{TOY_UNIVERSE}-shapes/ontology.ttl",
    } <= files.keys()
    assert f"{TOY_UNIVERSE}/stale.html" not in files


@pytest.mark.usefixtures("commands")
def test_a_new_version_keeps_the_old_one(ontology_dir: Path, tmp_path: Path) -> None:
    site, published = tmp_path / "site", tmp_path / "published"
    build.build_site(ontology_dir, JAR, site)
    build.add_to_published(site, published)
    (published / ".nojekyll").touch()
    (published / TOY_UNIVERSE / "stale.html").touch()
    first = list_files(published / TOY_UNIVERSE / TOY_VERSION)

    edit_toy(ontology_dir, TOY_VERSION, "1.3.0")
    edit_toy(ontology_dir, "A small device", "A tiny device")
    build.build_site(ontology_dir, JAR, site)
    build.add_to_published(site, published)

    assert list_files(published / TOY_UNIVERSE / TOY_VERSION) == first
    assert (published / TOY_UNIVERSE / "1.3.0" / "ontology.ttl").is_file()
    assert "A tiny device" in (published / TOY_UNIVERSE / "ontology.ttl").read_text()
    assert not (published / TOY_UNIVERSE / "stale.html").exists()
    assert (published / ".nojekyll").is_file()


@pytest.mark.usefixtures("commands")
def test_a_published_version_never_changes(ontology_dir: Path, tmp_path: Path) -> None:
    site, published = tmp_path / "site", tmp_path / "published"
    build.build_site(ontology_dir, JAR, site)
    build.add_to_published(site, published)
    frozen = published / TOY_UNIVERSE / TOY_VERSION / "index.html"
    frozen.write_text("first build", encoding="utf-8")

    build.add_to_published(site, published)

    assert frozen.read_text() == "first build"


@pytest.mark.usefixtures("commands")
def test_other_content_under_a_published_version_copies_nothing(
    ontology_dir: Path, tmp_path: Path
) -> None:
    site, published = tmp_path / "site", tmp_path / "published"
    build.build_site(ontology_dir, JAR, site)
    build.add_to_published(site, published)
    before = list_files(published)
    edit_toy(ontology_dir, "A small device", "A tiny device")
    build.build_site(ontology_dir, JAR, site)

    with pytest.raises(build.VersionConflictError, match=f"^{TOY_UNIVERSE}: version {TOY_VERSION}"):
        build.add_to_published(site, published)
    assert list_files(published) == before
