"""Builds the documentation site of the ontologies with WIDOCO, a Java command line tool.

Map: `list_pages` reads the core and every universe and stops at a header that lacks a
field. `build_site` writes 1 page per ontology with `write_page`, its frozen version folder,
the shapes and the landing page. A universe page is built with the core that WIDOCO wrote
before it, so it does not depend on what `https://w3id.org` serves. `add_to_published` merges
a built site into the published one, where a version folder never changes.
"""

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, VANN
from rdflib.plugins.parsers.notation3 import BadSyntax

from muon.config import PROJECT_ROOT
from muon.ingestion.seed import INDIVIDUALS_DIR_NAME
from muon.ontology.model import (
    CORE_DIR_NAME,
    CORE_NAMESPACE,
    FRAGMENT_SEPARATOR,
    TTL_SUFFIX,
    TURTLE_FORMAT,
    UNIVERSES_DIR_NAME,
)

BIBO = Namespace("http://purl.org/ontology/bibo/")
HEADER_FIELDS = {
    "dcterms:title": DCTERMS.title,
    "dcterms:description": DCTERMS.description,
    "dcterms:creator": DCTERMS.creator,
    "dcterms:created": DCTERMS.created,
    "dcterms:modified": DCTERMS.modified,
    "dcterms:license": DCTERMS.license,
    "owl:versionInfo": OWL.versionInfo,
    "owl:versionIRI": OWL.versionIRI,
    "vann:preferredNamespacePrefix": VANN.preferredNamespacePrefix,
    "vann:preferredNamespaceUri": VANN.preferredNamespaceUri,
    "bibo:status": BIBO.status,
}
SHAPES_DIR_NAME = "shapes"
SHAPES_FILE_SUFFIX = ".shacl.ttl"
SHAPES_SLUG_SUFFIX = "-shapes"
ONTOLOGY_FILE_NAME = "ontology.ttl"
INDEX_FILE_NAME = "index.html"
WIDOCO_INDEX_FILE_NAME = "index-en.html"
# WIDOCO only logs a failed diagram or serialization, so their files are checked.
WIDOCO_OUTPUT_FILES = (
    WIDOCO_INDEX_FILE_NAME,
    ONTOLOGY_FILE_NAME,
    "ontology.owl",
    "ontology.jsonld",
    "ontology.nt",
    "webvowl/index.html",
    "webvowl/data/ontology.json",
)
WIDOCO_FLAGS = (
    "-getOntologyMetadata",
    "-uniteSections",
    "-webVowl",
    "-noPlaceHolderText",
    "-rewriteAll",
    "-lang",
    "en",
)
IMPORT_FLAG = "-import"
# The field of the page header that the prefix is written before.
DOWNLOAD_FIELD = "<dt>Download serialization:</dt>"
VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d+")
TEMPLATES_DIR = Path(__file__).parent / "templates"
LANDING_TEMPLATE = "landing.html"
DEFAULT_ONTOLOGY_DIR = PROJECT_ROOT / "ontology"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dist" / "ontology-site"


class SiteBuildError(Exception):
    """The site cannot be built. The message names the ontology and the cause."""


class VersionConflictError(SiteBuildError):
    """A published version holds other content than the new build of the same version."""


@dataclass(frozen=True)
class OntologyPage:
    """1 ontology with a page of its own. `graph` is what the page shows."""

    slug: str
    title: str
    version: str
    prefix: str
    graph: Graph


def list_pages(ontology_dir: Path) -> tuple[OntologyPage, ...]:
    """Return the core, then each universe in name order.

    Raises `SiteBuildError` for a header that lacks a field.
    """
    universe_paths = sorted((ontology_dir / UNIVERSES_DIR_NAME).glob(f"*{TTL_SUFFIX}"))
    slugs = (CORE_DIR_NAME, *(path.stem for path in universe_paths))
    return tuple(build_page(ontology_dir, slug) for slug in slugs)


def build_page(ontology_dir: Path, slug: str) -> OntologyPage:
    graph = build_page_graph(ontology_dir, slug)
    require_header(graph, slug)
    ontology = find_ontology(graph)
    return OntologyPage(
        slug=slug,
        title=str(graph.value(ontology, DCTERMS.title)),
        version=str(graph.value(ontology, OWL.versionInfo)),
        prefix=str(graph.value(ontology, VANN.preferredNamespacePrefix)),
        graph=graph,
    )


def build_page_graph(ontology_dir: Path, slug: str) -> Graph:
    """Return the T-Box of `slug` with its individuals, and `rdfs:isDefinedBy` on each term.

    The core is not merged into a universe, since it has a page of its own.
    """
    individuals_path = ontology_dir / INDIVIDUALS_DIR_NAME / f"{slug}{TTL_SUFFIX}"
    paths = list_tbox_paths(ontology_dir, slug)
    if individuals_path.is_file():
        paths = (*paths, individuals_path)
    graph = parse_ttl_files(paths)
    ontology = find_ontology(graph)
    if ontology is None:
        raise SiteBuildError(f"{slug}: no owl:Ontology in {', '.join(map(str, paths))}")
    namespace = f"{ontology}{FRAGMENT_SEPARATOR}"
    terms = {
        subject
        for subject in graph.subjects()
        if isinstance(subject, URIRef) and subject.startswith(namespace)
    }
    for term in terms:
        graph.add((term, RDFS.isDefinedBy, ontology))
    return graph


def list_tbox_paths(ontology_dir: Path, slug: str) -> tuple[Path, ...]:
    if slug == CORE_DIR_NAME:
        return tuple(sorted((ontology_dir / CORE_DIR_NAME).glob(f"*{TTL_SUFFIX}")))
    return (ontology_dir / UNIVERSES_DIR_NAME / f"{slug}{TTL_SUFFIX}",)


def parse_ttl_files(paths: Sequence[Path]) -> Graph:
    graph = Graph()
    for path in paths:
        try:
            graph.parse(path, format=TURTLE_FORMAT)
        except (OSError, BadSyntax) as error:
            raise SiteBuildError(f"Failed to parse {path}: {error}") from error
    return graph


def find_ontology(graph: Graph) -> URIRef | None:
    node = graph.value(predicate=RDF.type, object=OWL.Ontology)
    return node if isinstance(node, URIRef) else None


def check_header(graph: Graph) -> tuple[str, ...]:
    """Return the names of the header fields the ontology lacks. A blank text counts as missing."""
    ontology = find_ontology(graph)
    return tuple(
        name
        for name, predicate in HEADER_FIELDS.items()
        if ontology is None or not has_text(graph, ontology, predicate)
    )


def has_text(graph: Graph, ontology: URIRef, predicate: URIRef) -> bool:
    return any(
        isinstance(value, Literal | URIRef) and str(value).strip()
        for value in graph.objects(ontology, predicate)
    )


def require_header(graph: Graph, slug: str) -> None:
    missing = check_header(graph)
    if missing:
        raise SiteBuildError(f"{slug}: the ontology header lacks {', '.join(missing)}")


def write_page(jar: Path, page: OntologyPage, target: Path, core_dir: Path | None = None) -> None:
    """Write the page of `page` into `target`. A universe needs the built core in `core_dir`."""
    source = target.with_suffix(TTL_SUFFIX)
    page.graph.serialize(source, format=TURTLE_FORMAT, encoding="utf-8")
    run_widoco(jar, source, target, core_dir)
    if core_dir is not None:
        check_core_loaded(target, page.slug)
    add_prefix(target, page)


def run_widoco(jar: Path, source: Path, target: Path, import_dir: Path | None = None) -> None:
    """Write the page of the ttl file `source` into `target`.

    WIDOCO resolves an `owl:imports` with the RDF/XML files of `import_dir`. It ignores ttl files
    there without a warning. Raises `SiteBuildError` with the output of WIDOCO when it fails or
    skips a file.
    """
    command = ["java", "-jar", str(jar), "-ontFile", str(source), "-outFolder", str(target)]
    if import_dir is not None:
        command += [IMPORT_FLAG, str(import_dir)]
    try:
        completed = subprocess.run(
            [*command, *WIDOCO_FLAGS],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as error:
        raise SiteBuildError(f"{source.stem}: cannot run WIDOCO: {error}") from error
    if completed.returncode != 0:
        raise SiteBuildError(
            f"{source.stem}: WIDOCO exited with code {completed.returncode}:\n{completed.stdout}"
        )
    missing = [name for name in WIDOCO_OUTPUT_FILES if not (target / name).is_file()]
    if missing:
        raise SiteBuildError(
            f"{source.stem}: WIDOCO wrote no {', '.join(missing)}:\n{completed.stdout}"
        )
    shutil.copyfile(target / WIDOCO_INDEX_FILE_NAME, target / INDEX_FILE_NAME)


def check_core_loaded(target: Path, slug: str) -> None:
    """Raise `SiteBuildError` when WIDOCO wrote a universe page without the core.

    WIDOCO skips an import it cannot load. It then declares each core term itself, and declares a
    core property as an annotation property. With the core loaded it declares no core term.
    """
    graph = parse_ttl_files([target / ONTOLOGY_FILE_NAME])
    declared = {
        str(term) for term in graph.subjects(RDF.type) if str(term).startswith(CORE_NAMESPACE)
    }
    if declared:
        raise SiteBuildError(
            f"{slug}: WIDOCO did not load the core and declared {', '.join(sorted(declared))}"
        )


def add_prefix(target: Path, page: OntologyPage) -> None:
    """Add the preferred prefix to the page header.

    WIDOCO shows it only in the introduction, which `-noPlaceHolderText` leaves out.
    """
    field = f"<dt>Preferred prefix:</dt>\n<dd>{html.escape(page.prefix)}</dd>\n"
    for name in (WIDOCO_INDEX_FILE_NAME, INDEX_FILE_NAME):
        path = target / name
        text = path.read_text(encoding="utf-8")
        if text.count(DOWNLOAD_FIELD) != 1:
            raise SiteBuildError(f"{page.slug}: {name} does not hold 1 {DOWNLOAD_FIELD}")
        path.write_text(text.replace(DOWNLOAD_FIELD, field + DOWNLOAD_FIELD), encoding="utf-8")


def render_landing_page(pages: Sequence[OntologyPage]) -> str:
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    return environment.get_template(LANDING_TEMPLATE).render(pages=pages)


def build_site(ontology_dir: Path, jar: Path, target: Path) -> None:
    """Write the whole site into `target`. Every header is checked before WIDOCO runs."""
    pages = list_pages(ontology_dir)
    shapes_paths = list_shapes(ontology_dir)
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work_dir:
        core_dir = Path(work_dir) / CORE_DIR_NAME
        for page in pages:
            built = Path(work_dir) / page.slug
            write_page(jar, page, built, None if page.slug == CORE_DIR_NAME else core_dir)
            remove_path(target / page.slug)
            shutil.copytree(built, target / page.slug)
            shutil.copytree(built, target / page.slug / page.version)
    for slug, path in shapes_paths.items():
        shapes_dir = target / slug
        shapes_dir.mkdir(exist_ok=True)
        shutil.copyfile(path, shapes_dir / ONTOLOGY_FILE_NAME)
    (target / INDEX_FILE_NAME).write_text(render_landing_page(pages), encoding="utf-8")


def list_shapes(ontology_dir: Path) -> dict[str, Path]:
    """Return the shapes files by the slug they are published under, `<universe>-shapes`."""
    shapes_paths = {
        path.name.removesuffix(SHAPES_FILE_SUFFIX) + SHAPES_SLUG_SUFFIX: path
        for path in sorted((ontology_dir / SHAPES_DIR_NAME).glob(f"*{SHAPES_FILE_SUFFIX}"))
    }
    for slug, path in shapes_paths.items():
        require_header(parse_ttl_files([path]), slug)
    return shapes_paths


def add_to_published(site: Path, published: Path) -> None:
    """Replace the latest pages of `published` and add the version folders it lacks.

    Raises `VersionConflictError` before it copies anything when a published version holds
    another graph. Everything in `published` that the site does not have stays.
    """
    for version_dir in list_version_dirs(site):
        check_version(version_dir, published / version_dir.relative_to(site))
    published.mkdir(parents=True, exist_ok=True)
    for source in sorted(site.iterdir()):
        if source.is_dir():
            replace_latest(source, published / source.name)
        else:
            shutil.copyfile(source, published / source.name)


def list_version_dirs(site: Path) -> list[Path]:
    return sorted(
        path for path in site.glob("*/*") if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
    )


def check_version(version_dir: Path, published_dir: Path) -> None:
    if not published_dir.is_dir():
        return
    new, old = (
        parse_ttl_files([path / ONTOLOGY_FILE_NAME]) for path in (version_dir, published_dir)
    )
    if not isomorphic(new, old):
        raise VersionConflictError(
            f"{version_dir.parent.name}: version {version_dir.name} is already published with "
            "other content. Raise the version of the ontology."
        )


def replace_latest(source: Path, target: Path) -> None:
    """Replace what `target` holds, except for its version folders."""
    target.mkdir(exist_ok=True)
    kept = {
        path.name
        for path in target.iterdir()
        if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
    }
    for path in list(target.iterdir()):
        if path.name not in kept:
            remove_path(path)
    for path in sorted(source.iterdir()):
        if path.name in kept:
            continue
        if path.is_dir():
            shutil.copytree(path, target / path.name)
        else:
            shutil.copyfile(path, target / path.name)


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m widoco.build", description="Build the documentation site of the ontologies"
    )
    parser.add_argument("--widoco-jar", type=Path, required=True, help="the WIDOCO jar")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT_DIR, help="folder to write the site to"
    )
    parser.add_argument(
        "--published", type=Path, help="published site that gets the new pages and versions"
    )
    arguments = parser.parse_args()
    try:
        build_site(DEFAULT_ONTOLOGY_DIR, arguments.widoco_jar, arguments.output)
        if arguments.published is not None:
            add_to_published(arguments.output, arguments.published)
    except SiteBuildError as error:
        raise SystemExit(f"error: {error}") from error
    print(f"site: {arguments.output}")


if __name__ == "__main__":
    main()
