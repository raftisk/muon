"""The ingest request of a page type test, with the pins of the pages the run parsed."""

from pathlib import Path

from muon.config import DEFAULT_UNIVERSES_DIR
from muon.ingestion.bulbapedia.ingest import IngestRequest, PageRun
from muon.ingestion.bulbapedia.pages import PagePin


def build_request(
    ontology_dir: Path, plan_root: Path, run: PageRun, titles: tuple[str, ...] = ()
) -> IngestRequest:
    pins = tuple(
        PagePin(
            title=page.title,
            page_id=page.page_id,
            revision_id=page.revision_id,
            sha1="0" * 40,
        )
        for page in run.pages
    )
    return IngestRequest(
        ontology_dir=ontology_dir,
        universes_dir=DEFAULT_UNIVERSES_DIR,
        titles=titles,
        pins=pins,
        plan_root=plan_root,
    )
