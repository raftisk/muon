"""A job over a toy universe gives a batch its policy allows."""

import json
from collections.abc import Mapping
from pathlib import Path

from muon.ingestion.batch import GraphBatch, NodeRecord
from muon.ingestion.llm_extraction.job import (
    ClassSlice,
    EdgeSlice,
    InputItem,
    MappedDraft,
    ResolvedRecord,
    SliceSpec,
)
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY, ExtractionState
from muon.ingestion.llm_extraction.run import prepare_job, run_direct
from muon.ingestion.llm_extraction.slice import load_slice_sources
from muon.ingestion.llm_extraction.store import read_artifact
from muon.ingestion.policy import WritePolicy, check_policy
from tests.fixtures.toy_ontology import TOY_UNIVERSE, copy_toy_ontology
from tests.unit.ingestion.llm_extraction.feebas_job import DictReferenceIndex
from tests.unit.ingestion.llm_extraction.run_fakes import (
    FakeProvider,
    build_answer,
    build_client,
    build_context,
)

TOY = "https://muon.dev/ns/muontoy#"
GADGET = TOY + "ToyGadget"
WEIGHT = TOY + "weight"
HAS_COLOR = TOY + "hasColor"
KEY = "delta"
EMPTY_SHAPES = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n"
ANSWER = {
    "ToyGadget": [{"quote": "Delta is red.", "weight": 2.5, "hasColor": "red"}],
    "proposals": [],
    "stays_in_text": [],
}


class ToyJob:
    name = "toy_gadgets"
    universe = TOY_UNIVERSE
    prompt_version = "v1"
    slice_spec = SliceSpec(
        classes=(
            ClassSlice(
                class_iri=GADGET,
                datatype_properties=(WEIGHT,),
                edges=(EdgeSlice(property_iri=HAS_COLOR),),
            ),
        )
    )
    policy = WritePolicy(
        job="toy_gadgets",
        owned_classes=frozenset({GADGET}),
        owner_properties=frozenset({WEIGHT, EXTRACTED_BY}),
        required_owner_properties=frozenset({EXTRACTED_BY}),
        edge_properties=frozenset({HAS_COLOR}),
        claim_rules=(),
    )
    rule_rows = ""
    stays_in_text_rows: Mapping[str, str] = {}
    expected_output_tokens = 100

    def __init__(self, prompts_dir: Path) -> None:
        self.instructions_path = prompts_dir / "instructions.md"
        self.item_template_path = prompts_dir / "item.md"
        self.instructions_path.write_text("Add 1 record per gadget.", encoding="utf-8")
        self.item_template_path.write_text("Note: {{text}}", encoding="utf-8")
        self.reference_index = DictReferenceIndex(())

    def load_items(self) -> tuple[InputItem, ...]:
        owner = NodeRecord(class_iri=GADGET, id=KEY, name="Delta").node_ref
        return (InputItem(key=KEY, owner=owner, fields={"text": "Delta is red."}),)

    def build_id(self, record: ResolvedRecord) -> str:
        return KEY

    def build_batch(self, item: InputItem, mapped: MappedDraft) -> GraphBatch | None:
        return GraphBatch(
            universe=self.universe,
            scope=self.policy.owned_classes,
            nodes=(*(record.node for record in mapped.records), *mapped.stubs),
            edges=tuple(edge for record in mapped.records for edge in record.edges),
        )


async def test_a_toy_job_gives_a_batch_its_policy_allows(tmp_path: Path) -> None:
    ontology_dir = copy_toy_ontology(tmp_path / "ontology")
    shapes_dir = ontology_dir / "shapes"
    shapes_dir.mkdir()
    (shapes_dir / f"{TOY_UNIVERSE}.shacl.ttl").write_text(EMPTY_SHAPES, encoding="utf-8")
    job = ToyJob(tmp_path)
    prepared = prepare_job(job, load_slice_sources(ontology_dir, TOY_UNIVERSE))
    provider = FakeProvider(answers={"": build_answer(json.dumps(ANSWER))})
    folder = tmp_path / "llm"

    async with build_client(provider) as client:
        await run_direct(build_context(client, folder, prepared), job.load_items())

    artifact = read_artifact(folder, KEY)
    assert artifact is not None
    assert artifact.state is ExtractionState.EXTRACTED
    assert artifact.batch is not None
    assert check_policy(artifact.batch, job.policy) == ()
    assert [edge.end.id for edge in artifact.batch.edges] == ["red"]
