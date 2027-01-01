import json
from pathlib import Path

import pytest

from muon.ingestion.llm_extraction.job import compute_input_hash
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.store import (
    Artifact,
    ArtifactUsage,
    CallMode,
    PendingBatch,
    StoreError,
    build_item_path,
    delete_pending,
    find_other_pending,
    read_artifact,
    read_artifacts,
    read_pending,
    resolve_job_folder,
    should_skip,
    write_artifact,
    write_pending,
)
from tests.unit.ingestion.llm_extraction.feebas_job import ITEM_KEY, FeebasJob
from tests.unit.ingestion.llm_extraction.run_fakes import build_settings

USAGE = ArtifactUsage(
    input_tokens=1_000_000, cached_input_tokens=400_000, output_tokens=500_000, reasoning_tokens=7
)


def build_artifact(
    key: str = ITEM_KEY,
    state: ExtractionState = ExtractionState.EXTRACTED,
    mode: CallMode = CallMode.DIRECT,
) -> Artifact:
    job = FeebasJob()
    return Artifact(
        key=key,
        owner=job.items[0].owner,
        input_hash=compute_input_hash(job.items[0]),
        job=job.name,
        prompt_hash="a" * 64,
        model="test-model",
        mode=mode,
        messages=({"role": "user", "content": "text"},),
        state=state,
        usage=USAGE,
    )


def test_the_folder_names_the_universe_job_prompt_and_model(tmp_path: Path) -> None:
    settings = build_settings(model="Qwen3.8 Flash")

    folder = resolve_job_folder(tmp_path, FeebasJob(), "3fa9c2d1", settings)

    assert folder == tmp_path / "pkmn" / "feebas-evolution" / "3fa9c2d1" / "qwen3-8-flash"


def test_a_level_has_its_own_folder_beside_the_model(tmp_path: Path) -> None:
    plain, high = (
        resolve_job_folder(tmp_path, FeebasJob(), "3fa9c2d1", build_settings(**values))
        for values in ({}, {"reasoning": "high"})
    )

    assert high == plain.with_name(f"{plain.name}@high")


def test_a_pending_batch_of_another_prompt_is_found(tmp_path: Path) -> None:
    pending = PendingBatch(batch_id="batch-1", inputs=FeebasJob().items)
    own, sibling, other_model = (
        tmp_path / "job" / label / model
        for label, model in (("aaaa", "m"), ("bbbb", "m"), ("cccc", "other"))
    )
    for folder in (own, sibling, other_model):
        write_pending(folder, pending)

    assert find_other_pending(own) == (sibling / "pending-batch.json",)


def test_distinct_keys_never_share_a_file(tmp_path: Path) -> None:
    path = build_item_path(tmp_path, ITEM_KEY)

    assert path.name == "2610%3Aevolution%3A1.json"
    assert path != build_item_path(tmp_path, "2610-evolution-1")


def test_an_artifact_round_trips_and_rewrites_the_same_bytes(tmp_path: Path) -> None:
    artifact = build_artifact()
    write_artifact(tmp_path, artifact)
    first = build_item_path(tmp_path, ITEM_KEY).read_bytes()

    stored = read_artifact(tmp_path, ITEM_KEY)
    assert stored == artifact
    write_artifact(tmp_path, stored)

    assert build_item_path(tmp_path, ITEM_KEY).read_bytes() == first
    assert read_artifacts(tmp_path) == (artifact,)


def test_an_artifact_stored_without_a_cost_or_level_is_read(tmp_path: Path) -> None:
    write_artifact(tmp_path, build_artifact())
    path = build_item_path(tmp_path, ITEM_KEY)
    stored = json.loads(path.read_text("utf-8"))
    del stored["cost"], stored["reasoning"]
    path.write_text(json.dumps(stored), encoding="utf-8")

    assert read_artifact(tmp_path, ITEM_KEY) == build_artifact()


def test_an_unreadable_file_is_named(tmp_path: Path) -> None:
    path = build_item_path(tmp_path, ITEM_KEY)
    path.parent.mkdir(parents=True)
    path.write_text("{", encoding="utf-8")

    with pytest.raises(StoreError, match=path.name):
        read_artifact(tmp_path, ITEM_KEY)


def test_only_an_unchanged_input_with_an_answer_is_skipped() -> None:
    artifact = build_artifact()

    assert should_skip(artifact, artifact.input_hash)
    assert not should_skip(artifact, "changed")
    assert not should_skip(build_artifact(state=ExtractionState.FAILED), artifact.input_hash)
    assert not should_skip(None, artifact.input_hash)


def test_a_pending_batch_round_trips(tmp_path: Path) -> None:
    pending = PendingBatch(batch_id="batch-1", inputs=FeebasJob().items)
    assert read_pending(tmp_path) is None

    write_pending(tmp_path, pending)
    assert read_pending(tmp_path) == pending
    delete_pending(tmp_path)

    assert read_pending(tmp_path) is None
