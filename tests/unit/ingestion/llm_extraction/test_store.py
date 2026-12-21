from pathlib import Path

import pytest
from pydantic import SecretStr

from muon.config import LLMSettings
from muon.ingestion.llm_extraction.job import compute_input_hash
from muon.ingestion.llm_extraction.mapper import ExtractionState
from muon.ingestion.llm_extraction.store import (
    Artifact,
    ArtifactUsage,
    CallMode,
    PendingBatch,
    Prices,
    StoreError,
    build_item_path,
    build_ledger,
    build_report,
    compute_cost,
    delete_pending,
    find_other_pending,
    read_artifact,
    read_artifacts,
    read_pending,
    read_prices,
    resolve_job_folder,
    should_skip,
    write_artifact,
    write_ledger,
    write_pending,
    write_report,
)
from tests.unit.ingestion.llm_extraction.feebas_job import ITEM_KEY, FeebasJob

PRICES = Prices(input=2.0, cached_input=1.0, output=8.0, batch_discount=0.5)
USAGE = ArtifactUsage(
    input_tokens=1_000_000, cached_input_tokens=400_000, output_tokens=500_000, reasoning_tokens=7
)
DIRECT_COST = 5.6


def build_artifact(
    key: str = ITEM_KEY,
    state: ExtractionState = ExtractionState.EXTRACTED,
    mode: CallMode = CallMode.DIRECT,
) -> Artifact:
    job = FeebasJob()
    return Artifact(
        key=key,
        input_hash=compute_input_hash(job.items[0]),
        job=job.name,
        prompt_hash="a" * 64,
        model="test-model",
        mode=mode,
        messages=({"role": "user", "content": "text"},),
        state=state,
        usage=USAGE,
    )


def build_settings(**prices: float) -> LLMSettings:
    return LLMSettings(
        _env_file=None,
        base_url="https://provider.test/v1",
        api_key=SecretStr("key"),
        model="m",
        **prices,
    )


def test_the_folder_names_the_universe_job_prompt_and_model(tmp_path: Path) -> None:
    folder = resolve_job_folder(tmp_path, FeebasJob(), "3fa9c2d1", "Qwen3.8 Flash")

    assert folder == tmp_path / "pkmn" / "feebas_evolution" / "3fa9c2d1" / "qwen3-8-flash"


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


def test_the_ledger_lists_an_input_with_no_artifact_as_missing(tmp_path: Path) -> None:
    items = FeebasJob().items

    assert build_ledger(items, ())[0].state == "missing"
    entries = build_ledger(items, (build_artifact(),))
    write_ledger(tmp_path, entries)

    assert entries[0].state is ExtractionState.EXTRACTED
    assert ITEM_KEY in (tmp_path / "ledger.json").read_text(encoding="utf-8")


def test_the_batch_discount_lowers_the_cost() -> None:
    assert compute_cost(USAGE, PRICES, CallMode.DIRECT) == pytest.approx(DIRECT_COST)
    assert compute_cost(USAGE, PRICES, CallMode.BATCH) == pytest.approx(DIRECT_COST / 2)


def test_the_report_sums_states_tokens_and_cost(tmp_path: Path) -> None:
    artifacts = (build_artifact("a"), build_artifact("b", mode=CallMode.BATCH))

    report = build_report(artifacts, PRICES)
    write_report(tmp_path, report)

    assert report.states["extracted"] == 2
    assert report.states["failed"] == 0
    assert report.tokens.input_tokens == 2 * USAGE.input_tokens
    assert report.cost == pytest.approx(DIRECT_COST * 1.5)
    assert (tmp_path / "report.json").is_file()


def test_a_report_with_no_prices_holds_tokens_only() -> None:
    report = build_report((build_artifact(),), None)

    assert report.cost is None
    assert not report.has_prices


def test_prices_need_all_3_values() -> None:
    assert read_prices(build_settings(input_price=1, output_price=2)) is None
    prices = read_prices(build_settings(input_price=1, cached_input_price=0, output_price=2))
    assert prices is not None
    assert prices.batch_discount == 0


def test_a_pending_batch_round_trips(tmp_path: Path) -> None:
    pending = PendingBatch(batch_id="batch-1", inputs=FeebasJob().items)
    assert read_pending(tmp_path) is None

    write_pending(tmp_path, pending)
    assert read_pending(tmp_path) == pending
    delete_pending(tmp_path)

    assert read_pending(tmp_path) is None
