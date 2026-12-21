from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from muon.ingestion.batch import EdgeRecord, NodeRecord, NodeRef
from muon.ingestion.llm_extraction.job import MapNote, MappedRecord
from muon.ingestion.llm_extraction.mapper import EXTRACTED_BY, ExtractionState
from muon.ingestion.llm_extraction.report import (
    FolderCounts,
    RunReportInput,
    render_run_report,
    summarize_run,
    write_run_report,
)
from muon.ingestion.llm_extraction.store import Artifact, ArtifactUsage, CallMode, Prices
from muon.validation.report import Violation

PKMN = "https://muon.dev/ns/pkmn#"
PRICES = Prices(input=2.0, cached_input=1.0, output=8.0, batch_discount=0.5)
USAGE = ArtifactUsage(
    input_tokens=1_000_000, cached_input_tokens=400_000, output_tokens=500_000, reasoning_tokens=7
)
DIRECT_COST = 5.6
STARTED_AT = datetime(2026, 12, 22, 10, 15, tzinfo=UTC)
EFFECT = NodeRef(class_iri=PKMN + "AbilityEffect", id="thick-fat-g3")


def build_artifact(
    key: str, state: ExtractionState, mode: CallMode = CallMode.DIRECT, **fields: Any
) -> Artifact:
    return Artifact(
        key=key,
        owner=NodeRef(class_iri=PKMN + "Ability", id=key),
        input_hash="h",
        job="ability-effect",
        prompt_hash="a" * 64,
        model="test-model",
        mode=mode,
        messages=(),
        state=state,
        **fields,
    )


def build_record() -> MappedRecord:
    node = NodeRecord(
        class_iri=EFFECT.class_iri,
        id=EFFECT.id,
        name=EFFECT.id,
        properties={PKMN + "damageMultiplier": 0.5, EXTRACTED_BY: "stamp"},
    )
    edge = EdgeRecord(
        property_iri=PKMN + "affectsType",
        start=EFFECT,
        end=NodeRef(class_iri=PKMN + "Type", id="fire"),
        properties={"role": "target"},
    )
    return MappedRecord(node=node, edges=(edge,), quote="Halves Fire\ndamage.")


def build_entry(**fields: str) -> Mapping[str, str]:
    return {"reason": "No term holds it.", "quote": "a quote", **fields}


def build_artifacts() -> tuple[Artifact, ...]:
    return (
        build_artifact("blaze", ExtractionState.EXTRACTED, usage=USAGE),
        build_artifact(
            "levitate",
            ExtractionState.STAYS_IN_TEXT,
            draft={"proposals": [], "stays_in_text": [build_entry(row="F4")]},
        ),
        build_artifact(
            "thick-fat",
            ExtractionState.PARTIAL,
            records=(build_record(),),
            notes=(
                MapNote(
                    class_name="AbilityEffect", field="affectsType", value="Fir", cause="unknown"
                ),
            ),
            draft={
                "proposals": [build_entry(kind="object_property", name="halves")],
                "stays_in_text": [],
            },
        ),
        build_artifact("sturdy", ExtractionState.GAP),
        build_artifact(
            "simple",
            ExtractionState.REJECTED,
            violations=(
                Violation(
                    rule_id="E2", node=EFFECT, property_name="damageMultiplier", message="too many"
                ),
                Violation(rule_id="P2", message="stubs not allowed"),
            ),
        ),
        build_artifact("intimidate", ExtractionState.FAILED, failure="api error:\nboom"),
    )


def build_input(artifacts: tuple[Artifact, ...], prices: Prices | None) -> RunReportInput:
    return RunReportInput(
        source="bulbapedia",
        job="ability-effect",
        model="test-model",
        prompt_label="aaaaaaaa",
        started_at=STARTED_AT,
        artifacts=artifacts,
        summary=summarize_run(artifacts, prices),
        folder=FolderCounts(inputs=10, answered=5, failed=1, unanswered=4),
    )


GOLDEN = """\
# Extraction run 20261222-101500

Source bulbapedia, job ability-effect, model test-model, prompt aaaaaaaa, mode direct.

| State | Items |
|---|---|
| failed | 1 |
| rejected | 1 |
| gap | 1 |
| partial | 1 |
| stays_in_text | 1 |
| extracted | 1 |

Tokens: 1000000 input (400000 cached), 500000 output (7 reasoning). Cost: no price set.

## failed: intimidate

Owner: Ability `intimidate`.
Failure: api error: boom

## rejected: simple

Owner: Ability `simple`.

Violations:
- E2 on AbilityEffect `thick-fat-g3` damageMultiplier: too many
- P2: stubs not allowed

## gap: sturdy

Owner: Ability `sturdy`.

## partial: thick-fat

Owner: Ability `thick-fat`.

Records:
- AbilityEffect `thick-fat-g3`: damageMultiplier 0.5
  - affectsType -> Type `fire` (role target)
  - Quote: "Halves Fire damage."

Dropped:
- AbilityEffect.affectsType "Fir": unknown

Proposals:
- object_property `halves`: No term holds it. Quote: "a quote"

## stays_in_text: levitate

Owner: Ability `levitate`.

Stays in text:
- F4: No term holds it. Quote: "a quote"

## extracted: blaze

Owner: Ability `blaze`.

## Folder

Inputs 10, answered 5, failed 1, no answer 4.
"""


def test_the_report_shows_every_state_and_part() -> None:
    assert render_run_report(build_input(build_artifacts(), None)) == GOLDEN


def test_the_summary_sums_states_tokens_and_cost() -> None:
    artifacts = (
        build_artifact("a", ExtractionState.EXTRACTED, usage=USAGE),
        build_artifact("b", ExtractionState.EXTRACTED, CallMode.BATCH, usage=USAGE),
    )

    summary = summarize_run(artifacts, PRICES)

    assert summary.states["extracted"] == 2
    assert summary.states["failed"] == 0
    assert summary.tokens.input_tokens == 2 * USAGE.input_tokens
    assert summary.cost == pytest.approx(DIRECT_COST * 1.5)
    assert summary.has_prices


def test_a_summary_with_no_prices_holds_tokens_only() -> None:
    summary = summarize_run((build_artifact("a", ExtractionState.GAP),), None)

    assert summary.cost is None
    assert not summary.has_prices


def test_the_file_is_named_by_the_start_of_the_run(tmp_path: Path) -> None:
    report = build_input(build_artifacts(), PRICES)

    path = write_run_report(tmp_path, report)

    assert path == tmp_path / "runs" / "20261222-101500.md"
    assert path.read_text("utf-8") == render_run_report(report)
