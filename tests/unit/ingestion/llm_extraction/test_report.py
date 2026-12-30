from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from muon.ingestion.batch import EdgeRecord, NodeRecord, NodeRef
from muon.ingestion.llm_extraction.gold import GoldBar, GoldScore, load_gold_set, score_gold
from muon.ingestion.llm_extraction.job import MapNote, MappedRecord
from muon.ingestion.llm_extraction.mapper import (
    EXTRACTED_BY,
    KEPT_ONCE_CAUSE,
    ExtractionState,
)
from muon.ingestion.llm_extraction.report import (
    EvaluationInput,
    FolderCounts,
    RunReportInput,
    find_unmatched_quotes,
    format_cost,
    list_hosts,
    render_evaluation,
    render_run_report,
    render_score_summary,
    summarize_run,
    write_run_report,
)
from muon.ingestion.llm_extraction.store import Artifact, ArtifactUsage, CallMode
from muon.validation.report import Violation
from tests.unit.ingestion.llm_extraction.gold_fakes import (
    BLAZE_GOLD,
    AbilityJob,
    build_ability_item,
    build_ability_slice,
    build_effect_batch,
    store_answer,
    write_gold,
)

PKMN = "https://w3id.org/muon/pkmn#"
USAGE = ArtifactUsage(
    input_tokens=1_000_000, cached_input_tokens=400_000, output_tokens=500_000, reasoning_tokens=7
)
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


UNMODELLED = {"quote": "a quote", "missing": "No term holds it."}
PROPOSAL = {
    "quote": "a quote",
    "change": "new_field",
    "name": "halves",
    "reason": "It would hold the factor.",
}


def build_artifacts() -> tuple[Artifact, ...]:
    return (
        build_artifact("blaze", ExtractionState.EXTRACTED, usage=USAGE),
        build_artifact(
            "levitate",
            ExtractionState.STAYS_IN_TEXT,
            draft={"unmodelled": [UNMODELLED], "proposals": []},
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
            draft={"unmodelled": [UNMODELLED], "proposals": [PROPOSAL]},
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


def build_input(artifacts: tuple[Artifact, ...]) -> RunReportInput:
    return RunReportInput(
        universe="pkmn",
        job="ability-effect",
        model="test-model",
        reasoning="high",
        prompt_label="aaaaaaaa",
        started_at=STARTED_AT,
        artifacts=artifacts,
        summary=summarize_run(artifacts),
        folder=FolderCounts(inputs=10, answered=5, failed=1, unanswered=4),
    )


GOLDEN = """\
# Extraction run 20261222-101500

Universe pkmn, entry ability-effect, model test-model, reasoning high, prompt aaaaaaaa, mode direct.

| State | Items |
|---|---|
| failed | 1 |
| rejected | 1 |
| gap | 1 |
| partial | 1 |
| stays_in_text | 1 |
| extracted | 1 |

Tokens: 1000000 input (400000 cached), 500000 output (7 reasoning). Cost: not reported.

## Proposals

- Ability `thick-fat`: new_field `halves`: It would hold the factor. Quote: "a quote"

## Unmodelled facts with no proposal

- Ability `levitate`: No term holds it. Quote: "a quote"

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

Unmodelled:
- No term holds it. Quote: "a quote"

Proposals:
- new_field `halves`: It would hold the factor. Quote: "a quote"

## stays_in_text: levitate

Owner: Ability `levitate`.

Unmodelled:
- No term holds it. Quote: "a quote"

## extracted: blaze

Owner: Ability `blaze`.

## Folder

Inputs 10, answered 5, failed 1, no answer 4.
"""


def test_the_report_shows_every_state_and_part() -> None:
    assert render_run_report(build_input(build_artifacts())) == GOLDEN


def test_the_summary_sums_states_tokens_and_cost() -> None:
    artifacts = (
        build_artifact("a", ExtractionState.EXTRACTED, usage=USAGE, cost=0.25),
        build_artifact("b", ExtractionState.EXTRACTED, CallMode.BATCH, usage=USAGE, cost=0.5),
    )

    summary = summarize_run(artifacts)

    assert summary.states["extracted"] == 2
    assert summary.states["failed"] == 0
    assert summary.tokens.input_tokens == 2 * USAGE.input_tokens
    assert summary.cost == pytest.approx(0.75)
    assert format_cost(summary) == "0.7500"


def test_an_answer_without_a_cost_is_counted_and_a_failed_call_is_not() -> None:
    answered = [
        build_artifact(key, ExtractionState.GAP, response={"id": key}, cost=cost)
        for key, cost in (("a", 0.1234), ("b", None), ("c", None))
    ]
    failed = build_artifact("d", ExtractionState.FAILED, failure="api error")

    assert format_cost(summarize_run([*answered, failed])) == "0.1234 (2 answers report no cost)"
    assert format_cost(summarize_run(answered[1:])) == "not reported"


def test_the_report_names_the_hosts_that_answered() -> None:
    artifacts = tuple(
        build_artifact(key, ExtractionState.GAP, response={"provider": host})
        for key, host in (("a", "Host B"), ("b", "Host A"), ("c", "Host B"), ("d", None))
    )

    assert list_hosts(artifacts) == ("Host A", "Host B")
    assert "\n\nHosts: Host A, Host B.\n\n" in render_run_report(build_input(artifacts))


def test_the_file_is_named_by_the_start_of_the_run(tmp_path: Path) -> None:
    report = build_input(build_artifacts())

    path = write_run_report(tmp_path, report)

    assert path == tmp_path / "runs" / "20261222-101500.md"
    assert path.read_text("utf-8") == render_run_report(report)


OTHER_OWNERS_GOLD = "".join(
    f'\n[[owner]]\nid = "{owner_id}"\n[[owner.record]]\nclass = "AbilityEffect"\n'
    'trigger = "passive"\n'
    for owner_id in ("intimidate", "hustle", "volt-absorb")
)
DRAFTED = [
    {
        "powerMultiplier": 1.5,
        "hpBelowThreshold": 0.33,
        "trigger": "on_attack",
        "requires": [("Type", "fire", {"role": "move"})],
        "validIn": [("Generation", "generation-iii"), ("Generation", "generation-v")],
    },
    {
        "statMultiplier": 1.5,
        "affectsStat": [("Stat", "attack")],
        "hpBelowThreshold": 0.3333,
        "trigger": "on_attack",
        "target": "foe",
        "requires": [("Type", "fire", {"role": "move"})],
        "validIn": [("Generation", "generation-v")],
    },
    {"damageMultiplier": 1.5, "trigger": "on_attack"},
]


def build_score(folder: Path) -> GoldScore:
    job = AbilityJob()
    items = tuple(
        build_ability_item(owner) for owner in ("blaze", "technician", "intimidate", "hustle")
    )
    store_answer(folder, items[0], build_effect_batch(DRAFTED))
    store_answer(folder, items[1], None, ExtractionState.STAYS_IN_TEXT)
    store_answer(folder, items[2], None, ExtractionState.FAILED)
    path = write_gold(folder, BLAZE_GOLD + OTHER_OWNERS_GOLD)
    gold = load_gold_set(path, job, build_ability_slice())
    assert gold is not None
    return score_gold(gold, items, folder)


def build_evaluation(score: GoldScore) -> EvaluationInput:
    return EvaluationInput(
        job="ability-effect",
        model="test-model",
        reasoning="high",
        prompt_label="aaaaaaaa",
        score=score,
    )


GOLDEN_EVALUATION = """\
# Gold evaluation

Job ability-effect, model test-model, reasoning high, prompt aaaaaaaa.

```text
gold: 3 of 5 owners scored, 1 with no answer yet, 1 with no input
  precision 0.33 (1 of 3 written records are right)
  recall 0.33 (1 of 3 gold records are found)
  coverage 0.82 (9 of 11 gold facts are found)
  scope 0.00 (0 of 1 right records have the right validIn)
  no bar set
```

## blaze

Inputs: `blaze:effect:1` extracted.

Right:
- AbilityEffect `drafted-1`: hpBelowThreshold 0.33, powerMultiplier 1.5, trigger on_attack, \
requires Type `fire` (role move), validIn Generation `generation-iii`, validIn Generation \
`generation-v`
  - validIn: expected Generation `generation-iv`, drafted Generation `generation-v`

Wrong:
- AbilityEffect `drafted-2`: hpBelowThreshold 0.3333, statMultiplier 1.5, target foe, trigger \
on_attack, affectsStat Stat `attack`, requires Type `fire` (role move), validIn Generation \
`generation-v`
  - affectsStat: missing Stat `special-attack`
  - target: expected self or nothing, drafted foe

Extra:
- AbilityEffect `drafted-3`: damageMultiplier 1.5, trigger on_attack

## intimidate

Inputs: `intimidate:effect:1` failed.

Missing:
- AbilityEffect: trigger passive

## Owners without errors

- technician: `technician:effect:1` stays_in_text, right records 0

## Not scored

No answer yet: hustle.
No input: volt-absorb.
"""


def test_the_evaluation_shows_every_kind_of_record(tmp_path: Path) -> None:
    assert render_evaluation(build_evaluation(build_score(tmp_path))) == GOLDEN_EVALUATION


def test_the_bar_line_judges_the_numbers_it_sets(tmp_path: Path) -> None:
    score = build_score(tmp_path)
    marked = replace(score, bar=GoldBar(precision=0.0, recall=0.8))
    unscored = replace(score, owners=(), bar=GoldBar(scope=0.9))

    assert render_score_summary(score)[-1] == "  no bar set"
    assert render_score_summary(marked)[-1] == "  bar: precision pass (0.00), recall fail (0.80)"
    assert render_score_summary(unscored)[-1] == "  bar: scope n/a (0.90)"


def test_a_run_report_with_a_score_has_a_gold_section(tmp_path: Path) -> None:
    score = build_score(tmp_path)
    report = replace(build_input(build_artifacts()), score=score)

    summary = "\n".join(render_score_summary(score))
    assert f"## Gold\n\n```text\n{summary}\n```\n\n## Folder" in render_run_report(report)


def build_proposal(change: str, name: str) -> dict[str, str]:
    return {**PROPOSAL, "change": change, "name": name}


def test_proposals_are_listed_by_change_then_name() -> None:
    artifacts = (
        build_artifact(
            "blaze",
            ExtractionState.GAP,
            draft={
                "proposals": [build_proposal("new_value", "b"), build_proposal("new_field", "c")]
            },
        ),
        build_artifact(
            "sturdy", ExtractionState.GAP, draft={"proposals": [build_proposal("new_field", "a")]}
        ),
    )

    text = render_run_report(build_input(artifacts))

    listed = text.split("## Proposals\n\n")[1].split("\n\n")[0].splitlines()
    assert [line.split("`: It")[0] for line in listed] == [
        "- Ability `sturdy`: new_field `a",
        "- Ability `blaze`: new_field `c",
        "- Ability `blaze`: new_value `b",
    ]


def test_an_answer_with_nothing_in_it_is_listed() -> None:
    empty = {"unmodelled": [], "proposals": []}
    artifacts = (
        build_artifact("cacophony", ExtractionState.STAYS_IN_TEXT, draft=empty),
        build_artifact(
            "levitate", ExtractionState.STAYS_IN_TEXT, draft={"unmodelled": [UNMODELLED]}
        ),
    )

    text = render_run_report(build_input(artifacts))

    assert "## Empty answers\n\n- Ability `cacophony`\n\n##" in text


def test_only_a_quote_missing_from_the_text_is_listed() -> None:
    draft = {
        "AbilityEffect": [{"quote": "raises\nAttack"}, {"quote": "raises Defense"}],
        "unmodelled": [{"quote": "raises  Attack", "missing": "x"}],
        "proposals": [{**PROPOSAL, "quote": "raises Defense"}],
    }
    artifact = build_artifact("blaze", ExtractionState.PARTIAL, draft=draft)
    artifact = artifact.model_copy(
        update={
            "messages": (
                {"role": "system", "content": "raises Defense"},
                {"role": "user", "content": "It raises Attack\nby 1."},
            )
        }
    )

    assert find_unmatched_quotes(artifact) == ("raises Defense",)
    report = render_run_report(build_input((artifact,)))
    assert '## Quotes not in the text\n\n- Ability `blaze`: "raises Defense"\n\n##' in report


def test_the_evaluation_names_a_missing_unmodelled_fact(tmp_path: Path) -> None:
    item = build_ability_item("technician")
    store_answer(tmp_path, item, None, ExtractionState.STAYS_IN_TEXT, {"unmodelled": []})
    path = write_gold(tmp_path, BLAZE_GOLD + "has_unmodelled = true\n")
    gold = load_gold_set(path, AbilityJob(), build_ability_slice())
    assert gold is not None

    score = score_gold(gold, (item,), tmp_path)

    line = "  unmodelled 0.00 (0 of 1 owners that need an unmodelled fact list 1)"
    assert line in render_score_summary(score)
    evaluation = render_evaluation(build_evaluation(score))
    assert "Unmodelled:\n- the gold set expects an unmodelled fact" in evaluation


def test_unknown_numbers_and_overlaps_are_listed() -> None:
    plain = build_record()
    node = plain.node.model_copy(
        update={
            "id": "thick-fat-other",
            "name": "Thick Fat: Halves 75%",
            "properties": {**plain.node.properties, PKMN + "condition": "Only at night."},
        }
    )
    other = plain.model_copy(update={"node": node})
    artifact = build_artifact("thick-fat", ExtractionState.EXTRACTED, records=(plain, other))
    report_input = replace(build_input((artifact,)), detail_fields=(PKMN + "condition",))

    report = render_run_report(report_input)

    assert (
        "## Names with an unknown number\n\n"
        '- Ability `thick-fat`: `thick-fat-other` "Thick Fat: Halves 75%": 75%\n\n##'
    ) in report
    assert (
        "## Records that hold at the same time and differ only in details\n\n"
        "- Ability `thick-fat`: `thick-fat-g3` and `thick-fat-other`\n\n##"
    ) in report


def test_a_repeated_target_is_listed() -> None:
    kept, dropped = (
        MapNote(class_name="AbilityEffect", field="immuneTo", value=value, cause=cause)
        for value, cause in (("fire", KEPT_ONCE_CAUSE), ("ice", "unknown"))
    )
    artifact = build_artifact("thick-fat", ExtractionState.PARTIAL).model_copy(
        update={"notes": (kept, dropped)}
    )

    report = render_run_report(build_input((artifact,), None))

    assert (
        "## Lists with a repeated target\n\n"
        "- Ability `thick-fat`: AbilityEffect.immuneTo `fire`\n\n##"
    ) in report
