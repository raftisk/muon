"""1 ability page extract to its pass 1 and pass 2 batches.

Pass 1 owns the Ability (scope {`Ability`}). The Generation it was introduced in is an
A-Box stub, resolved by label so a missing name fails the page. The species pages give
`hasAbility`.

Pass 2 owns the TextChunks of the page (scope {`TextChunk`}). Every chunk `describes` the
Ability, a flavor chunk links `fromWork` to its VersionGroups, and a mention links in
through `mentionedIn`.

This module knows the pkmn universe, as every ingestion module of a source does.
"""

from dataclasses import dataclass

from muon.ingestion.batch import GraphBatch, NodeRecord, PropertyValue
from muon.ingestion.bulbapedia.abilities.chunks import (
    FLAVOR_SECTION_PATH,
    NO_ABILITY_VERSION_GROUPS,
    SUP_CODES,
)
from muon.ingestion.bulbapedia.abilities.page import (
    GENERATION_KEY,
    INFOBOX_LABEL,
    AbilityNote,
    AbilityNoteKind,
    AbilityPageExtract,
)
from muon.ingestion.bulbapedia.batching import (
    ABILITY,
    ALIASES,
    DESCRIBES,
    GENERATION,
    INTRODUCED_IN,
    PKMN,
    SOURCE_URL,
    TEXT_CHUNK,
    VERSION_GROUP,
    AboxIndex,
    BatchBuildError,
    MentionContext,
    Parts,
    SpeciesResolver,
    assemble_batch,
    build_chunk_record,
    build_edge,
    build_mention_parts,
    build_stub,
    build_work_parts,
    describe_unresolved,
    drop_none,
    join_parts,
    number_chunks,
    require_abox,
)
from muon.ingestion.bulbapedia.chunking import ChunkAspect
from muon.ingestion.bulbapedia.pages import build_permalink

EFFECT_TEXT = PKMN + "effectText"
SUP_CODE_FIELD = "sup code"

ABILITY_SCOPE = frozenset({ABILITY})

ABILITY_CHUNK_SCOPE = frozenset({TEXT_CHUNK})


class SupCodeError(Exception):
    """`SUP_CODES` or `NO_ABILITY_VERSION_GROUPS` names a version group the A-Box lacks."""


@dataclass(frozen=True)
class AbilityContext:
    """What `require_abox` needs to name a failed ability page."""

    page_title: str
    abox: AboxIndex


@dataclass(frozen=True)
class AbilityChunkInputs:
    """What pass 2 resolves against, and the permalink of the page its chunks cite."""

    abox: AboxIndex
    resolve_species: SpeciesResolver
    source_url: str


@dataclass(frozen=True)
class AbilityChunkBuild:
    batch: GraphBatch
    notes: tuple[AbilityNote, ...]


def build_ability_record(extract: AbilityPageExtract, effect_text: str | None) -> NodeRecord:
    """Return the Ability owner record, without the properties that have no value."""
    properties: dict[str, PropertyValue | None] = {
        EFFECT_TEXT: effect_text,
        ALIASES: extract.aliases or None,
        SOURCE_URL: build_permalink(extract.title, extract.revision_id),
    }
    return NodeRecord(
        class_iri=ABILITY, id=extract.id, name=extract.name, properties=drop_none(properties)
    )


def build_ability_batch(
    extract: AbilityPageExtract, abox: AboxIndex, effect_text: str | None
) -> GraphBatch:
    """Build the pass 1 batch of 1 page. A generation the A-Box lacks raises
    `BatchBuildError`."""
    context = AbilityContext(extract.title, abox)
    ability = build_ability_record(extract, effect_text)
    generation = require_abox(
        context, GENERATION, extract.generation_label, (INFOBOX_LABEL, GENERATION_KEY)
    )
    parts = Parts(
        nodes=(ability, generation), edges=(build_edge(INTRODUCED_IN, ability, generation),)
    )
    return assemble_batch(ABILITY_SCOPE, parts)


def build_ability_chunk_batch(
    extract: AbilityPageExtract, inputs: AbilityChunkInputs
) -> AbilityChunkBuild:
    """Build the pass 2 batch of 1 page.

    Raises `ChunkBuildError` for a chunk id collision and `BatchBuildError` for a flavor
    label the A-Box lacks; `check_sup_codes` keeps the latter from happening. A mention
    that resolves to nothing becomes a note.
    """
    ability = build_stub(ABILITY, extract.name)
    mentions = MentionContext(inputs.abox, inputs.resolve_species)
    parts: list[Parts] = []
    notes: list[AbilityNote] = []
    for fact, label in number_chunks(extract.title, extract.chunks):
        chunk = build_chunk_record(fact, label, ability, inputs.source_url)
        parts.append(Parts((chunk, ability), (build_edge(DESCRIBES, chunk, ability),)))
        if fact.aspect is ChunkAspect.FLAVOR:
            work_parts, missing = build_work_parts(fact, chunk, inputs.abox, VERSION_GROUP)
            if missing:
                raise BatchBuildError(
                    extract.title, FLAVOR_SECTION_PATH, SUP_CODE_FIELD, missing[0]
                )
            parts.append(work_parts)
        mention_parts, unresolved = build_mention_parts(fact, chunk, ability, mentions)
        parts.append(mention_parts)
        notes.extend(
            AbilityNote(
                kind=AbilityNoteKind.UNRESOLVED_MENTION,
                field=fact.section_path,
                detail=describe_unresolved(mention),
            )
            for mention in unresolved
        )
    joined = join_parts(parts)
    return AbilityChunkBuild(batch=assemble_batch(ABILITY_CHUNK_SCOPE, joined), notes=tuple(notes))


def check_sup_codes(seed: GraphBatch) -> None:
    """Fail unless every `SUP_CODES` and `NO_ABILITY_VERSION_GROUPS` label is an A-Box
    VersionGroup."""
    groups = {node.name for node in seed.nodes if node.class_iri == VERSION_GROUP}
    problems = [
        f"{code} names {label!r}, which is no A-Box VersionGroup"
        for code, labels in SUP_CODES.items()
        for label in labels
        if label not in groups
    ]
    problems.extend(
        f"NO_ABILITY_VERSION_GROUPS names {label!r}, which is no A-Box VersionGroup"
        for label in NO_ABILITY_VERSION_GROUPS
        if label not in groups
    )
    if problems:
        raise SupCodeError("; ".join(problems))
