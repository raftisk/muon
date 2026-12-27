"""An ability effect slice with the 2 edges whose role is paired with their targets."""

from muon.ingestion.llm_extraction.job import ClassSlice, EdgeSlice, SliceSpec
from tests.unit.ingestion.llm_extraction.feebas_job import PKMN, REQUIRES, ROLE

HAS_EXCEPTION = PKMN + "hasException"
EFFECT_ROLES = ("move", "field", "self", "foe", "ally")
ABILITY_LINK_SPEC = SliceSpec(
    classes=(
        ClassSlice(
            class_iri=PKMN + "AbilityEffect",
            edges=tuple(
                EdgeSlice(
                    property_iri=property_iri,
                    edge_properties=(ROLE,),
                    property_values={ROLE: EFFECT_ROLES},
                )
                for property_iri in (REQUIRES, HAS_EXCEPTION)
            ),
        ),
    )
)
