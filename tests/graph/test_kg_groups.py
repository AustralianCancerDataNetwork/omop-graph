"""Standardisation groups: the targets, fallbacks and companions of a concept."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
from fixtures.groups_cdm import (
    ACCIDENT,
    ACCIDENT_SOURCE,
    BREECH,
    BREECH_OBSERVATION,
    BREECH_SOURCE,
    DEVICE,
    HISTORY,
    MEASURED,
    NO_TOBACCO,
    RETIRED_SOURCE,
    SMOKER_SOURCE,
    SMOKER_VALUE,
    VALUE_ONLY_SOURCE,
    YEAR,
    groups_cdm,
)

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import IDENTITY_FILTER, EdgeFilter
from omop_graph.graph.model.nodes import (
    GroupEntry,
    GroupRole,
    MappingCardinality,
    StandardisationGroup,
)

TARGET, FALLBACK, COMPANION = GroupRole.TARGET, GroupRole.FALLBACK, GroupRole.COMPANION


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with groups_cdm() as sessions:
        yield KnowledgeGraph(sessions)


def test_the_companions_of_maps_to_are_the_relationships_classified_so(kg) -> None:
    assert kg.companions_of("Maps to") == {"Maps to value", "Maps to unit"}
    assert kg.predicate("Maps to value").companion_of == "Maps to"


def test_a_split_source_keeps_its_targets_and_its_companion_unpaired(kg) -> None:
    group = kg.standardisation_groups([SMOKER_SOURCE])[SMOKER_SOURCE]

    assert group == StandardisationGroup(
        SMOKER_SOURCE,
        (
            GroupEntry(TARGET, HISTORY, "Maps to"),
            GroupEntry(TARGET, NO_TOBACCO, "Maps to"),
            GroupEntry(COMPANION, SMOKER_VALUE, "Maps to value"),
        ),
    )
    assert group.targets == (HISTORY, NO_TOBACCO)
    assert group.companions == (GroupEntry(COMPANION, SMOKER_VALUE, "Maps to value"),)


def test_standardise_lists_the_targets_of_the_group_without_the_companions(kg) -> None:
    ids = [SMOKER_SOURCE, ACCIDENT_SOURCE, VALUE_ONLY_SOURCE, MEASURED, RETIRED_SOURCE]
    groups = kg.standardisation_groups(ids)

    assert kg.standardise(ids) == {
        concept_id: group.targets for concept_id, group in groups.items()
    }
    assert kg.standardise([ACCIDENT_SOURCE]) == {ACCIDENT_SOURCE: (ACCIDENT,)}


def test_a_source_with_only_a_companion_has_a_group_without_targets(kg) -> None:
    group = kg.standardisation_groups([VALUE_ONLY_SOURCE])[VALUE_ONLY_SOURCE]

    assert group.targets == ()
    assert group.companions == (GroupEntry(COMPANION, SMOKER_VALUE, "Maps to value"),)
    assert kg.standardise([VALUE_ONLY_SOURCE]) == {VALUE_ONLY_SOURCE: ()}


def test_a_standard_concept_is_its_own_target_and_keeps_its_companions(kg) -> None:
    assert kg.standardisation_groups([MEASURED])[MEASURED].entries == (
        GroupEntry(TARGET, MEASURED, None),
        GroupEntry(COMPANION, YEAR, "Maps to unit"),
    )


def test_the_reverse_of_a_companion_is_not_read(kg) -> None:
    assert kg.companions([SMOKER_VALUE, DEVICE, YEAR]) == {
        SMOKER_VALUE: (),
        DEVICE: (),
        YEAR: (),
    }


def test_a_source_without_a_maps_to_target_has_fallbacks(kg) -> None:
    assert kg.standardisation_groups([RETIRED_SOURCE])[RETIRED_SOURCE].entries == (
        GroupEntry(FALLBACK, HISTORY, "Concept replaced by"),
    )


def test_the_domain_rule_applies_to_targets_and_companions_alike(kg) -> None:
    within = replace(IDENTITY_FILTER, within_domain=True)
    groups = kg.standardisation_groups([ACCIDENT_SOURCE, BREECH_SOURCE], within)

    assert groups[ACCIDENT_SOURCE].entries == (GroupEntry(TARGET, ACCIDENT, "Maps to"),)
    assert groups[BREECH_SOURCE].targets == (BREECH,)
    assert kg.standardisation_groups([BREECH_SOURCE])[BREECH_SOURCE].targets == (
        BREECH,
        BREECH_OBSERVATION,
    )
    assert kg.companions([ACCIDENT_SOURCE]) == {
        ACCIDENT_SOURCE: (GroupEntry(COMPANION, DEVICE, "Maps to value"),)
    }


def test_there_are_no_companions_when_the_filter_does_not_follow_maps_to(kg) -> None:
    replaced_only = EdgeFilter(predicate_ids=frozenset({"Concept replaced by"}))

    assert kg.companions([SMOKER_SOURCE], replaced_only) == {SMOKER_SOURCE: ()}
    assert kg.companions([SMOKER_SOURCE], EdgeFilter(predicate_ids=frozenset({"Maps to"}))) == {
        SMOKER_SOURCE: (GroupEntry(COMPANION, SMOKER_VALUE, "Maps to value"),)
    }


@pytest.mark.parametrize(
    ("cardinality", "splits"),
    [
        (MappingCardinality.ONE_TO_ONE, False),
        (MappingCardinality.ONE_TO_MANY, True),
        (MappingCardinality.MANY_TO_ONE, False),
        (MappingCardinality.MANY_TO_MANY, True),
        (MappingCardinality.ONE_TO_NONE, False),
    ],
)
def test_a_mapping_splits_when_its_subject_has_several_objects(cardinality, splits) -> None:
    assert cardinality.splits is splits


def test_a_split_source_reads_as_split_in_its_maps_to_edges(kg) -> None:
    edges = [(SMOKER_SOURCE, "Maps to", HISTORY), (SMOKER_SOURCE, "Maps to", NO_TOBACCO)]

    assert all(cardinality.splits for cardinality in kg.cardinalities(edges).values())
