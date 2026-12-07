from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.hierarchy_cdm import (
    BEYOND,
    CANCER,
    DISEASE,
    HIDDEN,
    LUNG,
    LUNG_CANCER,
    ORPHAN,
    OUTDATED,
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    SOURCE_LUNG,
    SOURCE_TWO,
    THORAX_ORGAN,
    hierarchy_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import SUBSUMES_FILTER
from omop_graph.graph.model.scope import STANDARD_CONCEPTS


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm() as sessions:
        yield KnowledgeGraph(sessions)


def test_a_non_standard_concept_reaches_nothing_unless_it_stands_in(kg) -> None:
    assert kg.closure([SOURCE])[SOURCE] == frozenset()


def test_a_non_standard_concept_reaches_its_standard_concept_and_its_ancestors(kg) -> None:
    reached = kg.closure([SOURCE, SOURCE_LUNG, ORPHAN], standardise=True)

    assert reached[SOURCE] == {LUNG_CANCER, CANCER, SMOKING_RELATED, DISEASE, HIDDEN, OUTER_ROOT}
    assert reached[SOURCE_LUNG] == {LUNG, THORAX_ORGAN}
    assert reached[ORPHAN] == frozenset()


def test_the_walk_passes_through_an_active_concept_and_not_through_a_deprecated_one(kg) -> None:
    reached = kg.closure([CANCER])[CANCER]

    assert HIDDEN in reached
    assert OUTER_ROOT in reached
    assert OUTDATED not in reached
    assert BEYOND not in reached


def test_a_deprecated_end_is_reported_when_the_scope_selects_it_but_not_walked_through(kg) -> None:
    reached = kg.closure([CANCER], concept_filter=None)[CANCER]

    assert OUTDATED in reached
    assert BEYOND not in reached


def test_a_deprecated_start_is_walked_from_since_the_start_is_given(kg) -> None:
    assert kg.closure([OUTDATED])[OUTDATED] == {BEYOND}


def test_every_concept_is_walked_through_when_through_selects_every_concept(kg) -> None:
    everything = kg.closure([CANCER], concept_filter=None, through=ConceptFilter())[CANCER]

    assert {OUTDATED, BEYOND} <= everything
    assert kg.closure([OUTDATED], concept_filter=None, through=ConceptFilter())[OUTDATED] == {
        BEYOND
    }


def test_a_concept_with_several_standard_concepts_reaches_what_each_of_them_reaches(kg) -> None:
    both = kg.closure([SOURCE, SOURCE_LUNG], standardise=True)

    assert kg.closure([SOURCE_TWO], standardise=True)[SOURCE_TWO] == (
        both[SOURCE] | both[SOURCE_LUNG]
    )


def test_a_standard_concept_reaches_the_same_with_and_without_standardise(kg) -> None:
    assert kg.closure([LUNG_CANCER, LUNG], standardise=True) == kg.closure([LUNG_CANCER, LUNG])


def test_standardise_applies_the_concept_filter_to_the_walk(kg) -> None:
    scoped = kg.closure([SOURCE], concept_filter=STANDARD_CONCEPTS, standardise=True)

    assert HIDDEN not in scoped[SOURCE]
    assert scoped[SOURCE] == {LUNG_CANCER, CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT}


def test_standardise_walks_down_from_the_standard_concepts(kg) -> None:
    reached = kg.closure([SOURCE], SUBSUMES_FILTER, standardise=True)

    assert reached[SOURCE] == {LUNG_CANCER}


def test_standardise_keeps_every_requested_concept_and_none_twice(kg) -> None:
    reached = kg.closure([SOURCE, SOURCE, ORPHAN], standardise=True)

    assert set(reached) == {SOURCE, ORPHAN}
    assert reached[ORPHAN] == frozenset()


def test_a_walk_from_a_concept_that_does_not_exist_names_every_missing_concept(kg) -> None:
    with pytest.raises(UnknownConceptError) as raised:
        kg.closure([SOURCE, 999999, 999998], standardise=True)

    assert raised.value.concept_ids == (999999, 999998)
