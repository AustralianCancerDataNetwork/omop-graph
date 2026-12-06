"""The SKOS interface: broader and narrower from ``Is a``, exact and related from the mappings."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.helpers import curie
from fixtures.hierarchy_cdm import (
    CANCER,
    DISEASE,
    HIDDEN,
    LUNG_CANCER,
    OUTER_ROOT,
    SMOKING_RELATED,
    hierarchy_cdm,
)
from fixtures.mappings_cdm import (
    EQ_ONE,
    EQ_ONE_TARGET,
    EQ_SPLIT,
    ICDO,
    SOURCE_ICD,
    STANDARD,
    mappings_cdm,
    named,
)

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation


@pytest.fixture(scope="module")
def hierarchy() -> Iterator[OMOPAlchemyImplementation]:
    with hierarchy_cdm() as sessions:
        yield OMOPAlchemyImplementation(kg=KnowledgeGraph(sessions))


@pytest.fixture(scope="module")
def mappings() -> Iterator[OMOPAlchemyImplementation]:
    with mappings_cdm() as sessions:
        yield OMOPAlchemyImplementation(kg=KnowledgeGraph(sessions))


def test_the_concepts_are_the_entities_of_the_adapter(hierarchy) -> None:
    assert list(hierarchy.concepts()) == list(hierarchy.entities())


def test_the_broader_concepts_are_the_is_a_parents(hierarchy) -> None:
    assert set(hierarchy.broader(curie(LUNG_CANCER))) == {curie(CANCER), curie(SMOKING_RELATED)}
    assert set(hierarchy.broader(curie(CANCER))) == {curie(DISEASE), curie(OUTER_ROOT)}
    assert list(hierarchy.broader(curie(HIDDEN))) == [curie(OUTER_ROOT)]


def test_the_narrower_concepts_are_the_is_a_children_with_an_excluded_child_replaced(
    hierarchy,
) -> None:
    assert set(hierarchy.narrower(curie(DISEASE))) == {curie(CANCER), curie(SMOKING_RELATED)}
    assert set(hierarchy.narrower(curie(CANCER))) == {curie(LUNG_CANCER)}
    assert set(hierarchy.narrower(curie(OUTER_ROOT))) == {curie(CANCER)}


def test_narrower_is_the_inverse_of_broader(hierarchy) -> None:
    concepts = list(hierarchy.concepts())
    broader = {c: set(hierarchy.broader(c)) for c in concepts}
    narrower = {c: set(hierarchy.narrower(c)) for c in concepts}

    assert {(a, b) for a, parents in broader.items() for b in parents} == {
        (a, b) for b, children in narrower.items() for a in children
    }


def test_a_one_to_one_equivalence_is_exact(mappings) -> None:
    assert list(mappings.exact(curie(EQ_ONE))) == [named(EQ_ONE_TARGET)]
    assert list(mappings.exact(curie(EQ_ONE_TARGET))) == [named(EQ_ONE)]


def test_maps_to_and_a_split_equivalence_are_not_exact(mappings) -> None:
    assert list(mappings.exact(curie(SOURCE_ICD))) == []
    assert list(mappings.exact(curie(STANDARD))) == []
    assert list(mappings.exact(curie(EQ_SPLIT))) == []


def test_an_association_mapping_is_related(mappings) -> None:
    assert list(mappings.related(curie(STANDARD))) == [named(ICDO)]
    assert list(mappings.related(curie(ICDO))) == [named(STANDARD)]
    assert list(mappings.related(curie(SOURCE_ICD))) == []
