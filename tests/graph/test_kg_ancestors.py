from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.chain_cdm import HOLDER, HOLDER_LEAF, HOLDER_MIDDLE, chain_cdm
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import ClosureMode


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with chain_cdm() as sessions:
        yield KnowledgeGraph(sessions)


def test_the_ancestors_are_those_of_every_level_without_the_concept_itself(kg) -> None:
    assert kg.ancestors(HOLDER_LEAF) == (HOLDER, HOLDER_MIDDLE)
    assert kg.ancestors(HOLDER) == ()
    assert kg.parents(HOLDER_LEAF) == (HOLDER_MIDDLE,)


def test_the_descendants_are_those_of_every_level_without_the_concept_itself(kg) -> None:
    assert kg.descendants(HOLDER) == (HOLDER_MIDDLE, HOLDER_LEAF)
    assert kg.descendants(HOLDER_LEAF) == ()
    assert kg.children(HOLDER) == (HOLDER_MIDDLE,)


def test_the_strict_hierarchy_is_asked_for_by_walking(kg) -> None:
    assert kg.ancestors(HOLDER_LEAF, closure_mode=ClosureMode.WALK) == (HOLDER, HOLDER_MIDDLE)
    assert kg.descendants(HOLDER, closure_mode=ClosureMode.WALK) == (HOLDER_MIDDLE, HOLDER_LEAF)
    assert kg.children(HOLDER, closure_mode=ClosureMode.WALK) == (HOLDER_MIDDLE,)


@pytest.mark.parametrize("closure_mode", [ClosureMode.WALK, ClosureMode.TABLE])
def test_an_unknown_concept_has_no_ancestors_or_descendants(kg, closure_mode) -> None:
    for method in (kg.ancestors, kg.descendants, kg.parents, kg.children):
        with pytest.raises(UnknownConceptError):
            method(999999, closure_mode=closure_mode)


def test_a_scope_filters_what_the_ancestors_report(kg) -> None:
    assert kg.ancestors(HOLDER_LEAF, ConceptFilter(concept_ids=(HOLDER,))) == (HOLDER,)


def test_the_ancestors_and_descendants_are_those_of_the_ohdsi_ancestry(kg) -> None:
    assert kg.ancestors(HOLDER_LEAF) == tuple(sorted(kg.ohdsi_ancestry([HOLDER_LEAF])[HOLDER_LEAF]))
    assert kg.descendants(HOLDER) == tuple(
        sorted(kg.ohdsi_ancestry([HOLDER], HierarchyDirection.DOWN)[HOLDER])
    )
