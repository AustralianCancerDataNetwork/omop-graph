from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.chain_cdm import HOLDER, HOLDER_LEAF, HOLDER_MIDDLE, chain_cdm

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.queries import q_ancestors, q_descendants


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


def test_the_strict_hierarchy_is_asked_for_with_isa_only(kg) -> None:
    assert kg.ancestors(HOLDER_LEAF, isa_only=True) == (HOLDER, HOLDER_MIDDLE)
    assert kg.descendants(HOLDER, isa_only=True) == (HOLDER_MIDDLE, HOLDER_LEAF)


@pytest.mark.parametrize("isa_only", [True, False])
def test_an_unknown_concept_has_no_ancestors_or_descendants(kg, isa_only) -> None:
    with pytest.raises(UnknownConceptError):
        kg.ancestors(999999, isa_only=isa_only)
    with pytest.raises(UnknownConceptError):
        kg.descendants(999999, isa_only=isa_only)


def test_the_ancestors_and_descendants_are_those_of_the_ohdsi_ancestry(kg) -> None:
    assert kg.ancestors(HOLDER_LEAF) == tuple(sorted(kg.ohdsi_ancestry([HOLDER_LEAF])[HOLDER_LEAF]))
    assert kg.descendants(HOLDER) == tuple(
        sorted(kg.ohdsi_ancestry([HOLDER], HierarchyDirection.DOWN)[HOLDER])
    )


def test_the_ancestor_and_descendant_queries_return_the_ids_of_the_table(kg) -> None:
    with kg.session_factory() as session:
        ancestors = set(session.execute(q_ancestors(HOLDER_LEAF)).scalars())
        descendants = set(session.execute(q_descendants(HOLDER)).scalars())

    assert ancestors == {HOLDER, HOLDER_MIDDLE}
    assert descendants == {HOLDER_MIDDLE, HOLDER_LEAF}
