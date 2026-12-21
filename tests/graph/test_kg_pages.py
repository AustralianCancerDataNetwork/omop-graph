from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.hierarchy_cdm import (
    CANCER,
    DISEASE,
    LUNG_CANCER,
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    SOURCE_TWO,
    UPDATED,
    hierarchy_cdm,
)
from omop_alchemy.statements import Page
from omop_alchemy.toolkit.core.concepts import ConceptSetItem, concept_set_select

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.nodes import AncestryLevels
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield KnowledgeGraph(sessions)


def test_an_ancestry_page_holds_the_window_and_the_total(kg) -> None:
    assert kg.ancestry_page(CANCER, limit=2) == Page(
        [(DISEASE, AncestryLevels(1, 1)), (UPDATED, AncestryLevels(2, 2))], 3
    )
    assert kg.ancestry_page(CANCER, limit=2, offset=2) == Page(
        [(OUTER_ROOT, AncestryLevels(2, 2))], 3
    )


def test_an_ancestry_page_reads_descendants(kg) -> None:
    page = kg.ancestry_page(DISEASE, HierarchyDirection.DOWN, limit=10)

    assert [concept_id for concept_id, _ in page.rows] == [CANCER, SMOKING_RELATED, LUNG_CANCER]


def test_an_ancestry_page_counts_only_the_concepts_in_scope(kg) -> None:
    page = kg.ancestry_page(CANCER, limit=10, concept_filter=ACTIVE_CONCEPTS)

    assert [concept_id for concept_id, _ in page.rows] == [DISEASE, OUTER_ROOT]
    assert page.total == 2


def test_an_ancestry_page_reads_self_only_when_asked(kg) -> None:
    assert kg.ancestry_page(LUNG_CANCER, limit=1, max_levels=0).total == 0
    assert kg.ancestry_page(LUNG_CANCER, limit=1, max_levels=0, include_self=True).rows == [
        (LUNG_CANCER, AncestryLevels(0, 0))
    ]


def test_an_ancestry_page_refuses_an_unknown_concept(kg) -> None:
    with pytest.raises(UnknownConceptError):
        kg.ancestry_page(999_999, limit=1)


def test_an_ancestry_page_refuses_a_limit_below_one(kg) -> None:
    with pytest.raises(ValueError, match="limit"):
        kg.ancestry_page(CANCER, limit=0)


@pytest.mark.parametrize(
    ("items", "members"),
    [
        (
            (
                ConceptSetItem(DISEASE, include_descendants=True),
                ConceptSetItem(CANCER, include_descendants=True, is_excluded=True),
            ),
            (DISEASE, SMOKING_RELATED),
        ),
        (
            (
                ConceptSetItem(DISEASE, include_descendants=True),
                ConceptSetItem(CANCER, include_descendants=True, is_excluded=True),
                ConceptSetItem(LUNG_CANCER),
            ),
            (DISEASE, SMOKING_RELATED, LUNG_CANCER),
        ),
        ((ConceptSetItem(LUNG_CANCER, include_mapped=True),), (LUNG_CANCER, SOURCE, SOURCE_TWO)),
    ],
)
def test_a_concept_set_page_resolves_the_expression(kg, items, members) -> None:
    assert kg.concept_set_page(items, limit=10) == Page(list(members), len(members))


def test_a_concept_set_page_matches_the_omop_alchemy_query(kg) -> None:
    items = (
        ConceptSetItem(DISEASE, include_descendants=True),
        ConceptSetItem(CANCER, include_descendants=True, is_excluded=True),
        ConceptSetItem(LUNG_CANCER, include_mapped=True),
    )
    with kg.session_factory() as session:
        expected = sorted(session.scalars(concept_set_select(items)))

    assert kg.concept_set_page(items, limit=100).rows == expected


def test_a_concept_set_page_holds_the_window_and_the_total(kg) -> None:
    items = (ConceptSetItem(DISEASE, include_descendants=True),)

    assert kg.concept_set_page(items, limit=2, offset=1) == Page([CANCER, SMOKING_RELATED], 4)


def test_a_concept_set_page_refuses_an_unknown_concept(kg) -> None:
    with pytest.raises(UnknownConceptError):
        kg.concept_set_page((ConceptSetItem(999_999),), limit=1)
