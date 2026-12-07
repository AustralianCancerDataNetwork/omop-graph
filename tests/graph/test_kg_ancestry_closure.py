"""The closure modes, which read ``concept_ancestor`` for standard concepts or walk the edges."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.hierarchy_cdm import (
    CANCER,
    COHORT,
    DISEASE,
    HIDDEN,
    LOOP_A,
    LOOP_B,
    LUNG_CANCER,
    OUTDATED,
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    hierarchy_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import DEFAULT_EDGE_FILTER, ClosureMode
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS, STANDARD_CONCEPTS

TABLE_ANCESTORS = {CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, COHORT, OUTDATED}
AUTO = ClosureMode.AUTO
TABLE = ClosureMode.TABLE
WALK = ClosureMode.WALK


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield KnowledgeGraph(sessions)


def test_the_default_mode_walks_the_is_a_edges(kg) -> None:
    strict = kg.closure([LUNG_CANCER])[LUNG_CANCER]

    assert COHORT not in strict
    assert HIDDEN in strict
    assert strict == kg.closure([LUNG_CANCER], closure_mode=WALK)[LUNG_CANCER]


def test_a_standard_concept_reads_what_the_table_holds(kg) -> None:
    for mode in (AUTO, TABLE):
        assert kg.closure([LUNG_CANCER], closure_mode=mode)[LUNG_CANCER] == TABLE_ANCESTORS


def test_the_table_reaches_no_non_standard_concept_the_walk_reaches(kg) -> None:
    assert HIDDEN not in kg.closure([LUNG_CANCER], closure_mode=AUTO)[LUNG_CANCER]


def test_the_strict_walk_in_a_standard_scope_is_within_the_table(kg) -> None:
    for direction in HierarchyDirection:
        walked = kg.closure([LUNG_CANCER, DISEASE], direction, concept_filter=STANDARD_CONCEPTS)
        read = kg.closure(
            [LUNG_CANCER, DISEASE], direction, concept_filter=STANDARD_CONCEPTS, closure_mode=AUTO
        )

        assert all(walked[concept_id] <= read[concept_id] for concept_id in walked)


def test_descendants_are_read_from_the_table(kg) -> None:
    assert kg.closure([DISEASE], HierarchyDirection.DOWN, closure_mode=AUTO)[DISEASE] == {
        CANCER,
        SMOKING_RELATED,
        LUNG_CANCER,
    }


def test_auto_walks_a_non_standard_concept(kg) -> None:
    assert kg.closure([HIDDEN], closure_mode=AUTO)[HIDDEN] == {OUTER_ROOT}
    assert kg.closure([SOURCE], closure_mode=AUTO)[SOURCE] == frozenset()


def test_table_reads_nothing_for_a_non_standard_concept(kg) -> None:
    assert kg.closure([HIDDEN], closure_mode=TABLE)[HIDDEN] == frozenset()


def test_a_standard_concept_without_rows_reaches_nothing_even_where_edges_exist(kg) -> None:
    assert kg.closure([LOOP_A])[LOOP_A] == {LOOP_B}
    assert kg.closure([LOOP_A], closure_mode=AUTO)[LOOP_A] == frozenset()


def test_starts_of_both_kinds_are_answered_each_its_own_way(kg) -> None:
    reached = kg.closure([LUNG_CANCER, HIDDEN], closure_mode=AUTO)

    assert reached[LUNG_CANCER] == TABLE_ANCESTORS
    assert reached[HIDDEN] == {OUTER_ROOT}


def test_auto_walks_any_other_edge_filter(kg) -> None:
    assert (
        kg.closure([LUNG_CANCER], edge_filter=DEFAULT_EDGE_FILTER, closure_mode=AUTO)[LUNG_CANCER]
        == kg.closure([LUNG_CANCER], edge_filter=DEFAULT_EDGE_FILTER)[LUNG_CANCER]
    )


def test_auto_walks_when_there_is_no_edge_filter(kg) -> None:
    assert (
        kg.closure([LUNG_CANCER], edge_filter=None, closure_mode=AUTO)[LUNG_CANCER]
        == kg.closure([LUNG_CANCER], edge_filter=None)[LUNG_CANCER]
    )


def test_table_refuses_any_other_edge_filter(kg) -> None:
    with pytest.raises(ValueError, match="IS_A_FILTER"):
        kg.closure([LUNG_CANCER], edge_filter=DEFAULT_EDGE_FILTER, closure_mode=TABLE)


def test_the_scope_is_applied_to_what_the_table_reaches(kg) -> None:
    scope = ConceptFilter(concept_ids=(DISEASE, COHORT))

    assert kg.closure([LUNG_CANCER], concept_filter=scope, closure_mode=AUTO)[LUNG_CANCER] == {
        DISEASE,
        COHORT,
    }


def test_the_active_scope_selects_what_a_walk_reaches_anyway(kg) -> None:
    assert (
        kg.closure([LUNG_CANCER], concept_filter=ACTIVE_CONCEPTS, closure_mode=WALK)[LUNG_CANCER]
        == kg.closure([LUNG_CANCER], closure_mode=WALK)[LUNG_CANCER]
    )


def test_the_active_scope_leaves_out_what_the_table_holds_for_a_deprecated_concept(kg) -> None:
    for mode in (AUTO, TABLE):
        assert kg.closure([LUNG_CANCER], concept_filter=ACTIVE_CONCEPTS, closure_mode=mode)[
            LUNG_CANCER
        ] == TABLE_ANCESTORS - {OUTDATED}


def test_a_non_standard_concept_stands_in_for_its_standard_concepts(kg) -> None:
    assert kg.closure([SOURCE], standardise=True, closure_mode=AUTO)[SOURCE] == {
        LUNG_CANCER,
        *TABLE_ANCESTORS,
    }


def test_the_information_content_of_each_mode_is_kept_apart(kg) -> None:
    fresh = KnowledgeGraph(kg.session_factory)
    fresh.information_content([DISEASE], closure_mode=WALK)
    fresh.information_content([DISEASE], closure_mode=AUTO)
    fresh.information_content([DISEASE], closure_mode=AUTO)

    assert len(fresh._descendant_counts) == 2


def test_a_strict_similarity_follows_the_is_a_edges(kg) -> None:
    assert HIDDEN in kg.common_ancestors(LUNG_CANCER, CANCER, closure_mode=WALK)
    assert HIDDEN not in kg.common_ancestors(LUNG_CANCER, CANCER)
