"""The closure modes of ``reach``, which reads ``concept_ancestor`` or walks the edges, and ``closure``, which only walks."""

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
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    UPDATED,
    hierarchy_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import (
    IS_A_FILTER,
    SUBSUMES_FILTER,
    ClosureMode,
)
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS, STANDARD_CONCEPTS

TABLE_ANCESTORS = {CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, COHORT, UPDATED}
TABLE = ClosureMode.TABLE
WALK = ClosureMode.WALK
UP = HierarchyDirection.UP
DOWN = HierarchyDirection.DOWN


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield KnowledgeGraph(sessions)


def test_closure_walks_the_is_a_edges(kg) -> None:
    strict = kg.closure([LUNG_CANCER])[LUNG_CANCER]

    assert COHORT not in strict
    assert HIDDEN in strict


def test_a_table_read_gives_what_the_table_holds(kg) -> None:
    assert kg.reach([LUNG_CANCER], UP, None, TABLE)[LUNG_CANCER] == TABLE_ANCESTORS


def test_the_table_reaches_no_non_standard_concept_the_walk_reaches(kg) -> None:
    assert HIDDEN not in kg.reach([LUNG_CANCER], UP, None, TABLE)[LUNG_CANCER]


def test_the_strict_walk_in_a_standard_scope_is_within_the_table(kg) -> None:
    for direction in (UP, DOWN):
        walked = kg.reach([LUNG_CANCER, DISEASE], direction, STANDARD_CONCEPTS, WALK)
        read = kg.reach([LUNG_CANCER, DISEASE], direction, STANDARD_CONCEPTS, TABLE)

        assert all(walked[concept_id] <= read[concept_id] for concept_id in walked)


def test_descendants_are_read_from_the_table(kg) -> None:
    assert kg.reach([DISEASE], DOWN, None, TABLE)[DISEASE] == {CANCER, SMOKING_RELATED, LUNG_CANCER}


def test_the_table_reads_nothing_for_a_non_standard_concept_and_the_walk_reads_its_edges(
    kg,
) -> None:
    assert kg.reach([HIDDEN], UP, None, TABLE)[HIDDEN] == frozenset()
    assert kg.reach([HIDDEN], UP, None, WALK)[HIDDEN] == {OUTER_ROOT}
    assert kg.reach([SOURCE], UP, None, WALK)[SOURCE] == frozenset()


def test_a_standard_concept_without_rows_reaches_nothing_from_the_table_where_edges_exist(
    kg,
) -> None:
    assert kg.closure([LOOP_A])[LOOP_A] == {LOOP_B}
    assert kg.reach([LOOP_A], UP, None, TABLE)[LOOP_A] == frozenset()


def test_the_scope_is_applied_to_what_the_table_reaches(kg) -> None:
    scope = ConceptFilter(concept_ids=(DISEASE, COHORT))

    assert kg.reach([LUNG_CANCER], UP, scope, TABLE)[LUNG_CANCER] == {DISEASE, COHORT}


def test_the_active_scope_leaves_out_what_the_table_holds_for_a_deprecated_concept(kg) -> None:
    assert kg.reach([LUNG_CANCER], UP, ACTIVE_CONCEPTS, TABLE)[LUNG_CANCER] == (
        TABLE_ANCESTORS - {UPDATED}
    )


def test_a_non_standard_concept_stands_in_for_its_standard_concepts(kg) -> None:
    assert kg.reach([SOURCE], UP, None, TABLE, standardise=True)[SOURCE] == {
        LUNG_CANCER,
        *TABLE_ANCESTORS,
    }


def test_a_stand_in_the_scope_does_not_select_is_not_reported(kg) -> None:
    scope = ConceptFilter(concept_ids=(DISEASE,))

    assert kg.reach([SOURCE], UP, scope, TABLE, standardise=True)[SOURCE] == {DISEASE}
    assert kg.closure([SOURCE], concept_filter=scope, standardise=True)[SOURCE] == {DISEASE}


def test_the_information_content_of_each_mode_is_kept_apart(kg) -> None:
    fresh = KnowledgeGraph(kg.session_factory)
    fresh.information_content([DISEASE], closure_mode=WALK)
    fresh.information_content([DISEASE], closure_mode=TABLE)
    fresh.information_content([DISEASE], closure_mode=TABLE)

    assert len(fresh._descendant_counts) == 2


def test_a_strict_similarity_follows_the_is_a_edges(kg) -> None:
    assert HIDDEN in kg.common_ancestors(LUNG_CANCER, CANCER, closure_mode=WALK)
    assert HIDDEN not in kg.common_ancestors(LUNG_CANCER, CANCER)


def test_a_filter_reads_forwards_and_the_two_named_filters_mirror_each_other(kg) -> None:
    ancestors = kg.closure([LUNG_CANCER, DISEASE], IS_A_FILTER)
    descendants = kg.closure([LUNG_CANCER, DISEASE], SUBSUMES_FILTER)

    assert ancestors[LUNG_CANCER] == {CANCER, SMOKING_RELATED, DISEASE, HIDDEN, OUTER_ROOT}
    assert descendants[DISEASE] == {CANCER, SMOKING_RELATED, LUNG_CANCER}
    assert descendants[LUNG_CANCER] == frozenset()
    for concept_id, above in ancestors.items():
        for other in above & {DISEASE, CANCER, SMOKING_RELATED}:
            assert concept_id in kg.closure([other], SUBSUMES_FILTER)[other]


def test_max_levels_stops_a_walk_after_that_many_steps(kg) -> None:
    assert kg.closure([LUNG_CANCER], max_levels=1)[LUNG_CANCER] == {CANCER, SMOKING_RELATED}
    assert kg.closure([LUNG_CANCER], max_levels=2)[LUNG_CANCER] == {
        CANCER,
        SMOKING_RELATED,
        DISEASE,
        HIDDEN,
    }
    assert kg.closure([DISEASE], SUBSUMES_FILTER, max_levels=1)[DISEASE] == {
        CANCER,
        SMOKING_RELATED,
    }
    assert kg.closure([LOOP_A], max_levels=5)[LOOP_A] == {LOOP_B}


def test_max_levels_reads_the_table_by_the_fewest_levels(kg) -> None:
    assert kg.reach([LUNG_CANCER], UP, None, TABLE, max_levels=1)[LUNG_CANCER] == {
        DISEASE,
        COHORT,
        CANCER,
        SMOKING_RELATED,
    }
    assert kg.reach([LUNG_CANCER], UP, None, TABLE)[LUNG_CANCER] == TABLE_ANCESTORS


def test_max_levels_below_zero_is_refused(kg) -> None:
    with pytest.raises(ValueError, match="max_levels"):
        kg.closure([LUNG_CANCER], max_levels=-1)
    with pytest.raises(ValueError, match="max_levels"):
        kg.reach([LUNG_CANCER], UP, max_levels=-1)


def test_max_levels_zero_reaches_only_level_zero(kg) -> None:
    assert kg.closure([LUNG_CANCER], max_levels=0)[LUNG_CANCER] == frozenset()
    assert kg.reach([LUNG_CANCER], UP, None, TABLE, max_levels=0)[LUNG_CANCER] == frozenset()


def test_a_start_that_is_not_standard_stands_in_for_its_standard_concepts_going_down(kg) -> None:
    assert kg.reach([SOURCE], DOWN, None, TABLE, standardise=True)[SOURCE] == kg.reach(
        [LUNG_CANCER], DOWN, None, TABLE
    )[LUNG_CANCER] | {LUNG_CANCER}
