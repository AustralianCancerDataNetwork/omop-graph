from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.hierarchy_cdm import (
    CANCER,
    COHORT,
    DISEASE,
    LUNG_CANCER,
    OUTER_ROOT,
    SOURCE,
    UPDATED,
    hierarchy_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.nodes import AncestryLevels
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS, ALL_CONCEPTS


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm() as sessions:
        yield KnowledgeGraph(sessions)


@pytest.fixture(scope="module")
def complete_kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield KnowledgeGraph(sessions)


def test_the_ancestors_are_read_from_the_table_with_their_levels(kg) -> None:
    assert kg.ohdsi_ancestry([LUNG_CANCER])[LUNG_CANCER] == {
        DISEASE: AncestryLevels(1, 1),
        COHORT: AncestryLevels(1, 1),
        OUTER_ROOT: AncestryLevels(3, 4),
    }


def test_the_descendants_are_read_from_the_table(kg) -> None:
    assert kg.ohdsi_ancestry([DISEASE], HierarchyDirection.DOWN)[DISEASE] == {
        LUNG_CANCER: AncestryLevels(1, 1)
    }


def test_a_concept_never_reaches_itself(kg) -> None:
    assert LUNG_CANCER not in kg.ohdsi_ancestry([LUNG_CANCER])[LUNG_CANCER]


def test_a_concept_without_rows_reaches_nothing(kg) -> None:
    assert kg.ohdsi_ancestry([SOURCE])[SOURCE] == {}


def test_a_scope_reports_only_the_concepts_it_selects(kg) -> None:
    scope = ConceptFilter(concept_ids=(DISEASE, OUTER_ROOT))

    assert set(kg.ohdsi_ancestry([LUNG_CANCER], concept_filter=scope)[LUNG_CANCER]) == {
        DISEASE,
        OUTER_ROOT,
    }


def test_the_active_scope_leaves_out_an_ancestor_that_is_not_active(complete_kg) -> None:
    assert UPDATED in complete_kg.ohdsi_ancestry([CANCER], concept_filter=ALL_CONCEPTS)[CANCER]
    assert (
        UPDATED not in complete_kg.ohdsi_ancestry([CANCER], concept_filter=ACTIVE_CONCEPTS)[CANCER]
    )


def test_max_levels_reads_only_the_rows_within_that_many_levels(kg) -> None:
    assert set(kg.ohdsi_ancestry([LUNG_CANCER], max_levels=1)[LUNG_CANCER]) == {DISEASE, COHORT}
    assert set(kg.ohdsi_ancestry([LUNG_CANCER], max_levels=3)[LUNG_CANCER]) == {
        DISEASE,
        COHORT,
        OUTER_ROOT,
    }


def test_max_levels_below_zero_is_refused(kg) -> None:
    with pytest.raises(ValueError, match="max_levels"):
        kg.ohdsi_ancestry([LUNG_CANCER], max_levels=-1)


def test_max_levels_zero_reads_only_level_zero(kg) -> None:
    assert kg.ohdsi_ancestry([LUNG_CANCER], max_levels=0)[LUNG_CANCER] == {}


def test_include_self_reads_the_row_to_itself(kg) -> None:
    assert kg.ohdsi_ancestry([LUNG_CANCER], include_self=True)[LUNG_CANCER][
        LUNG_CANCER
    ] == AncestryLevels(0, 0)


def test_an_unknown_concept_is_refused(kg) -> None:
    with pytest.raises(UnknownConceptError):
        kg.ohdsi_ancestry([999999])
