"""Common parents of seeds, standardised through ``Maps to`` and counted over the ``Is a`` hierarchy."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.cdm_builders import (
    ancestor,
    classified,
    concept,
    edge,
    edge_pair,
    relationship,
    relationship_class,
    sqlite_cdm,
)
from fixtures.hierarchy_cdm import (
    CANCER,
    COHORT,
    DISEASE,
    LUNG_CANCER,
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    UNMAPPED,
    hierarchy_cdm,
)

from omop_graph.extensions.relationship_classification import (
    HierarchyDirection,
    PredicateKind,
)
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.reasoning.phenotypes.phenotype_simplifier import (
    find_common_parents,
)

(
    SEED_ONE,
    SEED_TWO,
    SOURCE_SEED,
    PARENT,
    STANDARD_OF_SEED,
    TARGET_ONE,
    TARGET_TWO,
    UNMAPPED_PARENT,
    AMBIGUOUS,
    SEED_THREE,
    SEED_FOUR,
    OTHER_CHILD,
    BELOW_SEED,
) = range(600, 613)


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    """Seeds under parents that map to one, to no and to two standard concepts."""
    rows = [
        concept(SEED_ONE),
        concept(SEED_TWO),
        concept(SOURCE_SEED, standard_concept=None),
        concept(PARENT, standard_concept=None),
        concept(STANDARD_OF_SEED),
        concept(TARGET_ONE),
        concept(TARGET_TWO),
        concept(UNMAPPED_PARENT, standard_concept=None),
        concept(AMBIGUOUS, standard_concept=None),
        concept(SEED_THREE),
        concept(SEED_FOUR),
        concept(OTHER_CHILD),
        concept(BELOW_SEED),
        relationship("Is a", "Subsumes"),
        relationship("Subsumes", "Is a"),
        relationship("Maps to", "Mapped from"),
        relationship("Mapped from", "Maps to"),
        relationship_class(PredicateKind.IDENTITY, "Exact"),
        relationship_class(PredicateKind.HIERARCHY, "Taxonomic - up"),
        relationship_class(PredicateKind.HIERARCHY, "Taxonomic - down"),
        classified(
            "Is a",
            PredicateKind.HIERARCHY,
            "Taxonomic - up",
            generalises=True,
            direction=HierarchyDirection.UP,
        ),
        classified(
            "Subsumes",
            PredicateKind.HIERARCHY,
            "Taxonomic - down",
            direction=HierarchyDirection.DOWN,
        ),
        classified("Maps to", PredicateKind.IDENTITY, "Exact"),
        classified("Mapped from", PredicateKind.IDENTITY, "Exact"),
        *edge_pair(PARENT, "Maps to", "Mapped from", TARGET_ONE),
        *edge_pair(AMBIGUOUS, "Maps to", "Mapped from", TARGET_ONE),
        *edge_pair(AMBIGUOUS, "Maps to", "Mapped from", TARGET_TWO),
        *edge_pair(SOURCE_SEED, "Maps to", "Mapped from", STANDARD_OF_SEED),
        edge(STANDARD_OF_SEED, "Is a", TARGET_ONE),
        edge(SEED_ONE, "Is a", TARGET_ONE),
        edge(OTHER_CHILD, "Is a", TARGET_ONE),
        edge(BELOW_SEED, "Is a", SEED_ONE),
        ancestor(TARGET_ONE, STANDARD_OF_SEED),
        ancestor(TARGET_ONE, SEED_ONE),
        ancestor(TARGET_ONE, OTHER_CHILD),
        ancestor(TARGET_ONE, BELOW_SEED, 2),
        ancestor(SEED_ONE, BELOW_SEED),
        ancestor(PARENT, SEED_ONE),
        ancestor(PARENT, SEED_TWO),
        ancestor(UNMAPPED_PARENT, SEED_ONE),
        ancestor(UNMAPPED_PARENT, SEED_TWO),
        ancestor(AMBIGUOUS, SEED_THREE),
        ancestor(AMBIGUOUS, SEED_FOUR),
    ]
    with sqlite_cdm(rows) as sessions:
        yield KnowledgeGraph(sessions)


def test_the_standard_concept_of_a_non_standard_seed_and_what_lies_below_a_seed_do_not_pollute(
    kg,
) -> None:
    parents = find_common_parents([SEED_ONE, SOURCE_SEED], kg, min_coverage=1)

    assert parents[TARGET_ONE].descendants >= {STANDARD_OF_SEED, SEED_ONE, OTHER_CHILD, BELOW_SEED}
    assert parents[TARGET_ONE].pollution == 1


def test_a_parent_is_credited_to_its_one_standard_concept(kg) -> None:
    parents = find_common_parents([SEED_ONE, SEED_TWO], kg)

    assert parents[TARGET_ONE].found == {SEED_ONE, SEED_TWO}
    assert PARENT not in parents


def test_a_parent_without_a_standard_concept_stands_for_itself(kg) -> None:
    parents = find_common_parents([SEED_ONE, SEED_TWO], kg)

    assert parents[UNMAPPED_PARENT].found == {SEED_ONE, SEED_TWO}


def test_a_parent_with_two_standard_concepts_is_credited_to_both(kg) -> None:
    parents = find_common_parents([SEED_THREE, SEED_FOUR], kg)

    assert parents[TARGET_ONE].found == {SEED_THREE, SEED_FOUR}
    assert parents[TARGET_TWO].found == {SEED_THREE, SEED_FOUR}
    assert AMBIGUOUS not in parents


def test_a_seed_with_two_standard_concepts_is_covered_by_both(kg) -> None:
    alone = find_common_parents([SEED_ONE], kg, min_coverage=1)
    with_ambiguous = find_common_parents([AMBIGUOUS, SEED_ONE], kg, min_coverage=1)

    assert alone[TARGET_ONE].pollution == 2
    assert with_ambiguous[TARGET_ONE].pollution == 0


def test_a_non_standard_seed_takes_the_parents_of_its_standard_concept(kg) -> None:
    parents = find_common_parents([SOURCE_SEED, SEED_ONE], kg)

    assert parents[TARGET_ONE].found == {SOURCE_SEED, SEED_ONE}
    assert parents[TARGET_ONE].max_depth == 1


def test_a_non_standard_seed_is_a_seed_of_its_own_in_the_coverage(kg) -> None:
    parents = find_common_parents([SOURCE_SEED], kg, min_coverage=1)

    assert parents[TARGET_ONE].found == {SOURCE_SEED}
    assert parents[TARGET_ONE].coverage == 1


def test_the_levels_above_the_seeds_are_limited_by_the_fewest_levels(kg) -> None:
    assert BELOW_SEED not in find_common_parents([BELOW_SEED], kg, min_coverage=1, max_up_depth=0)
    one = find_common_parents([BELOW_SEED], kg, min_coverage=1, max_up_depth=1)
    two = find_common_parents([BELOW_SEED], kg, min_coverage=1, max_up_depth=2)

    assert set(one) == {SEED_ONE}
    assert set(two) == {SEED_ONE, TARGET_ONE}


def test_a_seed_that_does_not_exist_is_reported(kg) -> None:
    with pytest.raises(UnknownConceptError):
        find_common_parents([SEED_ONE, 999_999], kg)


@pytest.fixture(scope="module")
def hierarchy_kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield KnowledgeGraph(sessions)


def test_a_parent_is_counted_by_the_seeds_below_it_and_the_others_it_would_add(
    hierarchy_kg,
) -> None:
    parents = find_common_parents([LUNG_CANCER, SOURCE], hierarchy_kg, min_coverage=1)

    assert set(parents) == {DISEASE, CANCER, SMOKING_RELATED, COHORT, OUTER_ROOT}
    assert parents[DISEASE].found == {LUNG_CANCER, SOURCE}
    assert parents[DISEASE].descendants == {CANCER, SMOKING_RELATED, LUNG_CANCER, SOURCE}
    assert parents[DISEASE].coverage == 2
    assert parents[DISEASE].pollution == 2
    assert parents[DISEASE].purity == 0.5
    assert parents[DISEASE].completeness == 1.0
    assert parents[COHORT].descendants == {LUNG_CANCER, SOURCE, UNMAPPED}
    assert parents[COHORT].pollution == 1
    assert parents[COHORT].purity == pytest.approx(2 / 3)


def test_a_parent_that_covers_too_few_seeds_is_left_out(kg) -> None:
    assert TARGET_ONE not in find_common_parents([SEED_ONE, SEED_TWO], kg, min_coverage=3)
    assert set(find_common_parents([SEED_ONE], kg, min_coverage=1)) >= {TARGET_ONE}
