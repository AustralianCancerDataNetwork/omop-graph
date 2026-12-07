from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
from fixtures.hierarchy_cdm import (
    BEYOND,
    CANCER,
    DISEASE,
    HIDDEN,
    IN_SCOPE,
    LUNG,
    LUNG_CANCER,
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    SOURCE_TWO,
    UNMAPPED,
    UPDATED,
    hierarchy_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import ClosureMode
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS, ALL_CONCEPTS, STANDARD_CONCEPTS

TABLE = ClosureMode.TABLE


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield KnowledgeGraph(sessions)


def test_a_concept_is_its_own_common_ancestor_with_a_descendant(kg) -> None:
    assert kg.common_ancestors(LUNG_CANCER, SMOKING_RELATED) == {SMOKING_RELATED, DISEASE}
    assert kg.most_recent_common_ancestors(LUNG_CANCER, SMOKING_RELATED) == {SMOKING_RELATED}


def test_siblings_share_their_parent_as_the_most_recent_common_ancestor(kg) -> None:
    assert kg.common_ancestors(CANCER, SMOKING_RELATED) == {DISEASE}
    assert kg.most_recent_common_ancestors(CANCER, SMOKING_RELATED) == {DISEASE}


def test_concepts_in_separate_hierarchies_share_nothing(kg) -> None:
    assert kg.common_ancestors(LUNG_CANCER, LUNG) == frozenset()
    assert kg.most_recent_common_ancestors(LUNG_CANCER, LUNG) == frozenset()
    assert kg.common_descendants(LUNG_CANCER, LUNG) == frozenset()


def test_common_descendants_are_below_both(kg) -> None:
    assert kg.common_descendants(CANCER, SMOKING_RELATED) == {LUNG_CANCER}
    assert kg.common_descendants(DISEASE, LUNG_CANCER) == {LUNG_CANCER}


def test_a_standard_concept_reaches_no_non_standard_concept(kg) -> None:
    assert OUTER_ROOT in kg.common_ancestors(LUNG_CANCER, CANCER, concept_filter=STANDARD_CONCEPTS)
    assert HIDDEN not in kg.common_ancestors(LUNG_CANCER, CANCER)


def test_a_non_standard_concept_has_no_ancestry_in_the_table_and_is_walked_in_walk_mode(kg) -> None:
    assert kg.common_ancestors(HIDDEN, CANCER) == frozenset()
    assert kg.common_ancestors(HIDDEN, CANCER, closure_mode=ClosureMode.WALK) == {
        HIDDEN,
        OUTER_ROOT,
    }


def test_a_deprecated_concept_is_never_a_common_ancestor(kg) -> None:
    found = kg.common_ancestors(LUNG_CANCER, CANCER)

    assert UPDATED not in found
    assert BEYOND not in found


def test_jaccard_is_common_over_all_ancestors(kg) -> None:
    assert kg.jaccard_similarity(CANCER, SMOKING_RELATED) == pytest.approx(1 / 4)
    assert kg.jaccard_similarity(
        CANCER, SMOKING_RELATED, concept_filter=STANDARD_CONCEPTS
    ) == pytest.approx(1 / 4)
    assert kg.jaccard_similarity(
        CANCER, SMOKING_RELATED, concept_filter=ALL_CONCEPTS
    ) == pytest.approx(1 / 5)
    assert kg.jaccard_similarity(LUNG_CANCER, LUNG) == 0.0
    assert kg.jaccard_similarity(CANCER, CANCER) == 1.0


def test_information_content_falls_with_the_descendants(kg) -> None:
    scores = kg.information_content(
        [DISEASE, CANCER, LUNG_CANCER], concept_filter=STANDARD_CONCEPTS
    )

    assert scores[DISEASE] == pytest.approx(-math.log2(4 / IN_SCOPE))
    assert scores[CANCER] == pytest.approx(-math.log2(2 / IN_SCOPE))
    assert scores[LUNG_CANCER] == pytest.approx(math.log2(IN_SCOPE))
    assert scores[DISEASE] < scores[CANCER] < scores[LUNG_CANCER]


def test_a_concept_outside_the_scope_has_no_information_content(kg) -> None:
    with pytest.raises(ValueError, match=rf"\[{SOURCE}\] are outside the concept_filter"):
        kg.information_content([SOURCE], concept_filter=STANDARD_CONCEPTS)


def test_a_non_standard_concept_has_information_content_among_the_active_concepts(kg) -> None:
    assert kg.information_content([SOURCE])[SOURCE] == kg.information_content([UNMAPPED])[UNMAPPED]
    assert kg.information_content([SOURCE])[SOURCE] > kg.information_content([DISEASE])[DISEASE]


def test_a_pair_with_a_concept_outside_the_scope_is_refused_unless_it_is_standardised(kg) -> None:
    with pytest.raises(ValueError, match="outside the concept_filter"):
        kg.pairwise_similarity(SOURCE, CANCER, concept_filter=STANDARD_CONCEPTS)


def test_a_standardised_pair_scores_the_one_standard_concept_of_an_outside_concept(kg) -> None:
    similarity = kg.pairwise_similarity(
        SOURCE, CANCER, concept_filter=STANDARD_CONCEPTS, standardise=True
    )
    standard = kg.information_content([LUNG_CANCER], STANDARD_CONCEPTS)[LUNG_CANCER]

    assert similarity.information_content_a == standard
    assert (
        similarity.information_content_b
        == kg.information_content([CANCER], STANDARD_CONCEPTS)[CANCER]
    )


def test_a_concept_with_several_standard_concepts_has_the_union_of_their_lineages(kg) -> None:
    def lineage(concept_id: int) -> frozenset[int]:
        reached = kg.reach([concept_id], HierarchyDirection.UP, ACTIVE_CONCEPTS, TABLE)
        return reached[concept_id] | {concept_id}

    union = lineage(LUNG_CANCER) | lineage(LUNG)

    assert kg.common_ancestors(SOURCE_TWO, CANCER, standardise=True) == union & lineage(CANCER)
    assert kg.jaccard_similarity(SOURCE_TWO, CANCER, standardise=True) == pytest.approx(
        len(union & lineage(CANCER)) / len(union | lineage(CANCER))
    )


def test_a_concept_below_several_standard_concepts_is_as_specific_as_what_is_below_all_of_them(
    kg,
) -> None:
    similarity = kg.pairwise_similarity(SOURCE_TWO, CANCER, standardise=True)

    assert similarity.information_content_a == kg.information_content([UNMAPPED])[UNMAPPED]
    assert similarity.information_content_a >= kg.information_content([LUNG_CANCER])[LUNG_CANCER]
    assert similarity.information_content_a >= kg.information_content([LUNG])[LUNG]


def test_what_is_below_all_of_several_concepts_is_counted_with_the_concept_itself(kg) -> None:
    total = kg._scope_size(ACTIVE_CONCEPTS)

    assert kg._combined_information_content((CANCER, SMOKING_RELATED), ACTIVE_CONCEPTS, TABLE) == (
        pytest.approx(math.log2(total / 2))
    )


def test_a_standardised_concept_without_a_standard_concept_is_scored_as_itself(kg) -> None:
    with pytest.raises(ValueError, match="outside the concept_filter"):
        kg.pairwise_similarity(UNMAPPED, CANCER, concept_filter=STANDARD_CONCEPTS, standardise=True)
    assert (
        kg.pairwise_similarity(UNMAPPED, CANCER, standardise=True).common_ancestors == frozenset()
    )


def test_a_jaccard_of_a_concept_outside_a_given_scope_is_refused_unless_it_is_standardised(
    kg,
) -> None:
    with pytest.raises(ValueError, match="outside the concept_filter"):
        kg.jaccard_similarity(SOURCE, CANCER, concept_filter=STANDARD_CONCEPTS)
    assert kg.jaccard_similarity(SOURCE, CANCER) == 0.0
    assert kg.jaccard_similarity(SOURCE, CANCER, standardise=True) > 0


def test_a_standardised_concept_is_replaced_by_its_standard_concepts(kg) -> None:
    assert kg.jaccard_similarity(SOURCE, LUNG_CANCER, standardise=True) == 1.0
    assert SOURCE not in kg.common_ancestors(SOURCE, LUNG_CANCER, standardise=True)


def test_a_concept_the_scope_includes_never_scores_below_zero(kg) -> None:
    everything = ConceptFilter(concept_ids=(DISEASE,))
    score = kg.information_content([DISEASE], concept_filter=everything)[DISEASE]

    assert score == 0.0
    assert math.copysign(1.0, score) == 1.0


def test_the_information_content_is_the_same_when_read_again(kg) -> None:
    assert kg.information_content([DISEASE]) == kg.information_content([DISEASE])


def test_the_counts_are_kept_for_each_scope(kg) -> None:
    narrow = ConceptFilter(concept_ids=(DISEASE, CANCER))
    broad = kg.information_content([DISEASE])[DISEASE]

    assert kg.information_content([DISEASE], concept_filter=narrow)[DISEASE] == 0.0
    assert kg.information_content([DISEASE])[DISEASE] == broad


def test_no_concepts_have_no_information_content(kg) -> None:
    assert kg.information_content([]) == {}


def test_pairwise_similarity_scores_through_the_most_recent_ancestor(kg) -> None:
    similarity = kg.pairwise_similarity(LUNG_CANCER, CANCER, STANDARD_CONCEPTS)
    ancestor_ic = -math.log2(2 / IN_SCOPE)

    assert similarity.common_ancestors == {CANCER, DISEASE, OUTER_ROOT}
    assert similarity.most_recent_common_ancestors == {CANCER}
    assert similarity.ancestor_id == CANCER
    assert similarity.jaccard == pytest.approx(0.5)
    assert similarity.ancestor_information_content == pytest.approx(ancestor_ic)
    assert similarity.information_content_a == pytest.approx(math.log2(IN_SCOPE))
    assert similarity.information_content_b == pytest.approx(ancestor_ic)
    assert similarity.phenodigm == pytest.approx(math.sqrt(0.5 * ancestor_ic))


def test_pairwise_similarity_is_symmetric_in_its_scores(kg) -> None:
    forward = kg.pairwise_similarity(CANCER, SMOKING_RELATED)
    backward = kg.pairwise_similarity(SMOKING_RELATED, CANCER)

    assert forward.jaccard == backward.jaccard
    assert forward.ancestor_id == backward.ancestor_id == DISEASE
    assert forward.phenodigm == pytest.approx(backward.phenodigm)


def test_unrelated_concepts_score_zero_without_an_ancestor(kg) -> None:
    similarity = kg.pairwise_similarity(LUNG_CANCER, LUNG)

    assert similarity.ancestor_id is None
    assert similarity.ancestor_information_content == 0.0
    assert similarity.jaccard == 0.0
    assert similarity.phenodigm == 0.0


def test_a_concept_against_itself_is_as_similar_as_it_can_be(kg) -> None:
    similarity = kg.pairwise_similarity(CANCER, CANCER)

    assert similarity.jaccard == 1.0
    assert similarity.most_recent_common_ancestors == {CANCER}
    assert similarity.ancestor_information_content == similarity.information_content_a
