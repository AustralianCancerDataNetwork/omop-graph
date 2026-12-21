from __future__ import annotations

from fixtures.cdm_builders import ancestor, concept, is_a_classification, sqlite_cdm
from fixtures.mock_cdm import CONCEPT_META_ID, PARENT_CANCER_ID

from omop_graph.graph.kg import KnowledgeGraph


def test_get_potential_ancestors_batch_returns_only_real_ancestors(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    # CONCEPT_META_ID is a real concept but has no concept_ancestor row for 196653,
    # so it should be silently absent from the result, unlike PARENT_CANCER_ID.
    matches = mock_cdm_kg.get_potential_ancestors_batch(
        child_ids=(196653,), parent_ids=(PARENT_CANCER_ID, CONCEPT_META_ID)
    )

    assert set(matches[196653]) == {PARENT_CANCER_ID}
    match = matches[196653][PARENT_CANCER_ID]
    assert match.ancestor_concept_id == PARENT_CANCER_ID
    assert match.descendant_concept_id == 196653
    assert match.min_levels_of_separation == 2


def test_get_potential_ancestors_batch_no_matches_returns_empty_dict(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    matches = mock_cdm_kg.get_potential_ancestors_batch(
        child_ids=(196653,), parent_ids=(CONCEPT_META_ID,)
    )

    assert matches == {}


def test_get_potential_ancestors_batch_empty_parent_ids_returns_empty_dict(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    matches = mock_cdm_kg.get_potential_ancestors_batch(child_ids=(196653,), parent_ids=())

    assert matches == {}


def test_level_0_between_different_concepts_counts_and_a_concept_is_its_own_only_with_include_self() -> (
    None
):
    clinical_drug, branded_drug, ingredient = 740, 741, 742
    rows = [
        *(concept(concept_id) for concept_id in (clinical_drug, branded_drug, ingredient)),
        *(
            ancestor(concept_id, concept_id, 0)
            for concept_id in (clinical_drug, branded_drug, ingredient)
        ),
        ancestor(clinical_drug, branded_drug, 0),
        ancestor(ingredient, clinical_drug, 1),
        ancestor(ingredient, branded_drug, 1),
        *is_a_classification(),
    ]
    with sqlite_cdm(rows) as sessions:
        kg = KnowledgeGraph(sessions)

        match = kg.get_potential_ancestor(branded_drug, clinical_drug)
        assert match is not None
        assert match.min_levels_of_separation == 0
        assert kg.get_potential_ancestor(clinical_drug, clinical_drug) is None
        own = kg.get_potential_ancestor(clinical_drug, clinical_drug, include_self=True)
        assert own is not None
        assert own.min_levels_of_separation == 0
        assert kg.get_potential_ancestors_batch(
            (branded_drug,), (branded_drug, clinical_drug), include_self=True
        )[branded_drug].keys() == {branded_drug, clinical_drug}
        assert kg.ohdsi_ancestry([branded_drug], max_levels=0)[branded_drug].keys() == {
            clinical_drug
        }
        assert kg.get_potential_ancestors_batch((branded_drug,), (clinical_drug, ingredient))[
            branded_drug
        ].keys() == {clinical_drug, ingredient}
        assert kg.get_num_ancestors((branded_drug, clinical_drug, ingredient)) == {
            branded_drug: 2,
            clinical_drug: 1,
        }
