from __future__ import annotations

from fixtures.cdm_builders import ancestor, classified, concept, relationship, sqlite_cdm
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection, PredicateKind
from omop_graph.graph.kg import KnowledgeGraph


def test_entities_follow_the_given_concept_filter(mock_cdm_kg: KnowledgeGraph) -> None:
    assert list(mock_cdm_kg.entities(ConceptFilter(concept_ids=(196653,)))) == [196653]
    assert list(mock_cdm_kg.entities(limit=2)) == sorted(mock_cdm_kg.entities())[:2]
    assert list(mock_cdm_kg.entities(ConceptFilter(domains=("No such domain",)))) == []


def test_roots_leaves_and_singletons_follow_the_given_concept_filter(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    nothing = ConceptFilter(domains=("No such domain",))

    assert list(mock_cdm_kg.roots(nothing)) == []
    assert list(mock_cdm_kg.leaves(nothing)) == []
    assert list(mock_cdm_kg.singletons(nothing)) == []


def test_singletons_are_the_concepts_that_are_both_roots_and_leaves(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    roots, leaves = set(mock_cdm_kg.roots()), set(mock_cdm_kg.leaves())

    assert roots
    assert set(mock_cdm_kg.singletons()) == roots & leaves


def test_a_concept_with_only_a_level_0_parent_is_not_a_root() -> None:
    clinical_drug, branded_drug, alone = 700, 701, 702
    rows = [
        *(concept(concept_id) for concept_id in (clinical_drug, branded_drug, alone)),
        *(
            ancestor(concept_id, concept_id, 0)
            for concept_id in (clinical_drug, branded_drug, alone)
        ),
        ancestor(clinical_drug, branded_drug, 0),
        relationship("Is a", "Subsumes"),
        classified(
            "Is a",
            PredicateKind.HIERARCHY,
            "Taxonomic - up",
            generalises=True,
            direction=HierarchyDirection.UP,
        ),
    ]
    with sqlite_cdm(rows) as sessions:
        kg = KnowledgeGraph(sessions)

        assert set(kg.roots()) == {clinical_drug, alone}
        assert set(kg.leaves()) == {branded_drug, alone}
        assert set(kg.singletons()) == {alone}
