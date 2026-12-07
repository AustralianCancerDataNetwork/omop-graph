from __future__ import annotations

import pytest
from fixtures.cdm_builders import (
    ancestor,
    classified,
    concept,
    edge_pair,
    is_a_classification,
    relationship,
    sqlite_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection, PredicateKind
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import IS_A_FILTER, ClosureMode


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


def test_the_table_reads_level_0_and_a_walk_reads_the_edges() -> None:
    parent, child, alone = 710, 711, 712
    rows = [
        *(concept(concept_id) for concept_id in (parent, child, alone)),
        *(ancestor(concept_id, concept_id, 0) for concept_id in (parent, child, alone)),
        ancestor(parent, child, 0),
        *is_a_classification(),
    ]
    with sqlite_cdm(rows) as sessions:
        kg = KnowledgeGraph(sessions)

        assert set(kg.roots(closure_mode=ClosureMode.TABLE)) == {parent, alone}
        assert set(kg.roots(edge_filter=IS_A_FILTER, closure_mode=ClosureMode.WALK)) == {
            parent,
            child,
            alone,
        }
        assert set(kg.leaves(closure_mode=ClosureMode.WALK)) == {parent, child, alone}


def test_a_walk_without_an_edge_filter_follows_every_edge() -> None:
    parent, child, alone = 720, 721, 722
    rows = [
        *(concept(concept_id) for concept_id in (parent, child, alone)),
        *is_a_classification(),
        *edge_pair(child, "Is a", "Subsumes", parent),
    ]
    with sqlite_cdm(rows) as sessions:
        kg = KnowledgeGraph(sessions)

        assert set(kg.roots(closure_mode=ClosureMode.WALK)) == {alone}
        assert set(kg.singletons(closure_mode=ClosureMode.WALK)) == {alone}


def test_the_table_takes_no_edge_filter() -> None:
    rows = [concept(730), ancestor(730, 730, 0), *is_a_classification()]
    with sqlite_cdm(rows) as sessions:
        kg = KnowledgeGraph(sessions)

        for enumerate_ in (kg.roots, kg.leaves, kg.singletons):
            with pytest.raises(ValueError, match="TABLE"):
                list(enumerate_(edge_filter=IS_A_FILTER))
