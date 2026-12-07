"""Entailment and walks over the strict Is a hierarchy, on a small CDM where it differs from concept_ancestor."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
from fixtures.helpers import MAPPED_FROM, MAPS_TO, SITE, SITE_OF, SUBSUMES, curie
from fixtures.hierarchy_cdm import (
    CANCER,
    COHORT,
    DISEASE,
    HIDDEN,
    LOOP_A,
    LOOP_B,
    LUNG,
    LUNG_CANCER,
    OUTER_ROOT,
    SMOKING_RELATED,
    SOURCE,
    SOURCE_LUNG,
    SOURCE_TWO,
    THORAX_ORGAN,
    UNMAPPED,
    UPDATED,
    hierarchy_cdm,
)
from oaklib.datamodels.vocabulary import IS_A
from oaklib.interfaces.obograph_interface import GraphTraversalMethod

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import SUBSUMES_FILTER
from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation


@pytest.fixture(scope="module")
def adapter() -> Iterator[OMOPAlchemyImplementation]:
    with hierarchy_cdm(complete_ancestry=True) as sessions:
        yield OMOPAlchemyImplementation(kg=KnowledgeGraph(sessions))


def test_closure_follows_active_is_a_edges_only(adapter) -> None:
    up = adapter.kg.closure([LUNG_CANCER, LUNG])

    assert up[LUNG_CANCER] == {CANCER, SMOKING_RELATED, DISEASE, HIDDEN, OUTER_ROOT}
    assert up[LUNG] == {THORAX_ORGAN}


def test_closure_reports_only_concepts_in_scope_but_walks_through_the_rest(adapter) -> None:
    scoped = adapter.kg.closure([LUNG_CANCER], concept_filter=adapter.concept_filter)

    assert scoped[LUNG_CANCER] == {CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT}


def test_closure_down_and_cycles_never_reach_the_start(adapter) -> None:
    assert adapter.kg.closure([DISEASE], SUBSUMES_FILTER)[DISEASE] == {
        CANCER,
        SMOKING_RELATED,
        LUNG_CANCER,
    }
    assert adapter.kg.closure([LOOP_A])[LOOP_A] == {LOOP_B}


def test_entailed_outgoing_generalises_the_fillers(adapter) -> None:
    assert set(adapter.entailed_outgoing_relationships(curie(LUNG_CANCER))) == {
        (IS_A, curie(CANCER)),
        (IS_A, curie(SMOKING_RELATED)),
        (IS_A, curie(DISEASE)),
        (IS_A, curie(OUTER_ROOT)),
        (SITE, curie(LUNG)),
        (SITE, curie(THORAX_ORGAN)),
        (MAPPED_FROM, curie(SOURCE)),
    }


def test_entailed_outgoing_respects_the_predicate_filter(adapter) -> None:
    assert set(adapter.entailed_outgoing_relationships(curie(LUNG_CANCER), [SITE])) == {
        (SITE, curie(LUNG)),
        (SITE, curie(THORAX_ORGAN)),
    }


def test_a_concept_with_no_site_on_it_or_above_it_has_none(adapter) -> None:
    assert list(adapter.entailed_outgoing_relationships(curie(CANCER), [SITE])) == []


def test_entailed_incoming_reaches_through_descendants(adapter) -> None:
    assert set(adapter.entailed_incoming_relationships(curie(THORAX_ORGAN))) == {
        (IS_A, curie(LUNG)),
        (SITE, curie(LUNG_CANCER)),
    }
    assert set(adapter.entailed_incoming_relationships(curie(DISEASE), [IS_A])) == {
        (IS_A, curie(CANCER)),
        (IS_A, curie(SMOKING_RELATED)),
        (IS_A, curie(LUNG_CANCER)),
    }


def test_entailed_incoming_is_the_mirror_of_outgoing(adapter) -> None:
    outgoing = {
        (curie(LUNG_CANCER), p, o)
        for p, o in adapter.entailed_outgoing_relationships(curie(LUNG_CANCER))
    }
    incoming = {
        (s, p, o)
        for o in (
            curie(c)
            for c in (CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, LUNG, THORAX_ORGAN, SOURCE)
        )
        for p, s in adapter.entailed_incoming_relationships(o)
        if s == curie(LUNG_CANCER)
    }

    assert incoming == outgoing


def test_entailed_between(adapter) -> None:
    assert set(adapter.entailed_relationships_between(curie(LUNG_CANCER), curie(DISEASE))) == {IS_A}
    assert set(adapter.entailed_relationships_between(curie(LUNG_CANCER), curie(THORAX_ORGAN))) == {
        SITE
    }
    assert list(adapter.entailed_relationships_between(curie(DISEASE), curie(LUNG_CANCER))) == []
    assert list(adapter.entailed_relationships_between(curie(LUNG_CANCER), curie(UPDATED))) == []
    assert list(adapter.entailed_relationships_between(curie(LUNG_CANCER), curie(COHORT))) == []


def test_by_curie_variants_delegate(adapter) -> None:
    assert set(adapter.entailed_outgoing_relationships_by_curie(curie(LUNG))) == {
        (IS_A, curie(THORAX_ORGAN)),
        (SITE_OF, curie(LUNG_CANCER)),
    }
    assert set(adapter.entailed_incoming_relationships_by_curie(curie(LUNG))) == {
        (SITE, curie(LUNG_CANCER)),
        (MAPS_TO, curie(SOURCE_TWO)),
        (MAPS_TO, curie(SOURCE_LUNG)),
    }


def test_a_mapping_is_not_generalised_up_the_hierarchy(adapter) -> None:
    assert set(adapter.entailed_outgoing_relationships(curie(SOURCE_TWO), [MAPS_TO])) == {
        (MAPS_TO, curie(LUNG_CANCER)),
        (MAPS_TO, curie(LUNG)),
    }
    assert set(adapter.entailed_incoming_relationships(curie(THORAX_ORGAN), [MAPS_TO])) == set()


def test_a_relationship_that_does_not_generalise_is_stored_edges_only(adapter) -> None:
    assert set(adapter.entailed_outgoing_relationships(curie(LUNG), [SITE_OF])) == {
        (SITE_OF, curie(LUNG_CANCER))
    }


def test_a_named_down_relationship_is_stored_edges_only(adapter) -> None:
    asked = set(adapter.relationships(predicates=[SUBSUMES], include_entailed=True))

    assert (curie(DISEASE), SUBSUMES, curie(CANCER)) in asked
    assert (curie(CANCER), SUBSUMES, curie(LUNG_CANCER)) in asked
    assert (curie(DISEASE), SUBSUMES, curie(LUNG_CANCER)) not in asked
    assert {
        subject
        for subject, _, _ in adapter.relationships(
            subjects=[curie(DISEASE), curie(CANCER)], predicates=[SUBSUMES], include_entailed=True
        )
    } == {curie(DISEASE), curie(CANCER)}


def test_relationships_with_include_entailed_inverts(adapter) -> None:
    assert set(
        adapter.relationships(
            subjects=[curie(DISEASE)], predicates=[IS_A], include_entailed=True, invert=True
        )
    ) == {
        (curie(DISEASE), IS_A, curie(CANCER)),
        (curie(DISEASE), IS_A, curie(SMOKING_RELATED)),
        (curie(DISEASE), IS_A, curie(LUNG_CANCER)),
    }


def test_every_entailed_relationship_is_streamed_once(adapter) -> None:
    streamed = list(adapter._all_entailed_relationships())

    assert len(streamed) == len(set(streamed))
    assert (curie(LUNG_CANCER), IS_A, curie(DISEASE)) in streamed
    assert (curie(LUNG_CANCER), SITE, curie(THORAX_ORGAN)) in streamed
    assert not any(s == curie(COHORT) for s, _, _ in streamed)
    assert (curie(CANCER), IS_A, curie(UPDATED)) in streamed
    assert (curie(LUNG_CANCER), IS_A, curie(UPDATED)) not in streamed
    assert not any(s == curie(UPDATED) for s, _, _ in streamed)
    assert set(adapter.relationships(include_entailed=True, predicates=[SITE])) == {
        (curie(LUNG_CANCER), SITE, curie(LUNG)),
        (curie(LUNG_CANCER), SITE, curie(THORAX_ORGAN)),
    }


def test_the_graph_requires_subjects_or_objects(adapter) -> None:
    with pytest.raises(ValueError):
        list(adapter.kg.entailed_relationships(None, None))


def test_ancestors_of_a_standard_concept_are_read_from_the_table_within_scope(adapter) -> None:
    assert set(adapter.ancestors(curie(LUNG_CANCER))) == {
        curie(c) for c in (LUNG_CANCER, CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, COHORT)
    }
    assert set(adapter.ancestors(curie(LUNG_CANCER), reflexive=False)) == {
        curie(c) for c in (CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, COHORT)
    }


def test_ancestors_follow_several_predicates_at_once(adapter) -> None:
    assert set(adapter.ancestors(curie(LUNG_CANCER), [IS_A, SITE], reflexive=False)) == {
        curie(c) for c in (CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, LUNG, THORAX_ORGAN)
    }
    assert set(adapter.ancestors(curie(LUNG_CANCER), [SITE], reflexive=False)) == {curie(LUNG)}


def test_ancestors_take_many_starts_and_are_not_reflexive_over_each_other(adapter) -> None:
    starts = [curie(CANCER), curie(LUNG_CANCER)]

    assert set(adapter.ancestors(starts, reflexive=False)) == {
        curie(c) for c in (SMOKING_RELATED, DISEASE, OUTER_ROOT, COHORT)
    }


def test_no_predicates_read_the_table_and_any_predicates_walk_the_edges(adapter) -> None:
    table = set(adapter.ancestors(curie(LUNG_CANCER), reflexive=False))
    only_is_a = set(adapter.ancestors(curie(LUNG_CANCER), [IS_A], reflexive=False))
    with_site = set(adapter.ancestors(curie(LUNG_CANCER), [IS_A, SITE], reflexive=False))

    assert curie(COHORT) in table
    assert curie(COHORT) not in only_is_a
    assert curie(COHORT) not in with_site


def test_entailment_stays_on_the_is_a_hierarchy_where_the_table_is_wider(adapter) -> None:
    entailed = set(
        adapter.ancestors(curie(LUNG_CANCER), [IS_A], method=GraphTraversalMethod.ENTAILMENT)
    )
    table = set(adapter.ancestors(curie(LUNG_CANCER), reflexive=False))

    assert curie(COHORT) in table
    assert curie(COHORT) not in entailed
    assert table - {curie(COHORT)} == entailed
    assert set(adapter.ancestors(curie(LUNG_CANCER), [IS_A], reflexive=False)) == entailed


def test_descendants_and_their_count(adapter) -> None:
    assert set(adapter.descendants(curie(DISEASE), reflexive=False)) == {
        curie(c) for c in (CANCER, SMOKING_RELATED, LUNG_CANCER)
    }
    assert adapter.descendant_count(curie(DISEASE), reflexive=False) == 3
    assert set(adapter.descendants(curie(OUTER_ROOT), reflexive=False)) == {
        curie(CANCER),
        curie(LUNG_CANCER),
    }


def test_cycles_end_and_unknown_starts_are_left_out(adapter) -> None:
    graph = adapter.ancestor_graph(curie(LOOP_A))

    assert {node.id for node in graph.nodes} >= {curie(LOOP_A), curie(LOOP_B)}
    assert list(adapter.ancestors("OMOP:999999")) == []
    assert list(adapter.ancestors("OMOP:999999", reflexive=False)) == []


def test_the_ancestor_graph_stays_connected_through_concepts_outside_the_scope(adapter) -> None:
    graph = adapter.ancestor_graph(curie(LUNG_CANCER))

    assert {node.id for node in graph.nodes if node.type == "CLASS"} == {
        curie(c) for c in (LUNG_CANCER, CANCER, SMOKING_RELATED, DISEASE, HIDDEN, OUTER_ROOT)
    }
    assert {(e.sub, e.pred, e.obj) for e in graph.edges} == {
        (curie(LUNG_CANCER), IS_A, curie(CANCER)),
        (curie(LUNG_CANCER), IS_A, curie(SMOKING_RELATED)),
        (curie(CANCER), IS_A, curie(DISEASE)),
        (curie(CANCER), IS_A, curie(HIDDEN)),
        (curie(SMOKING_RELATED), IS_A, curie(DISEASE)),
        (curie(HIDDEN), IS_A, curie(OUTER_ROOT)),
    }
    assert {node.id: node.lbl for node in graph.nodes}[curie(CANCER)] == f"Concept {CANCER}"


def test_the_descendant_graph_and_a_start_without_edges(adapter) -> None:
    graph = adapter.descendant_graph([curie(DISEASE)])

    assert {e.sub for e in graph.edges} == {
        curie(c) for c in (CANCER, SMOKING_RELATED, LUNG_CANCER)
    }
    assert {n.id for n in adapter.ancestor_graph(curie(COHORT)).nodes} == {curie(COHORT)}


def test_paths_run_through_the_ancestor_graph(adapter) -> None:
    paths = set(adapter.paths([curie(LUNG_CANCER)], [curie(DISEASE)]))

    assert paths
    assert {s for s, _, _ in paths} == {curie(LUNG_CANCER)}
    assert {o for _, o, _ in paths} == {curie(DISEASE)}


def test_a_concept_node(adapter) -> None:
    node = adapter.node(curie(LUNG_CANCER), include_metadata=True)

    assert (node.id, node.lbl, node.type) == (
        curie(LUNG_CANCER),
        f"Concept {LUNG_CANCER}",
        "CLASS",
    )
    assert {(s.val, s.lang) for s in node.meta.synonyms} == {
        ("Lung neoplasm", "en"),
        ("Cancer de pulmon", "es"),
    }
    assert [x.val for x in node.meta.xrefs] == [f"SNOMED:C{LUNG_CANCER}"]
    assert not node.meta.deprecated


def test_a_deprecated_and_a_predicate_node(adapter) -> None:
    assert adapter.node(curie(UPDATED), include_metadata=True).meta.deprecated is True
    predicate = adapter.node(SITE)
    assert (predicate.lbl, predicate.type) == ("Has finding site", "PROPERTY")
    assert adapter.node("OMOP:999999") is None
    with pytest.raises(ValueError, match="does not exist"):
        adapter.node("OMOP:999999", strict=True)
    assert adapter.node(curie(CANCER), expand_curies=True).id != curie(CANCER)


def test_synonyms_of_many_concepts(adapter) -> None:
    found = list(adapter.synonym_property_values([curie(LUNG_CANCER), curie(CANCER)]))

    assert {c for c, _ in found} == {curie(LUNG_CANCER)}
    assert {spv.pred for _, spv in found} == {"hasExactSynonym"}


@pytest.fixture(scope="module")
def standardising(adapter) -> OMOPAlchemyImplementation:
    return OMOPAlchemyImplementation(kg=adapter.kg, standardise=True)


def test_a_concept_stands_for_its_standard_concepts(adapter) -> None:
    assert adapter.kg.standardise([LUNG_CANCER, SOURCE, SOURCE_TWO, UNMAPPED]) == {
        LUNG_CANCER: (LUNG_CANCER,),
        SOURCE: (LUNG_CANCER,),
        SOURCE_TWO: (LUNG_CANCER, LUNG),
        UNMAPPED: (),
    }


def test_a_non_standard_concept_has_no_ancestors_by_default(adapter) -> None:
    assert list(adapter.ancestors(curie(SOURCE), reflexive=False)) == []


def test_a_non_standard_concept_takes_the_ancestors_of_its_standard_concepts(
    standardising,
) -> None:
    assert set(standardising.ancestors(curie(SOURCE), reflexive=False)) == {
        curie(c) for c in (LUNG_CANCER, CANCER, SMOKING_RELATED, DISEASE, OUTER_ROOT, COHORT)
    }
    assert set(standardising.ancestors(curie(SOURCE_LUNG), reflexive=False)) == {
        curie(LUNG),
        curie(THORAX_ORGAN),
    }
    assert list(standardising.ancestors(curie(UNMAPPED), reflexive=False)) == [curie(COHORT)]


def test_a_concept_with_several_standard_concepts_walks_through_each_with_standardise(
    adapter, standardising
) -> None:
    assert set(standardising.ancestors(curie(SOURCE_TWO), reflexive=False)) == set(
        adapter.ancestors(curie(LUNG_CANCER))
    ) | set(adapter.ancestors(curie(LUNG)))


def test_a_standard_concept_walks_as_before_with_standardise(adapter, standardising) -> None:
    assert set(standardising.ancestors(curie(LUNG_CANCER))) == set(
        adapter.ancestors(curie(LUNG_CANCER))
    )


def test_a_non_standard_concept_takes_the_entailed_relationships_of_its_standard_concepts(
    adapter, standardising
) -> None:
    own = set(adapter.entailed_outgoing_relationships(curie(SOURCE), [IS_A, SITE]))
    assert own == set()
    assert set(standardising.entailed_outgoing_relationships(curie(SOURCE), [IS_A, SITE])) == {
        (IS_A, curie(CANCER)),
        (IS_A, curie(DISEASE)),
        (IS_A, curie(SMOKING_RELATED)),
        (IS_A, curie(OUTER_ROOT)),
        (SITE, curie(LUNG)),
        (SITE, curie(THORAX_ORGAN)),
    }


def test_a_stand_in_does_not_lend_its_identity_relationships(adapter, standardising) -> None:
    triples = set(standardising.relationships(subjects=[curie(SOURCE)], include_entailed=True))

    assert triples >= {(curie(SOURCE), MAPS_TO, curie(LUNG_CANCER))}
    assert not {t for t in triples if t[1] == MAPPED_FROM}
    assert not {t for t in triples if t[0] == t[2]}


def test_entailed_relationships_are_reported_for_the_concept_that_stands_in(standardising) -> None:
    triples = set(
        standardising.relationships(
            subjects=[curie(SOURCE)], predicates=[SITE], include_entailed=True
        )
    )

    assert triples == {
        (curie(SOURCE), SITE, curie(LUNG)),
        (curie(SOURCE), SITE, curie(THORAX_ORGAN)),
    }


def test_climbing_the_parents_reaches_the_ancestors(adapter) -> None:
    for concept in (LUNG_CANCER, CANCER, SMOKING_RELATED, DISEASE, LUNG):
        found: set[str] = set()
        frontier = [curie(concept)]
        while frontier:
            frontier = [
                parent
                for child in frontier
                for parent in adapter.hierarchical_parents(child)
                if parent not in found
            ]
            found.update(frontier)

        assert found == set(adapter.ancestors(curie(concept), reflexive=False)) - {curie(COHORT)}


def test_a_parent_outside_the_adapters_scope_is_replaced_by_its_own_parents(adapter) -> None:
    assert set(adapter.hierarchical_parents(curie(CANCER))) == {curie(DISEASE), curie(OUTER_ROOT)}


def test_an_empty_predicate_list_follows_nothing_and_none_reads_the_table(adapter) -> None:
    assert list(adapter.ancestors(curie(LUNG_CANCER), [], reflexive=False)) == []
    assert list(adapter.descendants(curie(DISEASE), [], reflexive=False)) == []
    assert set(adapter.ancestors(curie(LUNG_CANCER), None, reflexive=False)) == set(
        adapter.ancestors(curie(LUNG_CANCER), reflexive=False)
    )
    assert set(adapter.ancestors(curie(LUNG_CANCER), None, reflexive=False)) > set(
        adapter.ancestors(curie(LUNG_CANCER), [IS_A], reflexive=False)
    )


def test_a_predicate_that_leads_the_wrong_way_is_refused_with_the_one_to_pass(adapter) -> None:
    with pytest.raises(ValueError, match="ancestors was given .*Subsumes.*children.*subClassOf"):
        list(adapter.ancestors(curie(CANCER), [SUBSUMES]))
    with pytest.raises(ValueError, match="descendants was given .*Subsumes.*parents.*subClassOf"):
        list(adapter.descendants(curie(CANCER), [SUBSUMES]))


def test_the_graphs_and_the_entailed_walks_refuse_it_too(adapter) -> None:
    with pytest.raises(ValueError, match="Subsumes"):
        adapter.ancestor_graph([curie(CANCER)], [SUBSUMES])
    with pytest.raises(ValueError, match="Subsumes"):
        adapter.descendant_graph([curie(CANCER)], [SUBSUMES])
    with pytest.raises(ValueError, match="Subsumes"):
        list(adapter.ancestors(curie(CANCER), [SUBSUMES], method=GraphTraversalMethod.ENTAILMENT))
    with pytest.raises(ValueError, match="Subsumes"):
        list(adapter.descendants(curie(CANCER), [SUBSUMES], method=GraphTraversalMethod.ENTAILMENT))


def test_one_predicate_of_a_list_that_leads_the_wrong_way_refuses_the_call(adapter) -> None:
    with pytest.raises(ValueError, match="Subsumes"):
        list(adapter.ancestors(curie(CANCER), [IS_A, SUBSUMES]))


def test_a_predicate_without_a_direction_is_accepted_both_ways(adapter) -> None:
    assert set(adapter.ancestors(curie(LUNG_CANCER), [SITE], reflexive=False)) == {curie(LUNG)}
    assert set(adapter.descendants(curie(LUNG), [SITE], reflexive=False)) == {curie(LUNG_CANCER)}


def test_the_hop_names_the_parents_it_replaced(adapter, caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="omop_graph.oaklib_interface.basic_ontology"):
        adapter.hierarchical_parents(curie(CANCER))

    assert f"1 concept ({HIDDEN})" in caplog.text


def test_a_predicate_without_a_reverse_is_named_when_descendants_follows_nothing(
    adapter, caplog
) -> None:
    with caplog.at_level(logging.DEBUG, logger="omop_graph.oaklib_interface.obograph"):
        list(adapter.descendants(curie(DISEASE), ["OMOP_REL:Not%20a%20relationship"]))

    assert "Not a relationship" in caplog.text
