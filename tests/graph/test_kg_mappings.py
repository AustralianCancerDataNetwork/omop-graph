from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.hierarchy_cdm import (
    BEYOND,
    CANCER,
    COHORT,
    DISEASE,
    HIDDEN,
    LUNG_CANCER,
    SMOKING_RELATED,
    UPDATED,
    hierarchy_cdm,
)
from fixtures.mappings_cdm import (
    BRAND,
    EQ_ONE,
    EQ_ONE_TARGET,
    EQ_SPLIT,
    EQ_SPLIT_A,
    EQ_TWICE,
    EQ_TWICE_TARGET,
    EQ_TWO_IDS,
    EQ_TWO_IDS_LOINC,
    EQ_TWO_IDS_READ,
    ICDO,
    INGREDIENT,
    OTHER_SOURCE,
    REPLACED,
    SOURCE_ICD,
    SOURCE_READ,
    SPACED,
    SPLIT_A,
    SPLIT_B,
    SPLIT_SOURCE,
    STANDARD,
    mappings_cdm,
)
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import PredicateKind, PredicateSubkind
from omop_graph.graph.capabilities.concepts import UnknownConceptError
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import ClosureMode, EdgeFilter, MappingStrength
from omop_graph.graph.model.nodes import HeldMapping, MappingCardinality
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with mappings_cdm() as sessions:
        yield KnowledgeGraph(sessions)


@pytest.fixture(scope="module")
def hierarchy_kg() -> Iterator[KnowledgeGraph]:
    with hierarchy_cdm() as sessions:
        yield KnowledgeGraph(sessions)


@pytest.mark.parametrize(
    ("kind", "name", "strength"),
    [
        (PredicateKind.IDENTITY, "Exact equivalence", MappingStrength.EXACT),
        (PredicateKind.IDENTITY, "Near equivalence", MappingStrength.CLOSE),
        (PredicateKind.ASSOCIATION, "Mapping", MappingStrength.RELATED),
        (PredicateKind.IDENTITY, "Version lineage", None),
        (PredicateKind.ATTRIBUTE, "Mapping", None),
    ],
)
def test_a_subkind_is_a_mapping_of_one_strength_or_none(kind, name, strength) -> None:
    assert MappingStrength.of(PredicateSubkind(kind, name)) is strength


@pytest.mark.parametrize(
    ("subjects_of_object", "objects_of_subject", "expected"),
    [
        (1, 1, MappingCardinality.ONE_TO_ONE),
        (1, 2, MappingCardinality.ONE_TO_MANY),
        (3, 1, MappingCardinality.MANY_TO_ONE),
        (2, 2, MappingCardinality.MANY_TO_MANY),
        (1, 0, MappingCardinality.ONE_TO_NONE),
        (0, 1, MappingCardinality.NONE_TO_ONE),
        (0, 0, MappingCardinality.NONE_TO_NONE),
    ],
)
def test_the_cardinality_counts_the_subjects_of_the_object_and_the_objects_of_the_subject(
    subjects_of_object, objects_of_subject, expected
) -> None:
    assert MappingCardinality.of(subjects_of_object, objects_of_subject) is expected


def test_a_mapping_has_the_cardinality_of_its_valid_relationships(kg) -> None:
    edges = [
        (SPLIT_SOURCE, "Maps to", SPLIT_A),
        (SPLIT_SOURCE, "Maps to", SPLIT_B),
        (SOURCE_ICD, "Maps to", STANDARD),
        (SOURCE_READ, "Maps to", STANDARD),
    ]

    assert kg.cardinalities(edges) == dict(
        zip(
            edges,
            [
                MappingCardinality.MANY_TO_MANY,
                MappingCardinality.ONE_TO_MANY,
                MappingCardinality.MANY_TO_ONE,
                MappingCardinality.MANY_TO_ONE,
            ],
            strict=True,
        )
    )


def test_a_scope_keeps_the_edges_and_counts_the_cardinality_within_it(kg) -> None:
    maps_to = EdgeFilter(predicate_ids=frozenset({"Maps to"}))
    scope = ConceptFilter(concept_ids=(SPLIT_SOURCE, SPLIT_A))

    scoped = kg.mappings([SPLIT_SOURCE, OTHER_SOURCE], maps_to, concept_filter=scope)

    assert {(e.subject_id, e.object_id) for e in scoped} == {(SPLIT_SOURCE, SPLIT_A)}
    assert kg.cardinalities([(SPLIT_SOURCE, "Maps to", SPLIT_A)], scope) == {
        (SPLIT_SOURCE, "Maps to", SPLIT_A): MappingCardinality.ONE_TO_ONE
    }


def test_an_exact_equivalence_holds_only_one_to_one_over_every_exact_relationship(kg) -> None:
    edges = [
        (EQ_ONE, "SNOMED - LOINC eq", EQ_ONE_TARGET),
        (EQ_SPLIT, "SNOMED - LOINC eq", EQ_SPLIT_A),
        (EQ_TWO_IDS, "SNOMED - LOINC eq", EQ_TWO_IDS_LOINC),
        (EQ_TWO_IDS, "SNOMED - Read eq", EQ_TWO_IDS_READ),
        (EQ_TWO_IDS_LOINC, "LOINC - SNOMED eq", EQ_TWO_IDS),
        (EQ_TWICE, "SNOMED - LOINC eq", EQ_TWICE_TARGET),
        (EQ_TWICE, "SNOMED - Read eq", EQ_TWICE_TARGET),
    ]

    assert kg.held_mappings(edges) == {
        edges[0]: HeldMapping(MappingStrength.EXACT, MappingCardinality.ONE_TO_ONE),
        edges[1]: HeldMapping(MappingStrength.CLOSE, MappingCardinality.ONE_TO_MANY),
        edges[2]: HeldMapping(MappingStrength.CLOSE, MappingCardinality.ONE_TO_MANY),
        edges[3]: HeldMapping(MappingStrength.CLOSE, MappingCardinality.ONE_TO_MANY),
        edges[4]: HeldMapping(MappingStrength.CLOSE, MappingCardinality.MANY_TO_ONE),
        edges[5]: HeldMapping(MappingStrength.EXACT, MappingCardinality.ONE_TO_ONE),
        edges[6]: HeldMapping(MappingStrength.EXACT, MappingCardinality.ONE_TO_ONE),
    }
    assert kg.cardinalities(edges[2:4]) == dict.fromkeys(edges[2:4], MappingCardinality.ONE_TO_ONE)


def test_a_close_mapping_is_counted_with_the_exact_ones_that_hold_as_close(kg) -> None:
    maps_to = (EQ_TWO_IDS, "Maps to", EQ_TWO_IDS_LOINC)
    icdo = (ICDO, "ICDO - SNOMED", STANDARD)

    assert kg.cardinalities([maps_to])[maps_to] is MappingCardinality.ONE_TO_ONE
    assert kg.held_mappings([maps_to, icdo]) == {
        maps_to: HeldMapping(MappingStrength.CLOSE, MappingCardinality.ONE_TO_MANY),
        icdo: HeldMapping(MappingStrength.RELATED, MappingCardinality.ONE_TO_ONE),
    }


def test_an_edge_with_both_ends_in_the_source_is_listed_once(kg) -> None:
    brand_names = EdgeFilter(predicate_ids=frozenset({"Brand name of", "Has brand name"}))

    found = [
        (edge.subject_id, edge.predicate_id, edge.object_id)
        for edge in kg.mappings(None, brand_names, source="RxNorm")
    ]

    assert sorted(found) == [
        (BRAND, "Brand name of", INGREDIENT),
        (INGREDIENT, "Has brand name", BRAND),
    ]


def test_an_edge_is_listed_for_the_source_on_either_end(kg) -> None:
    maps_to = EdgeFilter(predicate_ids=frozenset({"Maps to", "Mapped from"}))

    from_source = {(e.subject_id, e.object_id) for e in kg.mappings(None, maps_to, source="Read")}

    assert from_source == {(SOURCE_READ, STANDARD), (STANDARD, SOURCE_READ)}


def test_the_predicate_reports_its_mapping_strength(kg) -> None:
    assert kg.predicate("Maps to").mapping_strength is MappingStrength.CLOSE
    assert kg.predicate("SNOMED - LOINC eq").mapping_strength is MappingStrength.EXACT
    assert kg.predicate("Concept replaced by").mapping_strength is None


def test_the_mapping_predicates_are_those_classified_as_mappings(kg) -> None:
    assert kg.mapping_predicates() == {
        "Maps to": MappingStrength.CLOSE,
        "Mapped from": MappingStrength.CLOSE,
        "SNOMED - LOINC eq": MappingStrength.EXACT,
        "LOINC - SNOMED eq": MappingStrength.EXACT,
        "SNOMED - Read eq": MappingStrength.EXACT,
        "Read - SNOMED eq": MappingStrength.EXACT,
        "Brand name of": MappingStrength.CLOSE,
        "Has brand name": MappingStrength.CLOSE,
        "ICDO - SNOMED": MappingStrength.RELATED,
        "SNOMED - ICDO": MappingStrength.RELATED,
    }


def test_a_non_standard_concept_maps_to_the_standard_concepts_by_maps_to(kg) -> None:
    assert kg.standard_mappings([SOURCE_ICD, SOURCE_READ, SPACED]) == {
        SOURCE_ICD: (STANDARD,),
        SOURCE_READ: (STANDARD,),
        SPACED: (STANDARD,),
    }


def test_a_standard_concept_and_an_unmapped_one_map_to_nothing(kg) -> None:
    assert kg.standard_mappings([STANDARD, INGREDIENT]) == {STANDARD: (), INGREDIENT: ()}


def test_mappings_are_not_worked_out_for_a_concept_that_does_not_exist(kg) -> None:
    with pytest.raises(UnknownConceptError) as raised:
        kg.standard_mappings([STANDARD, 999999, 999998])

    assert raised.value.concept_ids == (999999, 999998)


def test_the_strength_chooses_which_mappings_are_followed(kg) -> None:
    assert kg.standard_mappings([BRAND]) == {BRAND: ()}
    assert kg.standard_mappings([BRAND], MappingStrength.CLOSE) == {BRAND: (INGREDIENT,)}
    assert kg.standard_mappings([ICDO], MappingStrength.RELATED) == {ICDO: (STANDARD,)}


def test_a_concept_has_the_concepts_that_replace_it(kg) -> None:
    assert kg.replacements([REPLACED, STANDARD, 999999]) == {
        REPLACED: (STANDARD,),
        STANDARD: (),
        999999: (),
    }


def test_no_concepts_have_no_replacements(kg) -> None:
    assert kg.replacements([]) == {}


def test_parents_are_the_concept_ancestor_levels_by_default(hierarchy_kg) -> None:
    assert set(hierarchy_kg.parents(LUNG_CANCER)) == {DISEASE, COHORT}


WALK = ClosureMode.WALK


def test_a_scope_only_filters_the_parents_and_never_replaces_one(hierarchy_kg) -> None:
    standard = ConceptFilter(require_standard=True, include_classification=True)

    assert set(hierarchy_kg.parents(CANCER, standard, WALK)) == {DISEASE}
    assert set(hierarchy_kg.parents(CANCER, ACTIVE_CONCEPTS, WALK)) == {DISEASE, HIDDEN}


def test_a_scope_filters_the_parents_read_from_the_table(hierarchy_kg) -> None:
    assert hierarchy_kg.parents(LUNG_CANCER, ConceptFilter(concept_ids=(DISEASE,))) == (DISEASE,)


def test_a_deprecated_concept_has_the_parents_of_its_active_is_a_edges(hierarchy_kg) -> None:
    assert hierarchy_kg.parents(UPDATED, closure_mode=WALK) == (BEYOND,)


def test_the_is_a_parents_are_the_targets_of_active_is_a_edges(hierarchy_kg) -> None:
    assert set(hierarchy_kg.parents(LUNG_CANCER, closure_mode=WALK)) == {CANCER, SMOKING_RELATED}
    assert set(hierarchy_kg.parents(CANCER, closure_mode=WALK)) == {DISEASE, HIDDEN}


def test_the_children_are_one_level_down(hierarchy_kg) -> None:
    assert set(hierarchy_kg.children(DISEASE, closure_mode=WALK)) == {CANCER, SMOKING_RELATED}


def test_the_metadata_relationships_are_left_out_unless_the_filter_is_none(kg) -> None:
    assert "Has Module" not in {edge.predicate_id for edge in kg.mappings([STANDARD])}
    assert "Has Module" in {edge.predicate_id for edge in kg.mappings([STANDARD], None)}
