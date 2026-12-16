"""Mappings served as SSSOM, on a small CDM with every kind of mapping edge."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.cdm_builders import START
from fixtures.helpers import curie
from fixtures.mappings_cdm import (
    BRAND,
    EQ_ONE,
    EQ_ONE_TARGET,
    EQ_SPLIT,
    EQ_SPLIT_A,
    EQ_SPLIT_B,
    EQ_TWICE,
    EQ_TWICE_TARGET,
    EQ_TWO_IDS,
    EQ_TWO_IDS_LOINC,
    EQ_TWO_IDS_READ,
    ICDO,
    INGREDIENT,
    OTHER_SOURCE,
    REPLACED,
    SHARED_SOURCE,
    SHARED_STANDARD,
    SOURCE_ICD,
    SOURCE_READ,
    SPACED,
    SPLIT_A,
    SPLIT_B,
    SPLIT_SOURCE,
    STANDARD,
    UNIQUE_SOURCE,
    UNIQUE_STANDARD,
    mappings_cdm,
    named,
)
from oaklib.datamodels.vocabulary import (
    HAS_DBXREF,
    SKOS_CLOSE_MATCH,
    SKOS_EXACT_MATCH,
    SKOS_RELATED_MATCH,
)
from omop_alchemy.cdm.query import ConceptFilter
from sssom.constants import SEMAPV

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation
from omop_graph.oaklib_interface.unsupported import OMOPUnsupportedError


@pytest.fixture(scope="module")
def adapter() -> Iterator[OMOPAlchemyImplementation]:
    with mappings_cdm() as sessions:
        yield OMOPAlchemyImplementation(kg=KnowledgeGraph(sessions))


def summary(mappings) -> set[tuple[str, str, str]]:
    return {(m.subject_id, m.predicate_id, m.object_id) for m in mappings}


def test_a_one_to_one_equivalence_is_an_exact_match(adapter) -> None:
    mappings = list(adapter.sssom_mappings([curie(EQ_ONE)]))

    assert summary(mappings) == {
        (named(EQ_ONE), SKOS_EXACT_MATCH, named(EQ_ONE_TARGET)),
        (curie(EQ_ONE), HAS_DBXREF, f"SNOMED:C{EQ_ONE}"),
    }
    mapping = next(m for m in mappings if m.predicate_id == SKOS_EXACT_MATCH)
    assert (mapping.subject_source, mapping.object_source) == (
        adapter.codec.vocabulary_curie("SNOMED"),
        adapter.codec.vocabulary_curie("LOINC"),
    )
    assert mapping.mapping_justification == SEMAPV.UnspecifiedMatching.value
    assert mapping.mapping_date == START.isoformat()
    assert str(mapping.mapping_cardinality) == "1:1"
    assert mapping.comment == "OMOP relationship SNOMED - LOINC eq"


def test_maps_to_is_a_close_match_even_when_it_is_one_to_one(adapter) -> None:
    mappings = list(adapter.sssom_mappings([curie(UNIQUE_SOURCE)]))

    assert summary(mappings) == {
        (named(UNIQUE_SOURCE), SKOS_CLOSE_MATCH, named(UNIQUE_STANDARD)),
        (curie(UNIQUE_SOURCE), HAS_DBXREF, f"ICD10CM:C{UNIQUE_SOURCE}"),
    }
    mapping = next(m for m in mappings if m.predicate_id == SKOS_CLOSE_MATCH)
    assert str(mapping.mapping_cardinality) == "1:1"
    assert mapping.comment == "OMOP relationship Maps to"


def test_a_mapping_is_labelled_with_the_names_of_its_concepts(adapter) -> None:
    mappings = {m.predicate_id: m for m in adapter.sssom_mappings([curie(UNIQUE_SOURCE)])}
    transitive = next(adapter.get_transitive_mappings_by_curie(curie(UNIQUE_SOURCE)))

    close = mappings[SKOS_CLOSE_MATCH]
    assert (close.subject_label, close.object_label) == (
        f"Concept {UNIQUE_SOURCE}",
        f"Concept {UNIQUE_STANDARD}",
    )
    assert mappings[HAS_DBXREF].subject_label == f"Concept {UNIQUE_SOURCE}"
    assert (transitive.subject_label, transitive.object_label) == (
        close.subject_label,
        close.object_label,
    )


def test_an_equivalence_that_is_not_one_to_one_is_a_close_match(adapter) -> None:
    mappings = [
        m for m in adapter.sssom_mappings([curie(EQ_SPLIT)]) if m.predicate_id != HAS_DBXREF
    ]

    assert {m.object_id: (m.predicate_id, str(m.mapping_cardinality)) for m in mappings} == {
        named(EQ_SPLIT_A): (SKOS_CLOSE_MATCH, "1:n"),
        named(EQ_SPLIT_B): (SKOS_CLOSE_MATCH, "1:n"),
    }


def test_an_equivalence_one_to_one_under_each_of_two_relationships_is_a_close_match(
    adapter,
) -> None:
    mappings = {
        m.object_id: (m.predicate_id, str(m.mapping_cardinality))
        for m in adapter.sssom_mappings([curie(EQ_TWO_IDS), curie(EQ_TWICE)])
        if m.predicate_id != HAS_DBXREF
    }

    assert mappings == {
        named(EQ_TWO_IDS_LOINC): (SKOS_CLOSE_MATCH, "1:n"),
        named(EQ_TWO_IDS_READ): (SKOS_CLOSE_MATCH, "1:n"),
        named(EQ_TWICE_TARGET): (SKOS_EXACT_MATCH, "1:1"),
    }


def test_every_mapping_declares_that_its_cardinality_is_counted_by_predicate(adapter) -> None:
    mappings = [m for m in adapter.sssom_mappings() if m.predicate_id != HAS_DBXREF]
    transitive = list(adapter.get_transitive_mappings_by_curie(curie(SPLIT_SOURCE)))

    assert {tuple(m.cardinality_scope) for m in (*mappings, *transitive)} == {("predicate_id",)}


def test_a_mapping_that_is_not_one_to_one_is_a_close_match_with_its_cardinality(adapter) -> None:
    def cardinalities(subject: int) -> dict[str, tuple[str, str]]:
        return {
            m.object_id: (m.predicate_id, str(m.mapping_cardinality))
            for m in adapter.sssom_mappings([curie(subject)])
            if m.predicate_id != HAS_DBXREF
        }

    assert cardinalities(SPLIT_SOURCE) == {
        named(SPLIT_A): (SKOS_CLOSE_MATCH, "n:n"),
        named(SPLIT_B): (SKOS_CLOSE_MATCH, "1:n"),
    }
    assert cardinalities(OTHER_SOURCE) == {named(SPLIT_A): (SKOS_CLOSE_MATCH, "n:1")}
    assert cardinalities(SPLIT_B) == {named(SPLIT_SOURCE): (SKOS_CLOSE_MATCH, "n:1")}
    assert cardinalities(SOURCE_ICD) == {named(STANDARD): (SKOS_CLOSE_MATCH, "n:1")}


def test_a_standard_concept_is_the_subject_of_every_mapping_to_it(adapter) -> None:
    assert summary(adapter.sssom_mappings([curie(STANDARD)])) == {
        (named(STANDARD), SKOS_CLOSE_MATCH, named(SOURCE_ICD)),
        (named(STANDARD), SKOS_CLOSE_MATCH, named(SOURCE_READ)),
        (named(STANDARD), SKOS_CLOSE_MATCH, named(SPACED)),
        (named(STANDARD), SKOS_RELATED_MATCH, named(ICDO)),
        (curie(STANDARD), HAS_DBXREF, f"SNOMED:C{STANDARD}"),
    }


def test_each_kind_of_relationship_has_its_own_predicate(adapter) -> None:
    assert summary(adapter.sssom_mappings([curie(BRAND), curie(ICDO)])) >= {
        (named(BRAND), SKOS_CLOSE_MATCH, named(INGREDIENT)),
        (named(ICDO), SKOS_RELATED_MATCH, named(STANDARD)),
    }


def test_version_lineage_self_maps_and_deprecated_edges_are_not_mappings(adapter) -> None:
    every = summary(adapter.sssom_mappings())

    assert not any(named(REPLACED) in (s, o) for s, _, o in every if _ != HAS_DBXREF)
    assert (named(STANDARD), SKOS_CLOSE_MATCH, named(STANDARD)) not in every
    assert (named(SOURCE_READ), SKOS_CLOSE_MATCH, named(REPLACED)) not in every


def test_a_vocabulary_code_gives_the_mappings_of_its_concept(adapter) -> None:
    by_code = summary(adapter.sssom_mappings([f"ICD10CM:C{SOURCE_ICD}"]))

    assert by_code == summary(adapter.sssom_mappings([curie(SOURCE_ICD)]))
    assert (named(SOURCE_ICD), SKOS_CLOSE_MATCH, named(STANDARD)) in by_code


def test_a_vocabulary_that_is_not_a_curie_prefix_gets_a_safe_one(adapter) -> None:
    mappings = list(adapter.sssom_mappings([curie(SPACED)]))

    assert (curie(SPACED), HAS_DBXREF, named(SPACED)) in summary(mappings)
    assert {m.subject_source for m in mappings} == {
        adapter.codec.vocabulary_curie("Nebraska Lexicon")
    }
    by_curie = summary(mappings)
    assert summary(adapter.sssom_mappings([f"Nebraska_Lexicon:C{SPACED}"])) == by_curie
    assert summary(adapter.sssom_mappings([f"Nebraska Lexicon:C{SPACED}"])) == by_curie
    for source in (
        "Nebraska_Lexicon",
        "Nebraska Lexicon",
        adapter.codec.vocabulary_curie("Nebraska Lexicon"),
    ):
        assert summary(adapter.sssom_mappings([curie(STANDARD)], source=source)) == {
            (named(STANDARD), SKOS_CLOSE_MATCH, named(SPACED))
        }


def test_mappings_can_be_limited_to_a_vocabulary(adapter) -> None:
    assert summary(adapter.sssom_mappings([curie(STANDARD)], source="Read")) == {
        (named(STANDARD), SKOS_CLOSE_MATCH, named(SOURCE_READ))
    }


def test_every_mapping_is_listed_in_both_directions_with_the_cross_references_in_scope(
    adapter,
) -> None:
    every = summary(adapter.sssom_mappings())

    assert (named(SOURCE_ICD), SKOS_CLOSE_MATCH, named(STANDARD)) in every
    assert (named(STANDARD), SKOS_CLOSE_MATCH, named(SOURCE_ICD)) in every
    assert (curie(STANDARD), HAS_DBXREF, f"SNOMED:C{STANDARD}") in every
    assert (curie(SOURCE_ICD), HAS_DBXREF, f"ICD10CM:C{SOURCE_ICD}") not in every


def test_mappings_by_source(adapter) -> None:
    assert summary(adapter.sssom_mappings_by_source("RxNorm")) == {
        (named(BRAND), SKOS_CLOSE_MATCH, named(INGREDIENT)),
        (named(INGREDIENT), SKOS_CLOSE_MATCH, named(BRAND)),
        (curie(INGREDIENT), HAS_DBXREF, f"RxNorm:C{INGREDIENT}"),
    }


def test_simple_mappings(adapter) -> None:
    assert set(adapter.simple_mappings_by_curie(curie(SOURCE_ICD))) == {
        (SKOS_CLOSE_MATCH, named(STANDARD)),
        (HAS_DBXREF, f"ICD10CM:C{SOURCE_ICD}"),
    }
    assert (curie(BRAND), SKOS_CLOSE_MATCH, named(INGREDIENT)) in set(
        adapter.simple_mappings([curie(BRAND)])
    )


def test_the_cross_reference_is_not_an_alias(adapter) -> None:
    assert HAS_DBXREF not in adapter.entity_alias_map(curie(STANDARD))


def test_transitive_mappings_go_from_a_source_concept_to_its_standard_concepts(adapter) -> None:
    mappings = list(adapter.get_transitive_mappings_by_curie(curie(UNIQUE_SOURCE)))

    assert summary(mappings) == {(named(UNIQUE_SOURCE), SKOS_CLOSE_MATCH, named(UNIQUE_STANDARD))}
    assert {m.subject_source for m in mappings} == {adapter.codec.vocabulary_curie("ICD10CM")}
    assert {m.object_source for m in mappings} == {adapter.codec.vocabulary_curie("SNOMED")}
    assert {str(m.mapping_cardinality) for m in mappings} == {"1:1"}


def test_a_transitive_mapping_states_its_cardinality(adapter) -> None:
    mappings = list(adapter.get_transitive_mappings_by_curie(curie(SPLIT_SOURCE)))

    assert summary(mappings) == {
        (named(SPLIT_SOURCE), SKOS_CLOSE_MATCH, named(SPLIT_A)),
        (named(SPLIT_SOURCE), SKOS_CLOSE_MATCH, named(SPLIT_B)),
    }
    assert {m.object_id: str(m.mapping_cardinality) for m in mappings} == {
        named(SPLIT_A): "n:n",
        named(SPLIT_B): "1:n",
    }


def test_transitive_mappings_do_not_join_the_concepts_sharing_a_target(adapter) -> None:
    assert list(adapter.get_transitive_mappings_by_curie(curie(STANDARD))) == []


def test_clusters_are_unsupported(adapter) -> None:
    with pytest.raises(OMOPUnsupportedError, match="get_mapping_clusters"):
        adapter.get_mapping_clusters()


def test_a_source_does_not_widen_the_vocabularies_of_the_adapter(adapter) -> None:
    scoped = OMOPAlchemyImplementation(
        kg=adapter.kg, concept_filter=ConceptFilter(vocabularies=("ICD10CM",), require_active=True)
    )

    cross_references = {
        mapping
        for mapping in summary(scoped.sssom_mappings(None, "SNOMED"))
        if mapping[1] == HAS_DBXREF
    }

    assert cross_references == set()


def test_the_sources_are_the_vocabulary_concepts_the_adapter_lists_as_ontologies(adapter) -> None:
    ontologies = set(adapter.ontologies())
    sources = {
        source
        for m in adapter.sssom_mappings_by_source()
        for source in (m.subject_source, m.object_source)
    }

    assert sources <= ontologies


def test_the_placeholder_start_date_does_not_date_a_mapping(adapter) -> None:
    [placeholder] = [
        m for m in adapter.sssom_mappings([curie(OTHER_SOURCE)]) if m.predicate_id != HAS_DBXREF
    ]
    dated = next(
        m for m in adapter.sssom_mappings([curie(UNIQUE_SOURCE)]) if m.predicate_id != HAS_DBXREF
    )

    assert placeholder.mapping_date is None
    assert dated.mapping_date == START.isoformat()


def test_a_code_that_several_concepts_share_is_named_by_the_omop_curie(adapter) -> None:
    mappings = summary(adapter.sssom_mappings([curie(SHARED_SOURCE)]))

    assert (named(SHARED_SOURCE), SKOS_CLOSE_MATCH, curie(SHARED_STANDARD)) in mappings


def test_a_mapping_names_a_concept_in_a_form_the_adapter_resolves_back(adapter) -> None:
    for mapping in adapter.sssom_mappings():
        if mapping.predicate_id == HAS_DBXREF:
            continue
        for name in (mapping.subject_id, mapping.object_id):
            assert adapter.codec.resolve_concept(name) is not None, name
