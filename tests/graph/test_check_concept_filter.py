"""The valid domains, vocabularies and concept classes come from their own tables, not from the concepts."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.cdm_builders import classified, concept, relationship, relationship_class, sqlite_cdm
from omop_alchemy.cdm.model.vocabulary import Concept_Class, Domain, Vocabulary
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import (
    PredicateKind,
)
from omop_graph.graph.kg import KnowledgeGraph


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    rows = [
        Domain(domain_id="Condition", domain_name="Condition", domain_concept_id=19),
        Domain(domain_id="Unused", domain_name="Unused", domain_concept_id=20),
        Vocabulary(vocabulary_id="SNOMED", vocabulary_name="SNOMED", vocabulary_concept_id=1),
        Vocabulary(vocabulary_id="Unused", vocabulary_name="Unused", vocabulary_concept_id=2),
        Concept_Class(
            concept_class_id="Clinical Finding",
            concept_class_name="Clinical Finding",
            concept_class_concept_id=3,
        ),
        Concept_Class(
            concept_class_id="Unused", concept_class_name="Unused", concept_class_concept_id=4
        ),
        concept(1),
        relationship("Maps to", "Mapped from"),
        relationship_class(PredicateKind.IDENTITY, "Exact"),
        classified("Maps to", PredicateKind.IDENTITY, "Exact"),
    ]
    with sqlite_cdm(rows) as sessions:
        yield KnowledgeGraph(sessions)


def test_a_value_of_the_tables_is_valid_even_without_concepts(kg) -> None:
    kg.check_concept_filter(
        ConceptFilter(
            domains=("Unused",),
            vocabularies=("Unused",),
            concept_classes=("Unused",),
            excluded_concept_classes=("Clinical Finding",),
        )
    )


@pytest.mark.parametrize(
    ("concept_filter", "message"),
    [
        (ConceptFilter(domains=("Nope",)), r"Invalid domain.*\['Nope'\].*Available: \['Condition'"),
        (ConceptFilter(excluded_domains=("Nope",)), r"Invalid domain.*\['Nope'\]"),
        (ConceptFilter(vocabularies=("Nope",)), r"Invalid vocabulary.*Available: \['SNOMED'"),
        (ConceptFilter(excluded_vocabularies=("Nope",)), r"Invalid vocabulary.*\['Nope'\]"),
        (
            ConceptFilter(concept_classes=("Nope",)),
            r"Invalid concept class.*Available: \['Clinical Finding'",
        ),
        (ConceptFilter(excluded_concept_classes=("Nope",)), r"Invalid concept class.*\['Nope'\]"),
    ],
)
def test_a_value_that_is_in_no_table_is_refused_with_the_valid_ones(
    kg, concept_filter, message
) -> None:
    with pytest.raises(ValueError, match=message):
        kg.check_concept_filter(concept_filter)
