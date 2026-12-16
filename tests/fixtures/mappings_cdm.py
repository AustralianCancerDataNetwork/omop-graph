"""
A small CDM with every kind of mapping edge: exact, near, associated and version lineage.

Maps to is a near equivalence, as in the packaged classification, and the exact edges are the
equivalence pairs. The Maps to edges are of every cardinality: one source to one standard
concept, three sources to the STANDARD concept, and a source that splits into two with one of
them shared. The equivalence edges are one to one for EQ_ONE and one to two for EQ_SPLIT.
EQ_TWO_IDS is one to one under each of two equivalence relationships and one to two over
both, as RxNorm 40160975 is to SNOMED and VA Product, and also maps to one of the two by
Maps to. EQ_TWICE has one target stored under both. The edges of OTHER_SOURCE start on the date Athena gives to relationships without one.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from datetime import date

from omop_alchemy.cdm.model.vocabulary.vocabulary import Vocabulary
from sqlalchemy.orm import Session, sessionmaker

from fixtures.cdm_builders import (
    classified,
    concept,
    edge_pair,
    relationship,
    relationship_class,
    sqlite_cdm,
)
from omop_graph.extensions.relationship_classification import (
    PredicateKind,
)

STANDARD, SOURCE_ICD, SOURCE_READ, BRAND, INGREDIENT, REPLACED, ICDO, SPACED = range(300, 308)
UNIQUE_SOURCE, UNIQUE_STANDARD, SPLIT_SOURCE, SPLIT_A, SPLIT_B, OTHER_SOURCE = range(308, 314)
SHARED_STANDARD, SHARED_OTHER, SHARED_SOURCE = range(314, 317)
EQ_ONE, EQ_ONE_TARGET, EQ_SPLIT, EQ_SPLIT_A, EQ_SPLIT_B, MODULE = range(317, 323)
EQ_TWO_IDS, EQ_TWO_IDS_LOINC, EQ_TWO_IDS_READ, EQ_TWICE, EQ_TWICE_TARGET = range(323, 328)
SHARED_CODE = "SHARED"
VOCABULARY_OF = {
    **dict.fromkeys(
        (SOURCE_ICD, UNIQUE_SOURCE, SPLIT_SOURCE, OTHER_SOURCE, SHARED_SOURCE), "ICD10CM"
    ),
    **dict.fromkeys((BRAND, INGREDIENT), "RxNorm"),
    **dict.fromkeys((EQ_ONE_TARGET, EQ_SPLIT_A, EQ_SPLIT_B, EQ_TWO_IDS_LOINC), "LOINC"),
    **dict.fromkeys((SOURCE_READ, EQ_TWO_IDS_READ, EQ_TWICE_TARGET), "Read"),
    ICDO: "ICDO3",
    SPACED: "Nebraska Lexicon",
}
"""The vocabulary of each concept that is not in SNOMED."""


def named(concept_id: int) -> str:
    """The CURIE of a concept as its vocabulary names it, as a mapping carries it."""
    vocabulary = VOCABULARY_OF.get(concept_id, "SNOMED").replace(" ", "_")
    return f"{vocabulary}:C{concept_id}"


PAIRS = (
    ("Maps to", "Mapped from", PredicateKind.IDENTITY, "Near equivalence"),
    ("SNOMED - LOINC eq", "LOINC - SNOMED eq", PredicateKind.IDENTITY, "Exact equivalence"),
    ("SNOMED - Read eq", "Read - SNOMED eq", PredicateKind.IDENTITY, "Exact equivalence"),
    ("Brand name of", "Has brand name", PredicateKind.IDENTITY, "Near equivalence"),
    ("ICDO - SNOMED", "SNOMED - ICDO", PredicateKind.ASSOCIATION, "Mapping"),
    ("Concept replaced by", "Concept replaces", PredicateKind.IDENTITY, "Version lineage"),
    ("Has Module", "Module of", PredicateKind.METADATA, "Module"),
)


@contextmanager
def mappings_cdm() -> Generator[sessionmaker[Session]]:
    """Yield the session factory of the mappings CDM."""
    vocabularies = ("SNOMED", "ICD10CM", "Read", "RxNorm", "ICDO3", "Nebraska Lexicon", "LOINC")
    rows = [
        concept(STANDARD),
        concept(SOURCE_ICD, vocabulary_id="ICD10CM", standard_concept=None),
        concept(SOURCE_READ, vocabulary_id="Read", standard_concept=None),
        concept(BRAND, vocabulary_id="RxNorm", standard_concept=None),
        concept(INGREDIENT, vocabulary_id="RxNorm"),
        concept(REPLACED, standard_concept=None, invalid_reason="U"),
        concept(ICDO, vocabulary_id="ICDO3", standard_concept=None),
        concept(SPACED, vocabulary_id="Nebraska Lexicon", standard_concept=None),
        concept(UNIQUE_SOURCE, vocabulary_id="ICD10CM", standard_concept=None),
        concept(UNIQUE_STANDARD),
        concept(SPLIT_SOURCE, vocabulary_id="ICD10CM", standard_concept=None),
        concept(SPLIT_A),
        concept(SPLIT_B),
        concept(OTHER_SOURCE, vocabulary_id="ICD10CM", standard_concept=None),
        concept(SHARED_STANDARD, concept_code=SHARED_CODE),
        concept(SHARED_OTHER, concept_code=SHARED_CODE),
        concept(SHARED_SOURCE, vocabulary_id="ICD10CM", standard_concept=None),
        concept(EQ_ONE),
        concept(EQ_ONE_TARGET, vocabulary_id="LOINC"),
        concept(EQ_SPLIT),
        concept(EQ_SPLIT_A, vocabulary_id="LOINC"),
        concept(EQ_SPLIT_B, vocabulary_id="LOINC"),
        concept(MODULE),
        concept(EQ_TWO_IDS),
        concept(EQ_TWO_IDS_LOINC, vocabulary_id="LOINC"),
        concept(EQ_TWO_IDS_READ, vocabulary_id="Read"),
        concept(EQ_TWICE),
        concept(EQ_TWICE_TARGET, vocabulary_id="Read"),
        *(
            Vocabulary(vocabulary_id=v, vocabulary_name=v, vocabulary_concept_id=i)
            for i, v in enumerate(vocabularies)
        ),
        *(
            relationship(r, reverse)
            for pair in PAIRS
            for r, reverse in ((pair[0], pair[1]), (pair[1], pair[0]))
        ),
        *(relationship_class(kind, subkind) for kind, subkind in {(p[2], p[3]) for p in PAIRS}),
        *(
            classified(r, kind, subkind)
            for forward, backward, kind, subkind in PAIRS
            for r in (forward, backward)
        ),
        *edge_pair(SOURCE_ICD, "Maps to", "Mapped from", STANDARD),
        *edge_pair(SOURCE_READ, "Maps to", "Mapped from", STANDARD),
        *edge_pair(SOURCE_READ, "Maps to", "Mapped from", REPLACED, invalid_reason="D"),
        *edge_pair(STANDARD, "Maps to", "Mapped from", STANDARD),
        *edge_pair(BRAND, "Brand name of", "Has brand name", INGREDIENT),
        *edge_pair(ICDO, "ICDO - SNOMED", "SNOMED - ICDO", STANDARD),
        *edge_pair(REPLACED, "Concept replaced by", "Concept replaces", STANDARD),
        *edge_pair(SPACED, "Maps to", "Mapped from", STANDARD),
        *edge_pair(UNIQUE_SOURCE, "Maps to", "Mapped from", UNIQUE_STANDARD),
        *edge_pair(SPLIT_SOURCE, "Maps to", "Mapped from", SPLIT_A),
        *edge_pair(SPLIT_SOURCE, "Maps to", "Mapped from", SPLIT_B),
        *edge_pair(OTHER_SOURCE, "Maps to", "Mapped from", SPLIT_A, start=date(1970, 1, 1)),
        *edge_pair(SHARED_SOURCE, "Maps to", "Mapped from", SHARED_STANDARD),
        *edge_pair(EQ_ONE, "SNOMED - LOINC eq", "LOINC - SNOMED eq", EQ_ONE_TARGET),
        *edge_pair(EQ_SPLIT, "SNOMED - LOINC eq", "LOINC - SNOMED eq", EQ_SPLIT_A),
        *edge_pair(EQ_SPLIT, "SNOMED - LOINC eq", "LOINC - SNOMED eq", EQ_SPLIT_B),
        *edge_pair(STANDARD, "Has Module", "Module of", MODULE),
        *edge_pair(EQ_TWO_IDS, "SNOMED - LOINC eq", "LOINC - SNOMED eq", EQ_TWO_IDS_LOINC),
        *edge_pair(EQ_TWO_IDS, "SNOMED - Read eq", "Read - SNOMED eq", EQ_TWO_IDS_READ),
        *edge_pair(EQ_TWO_IDS, "Maps to", "Mapped from", EQ_TWO_IDS_LOINC),
        *edge_pair(EQ_TWICE, "SNOMED - LOINC eq", "LOINC - SNOMED eq", EQ_TWICE_TARGET),
        *edge_pair(EQ_TWICE, "SNOMED - Read eq", "Read - SNOMED eq", EQ_TWICE_TARGET),
    ]
    with sqlite_cdm(rows) as sessions:
        yield sessions
