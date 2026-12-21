"""Builders for the small in-memory CDMs the oaklib tests describe row by row."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from datetime import date
from typing import Any, cast

import sqlalchemy as sa
from omop_alchemy.cdm.model.vocabulary.concept import Concept
from omop_alchemy.cdm.model.vocabulary.concept_ancestor import Concept_Ancestor
from omop_alchemy.cdm.model.vocabulary.concept_class import Concept_Class
from omop_alchemy.cdm.model.vocabulary.concept_relationship import Concept_Relationship
from omop_alchemy.cdm.model.vocabulary.concept_synonym import Concept_Synonym
from omop_alchemy.cdm.model.vocabulary.domain import Domain
from omop_alchemy.cdm.model.vocabulary.relationship import Relationship
from omop_alchemy.cdm.model.vocabulary.vocabulary import Vocabulary
from orm_loader.helpers import Base
from sqlalchemy.orm import Session, sessionmaker

from omop_graph.extensions.relationship_classification import (
    HierarchyDirection,
    PredicateKind,
    RelationshipClass,
    RelationshipMapping,
)
from omop_graph.graph.model.language import OMOPLanguage

START = date(2020, 1, 1)
META_CONCEPT_ID = 0
"""The concept id the vocabulary tables give to their own domain, vocabulary and class concepts."""
END = date(2099, 12, 31)


def concept(
    concept_id: int,
    name: str | None = None,
    *,
    vocabulary_id: str = "SNOMED",
    standard_concept: str | None = "S",
    concept_code: str | None = None,
    domain_id: str = "Condition",
    **fields: Any,
) -> Concept:
    """A valid concept, a Condition named ``Concept <id>`` and coded ``C<id>`` unless told otherwise."""
    return Concept(
        concept_id=concept_id,
        concept_name=name or f"Concept {concept_id}",
        concept_code=concept_code or f"C{concept_id}",
        domain_id=domain_id,
        vocabulary_id=vocabulary_id,
        concept_class_id="Clinical Finding",
        standard_concept=standard_concept,
        valid_start_date=START,
        valid_end_date=END,
        **fields,
    )


def relationship(relationship_id: str, reverse: str) -> Relationship:
    """A relationship named after its id, without hierarchy or ancestry."""
    return Relationship(
        relationship_id=relationship_id,
        relationship_name=relationship_id,
        is_hierarchical="0",
        defines_ancestry="0",
        reverse_relationship_id=reverse,
        relationship_concept_id=0,
    )


def edge(
    subject: int,
    relationship_id: str,
    object_: int,
    *,
    invalid_reason: str | None = None,
    start: date = START,
) -> Concept_Relationship:
    """A concept relationship valid from *start*, deprecated with *invalid_reason*."""
    return Concept_Relationship(
        concept_id_1=subject,
        relationship_id=relationship_id,
        concept_id_2=object_,
        valid_start_date=start,
        valid_end_date=END,
        invalid_reason=invalid_reason,
    )


def edge_pair(
    subject: int,
    relationship_id: str,
    reverse: str,
    object_: int,
    *,
    invalid_reason: str | None = None,
    start: date = START,
) -> list[Concept_Relationship]:
    """A relationship and its reverse, as OMOP stores each pair."""
    return [
        edge(subject, relationship_id, object_, invalid_reason=invalid_reason, start=start),
        edge(object_, reverse, subject, invalid_reason=invalid_reason, start=start),
    ]


def ancestor(ancestor_id: int, descendant_id: int, levels: int = 1) -> Concept_Ancestor:
    """A ``concept_ancestor`` row with the same minimum and maximum separation."""
    return Concept_Ancestor(
        ancestor_concept_id=ancestor_id,
        descendant_concept_id=descendant_id,
        min_levels_of_separation=levels,
        max_levels_of_separation=levels,
    )


def synonym(concept_id: int, name: str, language: OMOPLanguage) -> Concept_Synonym:
    """A synonym of a concept in a language."""
    return Concept_Synonym(
        concept_id=concept_id,
        concept_synonym_name=name,
        language_concept_id=language.concept_id,
    )


def relationship_class(kind: PredicateKind, subkind: str) -> RelationshipClass:
    """A classification row for a subkind, with placeholder descriptions."""
    return RelationshipClass(
        predicate_kind=kind,
        predicate_subkind=subkind,
        description=subkind,
        semantics=subkind,
        inference="none",
    )


def classified(
    relationship_id: str,
    kind: PredicateKind,
    subkind: str,
    generalises: bool = False,
    direction: HierarchyDirection | None = None,
    companion_of: str | None = None,
) -> RelationshipMapping:
    """The classification of a relationship under a kind and subkind, with its direction, whether it generalises and what it is a companion of."""
    return RelationshipMapping(
        relationship_id=relationship_id,
        predicate_kind=kind,
        predicate_subkind=subkind,
        direction=direction,
        generalises=generalises,
        companion_of=companion_of,
    )


def is_a_classification() -> list:
    """The ``Is a`` and ``Subsumes`` relationships, classified as the hierarchy."""
    return [
        relationship("Is a", "Subsumes"),
        relationship("Subsumes", "Is a"),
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
    ]


CDM_MODELS: tuple[type[Base], ...] = (
    Concept,
    Concept_Ancestor,
    Concept_Class,
    Concept_Relationship,
    Concept_Synonym,
    Domain,
    Relationship,
    Vocabulary,
    RelationshipClass,
    RelationshipMapping,
)
"""The tables of the vocabulary and of the relationship classification."""


@contextmanager
def sqlite_cdm(
    rows: Iterable[Any], models: Iterable[type[Base]] = CDM_MODELS
) -> Generator[sessionmaker[Session]]:
    """
    Create an in-memory SQLite database with the tables of *models* and the *rows*.

    Yields the session factory, and disposes of the engine on exit.
    """
    engine = sa.create_engine("sqlite+pysqlite:///:memory:").execution_options(
        schema_translate_map={"primary": None, "vocab": None}
    )
    Base.metadata.create_all(engine, tables=[cast(sa.Table, model.__table__) for model in models])
    sessions = sessionmaker(bind=engine)
    with sessions() as session:
        session.add_all(list(rows))
        session.commit()
    try:
        yield sessions
    finally:
        engine.dispose()
