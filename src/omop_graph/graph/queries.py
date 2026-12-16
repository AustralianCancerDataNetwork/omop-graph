"""
SQLAlchemy query generators for the OMOP Knowledge Graph.

This module contains factory functions that produce SQLAlchemy `Select` statements.
These statements are executed by the `KnowledgeGraph` class against the OMOP CDM database.

The queries cover:
* Concept retrieval (by concept_id, concept_code, or list).
* Label and Synonym matching (exact, fuzzy, full-text).
* Predicate (Relationship) definitions.
* Graph Traversal (outgoing/incoming edges).
* Hierarchy analysis (parents, children, ancestors, roots, leaves).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import cast

from omop_alchemy.backends import (
    resolve_backend,
)
from omop_alchemy.cdm.model import InvalidReasonFlag, normalised_flag_expr
from omop_alchemy.cdm.model.vocabulary import (
    Concept,
    Concept_Ancestor,
    Concept_Relationship,
    Concept_Synonym,
    Domain,
    Relationship,
    Vocabulary,
)
from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.statements import in_values
from sqlalchemy import (
    Connection,
    Engine,
    Table,
    and_,
    case,
    distinct,
    exists,
    func,
    literal,
    or_,
    select,
    true,
    union,
)
from sqlalchemy.orm import InstrumentedAttribute, aliased
from sqlalchemy.sql import ColumnElement, CompoundSelect, Select

from ..extensions.relationship_classification import HierarchyDirection
from .model.counts import Grouping
from .model.edges import EdgeFilter
from .model.scope import ACTIVE_CONCEPTS, _apply_scope, limited


def _concept_has_standardness_expr():
    """True for concepts carrying a standardness flag: ``'S'`` or ``'C'``.

    Composed locally from omop-alchemy's two atomic predicates. The library
    deliberately publishes only ``is_standard`` (``'S'``) and
    ``is_classification`` (``'C'``); omop-graph is the one consumer that wants
    the union, for hierarchy traversal and match ranking where a classification
    node is a legitimate waypoint even though it is not a valid mapping target.

    Both predicates are two-valued in omop-alchemy >= 1.1, so no ``coalesce``
    compensation is required and ``NOT`` over this returns the true complement.
    """
    return or_(Concept.is_standard_expr(), Concept.is_classification_expr())


def _concept_match_order_terms(name_expr, rank_expr=None):
    """
    Build a stable ordering for concept label matches.

    Ordering logic:
    - Basic ordering
        1. Concepts carrying a standardness flag first
           (``_concept_has_standardness_expr()``: ``'S'`` or ``'C'``, tolerating
           blank/whitespace-only values as unset). Classification concepts share
           tier 0 with standard ones deliberately, as this orders match
           candidates, where a classification node is a legitimate result, not
           mapping targets.
        2. Active concepts first (``Concept.is_valid_expr()``: invalid_reason unset,
           i.e. NULL or blank/whitespace-only). CDM v5.4 permits only "D"/"U"/NULL,
           for which this matches the previous ``invalid_reason in ("D", "U")``
           test; out-of-spec values now rank as inactive rather than active.
        3. Shorter label length first (LENGTH(name))
        4. Lower concept_id as final tie-breaker
    - If rank_expr is provided (e.g. FTS rank):
        0. rank_expr (e.g. FTS: Highest full-text relevance score (ts_rank))

    This ensures that, for all search types, the most relevant, standard, active, and concise concepts are ranked first.
    """
    terms = []
    if rank_expr is not None:
        terms.append(rank_expr.desc())
    terms.extend(
        (
            case(
                (_concept_has_standardness_expr(), literal(0)),
                else_=literal(1),
            ),
            case(
                (Concept.is_valid_expr(), literal(0)),
                else_=literal(1),
            ),
            func.length(name_expr),
            Concept.concept_id,
        )
    )
    return tuple(terms)


def _scoped_and_sorted(
    stmt: Select, name_expr, concept_filter, sort: bool, rank_expr=None
) -> Select:
    """Apply the scope of a label query, and order its matches by quality when sort."""
    if concept_filter:
        stmt = _apply_scope(stmt, concept_filter)
    if sort:
        stmt = stmt.order_by(*_concept_match_order_terms(name_expr, rank_expr))
    return stmt


def q_concept_view(concept_id: int) -> Select:
    """
    Query for a single concept by its ID.

    Parameters
    ----------
    concept_id : int
        The concept_id.

    Returns
    -------
    Select
        A statement selecting standard concept columns.
    """
    return select(
        Concept.concept_id,
        Concept.concept_name,
        Concept.concept_code,
        Concept.vocabulary_id,
        Concept.domain_id,
        Concept.concept_class_id,
        Concept.is_standard_expr().label("standard_concept"),
        Concept.is_classification_expr().label("classification_concept"),
        Concept.valid_start_date,
        Concept.valid_end_date,
        Concept.invalid_reason,
    ).where(Concept.concept_id == concept_id)


def q_concept_views(concept_ids: tuple[int, ...], sort: bool = True) -> Select:
    """
    Query for multiple concepts by their IDs.

    Parameters
    ----------
    concept_ids : tuple[int, ...]
        A tuple of concept_ids.
    sort : bool, default True
        If True, order the concepts as label matches are ordered, see
        :func:`_concept_match_order_terms`.
        If False, do not add an ORDER BY clause (DB returns arbitrary order).

    Returns
    -------
    Select
        A statement selecting standard concept columns, optionally ordered by match quality.
    """
    stmt = select(
        Concept.concept_id,
        Concept.concept_name,
        Concept.concept_code,
        Concept.vocabulary_id,
        Concept.domain_id,
        Concept.concept_class_id,
        Concept.is_standard_expr().label("standard_concept"),
        Concept.is_classification_expr().label("classification_concept"),
        Concept.valid_start_date,
        Concept.valid_end_date,
        Concept.invalid_reason,
    ).where(in_values(Concept.concept_id, concept_ids))
    if sort:
        stmt = stmt.order_by(*_concept_match_order_terms(Concept.concept_name))
    return stmt


def q_duplicated_concept_codes(
    vocabulary_id: str | None = None, concept_codes: Iterable[str] | None = None
) -> Select:
    """
    Query the (vocabulary_id, concept_code) pairs shared by more than one concept_id.

    Parameters
    ----------
    vocabulary_id : str | None
        Only pairs with this vocabulary_id, or None for every vocabulary_id.
    concept_codes : Iterable[str] | None
        Only pairs with one of these concept_code values, or None for every concept_code.

    Returns
    -------
    Select
        A statement selecting ``vocabulary_id``, ``concept_code`` and ``valid_count``, the
        number of valid concept_id values with the pair, and ``valid_id``, the highest valid
        concept_id, which is the only one when ``valid_count`` is 1.
    """
    is_valid = Concept.is_valid_expr()
    stmt = select(
        Concept.vocabulary_id,
        Concept.concept_code,
        func.sum(case((is_valid, 1), else_=0)).label("valid_count"),
        func.max(case((is_valid, Concept.concept_id))).label("valid_id"),
    )
    if vocabulary_id is not None:
        stmt = stmt.where(Concept.vocabulary_id == vocabulary_id)
    if concept_codes is not None:
        stmt = stmt.where(in_values(Concept.concept_code, concept_codes))
    return stmt.group_by(Concept.vocabulary_id, Concept.concept_code).having(func.count() > 1)


def q_concepts_by_code(vocabulary_id: str, concept_code: str) -> Select:
    """
    Query the concept_id and validity of every concept with a vocabulary_id and concept_code.

    Parameters
    ----------
    vocabulary_id : str
        The vocabulary_id (e.g., 'SNOMED').
    concept_code : str
        The identifier the vocabulary itself uses (e.g., '12345').

    Returns
    -------
    Select
        A statement selecting ``concept_id`` and ``is_valid``, ordered by concept_id.
    """
    return (
        select(Concept.concept_id, Concept.is_valid_expr().label("is_valid"))
        .where(
            Concept.vocabulary_id == vocabulary_id,
            Concept.concept_code == concept_code,
        )
        .order_by(Concept.concept_id)
    )


def q_concept_name() -> Select:
    """
    Base query for concept names and their status.

    Returns
    -------
    Select
        A statement selecting ID, name, standard status, and active status.
    """
    return select(
        Concept.concept_id,
        Concept.concept_name.label("name"),
        _concept_has_standardness_expr().label("is_standard"),
        Concept.is_valid_expr().label("is_active"),
    )


def q_concept_synonym() -> Select:
    """
    Base query for concept synonyms joined with concept status.

    Returns
    -------
    Select
        A statement selecting ID, synonym name, and concept status flags.
    """
    return select(
        Concept.concept_id,
        Concept_Synonym.concept_synonym_name.label("name"),
        _concept_has_standardness_expr().label("is_standard"),
        Concept.is_valid_expr().label("is_active"),
    ).join(Concept, Concept.concept_id == Concept_Synonym.concept_id)


def q_concept_name_match(
    query_concept_name: str,
    concept_filter: ConceptFilter | None = None,
    synonym: bool = False,
    sort: bool = True,
) -> Select:
    """
    Query for exact case-insensitive matches on concept names.

    Parameters
    ----------
    query_concept_name : str
        The concept name to match.
    concept_filter : ConceptFilter, optional
        Additional filters (domain, vocab).
    synonym : bool, optional
        Whether to search in synonyms instead of concept names.

    Returns
    -------
    Select
        The query statement.
    """
    name_expr = Concept_Synonym.concept_synonym_name if synonym else Concept.concept_name

    if synonym:
        base_stmt = q_concept_synonym().where(
            func.lower(name_expr) == func.lower(query_concept_name)
        )
    else:
        base_stmt = q_concept_name().where(func.lower(name_expr) == func.lower(query_concept_name))
    return _scoped_and_sorted(base_stmt, name_expr, concept_filter, sort)


def q_concept_name_ilike(
    query_concept_name: str,
    concept_filter: ConceptFilter | None = None,
    synonym: bool = False,
    sort: bool = True,
    anchored: bool = False,
) -> Select:
    """
    Query for partial matches on concept names using ILIKE.

    Parameters
    ----------
    query_concept_name : str
        The concept name to search for. ``%``, ``_`` and ``\\`` match themselves.
    concept_filter : ConceptFilter, optional
        Additional filters.
    synonym : bool, optional
        Whether to search in synonyms instead of concept names.
    anchored : bool, optional
        If True, the name must start with the query instead of containing it.

    Returns
    -------
    Select
        The query statement.
    """
    name_expr = Concept_Synonym.concept_synonym_name if synonym else Concept.concept_name

    escaped = re.sub(r"([\\%_])", r"\\\1", query_concept_name)
    pattern = f"{escaped}%" if anchored else f"%{escaped}%"
    base_stmt = (q_concept_synonym() if synonym else q_concept_name()).where(
        name_expr.ilike(pattern, escape="\\")
    )
    return _scoped_and_sorted(base_stmt, name_expr, concept_filter, sort)


def q_concept_name_fulltext(
    query_concept_name: str,
    *,
    engine: Engine | Connection,
    concept_filter: ConceptFilter | None = None,
    synonym: bool = False,
    sort: bool = True,
) -> Select:
    """
    Query for concept names using PostgreSQL full-text search via the
    pre-computed tsvector columns and GIN indices.

    Requires the stored tsvector columns from ``omop-alchemy fulltext install``
    and ``omop-alchemy fulltext populate``. If they are absent, this raises
    ``FullTextError`` instead of falling back to on-demand tsvector
    generation.

    Parameters
    ----------
    query_concept_name : str
        The concept name to search for.
    engine : Engine or Connection
        Bindable whose schema_translate_map locates the vocabulary schema.
    concept_filter : ConceptFilter, optional
        Additional filters (domain, vocab).
    synonym : bool, optional
        Whether to search in synonyms instead of concept names.
    sort : bool, optional
        Whether to order by match quality.

    Raises
    ------
    FullTextError
        If the stored tsvector column is missing.
    """
    name_expr = Concept_Synonym.concept_synonym_name if synonym else Concept.concept_name
    target_table = Concept_Synonym if synonym else Concept
    stmt = q_concept_synonym() if synonym else q_concept_name()
    vector = resolve_backend(engine).fulltext_vector_column(
        engine, cast(Table, target_table.__table__)
    )
    query = func.plainto_tsquery("english", query_concept_name)

    stmt = stmt.where(vector.op("@@")(query))  # Hits the GIN index instantly

    return _scoped_and_sorted(stmt, name_expr, concept_filter, sort, func.ts_rank(vector, query))


def q_all_predicates() -> Select:
    """Query all defined relationships."""
    return select(
        Relationship.relationship_id,
        Relationship.relationship_name,
        Relationship.reverse_relationship_id,
    )


def _filter_concept_relationships(stmt: Select, edge_filter: EdgeFilter) -> Select:
    """Apply the validity, date, domain and relationship id conditions of edge_filter.

    The kind and subkind fields are not applied here: the caller resolves them to
    ``predicate_ids`` first, since the classification is not in the SQL tables.
    """
    if edge_filter.active_only:
        stmt = stmt.where(Concept_Relationship.is_valid_expr())

    if edge_filter.on is not None:
        stmt = stmt.where(
            and_(
                Concept_Relationship.valid_start_date <= edge_filter.on,
                Concept_Relationship.valid_end_date >= edge_filter.on,
            )
        )

    if edge_filter.within_domain:
        Subj = aliased(Concept)
        Obj = aliased(Concept)
        stmt = stmt.join(Subj, Concept_Relationship.concept_id_1 == Subj.concept_id)
        stmt = stmt.join(Obj, Concept_Relationship.concept_id_2 == Obj.concept_id)
        stmt = stmt.where(Subj.domain_id == Obj.domain_id)

    if edge_filter.predicate_ids is not None:
        stmt = stmt.where(
            in_values(Concept_Relationship.relationship_id, edge_filter.predicate_ids)
        )

    return stmt


def q_edges(
    subjects: tuple[int, ...] | None,
    objects: tuple[int, ...] | None,
    edge_filter: EdgeFilter,
    *,
    detailed: bool = False,
    ordered: bool = False,
) -> Select:
    """
    Query the edges between some subjects and some objects.

    Parameters
    ----------
    subjects : tuple[int, ...], optional
        Only edges that start at one of these concepts, or any when None.
    objects : tuple[int, ...], optional
        Only edges that end at one of these concepts, or any when None.
    edge_filter : EdgeFilter
        Conditions on the edges. Its kind and subkind fields are ignored, see
        :func:`_filter_concept_relationships`.
    detailed : bool, default=False
        If True, also select the validity dates and the deprecation reason, which an
        edge view needs. Without them the rows are (subject_id, predicate_id, object_id).
    ordered : bool, default=False
        If True, order by source concept, target concept, and relationship ID
        to make results reproducible. If False, row order is unspecified and
        may differ between runs and backends.
    """
    details = (
        (
            Concept_Relationship.valid_start_date,
            Concept_Relationship.valid_end_date,
            Concept_Relationship.invalid_reason,
        )
        if detailed
        else ()
    )
    columns = (
        Concept_Relationship.concept_id_1.label("subject_id"),
        Concept_Relationship.relationship_id.label("predicate_id"),
        Concept_Relationship.concept_id_2.label("object_id"),
        *details,
    )
    stmt = _filter_concept_relationships(select(*columns), edge_filter)

    if subjects is not None:
        stmt = stmt.where(in_values(Concept_Relationship.concept_id_1, subjects))

    if objects is not None:
        stmt = stmt.where(in_values(Concept_Relationship.concept_id_2, objects))

    if ordered:
        stmt = stmt.order_by(
            Concept_Relationship.concept_id_1,
            Concept_Relationship.concept_id_2,
            Concept_Relationship.relationship_id,
        )

    return stmt


def _passes(
    through: ConceptFilter, concept_id: ColumnElement[int] | InstrumentedAttribute[int]
) -> ColumnElement[bool]:
    """Correlated test that the concept with concept_id is one that through selects."""
    return exists(
        _apply_scope(select(Concept.concept_id).where(Concept.concept_id == concept_id), through)
    )


def q_ohdsi_ancestry(
    concept_ids: tuple[int, ...], direction: HierarchyDirection, max_levels: int | None = None
) -> Select:
    """
    Query the ``concept_ancestor`` rows of each concept.

    A concept's row to itself is left out.

    Parameters
    ----------
    concept_ids : tuple[int, ...]
        The concepts to read the rows of.
    direction : HierarchyDirection
        ``UP`` reads the ancestors of each concept and ``DOWN`` its descendants.
    max_levels : int, optional
        Only the rows whose fewest levels of separation are at most this many.

    Returns
    -------
    Select
        A statement selecting (origin, other, min_levels_of_separation,
        max_levels_of_separation).
    """
    near, far = (
        (Concept_Ancestor.descendant_concept_id, Concept_Ancestor.ancestor_concept_id)
        if direction is HierarchyDirection.UP
        else (Concept_Ancestor.ancestor_concept_id, Concept_Ancestor.descendant_concept_id)
    )
    stmt = select(
        near.label("origin"),
        far.label("other"),
        Concept_Ancestor.min_levels_of_separation,
        Concept_Ancestor.max_levels_of_separation,
    ).where(in_values(near, concept_ids), near != far)
    if max_levels is not None:
        stmt = stmt.where(Concept_Ancestor.min_levels_of_separation <= max_levels)
    return stmt


def q_closure(
    concept_ids: tuple[int, ...],
    edge_filter: EdgeFilter,
    through: ConceptFilter = ACTIVE_CONCEPTS,
    max_levels: int | None = None,
) -> Select:
    """
    Query the transitive closure of the edges of edge_filter.

    A relationship row is read as ``subject -relationship-> object``, always from its first
    concept to its second. The relationship decides the direction in a hierarchy: ``Is a``
    leads from a concept to its parents and ``Subsumes`` to its children. A concept is
    never reached from itself.

    Parameters
    ----------
    concept_ids : tuple[int, ...]
        The concepts to start from.
    edge_filter : EdgeFilter
        The edges to follow. Its kind and subkind fields are ignored, see
        :func:`_filter_concept_relationships`.
    through : ConceptFilter
        The concepts a walk may continue from. A concept that through does not select is
        still reached, but nothing is followed from it. The start is not tested.
    max_levels : int, optional
        Follow at most this many edges in a row.

    Returns
    -------
    Select
        A statement selecting the distinct (origin, reached) pairs.
    """
    near, far = Concept_Relationship.concept_id_1, Concept_Relationship.concept_id_2
    bounded = max_levels is not None
    seed = _filter_concept_relationships(
        select(
            near.label("origin"),
            far.label("reached"),
            *([literal(1).label("level")] if bounded else []),
        ).where(in_values(near, concept_ids)),
        edge_filter,
    )
    closure = seed.cte("closure", recursive=True)
    step = select(closure.c.origin, far, *([closure.c.level + 1] if bounded else []))
    step = step.select_from(closure).join(Concept_Relationship, near == closure.c.reached)
    if bounded:
        step = step.where(closure.c.level < max_levels)
    if not through.is_empty():
        step = step.where(_passes(through, closure.c.reached))
    closure = closure.union(_filter_concept_relationships(step, edge_filter))
    return (
        select(closure.c.origin, closure.c.reached)
        .where(closure.c.origin != closure.c.reached)
        .distinct()
    )


def _both_ends_in_scope(stmt: Select, concept_filter: ConceptFilter | None) -> Select:
    """Restrict stmt to the relationships whose two concepts concept_filter selects."""
    if concept_filter is None or concept_filter.is_empty():
        return stmt
    return stmt.where(
        _passes(concept_filter, Concept_Relationship.concept_id_1),
        _passes(concept_filter, Concept_Relationship.concept_id_2),
    )


def q_shared_ends(
    concept_ids: Iterable[int],
    predicate_ids: Iterable[str],
    at_subject: bool,
    concept_filter: ConceptFilter | None = None,
) -> Select:
    """
    Count the valid relationships of each id that have each of some concepts at one end.

    Self relationships are not counted, since they are not mappings. The counts give the
    cardinality of relationships, see :meth:`MappingsMixin.cardinalities`.

    Parameters
    ----------
    concept_ids : Iterable[int]
        The concepts at the end that is counted.
    predicate_ids : Iterable[str]
        The relationship ids to count.
    at_subject : bool
        Count by the first concept of the relationships, or by the second if False.
    concept_filter : ConceptFilter, optional
        Count only the relationships whose two concepts it selects. None counts all.

    Returns
    -------
    Select
        A statement selecting ``concept_id``, ``relationship_id`` and ``n``.
    """
    end = Concept_Relationship.concept_id_1 if at_subject else Concept_Relationship.concept_id_2
    stmt = select(
        end.label("concept_id"), Concept_Relationship.relationship_id, func.count().label("n")
    ).where(
        in_values(end, concept_ids),
        in_values(Concept_Relationship.relationship_id, predicate_ids),
        Concept_Relationship.concept_id_1 != Concept_Relationship.concept_id_2,
        normalised_flag_expr(Concept_Relationship.invalid_reason).is_(None),
    )
    return _both_ends_in_scope(stmt, concept_filter).group_by(
        end, Concept_Relationship.relationship_id
    )


def q_distinct_ends(
    concept_ids: Iterable[int],
    at_subject: bool,
    predicate_ids: Iterable[str],
    guarded_ids: Iterable[str] = (),
) -> Select:
    """
    Count, for each of some concepts at one end, the distinct concepts at the other end.

    The valid relationships of predicate_ids are counted, and those of guarded_ids that are
    not one to one among guarded_ids: another valid relationship of guarded_ids shares their
    subject but not their object, or their object but not their subject. A pair stored under
    several ids counts once. Self relationships are not counted.

    Parameters
    ----------
    concept_ids : Iterable[int]
        The concepts at the end that is counted.
    at_subject : bool
        Count by the first concept of the relationships, or by the second if False.
    predicate_ids : Iterable[str]
        The relationship ids that are always counted.
    guarded_ids : Iterable[str]
        The relationship ids counted only where they are not one to one among themselves.

    Returns
    -------
    Select
        A statement selecting ``concept_id`` and ``n``.
    """
    guarded = tuple(guarded_ids)
    end, other = (
        (Concept_Relationship.concept_id_1, Concept_Relationship.concept_id_2)
        if at_subject
        else (Concept_Relationship.concept_id_2, Concept_Relationship.concept_id_1)
    )

    def ends_of(relationship_ids: tuple[str, ...]) -> Select:
        return select(end.label("concept_id"), other.label("other")).where(
            in_values(end, concept_ids),
            in_values(Concept_Relationship.relationship_id, relationship_ids),
            Concept_Relationship.concept_id_1 != Concept_Relationship.concept_id_2,
            normalised_flag_expr(Concept_Relationship.invalid_reason).is_(None),
        )

    pairs: Select | CompoundSelect = ends_of(tuple(predicate_ids))
    if guarded:
        Shared = aliased(Concept_Relationship)
        not_one_to_one = exists(
            select(Shared.concept_id_1).where(
                in_values(Shared.relationship_id, guarded),
                Shared.concept_id_1 != Shared.concept_id_2,
                normalised_flag_expr(Shared.invalid_reason).is_(None),
                or_(
                    and_(
                        Shared.concept_id_1 == Concept_Relationship.concept_id_1,
                        Shared.concept_id_2 != Concept_Relationship.concept_id_2,
                    ),
                    and_(
                        Shared.concept_id_2 == Concept_Relationship.concept_id_2,
                        Shared.concept_id_1 != Concept_Relationship.concept_id_1,
                    ),
                ),
            )
        )
        pairs = union(pairs, ends_of(guarded).where(not_one_to_one))
    counted = pairs.subquery()
    return select(counted.c.concept_id, func.count(distinct(counted.c.other)).label("n")).group_by(
        counted.c.concept_id
    )


def q_mappings(
    concept_ids: tuple[int, ...] | None,
    edge_filter: EdgeFilter,
    source: str | None = None,
    concept_filter: ConceptFilter | None = None,
) -> tuple[Select, ...]:
    """
    Query the edges of edge_filter with the vocabulary_id, concept_code and concept_name of their concepts.

    Parameters
    ----------
    concept_ids : tuple[int, ...] | None
        Only edges starting from these concepts, or all edges when None.
    edge_filter : EdgeFilter
        Conditions on the edges, see :func:`q_edges`. Edges from a concept to itself are
        left out.
    source : str, optional
        Only edges with this vocabulary on either side. It is two queries, one for each
        side, since a condition on either side of the join cannot use an index.
    concept_filter : ConceptFilter, optional
        Only edges whose two concepts it selects. None selects all.

    Returns
    -------
    tuple[Select, ...]
        One query, or two when source is given. They return no edge twice. They are
        separate statements so that each is routed to the database hosting its tables.
    """

    def edges(side: Callable[[type[Concept], type[Concept]], ColumnElement[bool]]) -> Select:
        Subject = aliased(Concept)
        Object = aliased(Concept)
        stmt = (
            select(
                Concept_Relationship.concept_id_1.label("subject_id"),
                Concept_Relationship.relationship_id.label("predicate_id"),
                Concept_Relationship.concept_id_2.label("object_id"),
                Concept_Relationship.valid_start_date,
                Subject.vocabulary_id.label("subject_source"),
                Object.vocabulary_id.label("object_source"),
                Subject.concept_code.label("subject_code"),
                Object.concept_code.label("object_code"),
                Subject.concept_name.label("subject_name"),
                Object.concept_name.label("object_name"),
            )
            .join(Subject, Subject.concept_id == Concept_Relationship.concept_id_1)
            .join(Object, Object.concept_id == Concept_Relationship.concept_id_2)
            .where(Concept_Relationship.concept_id_1 != Concept_Relationship.concept_id_2)
            .where(side(Subject, Object))
        )
        stmt = _both_ends_in_scope(_filter_concept_relationships(stmt, edge_filter), concept_filter)
        if concept_ids is not None:
            stmt = stmt.where(in_values(Concept_Relationship.concept_id_1, concept_ids))
        return stmt

    if source is None:
        return (edges(lambda subject, object_: true()),)
    return (
        edges(lambda subject, object_: subject.vocabulary_id == source),
        edges(
            lambda subject, object_: and_(
                object_.vocabulary_id == source, subject.vocabulary_id != source
            )
        ),
    )


def q_entities(concept_filter: ConceptFilter = ACTIVE_CONCEPTS, limit: int | None = None) -> Select:
    """Query the ids of the concepts concept_filter selects, the lowest ``limit`` of them if set."""
    return limited(_apply_scope(select(Concept.concept_id), concept_filter), limit)


def q_concept_count(concept_filter: ConceptFilter = ACTIVE_CONCEPTS) -> Select:
    """Count the concepts concept_filter selects."""
    return select(func.count()).select_from(q_entities(concept_filter).subquery())


def q_concept_counts(concept_filter: ConceptFilter = ACTIVE_CONCEPTS) -> Select:
    """Count the concepts concept_filter selects by vocabulary, domain and validity."""
    deprecated = ~Concept.is_valid_expr()
    return _apply_scope(
        select(
            Concept.vocabulary_id,
            Concept.domain_id,
            deprecated.label("deprecated"),
            func.count().label("n"),
        ).group_by(Concept.vocabulary_id, Concept.domain_id, deprecated),
        concept_filter,
    )


def _subjects_in_scope(
    stmt: Select,
    concept_id: InstrumentedAttribute[int],
    concept_filter: ConceptFilter,
    always_join: bool = False,
) -> Select:
    """Restrict stmt to the rows whose concept ``concept_filter`` selects, joining only when needed."""
    if concept_filter.is_empty() and not always_join:
        return stmt
    return _apply_scope(stmt.join(Concept, Concept.concept_id == concept_id), concept_filter)


def _grouping_column(grouping: Grouping) -> InstrumentedAttribute[str]:
    """The concept column that concepts are grouped by."""
    return Concept.vocabulary_id if grouping is Grouping.VOCABULARY else Concept.domain_id


def q_relationship_counts(
    concept_filter: ConceptFilter, grouping: Grouping | None = None
) -> Select:
    """
    Count the active relationships by id, from the concepts ``concept_filter`` selects.

    With a grouping the rows also have the ``group`` of the subject concept.
    """
    group = [] if grouping is None else [_grouping_column(grouping).label("group")]
    stmt = (
        select(*group, Concept_Relationship.relationship_id, func.count().label("n"))
        .select_from(Concept_Relationship)
        .where(Concept_Relationship.is_valid_expr())
        .group_by(*group, Concept_Relationship.relationship_id)
    )
    return _subjects_in_scope(
        stmt, Concept_Relationship.concept_id_1, concept_filter, grouping is not None
    )


def q_synonym_counts(concept_filter: ConceptFilter, grouping: Grouping | None = None) -> Select:
    """
    Count the synonyms, and the distinct synonym names, of the concepts ``concept_filter`` selects.

    With a grouping the rows also have the ``group`` of the concept. Over every concept
    without a grouping, the distinct names are counted from a subquery of distinct names,
    which Postgres plans in parallel and runs about three times faster than a distinct count.
    """
    group = [] if grouping is None else [_grouping_column(grouping).label("group")]
    if grouping is None and concept_filter.is_empty():
        distinct_names = select(Concept_Synonym.concept_synonym_name).distinct().subquery()
        distinct = select(func.count()).select_from(distinct_names).scalar_subquery()
    else:
        distinct = func.count(Concept_Synonym.concept_synonym_name.distinct())
    stmt = (
        select(*group, func.count().label("statements"), distinct.label("distinct"))
        .select_from(Concept_Synonym)
        .group_by(*group)
    )
    return _subjects_in_scope(
        stmt, Concept_Synonym.concept_id, concept_filter, grouping is not None
    )


def q_synonyms(concept_ids: tuple[int, ...], language_concept_id: int | None = None) -> Select:
    """
    Query the synonyms of concept_ids with their language concept, ordered by name.

    Only the synonyms in the language language_concept_id are selected when it is given.
    """
    stmt = (
        select(
            Concept_Synonym.concept_id,
            Concept_Synonym.concept_synonym_name.label("name"),
            Concept_Synonym.language_concept_id,
        )
        .where(in_values(Concept_Synonym.concept_id, concept_ids))
        .order_by(Concept_Synonym.concept_id, Concept_Synonym.concept_synonym_name)
    )
    if language_concept_id is not None:
        stmt = stmt.where(Concept_Synonym.language_concept_id == language_concept_id)
    return stmt


def q_synonym_language_ids() -> Select:
    """Query the distinct language concept_ids used by synonyms."""
    return select(Concept_Synonym.language_concept_id).distinct()


def q_vocabularies() -> Select:
    """Query all vocabularies."""
    return select(
        Vocabulary.vocabulary_id,
        Vocabulary.vocabulary_name,
        Vocabulary.vocabulary_reference,
        Vocabulary.vocabulary_version,
        Vocabulary.vocabulary_concept_id,
    )


def q_domains() -> Select:
    """Query all domains with their concept_id."""
    return select(Domain.domain_id, Domain.domain_concept_id)


def q_obsolete_concepts(
    include_updated: bool = True,
    concept_filter: ConceptFilter | None = None,
    limit: int | None = None,
) -> Select:
    """
    Query the ids of deleted concepts, and of updated ones when include_updated.

    A concept_filter narrows them, by its vocabularies and domains and its other fields.
    With limit, the lowest ids are read.
    """
    reasons = [InvalidReasonFlag.DELETED]
    if include_updated:
        reasons.append(InvalidReasonFlag.UPDATED)
    stmt = select(Concept.concept_id).where(
        in_values(normalised_flag_expr(Concept.invalid_reason), reasons)
    )
    return limited(_apply_scope(stmt, concept_filter) if concept_filter else stmt, limit)


def _has_edge(edge_filter: EdgeFilter | None, outgoing: bool) -> ColumnElement[bool]:
    """
    Correlated test that a concept has an edge of edge_filter leaving or reaching it.

    An outgoing edge is a row ``concept -relationship-> other`` and an incoming edge is a
    row ``other -relationship-> concept``. Without edge_filter the test is for an ancestor
    other than the concept itself within one level in ``concept_ancestor`` when outgoing, and
    for such a descendant otherwise. Level 0 counts, as for ``parents`` and ``children``.

    Parameters
    ----------
    edge_filter : EdgeFilter, optional
        The edges that count.
    outgoing : bool
        True to look for an edge that leaves the concept, False for one that reaches it.

    Returns
    -------
    ColumnElement[bool]
        The condition, correlated with ``Concept``.
    """
    if edge_filter is None:
        return exists(
            select(1).where(
                (
                    Concept_Ancestor.descendant_concept_id
                    if outgoing
                    else Concept_Ancestor.ancestor_concept_id
                )
                == Concept.concept_id,
                Concept_Ancestor.min_levels_of_separation <= 1,
                Concept_Ancestor.ancestor_concept_id != Concept_Ancestor.descendant_concept_id,
            )
        )
    own_end = Concept_Relationship.concept_id_1 if outgoing else Concept_Relationship.concept_id_2
    return exists(
        _filter_concept_relationships(
            select(1).select_from(Concept_Relationship).where(own_end == Concept.concept_id),
            edge_filter,
        )
    )


def q_roots(
    concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
    edge_filter: EdgeFilter | None = None,
    limit: int | None = None,
) -> Select:
    """
    Query for root concepts (no parents).

    Parents are the closure's ancestors within one level, or with edge_filter the targets of
    outgoing edges it selects.
    """
    return limited(q_entities(concept_filter).where(~_has_edge(edge_filter, outgoing=True)), limit)


def q_leaves(
    concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
    edge_filter: EdgeFilter | None = None,
    limit: int | None = None,
) -> Select:
    """
    Query for leaf concepts (no children).

    Children are the closure's descendants within one level, or with edge_filter the sources of
    incoming edges it selects.
    """
    return limited(
        q_entities(concept_filter).where(~_has_edge(edge_filter, outgoing=False)),
        limit,
    )


def q_singletons(
    concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
    edge_filter: EdgeFilter | None = None,
    limit: int | None = None,
) -> Select:
    """Query for singleton concepts (no parents and no children). See :func:`q_roots`."""
    return limited(
        q_entities(concept_filter).where(
            ~_has_edge(edge_filter, outgoing=True),
            ~_has_edge(edge_filter, outgoing=False),
        ),
        limit,
    )


def q_domain_ids() -> Select:
    """Query the domain IDs of the domain table."""
    return select(Domain.domain_id)


def q_vocabulary_ids() -> Select:
    """Query the vocabulary_ids of the vocabulary table."""
    return select(Vocabulary.vocabulary_id)


def q_concept_potential_ancestor(child_id: int, parent_id: int) -> Select:
    """
    Check if a parent is an ancestor of a child, level 0 between different concept_ids included.
    """
    return select(
        Concept_Ancestor.ancestor_concept_id,
        Concept_Ancestor.descendant_concept_id,
        Concept_Ancestor.min_levels_of_separation,
    ).where(
        and_(
            Concept_Ancestor.ancestor_concept_id == parent_id,
            Concept_Ancestor.descendant_concept_id == child_id,
            Concept_Ancestor.ancestor_concept_id != Concept_Ancestor.descendant_concept_id,
        )
    )


def q_concept_potential_ancestors_batch(
    child_ids: tuple[int, ...], parent_ids: tuple[int, ...]
) -> Select:
    """
    Check which of several candidate parents are ancestors of one or more children.

    A concept_id is never its own ancestor, and level 0 between different concept_ids counts.

    Parameters
    ----------
    child_ids : tuple of int
        A tuple of descendant concept_ids for batch mode.
    parent_ids : tuple of int
        Candidate ancestor concept_ids to check.
    """
    return select(
        Concept_Ancestor.ancestor_concept_id,
        Concept_Ancestor.descendant_concept_id,
        Concept_Ancestor.min_levels_of_separation,
    ).where(
        and_(
            in_values(Concept_Ancestor.ancestor_concept_id, parent_ids),
            in_values(Concept_Ancestor.descendant_concept_id, child_ids),
            Concept_Ancestor.ancestor_concept_id != Concept_Ancestor.descendant_concept_id,
        )
    )


def q_concept_num_ancestors(concept_ids: tuple[int, ...]) -> Select:
    """
    Count the number of ancestors for each concept_id in the batch, level 0 between different concept_ids included.
    """
    return (
        select(
            Concept.concept_id,
            func.count(Concept_Ancestor.ancestor_concept_id).label("num_ancestors"),
        )
        .join(
            Concept_Ancestor,
            Concept.concept_id == Concept_Ancestor.descendant_concept_id,
        )
        .where(in_values(Concept.concept_id, concept_ids))
        .where(Concept_Ancestor.ancestor_concept_id != Concept_Ancestor.descendant_concept_id)
        .group_by(Concept.concept_id)
    )
