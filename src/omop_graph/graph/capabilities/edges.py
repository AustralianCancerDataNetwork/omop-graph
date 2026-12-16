"""Relationships and edges between concepts."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from dataclasses import replace
from typing import Literal

from omop_alchemy.statements import stream
from sqlalchemy import Row
from sqlalchemy.orm import Session
from sqlalchemy.sql import Select

# Local Application Imports
from ...extensions.relationship_classification import (
    PredicateSubkind,
)
from ..model.edges import (
    DEFAULT_EDGE_FILTER,
    EdgeFilter,
    EdgeView,
)
from ..queries import q_edges
from .predicates import PredicatesMixin


class EdgesMixin(PredicatesMixin):
    """Relationships and edges between concepts."""

    def relationships(
        self,
        subjects: Iterable[int] | None,
        *,
        objects: Iterable[int] | None = None,
        edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
        invert: bool = False,
    ) -> Generator[tuple[int, str, int], None, None]:
        """
        Query relationships between concepts.

        Any number of subjects and objects is allowed. With neither, every relationship
        the filter selects is read through a server-side cursor, so the table is never
        held in memory.

        This is the method for bulk reads, such as a closure, an entailment or a full scan.
        It returns plain tuples, which cost about 55 times less per row than the
        :class:`EdgeView` that :meth:`edges` builds with its dates and kind.

        Parameters
        ----------
        subjects : Iterable[int] | None
            Subject concept_ids, or None for any.
        objects : Iterable[int] | None
            Object concept_ids, or None for any.
        edge_filter : EdgeFilter, optional
            Which relationships to return. Defaults to ``DEFAULT_EDGE_FILTER``, which leaves
            out the metadata relationships. None selects every classified relationship.
            Relationships without a classification are skipped, as in :meth:`iter_edges`.
        invert : bool
            If True, swaps subjects and objects in the query and result.

        Yields
        ------
        Tuple[int, str, int]
            Triples of (subject_concept_id, relationship_id, object_concept_id).
            When ``invert=True``, the triple is (object_concept_id, relationship_id, subject_concept_id).
        """
        if invert:
            for s, p, o in self.relationships(
                subjects=objects,
                objects=subjects,
                edge_filter=edge_filter,
            ):
                yield o, p, s
            return

        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is None:
            return

        if subjects is None and objects is None:
            # The query has no IN list, so the rows are streamed.
            statement = stream(q_edges(None, None, resolved))
        else:
            statement = q_edges(
                None if subjects is None else tuple(subjects),
                None if objects is None else tuple(objects),
                resolved,
            )
        yield from self._classified_triples(statement)

    def _classified_triples(self, stmt: Select) -> Generator[tuple[int, str, int], None, None]:
        """Run the relationship triple query and keep the triples of classified relationships."""
        with self.session_factory() as session:
            for s, p, o in session.execute(stmt):
                if p in self._relationship_mapping:
                    yield s, p, o

    def edges(
        self,
        concept_ids: Iterable[int] | int,
        direction: Literal["in", "out"],
        edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
    ) -> tuple[EdgeView, ...]:
        """
        Retrieve all edges from one or multiple concepts.

        Every edge is read before any is returned, so memory grows with their number. The order
        of the edges is unspecified, see :meth:`iter_edges`, which can stream them in order.

        Parameters
        ----------
        concept_ids : int, Iterable[int]
            The source/target concept_id(s), however many.
        direction : str
            'out' for outgoing, 'in' for incoming.
        edge_filter : EdgeFilter, optional
            Which edges to return. Defaults to ``DEFAULT_EDGE_FILTER``, which leaves out the
            metadata relationships. None selects every classified relationship.

        Returns
        -------
        tuple[EdgeView, ...]
            The classified edges of the concepts, in no specified order.
        """
        with self.session_factory() as session:
            edges = tuple(
                self._edge_views(
                    session, concept_ids, direction, edge_filter, ordered=False, batched=False
                )
            )
        return edges

    def iter_edges(
        self,
        session: Session,
        concept_ids: int | Iterable[int],
        direction: Literal["in", "out"],
        edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
        ordered: bool = False,
        limit: int | None = None,
    ) -> Generator[EdgeView, None, None]:
        """
        Yield edges of concept_ids on session, classified from the relationship mapping.

        Edges whose relationship has no classification are skipped. If
        ``ordered=True``, edges are ordered by source concept, target concept,
        and relationship ID, making results reproducible. If ``ordered=False``, row order is unspecified and may
        differ between runs and backends.

        On dialects with server-side cursors the rows are fetched in batches, so a consumer that
        stops early, as ``traverse`` does at ``max_nodes``, does not read the remaining rows.

        Parameters
        ----------
        session : Session
            The session to read on.
        concept_ids : int | Iterable[int]
            The concepts the edges start from or end at, however many.
        direction : Literal["in", "out"]
            ``out`` for the edges that start at the concepts, ``in`` for those that end there.
        edge_filter : EdgeFilter | None
            Which edges to return, as in :meth:`edges`.
        ordered : bool
            If True, order the edges.
        limit : int, optional
            The most edges to yield over all the concepts, those that come first in the order.
            Needs ``ordered``.

        Yields
        ------
        EdgeView
            The classified edges.

        Raises
        ------
        ValueError
            If ``limit`` is given without ``ordered``.
        """
        yield from self._edge_views(
            session, concept_ids, direction, edge_filter, ordered=ordered, batched=True, limit=limit
        )

    def _edge_views(
        self,
        session: Session,
        concept_ids: int | Iterable[int],
        direction: Literal["in", "out"],
        edge_filter: EdgeFilter | None,
        *,
        ordered: bool,
        batched: bool,
        limit: int | None = None,
    ) -> Generator[EdgeView, None, None]:
        """
        Yield the classified edges of concept_ids, fetching their rows in batches if ``batched``.

        Parameters
        ----------
        session : Session
            The session to read on.
        concept_ids : int | Iterable[int]
            The concepts the edges start from or end at, however many.
        direction : Literal["in", "out"]
            ``out`` for the edges that start at the concepts, ``in`` for those that end there.
        edge_filter : EdgeFilter | None
            Which edges to return, as in :meth:`edges`.
        ordered : bool
            If True, order the edges.
        batched : bool
            If True, fetch the rows in batches, which costs more than a plain fetch for a small
            result.
        limit : int, optional
            The most edges to read, as in :meth:`iter_edges`.

        Yields
        ------
        EdgeView
            The classified edges.
        """
        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is None:
            return
        if limit is not None and resolved.predicate_ids is None:
            resolved = replace(resolved, predicate_ids=frozenset(self._relationship_mapping))

        ids = (concept_ids,) if isinstance(concept_ids, int) else tuple(concept_ids)
        stmt = q_edges(
            ids if direction == "out" else None,
            ids if direction == "in" else None,
            resolved,
            detailed=True,
            ordered=ordered,
            limit=limit,
        )
        for row in session.execute(stream(stmt) if batched else stmt):
            if (edge := self._edge_view(row)) is not None:
                yield edge

    def edges_between(
        self,
        subject_ids: Iterable[int],
        object_ids: Iterable[int],
        edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
    ) -> tuple[EdgeView, ...]:
        """
        Retrieve the edges that run from one of subject_ids to one of object_ids.

        Parameters
        ----------
        subject_ids : Iterable[int]
            The concepts the edges start from, however many.
        object_ids : Iterable[int]
            The concepts the edges end at, however many.
        edge_filter : EdgeFilter, optional
            Which edges to return. Defaults to ``DEFAULT_EDGE_FILTER``, which leaves out the
            metadata relationships. None selects every classified relationship.

        Returns
        -------
        tuple[EdgeView, ...]
            The classified edges between the two sets of concepts.
        """
        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is None:
            return ()
        stmt = q_edges(
            tuple(dict.fromkeys(subject_ids)),
            tuple(dict.fromkeys(object_ids)),
            resolved,
            detailed=True,
        )
        with self.session_factory() as session:
            edges = (self._edge_view(row) for row in session.execute(stmt))
            return tuple(edge for edge in edges if edge is not None)

    def _edge_view(self, row: Row) -> EdgeView | None:
        """The edge of a row, or None when its relationship has no classification."""
        mapping = self._relationship_mapping.get(row.predicate_id)
        if mapping is None:
            return None
        return EdgeView(
            **row._mapping,
            predicate_kind=mapping.predicate_kind,
            predicate_subkind=mapping.predicate_subkind,
        )

    def selected_relationships(self, edge_filter: EdgeFilter | None) -> frozenset[str]:
        """
        The classified relationships edge_filter selects.

        Parameters
        ----------
        edge_filter : EdgeFilter, optional
            The filter. None selects every classified relationship.

        Returns
        -------
        frozenset[str]
            The relationship ids, empty when it selects none.
        """
        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is None:
            return frozenset()
        classified = frozenset(self._relationship_mapping)
        return classified if resolved.predicate_ids is None else classified & resolved.predicate_ids

    def _resolve_edge_filter(self, edge_filter: EdgeFilter | None) -> EdgeFilter | None:
        """Fold the kind and subkind fields of edge_filter into ``predicate_ids``.

        Returns None when they select no relationship, so the caller has nothing
        to query. An empty set in any of the three fields selects none, where None selects all.

        Raises
        ------
        ValueError
            If ``predicate_subkinds`` names a subkind no relationship is classified under.
        """
        if edge_filter is None:
            edge_filter = EdgeFilter()
        if edge_filter.predicate_ids is not None and not edge_filter.predicate_ids:
            return None
        kinds, subkinds = edge_filter.predicate_kinds, edge_filter.predicate_subkinds
        if kinds is None and subkinds is None:
            return edge_filter

        if subkinds is not None:
            known = {
                PredicateSubkind(m.predicate_kind, m.predicate_subkind)
                for m in self._relationship_mapping.values()
            }
            if unknown := subkinds - known:
                raise ValueError(
                    f"Unknown predicate subkinds {sorted(map(str, unknown))}; "
                    f"valid subkinds are {sorted(map(str, known))}."
                )

        selected = frozenset(
            relationship_id
            for relationship_id, m in self._relationship_mapping.items()
            if (kinds is None or m.predicate_kind in kinds)
            and (
                subkinds is None
                or PredicateSubkind(m.predicate_kind, m.predicate_subkind) in subkinds
            )
        )
        if edge_filter.predicate_ids is not None:
            selected &= edge_filter.predicate_ids
        if not selected:
            return None
        return replace(
            edge_filter, predicate_ids=selected, predicate_kinds=None, predicate_subkinds=None
        )
