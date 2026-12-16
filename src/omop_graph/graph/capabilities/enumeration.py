"""Enumeration of concepts: all, roots, leaves, singletons and deprecated."""

from __future__ import annotations

from collections.abc import Callable, Generator

from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.statements import stream
from sqlalchemy.sql import Select

# Local Application Imports
from ..model.edges import (
    ClosureMode,
    EdgeFilter,
)
from ..model.scope import ACTIVE_CONCEPTS
from ..queries import (
    q_entities,
    q_leaves,
    q_obsolete_concepts,
    q_roots,
    q_singletons,
)
from .edges import EdgesMixin


class EnumerationMixin(EdgesMixin):
    """Enumeration of concepts: all, roots, leaves, singletons and deprecated."""

    def entities(
        self, concept_filter: ConceptFilter = ACTIVE_CONCEPTS, limit: int | None = None
    ) -> Generator[int, None, None]:
        """
        Yield the ids of the concepts selected by concept_filter.

        Defaults to the active concepts. The ids are read through
        a server-side cursor, so they are never all held in memory. With limit, the lowest
        ids are yielded.

        Parameters
        ----------
        concept_filter : ConceptFilter
            The concepts to select.
        limit : int, optional
            The most ids to yield, the lowest first.

        Yields
        ------
        int
            The concept_ids.
        """
        yield from self._stream_ids(q_entities(concept_filter, limit))

    def roots(
        self,
        concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
        edge_filter: EdgeFilter | None = None,
        limit: int | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> Generator[int, None, None]:
        """
        Yield root concept_ids (no parents) among those selected by concept_filter.

        With ``TABLE`` a parent is an ancestor within one level in ``concept_ancestor``,
        level 0 included. With ``WALK`` a parent is the target of an outgoing edge that
        edge_filter selects, all edges when edge_filter is None. With limit, the lowest
        concept_ids are yielded.

        Parameters
        ----------
        concept_filter : ConceptFilter
            The concept_ids to select.
        edge_filter : EdgeFilter, optional
            The edges that make a concept_id a parent or a child. It applies to ``WALK`` only,
            and ``TABLE`` rejects it.
        limit : int, optional
            The most concept_ids to yield, the lowest first.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor`` and ``WALK`` reads the edges.

        Yields
        ------
        int
            The concept_ids.

        Raises
        ------
        ValueError
            If closure_mode is ``TABLE`` and edge_filter is given.
        """
        return self._enumerate(q_roots, concept_filter, edge_filter, limit, closure_mode)

    def leaves(
        self,
        concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
        edge_filter: EdgeFilter | None = None,
        limit: int | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> Generator[int, None, None]:
        """
        Yield leaf concept_ids (no children) among those selected by concept_filter.

        With ``TABLE`` a child is a descendant within one level in ``concept_ancestor``,
        level 0 included. With ``WALK`` a child is the source of an incoming edge that
        edge_filter selects, all edges when edge_filter is None. With limit, the lowest
        concept_ids are yielded.

        Parameters
        ----------
        concept_filter : ConceptFilter
            The concept_ids to select.
        edge_filter : EdgeFilter, optional
            The edges that make a concept_id a parent or a child. It applies to ``WALK`` only,
            and ``TABLE`` rejects it.
        limit : int, optional
            The most concept_ids to yield, the lowest first.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor`` and ``WALK`` reads the edges.

        Yields
        ------
        int
            The concept_ids.

        Raises
        ------
        ValueError
            If closure_mode is ``TABLE`` and edge_filter is given.
        """
        return self._enumerate(q_leaves, concept_filter, edge_filter, limit, closure_mode)

    def singletons(
        self,
        concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
        edge_filter: EdgeFilter | None = None,
        limit: int | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> Generator[int, None, None]:
        """
        Yield singleton concept_ids (no parents and no children) among those selected by
        concept_filter. See :meth:`roots` for edge_filter and closure_mode.

        Parameters
        ----------
        concept_filter : ConceptFilter
            The concept_ids to select.
        edge_filter : EdgeFilter, optional
            The edges that make a concept_id a parent or a child. It applies to ``WALK`` only,
            and ``TABLE`` rejects it.
        limit : int, optional
            The most concept_ids to yield, the lowest first.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor`` and ``WALK`` reads the edges.

        Yields
        ------
        int
            The concept_ids.

        Raises
        ------
        ValueError
            If closure_mode is ``TABLE`` and edge_filter is given.
        """
        return self._enumerate(q_singletons, concept_filter, edge_filter, limit, closure_mode)

    def _enumerate(
        self,
        build: Callable[[ConceptFilter, EdgeFilter | None, int | None], Select],
        concept_filter: ConceptFilter,
        edge_filter: EdgeFilter | None,
        limit: int | None,
        closure_mode: ClosureMode,
    ) -> Generator[int, None, None]:
        """Stream build over the table, or over edge_filter resolved, every concept_id when it selects no edge."""
        if closure_mode is ClosureMode.TABLE:
            if edge_filter is not None:
                raise ValueError(
                    "The closure_mode TABLE reads concept_ancestor and takes no edge_filter. "
                    "Pass closure_mode=ClosureMode.WALK to select edges."
                )
            return self._stream_ids(build(concept_filter, None, limit))
        resolved = self._resolve_edge_filter(edge_filter)
        stmt = (
            build(concept_filter, resolved, limit)
            if resolved
            else q_entities(concept_filter, limit)
        )
        return self._stream_ids(stmt)

    def _stream_ids(self, stmt: Select) -> Generator[int, None, None]:
        """Yield the first column of stmt through a server-side cursor."""
        with self.session_factory() as session:
            yield from session.execute(stream(stmt)).scalars()

    def obsolete_concepts(
        self,
        include_updated: bool = True,
        concept_filter: ConceptFilter | None = None,
        limit: int | None = None,
    ) -> Generator[int, None, None]:
        """
        Yield the ids of deprecated concepts.

        Parameters
        ----------
        include_updated : bool
            If True, include the concepts updated into others (``invalid_reason`` ``U``)
            besides the deleted ones (``D``).
        concept_filter : ConceptFilter, optional
            Narrows the concepts, for example to some vocabularies or domains.
        limit : int, optional
            The most ids to yield, the lowest first.

        Yields
        ------
        int
            The concept_ids.
        """
        yield from self._stream_ids(q_obsolete_concepts(include_updated, concept_filter, limit))
