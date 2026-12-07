"""The ``Is a`` hierarchy: parents, children, ancestors, descendants, closure and ancestry."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace

from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy import Row

from ...extensions.relationship_classification import (
    HierarchyDirection,
)
from ..model.edges import (
    IDENTITY_FILTER,
    IS_A_FILTER,
    MAPS_TO_RELATIONSHIP_ID,
    SUBSUMES_FILTER,
    ClosureMode,
    EdgeFilter,
)
from ..model.nodes import (
    AncestorMatch,
    AncestryLevels,
)

# Local Application Imports
from ..model.scope import (
    ACTIVE_CONCEPTS,
    STANDARD_CONCEPTS,
    _require_scope,
    left_out,
    restricted_to_ids,
)
from ..queries import (
    q_closure,
    q_concept_num_ancestors,
    q_concept_potential_ancestor,
    q_concept_potential_ancestors_batch,
    q_entities,
    q_ohdsi_ancestry,
)
from .concepts import ConceptsMixin
from .edges import EdgesMixin

logger = logging.getLogger(__name__)


class HierarchyMixin(EdgesMixin, ConceptsMixin):
    """The ``Is a`` hierarchy: parents, children, ancestors, descendants, closure and ancestry."""

    def specificity(self, concept_id: int) -> float:
        """
        Compute specificity as the inverse of out-degree.
        Higher is more specific.

        Parameters
        ----------
        concept_id : int
            The concept.

        Returns
        -------
        float
            One over the number of outgoing edges, and 1.0 without any.
        """
        out_edges = self.edges(direction="out", concept_ids=concept_id)
        if not out_edges:
            return 1.0
        return 1.0 / len(out_edges)

    def parents(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> tuple[int, ...]:
        """
        Retrieve the parent concept ids of a concept, one level up.

        Parameters
        ----------
        concept_id : int
            The concept. It must fall into concept_filter to have parents, see
            :meth:`closure`.
        concept_filter : ConceptFilter, optional
            Report only the parents it selects. A parent it excludes is not replaced by its
            own parents. It is a scope, so it must not set ``limit``.
        closure_mode : ClosureMode
            ``TABLE`` reads the ancestors of ``concept_ancestor`` within one level, which
            include level 0, such as a branded drug under its clinical drug, and hold
            classification and cohort ancestry besides ``Is a``, and none for a non-standard
            concept. ``WALK`` follows one active ``Is a`` edge, see :meth:`closure`.

        Returns
        -------
        tuple[int, ...]
            The parent concept ids in order.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        """
        return self._neighbours(concept_id, IS_A_FILTER, concept_filter, closure_mode, 1)

    def children(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> tuple[int, ...]:
        """
        Retrieve the child concept ids of a concept, one level down.

        Parameters
        ----------
        concept_id : int
            The concept. It must fall into concept_filter to have children, see
            :meth:`closure`.
        concept_filter : ConceptFilter, optional
            Report only the children it selects. It is a scope, so it must not set ``limit``.
        closure_mode : ClosureMode
            ``TABLE`` reads the descendants of ``concept_ancestor`` within one level, which
            include level 0, and ``WALK`` follows one active ``Subsumes`` edge, see :meth:`closure`.

        Returns
        -------
        tuple[int, ...]
            The child concept ids in order.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        """
        return self._neighbours(concept_id, SUBSUMES_FILTER, concept_filter, closure_mode, 1)

    def ancestors(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> tuple[int, ...]:
        """
        Retrieve the ancestor concept ids of a concept, at every level.

        Parameters
        ----------
        concept_id : int
            The concept. It must fall into concept_filter to have ancestors, see
            :meth:`closure`.
        concept_filter : ConceptFilter, optional
            Report only the ancestors it selects. It is a scope, so it must not set ``limit``.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor``, which also holds classification and cohort
            ancestry, and ``WALK`` follows the ``Is a`` edges, see :meth:`closure`.

        Returns
        -------
        tuple[int, ...]
            The ancestor concept ids in order, without the concept itself.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        """
        return self._neighbours(concept_id, IS_A_FILTER, concept_filter, closure_mode, None)

    def descendants(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = None,
        closure_mode: ClosureMode = ClosureMode.TABLE,
    ) -> tuple[int, ...]:
        """
        Retrieve the descendant concept ids of a concept, at every level.

        Parameters
        ----------
        concept_id : int
            The concept. It must fall into concept_filter to have descendants, see
            :meth:`closure`.
        concept_filter : ConceptFilter, optional
            Report only the descendants it selects. It is a scope, so it must not set ``limit``.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor``, which also holds classification and cohort
            ancestry, and ``WALK`` follows the ``Subsumes`` edges, see :meth:`closure`.

        Returns
        -------
        tuple[int, ...]
            The descendant concept ids in order, without the concept itself.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        """
        return self._neighbours(concept_id, SUBSUMES_FILTER, concept_filter, closure_mode, None)

    def _neighbours(
        self,
        concept_id: int,
        edge_filter: EdgeFilter,
        concept_filter: ConceptFilter | None,
        closure_mode: ClosureMode,
        max_levels: int | None,
    ) -> tuple[int, ...]:
        """The sorted concepts :meth:`closure` reaches from one concept."""
        reached = self.closure(
            [concept_id],
            edge_filter,
            concept_filter,
            closure_mode=closure_mode,
            max_levels=max_levels,
        )
        return tuple(sorted(reached[concept_id]))

    @staticmethod
    def _table_direction(edge_filter: EdgeFilter) -> HierarchyDirection | None:
        """The way ``concept_ancestor`` is read for edge_filter, None if it holds no such reach."""
        if edge_filter == IS_A_FILTER:
            return HierarchyDirection.UP
        if edge_filter == SUBSUMES_FILTER:
            return HierarchyDirection.DOWN
        return None

    def closure(
        self,
        concept_ids: Iterable[int],
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = None,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.WALK,
        max_levels: int | None = None,
    ) -> dict[int, frozenset[int]]:
        """
        Find the concepts reached by following edges repeatedly from each concept.

        An edge is followed from its first concept to its second, so the edge filter alone
        decides the direction. ``Is a`` points from a concept to its parents and
        ``Subsumes`` to its children, so ``IS_A_FILTER`` reaches the ancestors and
        ``SUBSUMES_FILTER`` the descendants. Any other filter follows exactly the
        relationships it selects, which can be very large. ``closure_mode`` reads
        ``concept_ancestor`` instead where it matches, which is much faster for broad
        concepts, see :class:`ClosureMode`. The table also follows the other relationships
        that define ancestry, so a drug reaches its ingredient and a class its members, and
        it holds no non-standard concept.

        With the default ``active_only`` an edge is followed only between two active
        concepts, as in the ``concept_ancestor`` table. A concept that is not active
        reaches nothing, and is neither reached nor walked through.

        The starting concepts must fall into concept_filter to be useful. A concept outside
        it, such as a non-standard concept under a standard-only scope, usually reaches
        nothing that the scope selects. Change the scope, change the start, or pass
        standardise.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to start from.
        edge_filter : EdgeFilter
            The edges to follow. Relationships without a classification are not followed.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. The walk still passes through the other
            active concepts, so a concept above an excluded one is still reached. It is a
            scope, so it must not set ``limit``.
        standardise : bool
            If True, a non-standard concept stands in for each standard concept it maps to,
            see :meth:`standardise`. It reaches those concepts and everything reached from
            them, besides what it reaches itself, whether or not concept_filter selects the
            standard concepts themselves.
        closure_mode : ClosureMode
            ``WALK`` follows the edges of edge_filter. ``TABLE`` reads ``concept_ancestor``,
            and ``AUTO`` reads it for a standard or classification concept when edge_filter
            is ``IS_A_FILTER`` or ``SUBSUMES_FILTER`` and walks otherwise.
        max_levels : int, optional
            Follow at most this many edges in a row. The table is read by the fewest levels
            of separation.

        Returns
        -------
        dict[int, frozenset[int]]
            Every requested concept mapped to the concepts reached from it, never itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        ValueError
            If closure_mode is ``TABLE`` and edge_filter is neither ``IS_A_FILTER`` nor
            ``SUBSUMES_FILTER``, or if max_levels is below 1.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        return self._closure(
            starts, edge_filter, concept_filter, standardise, closure_mode, max_levels
        )

    def _closure(
        self,
        concept_ids: Iterable[int],
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = None,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.WALK,
        max_levels: int | None = None,
    ) -> dict[int, frozenset[int]]:
        """Reach as :meth:`closure` does, without checking that the concepts exist."""
        starts = tuple(dict.fromkeys(concept_ids))
        if concept_filter is not None:
            _require_scope(concept_filter)
        if max_levels is not None and max_levels < 1:
            raise ValueError(f"max_levels must be at least 1, got {max_levels}.")
        table_direction = self._table_direction(edge_filter)
        if closure_mode is ClosureMode.TABLE and table_direction is None:
            raise ValueError(
                "The closure_mode TABLE reads concept_ancestor, so edge_filter must be "
                "IS_A_FILTER or SUBSUMES_FILTER."
            )
        if standardise:
            stands_in = self._stands_in(starts)
            walked = self._closure(
                {stand_in for group in stands_in.values() for stand_in in group},
                edge_filter,
                concept_filter,
                closure_mode=closure_mode,
                max_levels=max_levels,
            )
            return {
                concept_id: frozenset(
                    set().union(
                        *(walked[stand_in] for stand_in in group), set(group) - {concept_id}
                    )
                )
                for concept_id, group in stands_in.items()
            }
        reached: dict[int, set[int]] = {concept_id: set() for concept_id in starts}
        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is not None:
            followed = frozenset(self._relationship_mapping)
            if resolved.predicate_ids is not None:
                followed &= resolved.predicate_ids
            resolved = replace(resolved, predicate_ids=followed)
        if resolved is None or not resolved.predicate_ids:
            logger.debug(
                "The edge_filter selects no classified relationship, so nothing is followed."
            )
        # Guard so that the query only runs when the message is logged.
        elif (
            resolved.active_only
            and logger.isEnabledFor(logging.DEBUG)
            and (inactive := set(starts) - self._within(starts, ACTIVE_CONCEPTS))
        ):
            logger.debug(
                "The edge_filter follows active concepts only, so these are not active and "
                "reach nothing: %s.",
                left_out(inactive),
            )
        to_walk = starts
        tabled: set[int] = set()
        if closure_mode is not ClosureMode.WALK and table_direction is not None:
            tabled = (
                set(starts)
                if closure_mode is ClosureMode.TABLE
                else self._within(starts, STANDARD_CONCEPTS)
            )
            to_walk = tuple(concept_id for concept_id in starts if concept_id not in tabled)
            found_in_table = self._ohdsi_ancestry(tuple(tabled), table_direction, max_levels)
            if closure_mode is ClosureMode.TABLE and (
                no_rows := [origin for origin, found in found_in_table.items() if not found]
            ):
                logger.debug(
                    "concept_ancestor has no rows for these, as for any non-standard concept, so "
                    "they reach nothing from the table: %s.",
                    left_out(no_rows),
                )
            for origin, found in found_in_table.items():
                reached[origin].update(found)
        if resolved is not None and resolved.predicate_ids:
            with self.session_factory() as session:
                for batch in self.batches(to_walk):
                    for origin, other in session.execute(q_closure(batch, resolved, max_levels)):
                        reached[origin].add(other)
        if concept_filter is not None and not (
            not tabled
            and concept_filter == ACTIVE_CONCEPTS
            and (resolved is None or resolved.active_only)
        ):
            every = set().union(*reached.values())
            in_scope = self._within(every, concept_filter)
            if dropped := every - in_scope:
                logger.debug(
                    "The concept_filter left out %s reached by the closure.", left_out(dropped)
                )
            reached = {concept_id: others & in_scope for concept_id, others in reached.items()}
        return {concept_id: frozenset(others) for concept_id, others in reached.items()}

    def ohdsi_ancestry(
        self,
        concept_ids: Iterable[int],
        direction: HierarchyDirection = HierarchyDirection.UP,
        concept_filter: ConceptFilter | None = None,
        max_levels: int | None = None,
    ) -> dict[int, dict[int, AncestryLevels]]:
        """
        Read the ancestors or descendants of each concept from the ``concept_ancestor`` table.

        This is the ancestry OHDSI builds, which is wider than :meth:`closure`. Besides
        ``Is a`` it follows every relationship flagged as defining ancestry, such as the
        drug product structure, the ATC classes of drugs and the therapeutic links, and it
        never passes through a concept that is not active. Its ancestors are standard or
        classification concepts and its descendants are standard. A non-standard concept has
        no rows, so standardise it first. It reads the table in one query per batch, which
        is much faster than :meth:`closure` for broad concepts.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to start from.
        direction : HierarchyDirection
            ``UP`` reads ancestors and ``DOWN`` descendants.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. It is a scope, so it must not set ``limit``.
            A concept it excludes is dropped from the result and logged at debug level.
        max_levels : int, optional
            Read only the concepts at most this many levels away, by the fewest levels of
            separation.

        Returns
        -------
        dict[int, dict[int, AncestryLevels]]
            Every requested concept mapped to the concepts it reaches, each with the fewest
            and most levels of separation. A concept never reaches itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        ValueError
            If max_levels is below 1.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        if concept_filter is not None:
            _require_scope(concept_filter)
        if max_levels is not None and max_levels < 1:
            raise ValueError(f"max_levels must be at least 1, got {max_levels}.")
        reached = self._ohdsi_ancestry(starts, direction, max_levels)
        if no_rows := [origin for origin, found in reached.items() if not found]:
            logger.debug(
                "concept_ancestor has no rows for these, as for any non-standard concept: %s.",
                left_out(no_rows),
            )
        if concept_filter is not None:
            every = {other for found in reached.values() for other in found}
            in_scope = self._within(every, concept_filter)
            if dropped := every - in_scope:
                logger.debug(
                    "The concept_filter left out %s read from concept_ancestor.",
                    left_out(dropped),
                )
            reached = {
                concept_id: {other: levels for other, levels in found.items() if other in in_scope}
                for concept_id, found in reached.items()
            }
        return reached

    def _ohdsi_ancestry(
        self,
        concept_ids: tuple[int, ...],
        direction: HierarchyDirection,
        max_levels: int | None = None,
    ) -> dict[int, dict[int, AncestryLevels]]:
        """Read the table as :meth:`ohdsi_ancestry` does, for concepts that exist, without a scope."""
        reached: dict[int, dict[int, AncestryLevels]] = {
            concept_id: {} for concept_id in concept_ids
        }
        with self.session_factory() as session:
            for batch in self.batches(concept_ids):
                for origin, other, fewest, most in session.execute(
                    q_ohdsi_ancestry(batch, direction, max_levels)
                ):
                    reached[origin][other] = AncestryLevels(fewest, most)
        return reached

    def standardise(
        self, concept_ids: Iterable[int], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, tuple[int, ...]]:
        """
        Find the standard concepts each concept stands for.

        A standard concept stands for itself. Any other concept stands for the standard
        concepts at the end of its ``Maps to`` edges, which may be several, and which this
        lists all of. Only a concept without a standard ``Maps to`` target stands for the
        standard concepts at the end of its other edges of ``edge_filter``, such as ``Concept
        replaced by``, since another relationship would add a second target to a concept that
        has one. Only a standard concept is a valid mapping
        target, so an edge to any other concept is not followed. A classification concept
        stands for the standard concept it maps to, as an ATC class stands for its
        ingredient, and for none when it has no mapping.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to standardise.
        edge_filter : EdgeFilter
            The edges that map a concept to its standard concepts.

        Returns
        -------
        dict[int, tuple[int, ...]]
            Every requested concept mapped to its standard concepts in ascending order,
            empty when it has none.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(ids)
        return self._standardise(ids, edge_filter)

    def _standardise(
        self, ids: tuple[int, ...], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, tuple[int, ...]]:
        """Standardise as :meth:`standardise` does, without checking that the concepts exist."""
        standard = self._standard_among(ids)
        sources = tuple(concept_id for concept_id in ids if concept_id not in standard)
        by_maps_to: dict[int, set[int]] = {concept_id: set() for concept_id in ids}
        by_other: dict[int, set[int]] = {concept_id: set() for concept_id in ids}
        for subject_id, predicate_id, object_id in self.relationships(
            sources, edge_filter=edge_filter
        ):
            (by_maps_to if predicate_id == MAPS_TO_RELATIONSHIP_ID else by_other)[subject_id].add(
                object_id
            )
        standard_targets = self._standard_among(
            set().union(*by_maps_to.values(), *by_other.values())
        )
        return {
            concept_id: (
                (concept_id,)
                if concept_id in standard
                else tuple(
                    sorted(
                        by_maps_to[concept_id] & standard_targets
                        or by_other[concept_id] & standard_targets
                    )
                )
            )
            for concept_id in ids
        }

    def standard_concept(
        self, concept_ids: Iterable[int], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, int | None]:
        """
        Find the one standard concept each concept stands for.

        Where :meth:`standardise` lists every standard concept, this is for callers that
        need a single one, which none of several can be.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to standardise.
        edge_filter : EdgeFilter
            The edges that map a concept to its standard concepts.

        Returns
        -------
        dict[int, int | None]
            Every requested concept mapped to its standard concept, which is itself when it
            is standard, and None when it has none.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        ValueError
            If a concept maps to several standard concepts, naming them. Pass the standard
            concept you mean.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(ids)
        return self._standard_concept(ids, edge_filter)

    def _standard_concept(
        self, ids: tuple[int, ...], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, int | None]:
        """Find the standard concepts as :meth:`standard_concept` does, for concepts that exist."""
        targets = self._standardise(ids, edge_filter)
        if several := {
            concept_id: found for concept_id, found in targets.items() if len(found) > 1
        }:
            raise ValueError(
                f"Each of these concepts maps to several standard concepts, so none can stand "
                f"for it: {several}. Pass the standard concept you mean."
            )
        return {concept_id: found[0] if found else None for concept_id, found in targets.items()}

    def _stands_in(self, concept_ids: Iterable[int]) -> dict[int, tuple[int, ...]]:
        """Map each concept to the concepts it stands in for: itself, then each of its standard concepts."""
        return {
            concept_id: (concept_id,) if targets in ((), (concept_id,)) else (concept_id, *targets)
            for concept_id, targets in self._standardise(tuple(dict.fromkeys(concept_ids))).items()
        }

    def _standard_among(self, concept_ids: Iterable[int]) -> set[int]:
        """Select the standard concepts among concept_ids, the valid mapping targets."""
        return self._within(concept_ids, ConceptFilter(require_standard=True))

    def _within(self, concept_ids: Iterable[int], concept_filter: ConceptFilter) -> set[int]:
        """Select the concepts among concept_ids that concept_filter selects."""
        found: set[int] = set()
        with self.session_factory() as session:
            for batch in self.batches(set(concept_ids)):
                stmt = q_entities(restricted_to_ids(concept_filter, batch))
                found.update(session.execute(stmt).scalars())
        return found

    def get_potential_ancestor(self, child_id: int, parent_id: int) -> AncestorMatch | None:
        """
        Check if an ancestry relationship exists between a child and parent.

        Parameters
        ----------
        child_id : int
            The descendant.
        parent_id : int
            The ancestor.

        Returns
        -------
        AncestorMatch | None
            The ancestry row, or None when the parent is not an ancestor.
        """

        with self.session_factory() as session:
            row = session.execute(q_concept_potential_ancestor(child_id, parent_id)).first()

        if row is None:
            return None
        return AncestorMatch(
            ancestor_concept_id=row.ancestor_concept_id,
            descendant_concept_id=row.descendant_concept_id,
            min_levels_of_separation=row.min_levels_of_separation,
        )

    def get_potential_ancestors_batch(
        self,
        child_ids: tuple[int, ...],
        parent_ids: tuple[int, ...],
    ) -> dict[int, dict[int, AncestorMatch]]:
        """Check which candidate parents are ancestors of one or more children.

        Parameters
        ----------
        child_ids : tuple of int
            A tuple of descendant concept IDs for batch mode.
        parent_ids : tuple of int
            Candidate ancestor concept IDs to check.

        Returns
        -------
        Dict[int, Dict[int, AncestorMatch]]
            When child_id is tuple: maps child_id -> {ancestor_concept_id -> AncestorMatch}.
        """
        if not parent_ids:
            return {}

        rows: list[Row] = []
        with self.session_factory() as session:
            for children, parents in self._pair_batches(child_ids, parent_ids):
                rows.extend(session.execute(q_concept_potential_ancestors_batch(children, parents)))

        result: dict[int, dict[int, AncestorMatch]] = defaultdict(dict)
        for row in rows:
            result[row.descendant_concept_id][row.ancestor_concept_id] = AncestorMatch(
                ancestor_concept_id=row.ancestor_concept_id,
                descendant_concept_id=row.descendant_concept_id,
                min_levels_of_separation=row.min_levels_of_separation,
            )
        return result

    def get_num_ancestors(self, concept_ids: tuple[int, ...]) -> dict[int, int]:
        """
        Get the count of ancestors for a batch of concepts.

        Parameters
        ----------
        concept_ids : tuple[int, ...]
            The concepts to count for.

        Returns
        -------
        dict[int, int]
            The number of ancestors of each concept that has any.
        """
        with self.session_factory() as session:
            rows = list(self._rows_in_batches(session, q_concept_num_ancestors, concept_ids))
        return {row.concept_id: row.num_ancestors for row in rows}
