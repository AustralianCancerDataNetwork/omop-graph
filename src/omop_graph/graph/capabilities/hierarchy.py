"""The ``Is a`` hierarchy: parents, children, ancestors, descendants, closure and ancestry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from typing import Literal

from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy import Row

from ...extensions.relationship_classification import (
    HierarchyDirection,
)
from ..model.edges import (
    IDENTITY_FILTER,
    IS_A_FILTER,
    MAPS_TO_RELATIONSHIP_ID,
    ClosureMode,
    EdgeFilter,
)
from ..model.nodes import (
    AncestorMatch,
    AncestryLevels,
)

# Local Application Imports
from ..model.scope import ACTIVE_CONCEPTS, STANDARD_CONCEPTS, _require_scope, restricted_to_ids
from ..queries import (
    q_children,
    q_closure,
    q_concept_num_ancestors,
    q_concept_potential_ancestor,
    q_concept_potential_ancestors_batch,
    q_entities,
    q_ohdsi_ancestry,
    q_parents,
)
from .concepts import ConceptsMixin
from .edges import EdgesMixin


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
        isa_only: bool = False,
        concept_filter: ConceptFilter | None = None,
    ) -> tuple[int, ...]:
        """
        Retrieve the parent concept ids of a concept.

        Parameters
        ----------
        concept_id : int
            The concept.
        isa_only : bool
            If True, the parents are the targets of its active ``Is a`` edges that end at
            an active concept, none if the concept itself is not active, as in
            :meth:`closure`. Otherwise they are its level 1 ancestors in the
            ``concept_ancestor`` table, which hold classification and cohort ancestry
            besides ``Is a``.
        concept_filter : ConceptFilter, optional
            Only with isa_only. Report only the concepts it selects. A parent it excludes
            is replaced by its own parents, repeatedly, so that climbing the parents
            reaches what :meth:`closure` reports with the same scope. It is a scope, so
            it must not set ``limit``.

        Returns
        -------
        tuple[int, ...]
            The parent concept ids.

        Raises
        ------
        ValueError
            If concept_filter is given without isa_only.
        """
        if concept_filter is not None and not isa_only:
            raise ValueError("A concept_filter applies to the Is a parents only, set isa_only.")
        if not isa_only:
            with self.session_factory() as session:
                return tuple(session.execute(q_parents(concept_id)).scalars())
        if concept_filter is None:
            return self._isa_neighbours(concept_id, "out")
        return self._reported_neighbours(concept_id, "out", concept_filter)

    def _isa_neighbours(self, concept_id: int, direction: Literal["in", "out"]) -> tuple[int, ...]:
        """
        The ends of the active ``Is a`` edges of an active concept that lead to an active concept.

        ``out`` gives the parents and ``in`` the children.
        """
        edges = self.edges(concept_id, direction=direction, edge_filter=IS_A_FILTER)
        ends = tuple(edge.object_id if direction == "out" else edge.subject_id for edge in edges)
        active = self._within({concept_id, *ends}, ACTIVE_CONCEPTS)
        return tuple(end for end in ends if concept_id in active and end in active)

    def _reported_neighbours(
        self, concept_id: int, direction: Literal["in", "out"], concept_filter: ConceptFilter
    ) -> tuple[int, ...]:
        """
        The ``Is a`` neighbours of a concept that concept_filter selects.

        A neighbour it excludes is replaced by its own neighbours in the same direction,
        repeatedly, so that going on step by step reaches what :meth:`closure` reports with
        the same scope. The parents and the children are each other's inverse.
        """
        neighbours = self._isa_neighbours(concept_id, direction)
        reported: dict[int, None] = {}
        seen = {concept_id}
        while neighbours:
            seen.update(neighbours)
            in_scope = self._within(neighbours, concept_filter)
            reported.update(dict.fromkeys(n for n in neighbours if n in in_scope))
            neighbours = tuple(
                dict.fromkeys(
                    further
                    for neighbour in neighbours
                    if neighbour not in in_scope
                    for further in self._isa_neighbours(neighbour, direction)
                    if further not in seen
                )
            )
        return tuple(reported)

    def children(
        self,
        concept_id: int,
        isa_only: bool = False,
        concept_filter: ConceptFilter | None = None,
    ) -> tuple[int, ...]:
        """
        Retrieve the child concept ids of a concept.

        Parameters
        ----------
        concept_id : int
            The concept.
        isa_only : bool
            If True, the children are the sources of the active ``Is a`` edges that end at
            the concept, none if it is not active, as in :meth:`closure`. Otherwise they
            are its level 1 descendants in the ``concept_ancestor`` table, which hold
            classification and cohort ancestry besides ``Is a``.
        concept_filter : ConceptFilter, optional
            Only with isa_only. Report only the concepts it selects. A child it excludes
            is replaced by its own children, repeatedly, as :meth:`parents` does. It is a
            scope, so it must not set ``limit``.

        Returns
        -------
        tuple[int, ...]
            The child concept ids.

        Raises
        ------
        ValueError
            If concept_filter is given without isa_only.
        """
        if concept_filter is not None and not isa_only:
            raise ValueError("A concept_filter applies to the Is a children only, set isa_only.")
        if not isa_only:
            with self.session_factory() as session:
                return tuple(session.execute(q_children(concept_id)).scalars())
        if concept_filter is None:
            return self._isa_neighbours(concept_id, "in")
        return self._reported_neighbours(concept_id, "in", concept_filter)

    def ancestors(self, concept_id: int, isa_only: bool = False) -> tuple[int, ...]:
        """
        Retrieve the ancestor concept ids of a concept, at every level.

        Parameters
        ----------
        concept_id : int
            The concept.
        isa_only : bool
            If True, the ancestors are those of the strict ``Is a`` hierarchy, see
            :meth:`closure`. Otherwise they are its ancestors in the ``concept_ancestor``
            table, read by :meth:`ohdsi_ancestry`, which also holds classification and cohort
            ancestry.

        Returns
        -------
        tuple[int, ...]
            The ancestor concept ids in order, without the concept itself.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        """
        if isa_only:
            return tuple(sorted(self.closure([concept_id])[concept_id]))
        return tuple(sorted(self.ohdsi_ancestry([concept_id], HierarchyDirection.UP)[concept_id]))

    def descendants(self, concept_id: int, isa_only: bool = False) -> tuple[int, ...]:
        """
        Retrieve the descendant concept ids of a concept, at every level.

        Parameters
        ----------
        concept_id : int
            The concept.
        isa_only : bool
            If True, the descendants are those of the strict ``Is a`` hierarchy, see
            :meth:`closure`. Otherwise they are its descendants in the ``concept_ancestor``
            table, read by :meth:`ohdsi_ancestry`, which also holds classification and cohort
            ancestry.

        Returns
        -------
        tuple[int, ...]
            The descendant concept ids in order, without the concept itself.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        """
        if isa_only:
            return tuple(sorted(self.closure([concept_id], HierarchyDirection.DOWN)[concept_id]))
        return tuple(sorted(self.ohdsi_ancestry([concept_id], HierarchyDirection.DOWN)[concept_id]))

    def closure(
        self,
        concept_ids: Iterable[int],
        direction: HierarchyDirection = HierarchyDirection.UP,
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = None,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.WALK,
    ) -> dict[int, frozenset[int]]:
        """
        Find the concepts reached by following edges repeatedly from each concept.

        By default this is the strict ``Is a`` ancestors, which unlike :meth:`parents`
        (``concept_ancestor``) holds no cohort, therapeutic or composition ancestry. Other
        edge filters give the closure over other relationships, which can be very large.
        ``closure_mode`` reads ``concept_ancestor`` instead where it matches, which is much
        faster for broad concepts, see :class:`ClosureMode`. The table also follows the
        other relationships that define ancestry, so a drug reaches its ingredient and a
        class its members, and it holds no non-standard concept.

        With the default ``active_only`` an edge is followed only between two active
        concepts, as in the ``concept_ancestor`` table. A concept that is not active
        reaches nothing, and is neither reached nor walked through. Standardise it to
        reach what its replacement reaches.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to start from.
        direction : HierarchyDirection
            ``UP`` follows an edge from its subject to its object, as to ancestors, and
            ``DOWN`` from its object to its subject, as to descendants.
        edge_filter : EdgeFilter
            The edges to follow. Relationships without a classification are not followed.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. The walk still passes through the other
            active concepts, so a concept above an excluded one is still reached. It is a scope, so it
            must not set ``limit``.
        standardise : bool
            If True, a non-standard concept stands in for each standard concept it maps to,
            see :meth:`standardise`. It reaches those concepts and everything reached from
            them, besides what it reaches itself, whether or not concept_filter selects the
            standard concepts themselves.
        closure_mode : ClosureMode
            ``WALK`` follows the edges of edge_filter. ``TABLE`` reads ``concept_ancestor``,
            and ``AUTO`` reads it for a standard or classification concept when edge_filter
            is ``IS_A_FILTER`` and walks otherwise.

        Returns
        -------
        dict[int, frozenset[int]]
            Every requested concept mapped to the concepts reached from it, never itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        ValueError
            If closure_mode is ``TABLE`` and edge_filter is not ``IS_A_FILTER``.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        return self._closure(
            starts, direction, edge_filter, concept_filter, standardise, closure_mode
        )

    def _closure(
        self,
        concept_ids: Iterable[int],
        direction: HierarchyDirection = HierarchyDirection.UP,
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = None,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.WALK,
    ) -> dict[int, frozenset[int]]:
        """Reach as :meth:`closure` does, without checking that the concepts exist."""
        starts = tuple(dict.fromkeys(concept_ids))
        if concept_filter is not None:
            _require_scope(concept_filter)
        if closure_mode is ClosureMode.TABLE and edge_filter != IS_A_FILTER:
            raise ValueError(
                "The closure_mode TABLE reads concept_ancestor, so edge_filter must be IS_A_FILTER."
            )
        if standardise:
            stands_in = self._stands_in(starts)
            walked = self._closure(
                {stand_in for group in stands_in.values() for stand_in in group},
                direction,
                edge_filter,
                concept_filter,
                closure_mode=closure_mode,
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
        to_walk = starts
        tabled: set[int] = set()
        if closure_mode is not ClosureMode.WALK and edge_filter == IS_A_FILTER:
            tabled = (
                set(starts)
                if closure_mode is ClosureMode.TABLE
                else self._within(starts, STANDARD_CONCEPTS)
            )
            to_walk = tuple(concept_id for concept_id in starts if concept_id not in tabled)
            for origin, found in self._ohdsi_ancestry(tuple(tabled), direction).items():
                reached[origin].update(found)
        if resolved is not None and resolved.predicate_ids:
            with self.session_factory() as session:
                for batch in self.batches(to_walk):
                    for origin, other in session.execute(q_closure(batch, direction, resolved)):
                        reached[origin].add(other)
        if concept_filter is not None and not (
            not tabled
            and concept_filter == ACTIVE_CONCEPTS
            and (resolved is None or resolved.active_only)
        ):
            in_scope = self._within(set().union(*reached.values()), concept_filter)
            reached = {concept_id: others & in_scope for concept_id, others in reached.items()}
        return {concept_id: frozenset(others) for concept_id, others in reached.items()}

    def ohdsi_ancestry(
        self,
        concept_ids: Iterable[int],
        direction: HierarchyDirection = HierarchyDirection.UP,
        concept_filter: ConceptFilter | None = None,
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

        Returns
        -------
        dict[int, dict[int, AncestryLevels]]
            Every requested concept mapped to the concepts it reaches, each with the fewest
            and most levels of separation. A concept never reaches itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        if concept_filter is not None:
            _require_scope(concept_filter)
        reached = self._ohdsi_ancestry(starts, direction)
        if concept_filter is not None:
            in_scope = self._within(
                {other for found in reached.values() for other in found}, concept_filter
            )
            reached = {
                concept_id: {other: levels for other, levels in found.items() if other in in_scope}
                for concept_id, found in reached.items()
            }
        return reached

    def _ohdsi_ancestry(
        self, concept_ids: tuple[int, ...], direction: HierarchyDirection
    ) -> dict[int, dict[int, AncestryLevels]]:
        """Read the table as :meth:`ohdsi_ancestry` does, for concepts that exist, without a scope."""
        reached: dict[int, dict[int, AncestryLevels]] = {
            concept_id: {} for concept_id in concept_ids
        }
        with self.session_factory() as session:
            for batch in self.batches(concept_ids):
                for origin, other, fewest, most in session.execute(
                    q_ohdsi_ancestry(batch, direction)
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
