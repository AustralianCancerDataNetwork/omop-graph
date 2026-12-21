"""The ``Is a`` hierarchy: parents, children, ancestors, descendants, closure and ancestry."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Container, Iterable
from dataclasses import replace

from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.statements import Page
from omop_alchemy.toolkit.core.concepts import (
    AncestryColumn,
    AncestryDirection,
    ConceptSetItem,
    ancestry_page,
    ancestry_select,
    concept_set_page,
)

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
    GroupEntry,
    GroupRole,
    StandardisationGroup,
)

# Local Application Imports
from ..model.scope import (
    ACTIVE_CONCEPTS,
    left_out,
    restricted_to_ids,
)
from ..queries import (
    q_closure,
    q_concept_num_ancestors,
    q_entities,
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
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        standardise: bool = False,
    ) -> tuple[int, ...]:
        """
        Retrieve the parent concept_ids of a concept_id, one level up.

        Parameters
        ----------
        concept_id : int
            The concept_id to find the parents of. It is not tested against concept_filter.
        concept_filter : ConceptFilter, optional
            Report only the concept_ids it selects. The active concept_ids by default, and
            None selects every concept_id.
        closure_mode : ClosureMode
            ``TABLE`` reads the ancestors in ``concept_ancestor`` within one level, which
            include level 0, such as a branded drug under its clinical drug, and hold
            classification and cohort ancestry besides ``Is a``. ``WALK`` follows one
            ``Is a`` edge, see :meth:`closure`.
        standardise : bool
            If True, a concept_id that is not standard is replaced by the standard
            concept_ids it maps to, see :meth:`standardise`.

        Returns
        -------
        tuple[int, ...]
            The parent concept_ids in order.

        Raises
        ------
        UnknownConceptError
            If the concept_id does not exist.
        """
        return self._neighbours(
            concept_id, HierarchyDirection.UP, concept_filter, closure_mode, standardise, 1
        )

    def children(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        standardise: bool = False,
    ) -> tuple[int, ...]:
        """
        Retrieve the child concept_ids of a concept_id, one level down.

        Parameters
        ----------
        concept_id : int
            The concept_id to find the children of. It is not tested against concept_filter.
        concept_filter : ConceptFilter, optional
            Report only the concept_ids it selects. The active concept_ids by default, and
            None selects every concept_id.
        closure_mode : ClosureMode
            ``TABLE`` reads the descendants in ``concept_ancestor`` within one level, which
            include level 0. ``WALK`` follows one ``Subsumes`` edge, see :meth:`closure`.
        standardise : bool
            If True, a concept_id that is not standard is replaced by the standard
            concept_ids it maps to, see :meth:`standardise`.

        Returns
        -------
        tuple[int, ...]
            The child concept_ids in order.

        Raises
        ------
        UnknownConceptError
            If the concept_id does not exist.
        """
        return self._neighbours(
            concept_id, HierarchyDirection.DOWN, concept_filter, closure_mode, standardise, 1
        )

    def ancestors(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        standardise: bool = False,
    ) -> tuple[int, ...]:
        """
        Retrieve the ancestor concept_ids of a concept_id, at every level.

        Parameters
        ----------
        concept_id : int
            The concept_id to find the ancestors of. It is not tested against concept_filter.
        concept_filter : ConceptFilter, optional
            Report only the concept_ids it selects. The active concept_ids by default, and
            None selects every concept_id.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor``, which also holds classification and cohort
            ancestry. ``WALK`` follows the ``Is a`` edges, see :meth:`closure`.
        standardise : bool
            If True, a concept_id that is not standard is replaced by the standard
            concept_ids it maps to, see :meth:`standardise`.

        Returns
        -------
        tuple[int, ...]
            The ancestor concept_ids in order, without the concept_id itself.

        Raises
        ------
        UnknownConceptError
            If the concept_id does not exist.
        """
        return self._neighbours(
            concept_id, HierarchyDirection.UP, concept_filter, closure_mode, standardise, None
        )

    def descendants(
        self,
        concept_id: int,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        standardise: bool = False,
    ) -> tuple[int, ...]:
        """
        Retrieve the descendant concept_ids of a concept_id, at every level.

        Parameters
        ----------
        concept_id : int
            The concept_id to find the descendants of. It is not tested against
            concept_filter.
        concept_filter : ConceptFilter, optional
            Report only the concept_ids it selects. The active concept_ids by default, and
            None selects every concept_id.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor``, which also holds classification and cohort
            ancestry. ``WALK`` follows the ``Subsumes`` edges, see :meth:`closure`.
        standardise : bool
            If True, a concept_id that is not standard is replaced by the standard
            concept_ids it maps to, see :meth:`standardise`.

        Returns
        -------
        tuple[int, ...]
            The descendant concept_ids in order, without the concept_id itself.

        Raises
        ------
        UnknownConceptError
            If the concept_id does not exist.
        """
        return self._neighbours(
            concept_id, HierarchyDirection.DOWN, concept_filter, closure_mode, standardise, None
        )

    def _neighbours(
        self,
        concept_id: int,
        direction: HierarchyDirection,
        concept_filter: ConceptFilter | None,
        closure_mode: ClosureMode,
        standardise: bool,
        max_levels: int | None,
    ) -> tuple[int, ...]:
        """The sorted concept_ids :meth:`_reach` finds from one concept_id."""
        reached = self.reach(
            [concept_id], direction, concept_filter, closure_mode, standardise, max_levels
        )
        return tuple(sorted(reached[concept_id]))

    def reach(
        self,
        concept_ids: Iterable[int],
        direction: HierarchyDirection,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        standardise: bool = False,
        max_levels: int | None = None,
    ) -> dict[int, frozenset[int]]:
        """
        Find the ancestors or descendants of each concept_id, read from closure_mode.

        This is the one call behind :meth:`parents`, :meth:`children`, :meth:`ancestors` and
        :meth:`descendants`, for many concept_ids at once.

        Parameters
        ----------
        concept_ids : Iterable[int]
            The concept_ids to start from. They are not tested against concept_filter.
        direction : HierarchyDirection
            ``UP`` finds ancestors and ``DOWN`` descendants.
        concept_filter : ConceptFilter, optional
            Report only the concept_ids it selects. The active concept_ids by default, and
            None selects every concept_id.
        closure_mode : ClosureMode
            ``TABLE`` reads ``concept_ancestor``. ``WALK`` calls :meth:`closure` with
            ``IS_A_FILTER`` going up and ``SUBSUMES_FILTER`` going down.
        standardise : bool
            If True, a concept_id that is not standard stands in for each standard
            concept_id it maps to, see :meth:`standardise`.
        max_levels : int, optional
            Find at most this many levels away. 0 finds, in ``TABLE`` mode, the concept_ids
            at level 0, such as a branded drug under its clinical drug, and in ``WALK`` mode
            nothing.

        Returns
        -------
        dict[int, frozenset[int]]
            Every requested concept_id mapped to the concept_ids found, never itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept_id does not exist.
        ValueError
            If max_levels is below 0.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        self._check_max_levels(max_levels)

        def read(ids: tuple[int, ...]) -> dict[int, frozenset[int]]:
            if closure_mode is ClosureMode.WALK:
                edge_filter = IS_A_FILTER if direction is HierarchyDirection.UP else SUBSUMES_FILTER
                return self._closure(ids, edge_filter, concept_filter, max_levels=max_levels)
            return {
                origin: frozenset(found)
                for origin, found in self._scoped_ancestry(
                    ids, direction, concept_filter, max_levels, include_self=False
                ).items()
            }

        return self._standing_in(starts, standardise, concept_filter, read)

    def _standing_in(
        self,
        starts: tuple[int, ...],
        standardise: bool,
        concept_filter: ConceptFilter | None,
        read: Callable[[tuple[int, ...]], dict[int, frozenset[int]]],
    ) -> dict[int, frozenset[int]]:
        """
        Read each start as read does, or with standardise, as the standard concept_ids it maps to.

        With standardise, a start that is not standard reaches what each standard concept_id
        it maps to reaches, and those concept_ids themselves, when concept_filter selects them.
        """
        if not standardise:
            return read(starts)
        stands_in = self._stands_in(starts)
        walked = read(tuple(dict.fromkeys(m for group in stands_in.values() for m in group)))
        replacements = {m for group in stands_in.values() for m in group[1:]}
        if concept_filter is not None and replacements:
            replacements &= self.within(replacements, concept_filter)
        return {
            concept_id: frozenset(
                set().union(
                    *(walked[member] for member in group),
                    (member for member in group[1:] if member in replacements),
                )
            )
            for concept_id, group in stands_in.items()
        }

    def closure(
        self,
        concept_ids: Iterable[int],
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        standardise: bool = False,
        through: ConceptFilter = ACTIVE_CONCEPTS,
        max_levels: int | None = None,
    ) -> dict[int, frozenset[int]]:
        """
        Find the concept_ids reached by following edges repeatedly from each concept_id.

        An edge is followed from its first concept_id to its second, so the edge filter alone
        decides the direction. ``Is a`` points from a concept_id to its parents and
        ``Subsumes`` to its children, so ``IS_A_FILTER`` reaches the ancestors and
        ``SUBSUMES_FILTER`` the descendants. Any other filter follows exactly the
        relationships it selects, which can be very large. It always follows edges. The
        ``concept_ancestor`` table is read by :meth:`ohdsi_ancestry`.

        The start is given, so it is tested against neither concept_filter nor through. A
        concept_id between the start and the end must be one that through selects, or the
        walk stops there. The end is reported if concept_filter selects it.

        Parameters
        ----------
        concept_ids : Iterable[int]
            The concept_ids to start from.
        edge_filter : EdgeFilter
            The edges to follow. Relationships without a classification are not followed.
        concept_filter : ConceptFilter, optional
            Report only the concept_ids it selects. The active concept_ids by default, and
            None selects every concept_id. The walk still passes through the others that
            through selects, so a concept_id above an excluded one is still reached.
        standardise : bool
            If True, a concept_id that is not standard stands in for each standard concept_id
            it maps to, see :meth:`standardise`. It reaches those concept_ids, when
            concept_filter selects them, and everything reached from them, besides what it
            reaches itself.
        through : ConceptFilter
            The concept_ids a walk may continue from. The default, ``ACTIVE_CONCEPTS``,
            never continues from a concept_id that is not active, as ``concept_ancestor``
            does. ``ConceptFilter()`` continues from every concept_id.
        max_levels : int, optional
            Follow at most this many edges in a row, so 0 reaches nothing.

        Returns
        -------
        dict[int, frozenset[int]]
            Every requested concept_id mapped to the concept_ids reached from it, never
            itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept_id does not exist.
        ValueError
            If max_levels is below 0.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        return self._standing_in(
            starts,
            standardise,
            concept_filter,
            lambda ids: self._closure(ids, edge_filter, concept_filter, through, max_levels),
        )

    def _closure(
        self,
        concept_ids: Iterable[int],
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        through: ConceptFilter = ACTIVE_CONCEPTS,
        max_levels: int | None = None,
    ) -> dict[int, frozenset[int]]:
        """Walk as :meth:`closure` does, without checking that the concept_ids exist."""
        starts = tuple(dict.fromkeys(concept_ids))
        self._check_max_levels(max_levels)
        reached: dict[int, set[int]] = {concept_id: set() for concept_id in starts}
        if max_levels == 0:
            return {concept_id: frozenset() for concept_id in starts}
        followed = self.selected_relationships(edge_filter)
        if not followed:
            logger.debug(
                "The edge_filter selects no classified relationship, so nothing is followed."
            )
        else:
            resolved = replace(
                edge_filter, predicate_ids=followed, predicate_kinds=None, predicate_subkinds=None
            )
            with self.session_factory() as session:
                for origin, other in session.execute(
                    q_closure(starts, resolved, through, max_levels)
                ):
                    reached[origin].add(other)
        if concept_filter is not None:
            every = set().union(*reached.values())
            in_scope = self.within(every, concept_filter)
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
        include_self: bool = False,
    ) -> dict[int, dict[int, AncestryLevels]]:
        """
        Read the ancestors or descendants of each concept from the ``concept_ancestor`` table.

        Reads ``omop_alchemy.toolkit.core.concepts.ancestry_select``.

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
            Report only the concepts it selects.
            A concept it excludes is dropped from the result and logged at debug level.
        max_levels : int, optional
            Read only the concepts at most this many levels away, by the fewest levels of
            separation. 0 reads level 0, such as a branded drug under its clinical drug.
        include_self : bool
            Read the row from a concept to itself, which only standard and classification
            concepts have, at level 0.

        Returns
        -------
        dict[int, dict[int, AncestryLevels]]
            Every requested concept mapped to the concepts it reaches, each with the fewest
            and most levels of separation. A concept reaches itself only with include_self.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        ValueError
            If max_levels is below 0.
        """
        starts = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(starts)
        self._check_max_levels(max_levels)
        return self._scoped_ancestry(
            starts, direction, concept_filter, max_levels, include_self=include_self
        )

    def ancestry_page(
        self,
        concept_id: int,
        direction: HierarchyDirection = HierarchyDirection.UP,
        *,
        limit: int,
        offset: int = 0,
        concept_filter: ConceptFilter | None = None,
        max_levels: int | None = None,
        include_self: bool = False,
    ) -> Page[tuple[int, AncestryLevels]]:
        """
        Read one page of the ancestors or descendants of a concept, with the total.

        Reads ``omop_alchemy.toolkit.core.concepts.ancestry_page``. The concepts are those
        :meth:`ohdsi_ancestry` reads, ordered by the fewest levels of separation, then by
        concept_id. concept_filter applies before paging, so the total counts only the
        concepts it selects.

        Parameters
        ----------
        concept_id : int
            The concept to start from.
        direction : HierarchyDirection
            ``UP`` reads ancestors and ``DOWN`` descendants.
        limit : int
            The most concepts in the page, at least 1.
        offset : int
            The concepts skipped before the page, at least 0.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects.
        max_levels : int, optional
            Read only the concepts at most this many levels away, by the fewest levels of
            separation, at least 0.
        include_self : bool
            Read the row from the concept to itself.

        Returns
        -------
        Page[tuple[int, AncestryLevels]]
            Each concept reached with its levels of separation, and the total.

        Raises
        ------
        UnknownConceptError
            If the concept does not exist.
        ValueError
            If limit is below 1, offset below 0 or max_levels below 0.
        """
        self.require_concepts([concept_id])
        with self.session_factory() as session:
            found = ancestry_page(
                session,
                concept_id,
                self._ancestry_direction(direction),
                limit=limit,
                offset=offset,
                max_levels=max_levels,
                concept_filter=concept_filter,
                include_self=include_self,
            )
        return Page(
            [(other, AncestryLevels(fewest, most)) for _, other, fewest, most in found.rows],
            found.total,
        )

    def concept_set_page(
        self,
        items: Collection[ConceptSetItem],
        *,
        limit: int,
        offset: int = 0,
        concept_filter: ConceptFilter | None = None,
    ) -> Page[int]:
        """
        Resolve a concept set expression to one page of its members, with the total.

        Reads ``omop_alchemy.toolkit.core.concepts.concept_set_page``. The members are
        ``(expanded(included) - expanded(excluded)) | listed``, where an item expands to its
        concept, its stored descendants when it includes descendants and the concepts that
        map to those when it includes mapped, and listed holds the concepts of the included
        items without descendants. An exclusion therefore never removes a listed concept,
        whereas ATLAS removes it. The members are ordered by concept_id, and concept_filter
        applies before paging.

        Parameters
        ----------
        items : Collection[ConceptSetItem]
            The items of the expression.
        limit : int
            The most members in the page, at least 1.
        offset : int
            The members skipped before the page, at least 0.
        concept_filter : ConceptFilter, optional
            Keep only the members it selects, listed ones included.

        Returns
        -------
        Page[int]
            The member concept_ids of the page, and the total.

        Raises
        ------
        UnknownConceptError
            If the concept of an item does not exist.
        ValueError
            If limit is below 1 or offset below 0.
        """
        self.require_concepts(item.concept_id for item in items)
        with self.session_factory() as session:
            found = concept_set_page(
                session, items, limit=limit, offset=offset, concept_filter=concept_filter
            )
        return Page([concept_id for (concept_id,) in found.rows], found.total)

    @staticmethod
    def _check_max_levels(max_levels: int | None) -> None:
        """Refuse a max_levels below 0."""
        if max_levels is not None and max_levels < 0:
            raise ValueError(f"max_levels must be at least 0, got {max_levels}.")

    @staticmethod
    def _ancestry_direction(direction: HierarchyDirection) -> AncestryDirection:
        """The omop-alchemy direction that reads what direction reaches."""
        return (
            AncestryDirection.ANCESTORS
            if direction is HierarchyDirection.UP
            else AncestryDirection.DESCENDANTS
        )

    def _scoped_ancestry(
        self,
        concept_ids: tuple[int, ...],
        direction: HierarchyDirection,
        concept_filter: ConceptFilter | None,
        max_levels: int | None,
        *,
        include_self: bool,
    ) -> dict[int, dict[int, AncestryLevels]]:
        """Read the table as :meth:`ohdsi_ancestry` does, for concept_ids that exist."""
        reached = self._ohdsi_ancestry(concept_ids, direction, max_levels, include_self)
        if no_rows := [origin for origin, found in reached.items() if not found]:
            logger.debug(
                "concept_ancestor has no rows for these, as for any non-standard concept: %s.",
                left_out(no_rows),
            )
        if concept_filter is not None:
            every = {other for found in reached.values() for other in found}
            in_scope = self.within(every, concept_filter)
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
        max_levels: int | None,
        include_self: bool,
    ) -> dict[int, dict[int, AncestryLevels]]:
        """Read the table as :meth:`ohdsi_ancestry` does, for concepts that exist, without a scope."""
        reached: dict[int, dict[int, AncestryLevels]] = {
            concept_id: {} for concept_id in concept_ids
        }
        stmt = ancestry_select(
            concept_ids,
            self._ancestry_direction(direction),
            max_levels=max_levels,
            include_self=include_self,
        )
        with self.session_factory() as session:
            for origin, other, fewest, most in session.execute(stmt):
                reached[origin][other] = AncestryLevels(fewest, most)
        return reached

    def standardise(
        self, concept_ids: Iterable[int], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, tuple[int, ...]]:
        """
        Find the standard concepts each concept stands for, as concept_ids.

        A standard concept stands for itself, any other for its standard ``Maps to``
        targets, or without those, the standard ends of its other edges.
        :meth:`standardisation_groups` adds the role and relationship of each, and the
        companions.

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

    def standardisation_groups(
        self, concept_ids: Iterable[int], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, StandardisationGroup]:
        """
        Find what each concept standardises to, with the role and relationship of each concept reached.

        The targets and fallbacks are those of :meth:`standardise`, and the companions those
        of :meth:`companions`.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to standardise.
        edge_filter : EdgeFilter
            The edges that map a concept to its standard concepts. Its validity, date and
            domain conditions also apply to the companions.

        Returns
        -------
        dict[int, StandardisationGroup]
            The group of every requested concept, with no entries when it has none.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(ids)
        targets = self._standard_entries(ids, edge_filter)
        companions = self._companions(ids, edge_filter)
        return {
            concept_id: StandardisationGroup(
                concept_id,
                tuple(
                    sorted((*targets[concept_id], *companions[concept_id]), key=GroupEntry.sort_key)
                ),
            )
            for concept_id in ids
        }

    def companions(
        self, concept_ids: Iterable[int], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, tuple[GroupEntry, ...]]:
        """
        Find the companions of each concept, the ends of its companions of ``Maps to``.

        A companion, such as ``Maps to value``, adds to the ``Maps to`` of a concept, so
        there are none when edge_filter does not select ``Maps to``. They are read with the
        validity, date and domain conditions of edge_filter, on the relationships classified
        as companions of ``Maps to`` in place of its relationships.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to read the companions of.
        edge_filter : EdgeFilter
            The edges that map a concept to its standard concepts.

        Returns
        -------
        dict[int, tuple[GroupEntry, ...]]
            Every requested concept mapped to its companion entries, empty when it has none.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(ids)
        return self._companions(ids, edge_filter)

    def _companions(
        self, ids: tuple[int, ...], edge_filter: EdgeFilter
    ) -> dict[int, tuple[GroupEntry, ...]]:
        """Read the companions as :meth:`companions` does, for concepts that exist."""
        found: dict[int, list[GroupEntry]] = {concept_id: [] for concept_id in ids}
        resolved = self._resolve_edge_filter(edge_filter)
        companion_ids = self.companions_of(MAPS_TO_RELATIONSHIP_ID)
        if (
            resolved is None
            or not companion_ids
            or (
                resolved.predicate_ids is not None
                and MAPS_TO_RELATIONSHIP_ID not in resolved.predicate_ids
            )
        ):
            return {concept_id: () for concept_id in ids}
        companion_filter = replace(
            edge_filter, predicate_ids=companion_ids, predicate_kinds=None, predicate_subkinds=None
        )
        for subject_id, predicate_id, object_id in self.relationships(
            ids, edge_filter=companion_filter
        ):
            found[subject_id].append(GroupEntry(GroupRole.COMPANION, object_id, predicate_id))
        return {
            concept_id: tuple(sorted(entries, key=GroupEntry.sort_key))
            for concept_id, entries in found.items()
        }

    def _standardise(
        self, ids: tuple[int, ...], edge_filter: EdgeFilter = IDENTITY_FILTER
    ) -> dict[int, tuple[int, ...]]:
        """Standardise as :meth:`standardise` does, without checking that the concepts exist."""
        return {
            concept_id: tuple(sorted({entry.concept_id for entry in entries}))
            for concept_id, entries in self._standard_entries(ids, edge_filter).items()
        }

    def _standard_entries(
        self, ids: tuple[int, ...], edge_filter: EdgeFilter
    ) -> dict[int, tuple[GroupEntry, ...]]:
        """The target or fallback entries of each concept, see :meth:`standardisation_groups`."""
        standard = self._standard_among(ids)
        sources = tuple(concept_id for concept_id in ids if concept_id not in standard)
        by_source: dict[int, list[tuple[str, int]]] = {concept_id: [] for concept_id in sources}
        for subject_id, predicate_id, object_id in self.relationships(
            sources, edge_filter=edge_filter
        ):
            by_source[subject_id].append((predicate_id, object_id))
        standard_targets = self._standard_among(
            object_id for edges in by_source.values() for _, object_id in edges
        )
        return {
            concept_id: (GroupEntry(GroupRole.TARGET, concept_id, None),)
            if concept_id in standard
            else self.standard_entries_of(by_source[concept_id], standard_targets)
            for concept_id in ids
        }

    @staticmethod
    def standard_entries_of(
        edges: Iterable[tuple[str, int]], standard: Container[int]
    ) -> tuple[GroupEntry, ...]:
        """
        Apply the rule of :meth:`standardise` to the edges of one concept that is not standard.

        Parameters
        ----------
        edges : Iterable[tuple[str, int]]
            Its edges, as (predicate_id, object_id).
        standard : Container[int]
            The standard concepts among the objects.

        Returns
        -------
        tuple[GroupEntry, ...]
            A target per standard ``Maps to`` end, or without any, a fallback per other
            standard end, ordered as :meth:`GroupEntry.sort_key` orders them.
        """
        edges = tuple(edges)
        for role, by_maps_to in ((GroupRole.TARGET, True), (GroupRole.FALLBACK, False)):
            if kept := sorted(
                (
                    GroupEntry(role, object_id, predicate_id)
                    for predicate_id, object_id in edges
                    if object_id in standard
                    and (predicate_id == MAPS_TO_RELATIONSHIP_ID) is by_maps_to
                ),
                key=GroupEntry.sort_key,
            ):
                return tuple(kept)
        return ()

    def _stands_in(self, concept_ids: Iterable[int]) -> dict[int, tuple[int, ...]]:
        """Map each concept to the concepts it stands in for: itself, then each of its standard concepts."""
        return {
            concept_id: (concept_id,) if targets in ((), (concept_id,)) else (concept_id, *targets)
            for concept_id, targets in self._standardise(tuple(dict.fromkeys(concept_ids))).items()
        }

    def _standard_among(self, concept_ids: Iterable[int]) -> set[int]:
        """Select the standard concepts among concept_ids, the valid mapping targets."""
        return self.within(concept_ids, ConceptFilter(require_standard=True))

    def within(self, concept_ids: Iterable[int], concept_filter: ConceptFilter) -> set[int]:
        """
        Select the concept_ids among concept_ids that concept_filter selects.

        Parameters
        ----------
        concept_ids : Iterable[int]
            The concept_ids to test.
        concept_filter : ConceptFilter
            The scope.

        Returns
        -------
        set[int]
            The concept_ids that exist and that concept_filter selects.
        """
        stmt = q_entities(restricted_to_ids(concept_filter, set(concept_ids)))
        with self.session_factory() as session:
            return set(session.execute(stmt).scalars())

    def get_potential_ancestor(
        self, child_id: int, parent_id: int, include_self: bool = False
    ) -> AncestorMatch | None:
        """
        Check if a concept_id is an ancestor of another in ``concept_ancestor``.

        Level 0 between different concept_ids counts, as it does in :meth:`ohdsi_ancestry`.
        Reads ``omop_alchemy.toolkit.core.concepts.ancestry_select``.

        Parameters
        ----------
        child_id : int
            The descendant concept_id.
        parent_id : int
            The ancestor concept_id.
        include_self : bool
            Count a concept_id as its own ancestor when it has the row to itself, which
            only standard and classification concepts have.

        Returns
        -------
        AncestorMatch | None
            The ancestry row, or None when parent_id is not an ancestor of child_id.
        """
        return (
            self.get_potential_ancestors_batch((child_id,), (parent_id,), include_self)
            .get(child_id, {})
            .get(parent_id)
        )

    def get_potential_ancestors_batch(
        self,
        child_ids: tuple[int, ...],
        parent_ids: tuple[int, ...],
        include_self: bool = False,
    ) -> dict[int, dict[int, AncestorMatch]]:
        """Check which candidate parents are ancestors of one or more children.

        Level 0 between different concept_ids counts, as it does in :meth:`ohdsi_ancestry`.
        Reads ``omop_alchemy.toolkit.core.concepts.ancestry_select``.

        Parameters
        ----------
        child_ids : tuple of int
            The descendant concept_ids.
        parent_ids : tuple of int
            Candidate ancestor concept_ids to check.
        include_self : bool
            Count a concept_id as its own ancestor when it has the row to itself, which
            only standard and classification concepts have.

        Returns
        -------
        dict[int, dict[int, AncestorMatch]]
            Each child_id with an ancestor among parent_ids mapped to
            {ancestor_concept_id: AncestorMatch}.
        """
        if not parent_ids:
            return {}
        stmt = ancestry_select(
            child_ids, AncestryDirection.ANCESTORS, others=parent_ids, include_self=include_self
        )
        result: dict[int, dict[int, AncestorMatch]] = defaultdict(dict)
        with self.session_factory() as session:
            for row in session.execute(stmt).mappings():
                child, parent = row[AncestryColumn.origin], row[AncestryColumn.other]
                result[child][parent] = AncestorMatch(
                    ancestor_concept_id=parent,
                    descendant_concept_id=child,
                    min_levels_of_separation=row[AncestryColumn.min_levels_of_separation],
                )
        return result

    def get_num_ancestors(self, concept_ids: tuple[int, ...]) -> dict[int, int]:
        """
        Count the ancestors of each concept_id in ``concept_ancestor``.

        A concept_id is never its own ancestor. Level 0 between different concept_ids counts,
        as it does in :meth:`ohdsi_ancestry`. Reads
        ``omop_alchemy.toolkit.core.concepts.ancestry_select``.

        Parameters
        ----------
        concept_ids : tuple[int, ...]
            The concept_ids to count for.

        Returns
        -------
        dict[int, int]
            The number of ancestors of each concept_id that has any.
        """
        with self.session_factory() as session:
            rows = list(session.execute(q_concept_num_ancestors(concept_ids)))
        return {row.concept_id: row.num_ancestors for row in rows}
