"""Structural similarity of concepts through the ``Is a`` hierarchy."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterable

from omop_alchemy.cdm.query import ConceptFilter

from ...extensions.relationship_classification import HierarchyDirection
from ..model.edges import IS_A_FILTER, ClosureMode, EdgeFilter
from ..model.scope import ACTIVE_CONCEPTS
from ..model.similarity import ConceptSimilarity
from ..queries import q_concept_count
from .hierarchy import HierarchyMixin


class StructuralSimilarityMixin(HierarchyMixin):
    """
    Common ancestors, information content and pairwise similarity of concepts.

    The ancestors are those of :meth:`closure` in the ``closure_mode`` given, which reads
    ``concept_ancestor`` for standard concepts by default,
    and each concept counts as its own ancestor and descendant. A ``concept_filter`` narrows the
    concepts that are reported and counted, while the walk still passes through the others.
    The common ancestors and descendants and the Jaccard similarity take no scope by default,
    so concepts of any vocabulary compare through their own hierarchy. Information content
    counts the concepts in its scope, so a concept outside the scope has none.
    """

    @functools.cached_property
    def _descendant_counts(self) -> dict[tuple[ConceptFilter, ClosureMode, int], int]:
        """The descendants counted for each concept, by scope, kept for this graph."""
        return {}

    @functools.cached_property
    def _scope_sizes(self) -> dict[ConceptFilter, int]:
        """The number of concepts each scope selects, kept for this graph."""
        return {}

    def _lineage(
        self,
        concept_ids: Iterable[int],
        direction: HierarchyDirection,
        edge_filter: EdgeFilter,
        concept_filter: ConceptFilter | None,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> dict[int, frozenset[int]]:
        """
        Map each concept to itself and the concepts reached from it.

        With standardise, a concept that maps to standard concepts is replaced by them, so
        its lineage is the union of theirs and does not hold the concept itself.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        if not standardise:
            reached = self._closure(
                ids, direction, edge_filter, concept_filter, closure_mode=closure_mode
            )
            return {concept_id: others | {concept_id} for concept_id, others in reached.items()}
        members = {
            concept_id: group[1:] or group for concept_id, group in self._stands_in(ids).items()
        }
        reached = self._closure(
            {member for group in members.values() for member in group},
            direction,
            edge_filter,
            concept_filter,
            closure_mode=closure_mode,
        )
        return {
            concept_id: frozenset().union(*(reached[member] | {member} for member in group))
            for concept_id, group in members.items()
        }

    def _pair_lineage(
        self,
        concept_a: int,
        concept_b: int,
        direction: HierarchyDirection,
        edge_filter: EdgeFilter,
        concept_filter: ConceptFilter | None,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> dict[int, frozenset[int]]:
        """Map two concepts, which must exist, each to itself and the concepts reached from it."""
        self.require_concepts((concept_a, concept_b))
        return self._lineage(
            (concept_a, concept_b),
            direction,
            edge_filter,
            concept_filter,
            standardise,
            closure_mode,
        )

    def common_ancestors(
        self,
        concept_a: int,
        concept_b: int,
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> frozenset[int]:
        """
        Return the concepts that are, or are above, both concepts.

        Parameters
        ----------
        concept_a : int
            The first concept.
        concept_b : int
            The second concept.
        edge_filter : EdgeFilter
            The edges that make up the hierarchy, ``Is a`` by default.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. The active concepts by default, and None
            selects every concept.
        standardise : bool
            If True, a non-standard concept is replaced by the standard concepts it maps to,
            and its lineage is the union of theirs, see :meth:`standardise`.
        closure_mode : ClosureMode
            Where the ancestry is read from, see :meth:`closure`. ``AUTO`` reads
            ``concept_ancestor`` for standard concepts, and ``WALK`` follows the ``Is a`` edges.

        Returns
        -------
        frozenset[int]
            The concepts above or equal to both.

        Raises
        ------
        UnknownConceptError
            If either concept does not exist.
        """
        lineage = self._pair_lineage(
            concept_a,
            concept_b,
            HierarchyDirection.UP,
            edge_filter,
            concept_filter,
            standardise,
            closure_mode,
        )
        return lineage[concept_a] & lineage[concept_b]

    def common_descendants(
        self,
        concept_a: int,
        concept_b: int,
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> frozenset[int]:
        """
        Return the concepts that are, or are below, both concepts.

        Parameters
        ----------
        concept_a : int
            The first concept.
        concept_b : int
            The second concept.
        edge_filter : EdgeFilter
            The edges that make up the hierarchy, ``Is a`` by default.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. The active concepts by default, and None
            selects every concept.
        standardise : bool
            If True, a non-standard concept is replaced by the standard concepts it maps to,
            and its lineage is the union of theirs, see :meth:`standardise`.
        closure_mode : ClosureMode
            Where the ancestry is read from, see :meth:`closure`. ``AUTO`` reads
            ``concept_ancestor`` for standard concepts, and ``WALK`` follows the ``Is a`` edges.

        Returns
        -------
        frozenset[int]
            The concepts below or equal to both.

        Raises
        ------
        UnknownConceptError
            If either concept does not exist.
        """
        lineage = self._pair_lineage(
            concept_a,
            concept_b,
            HierarchyDirection.DOWN,
            edge_filter,
            concept_filter,
            standardise,
            closure_mode,
        )
        return lineage[concept_a] & lineage[concept_b]

    def most_recent_common_ancestors(
        self,
        concept_a: int,
        concept_b: int,
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> frozenset[int]:
        """
        Return the common ancestors that have no descendant among the common ancestors.

        They are found from the ancestor sets alone, so no descendants are counted.

        Parameters
        ----------
        concept_a : int
            The first concept.
        concept_b : int
            The second concept.
        edge_filter : EdgeFilter
            The edges that make up the hierarchy, ``Is a`` by default.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. The active concepts by default, and None
            selects every concept.
        standardise : bool
            If True, a non-standard concept is replaced by the standard concepts it maps to,
            and its lineage is the union of theirs, see :meth:`standardise`.
        closure_mode : ClosureMode
            Where the ancestry is read from, see :meth:`closure`. ``AUTO`` reads
            ``concept_ancestor`` for standard concepts, and ``WALK`` follows the ``Is a`` edges.

        Returns
        -------
        frozenset[int]
            The common ancestors with no descendant among them.

        Raises
        ------
        UnknownConceptError
            If either concept does not exist.
        """
        lineage = self._pair_lineage(
            concept_a,
            concept_b,
            HierarchyDirection.UP,
            edge_filter,
            concept_filter,
            standardise,
            closure_mode,
        )
        return self._most_recent(
            lineage[concept_a] & lineage[concept_b], edge_filter, concept_filter, closure_mode
        )

    def _most_recent(
        self,
        common: frozenset[int],
        edge_filter: EdgeFilter,
        concept_filter: ConceptFilter | None,
        closure_mode: ClosureMode,
    ) -> frozenset[int]:
        """Drop the concepts of common that lie above another concept of it."""
        above = self._closure(
            common, HierarchyDirection.UP, edge_filter, concept_filter, closure_mode=closure_mode
        )
        return common - frozenset().union(*above.values())

    def jaccard_similarity(
        self,
        concept_a: int,
        concept_b: int,
        edge_filter: EdgeFilter = IS_A_FILTER,
        concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> float:
        """
        Return the common ancestors over all ancestors of either concept.

        Parameters
        ----------
        concept_a : int
            The first concept.
        concept_b : int
            The second concept.
        edge_filter : EdgeFilter
            The edges that make up the hierarchy, ``Is a`` by default.
        concept_filter : ConceptFilter, optional
            Report only the concepts it selects. The active concepts by default, and None
            selects every concept.
        standardise : bool
            If True, a non-standard concept is replaced by the standard concepts it maps to,
            and its lineage is the union of theirs, see :meth:`standardise`.
        closure_mode : ClosureMode
            Where the ancestry is read from, see :meth:`closure`. ``AUTO`` reads
            ``concept_ancestor`` for standard concepts, and ``WALK`` follows the ``Is a`` edges.

        Returns
        -------
        float
            The share of the ancestors of either concept that both have.

        Raises
        ------
        UnknownConceptError
            If either concept does not exist.
        ValueError
            If ``standardise`` is False and a concept is outside ``concept_filter``.
        """
        lineage = self._pair_lineage(
            concept_a,
            concept_b,
            HierarchyDirection.UP,
            edge_filter,
            concept_filter,
            standardise,
            closure_mode,
        )
        if concept_filter is not None and not standardise:
            self._require_in_scope((concept_a, concept_b), concept_filter)
        return len(lineage[concept_a] & lineage[concept_b]) / len(
            lineage[concept_a] | lineage[concept_b]
        )

    def information_content(
        self,
        concept_ids: Iterable[int],
        concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> dict[int, float]:
        """
        Return the information content of each concept, ``log2(concepts / descendants)``.

        The descendants include the concept itself and are found by :meth:`closure` in the
        ``closure_mode`` given. Both the descendants and the concepts are those in
        ``concept_filter``, so the top of a hierarchy is near zero and a leaf is high.
        Counts are cached for the lifetime of the graph.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to score.
        concept_filter : ConceptFilter
            The concepts that count, as descendants and in total.
        closure_mode : ClosureMode
            Where the descendants are read from, see :meth:`closure`. ``AUTO`` reads
            ``concept_ancestor`` for standard concepts, and ``WALK`` follows the ``Is a`` edges.

        Returns
        -------
        dict[int, float]
            Every requested concept mapped to its information content, never below zero.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        ValueError
            If a requested concept is outside ``concept_filter`` or it selects no concept.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        self.require_concepts(ids)
        return self._information_content(ids, concept_filter, closure_mode)

    def _information_content(
        self, ids: tuple[int, ...], concept_filter: ConceptFilter, closure_mode: ClosureMode
    ) -> dict[int, float]:
        """Score concepts that exist, as :meth:`information_content` does."""
        total = self._scope_total(concept_filter)
        self._require_in_scope(ids, concept_filter)
        counts = self._count_descendants(ids, concept_filter, closure_mode)
        return {concept_id: math.log2(total / counts[concept_id]) for concept_id in ids}

    def _scope_total(self, concept_filter: ConceptFilter) -> int:
        """The number of concepts concept_filter selects, which must be at least one."""
        if not (total := self._scope_size(concept_filter)):
            raise ValueError("The concept_filter selects no concept, so there is nothing to count.")
        return total

    def _scope_size(self, concept_filter: ConceptFilter) -> int:
        """The number of concepts ``concept_filter`` selects."""
        if concept_filter not in self._scope_sizes:
            with self.session_factory() as session:
                self._scope_sizes[concept_filter] = session.execute(
                    q_concept_count(concept_filter)
                ).scalar_one()
        return self._scope_sizes[concept_filter]

    def _count_descendants(
        self,
        concept_ids: tuple[int, ...],
        concept_filter: ConceptFilter,
        closure_mode: ClosureMode,
    ) -> dict[int, int]:
        """Count each concept and its descendants, reading the ones not cached."""
        missing = tuple(
            concept_id
            for concept_id in concept_ids
            if (concept_filter, closure_mode, concept_id) not in self._descendant_counts
        )
        if missing:
            below = self._closure(
                missing,
                HierarchyDirection.DOWN,
                IS_A_FILTER,
                concept_filter,
                closure_mode=closure_mode,
            )
            for concept_id, others in below.items():
                self._descendant_counts[(concept_filter, closure_mode, concept_id)] = (
                    len(others) + 1
                )
        return {
            concept_id: self._descendant_counts[(concept_filter, closure_mode, concept_id)]
            for concept_id in concept_ids
        }

    def _require_in_scope(self, concept_ids: Iterable[int], concept_filter: ConceptFilter) -> None:
        """Raise when a concept lies outside concept_filter, since it has no score there."""
        if outside := sorted(set(concept_ids) - self._within(concept_ids, concept_filter)):
            raise ValueError(
                f"The concepts {outside} are outside the concept_filter, so they cannot be "
                f"scored. Ask for a concept the scope selects, or widen the scope."
            )

    def _standing_information_content(
        self,
        concept_ids: tuple[int, ...],
        concept_filter: ConceptFilter,
        standardise: bool,
        closure_mode: ClosureMode,
    ) -> dict[int, float]:
        """
        The information content of each concept, or with standardise of what replaces it.

        A concept with one standard concept has that concept's score. One with several is
        below each of them, so what is below it is what is below all of them, and itself.
        """
        if not standardise:
            return self._information_content(concept_ids, concept_filter, closure_mode)
        members = {
            concept_id: group[1:] or group
            for concept_id, group in self._stands_in(concept_ids).items()
        }
        single = self._information_content(
            tuple({group[0] for group in members.values() if len(group) == 1}),
            concept_filter,
            closure_mode,
        )
        return {
            concept_id: single[group[0]]
            if len(group) == 1
            else self._combined_information_content(group, concept_filter, closure_mode)
            for concept_id, group in members.items()
        }

    def _combined_information_content(
        self, concept_ids: tuple[int, ...], concept_filter: ConceptFilter, closure_mode: ClosureMode
    ) -> float:
        """Score a concept that is below every one of concept_ids, and counts itself."""
        total = self._scope_total(concept_filter)
        self._require_in_scope(concept_ids, concept_filter)
        below = self._closure(
            concept_ids,
            HierarchyDirection.DOWN,
            IS_A_FILTER,
            concept_filter,
            closure_mode=closure_mode,
        )
        shared = frozenset.intersection(
            *(below[concept_id] | {concept_id} for concept_id in concept_ids)
        )
        return max(0.0, math.log2(total / (len(shared) + 1)))

    def pairwise_similarity(
        self,
        concept_a: int,
        concept_b: int,
        concept_filter: ConceptFilter = ACTIVE_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.AUTO,
    ) -> ConceptSimilarity:
        """
        Score the similarity of two concepts through the ``Is a`` hierarchy.

        Only the two concepts and their most recent common ancestors have their
        descendants counted, so the cost does not grow with the number of common ancestors.

        Parameters
        ----------
        concept_a : int
            The first concept.
        concept_b : int
            The second concept.
        concept_filter : ConceptFilter
            The concepts that are reported and counted.
        standardise : bool
            If True, a non-standard concept is replaced by the standard concepts it maps to,
            see :meth:`standardise`. Its ancestors are the union of theirs, and what is below
            it is what is below all of them, which gives its information content.
        closure_mode : ClosureMode
            Where the ancestry is read from, see :meth:`closure`. ``AUTO`` reads
            ``concept_ancestor`` for standard concepts, and ``WALK`` follows the ``Is a`` edges.

        Returns
        -------
        ConceptSimilarity
            The scores of the pair.

        Raises
        ------
        UnknownConceptError
            If either concept does not exist.
        ValueError
            If a concept, or with ``standardise`` a standard concept it maps to, is outside
            ``concept_filter``. Otherwise see :meth:`information_content`.
        """
        lineage = self._pair_lineage(
            concept_a,
            concept_b,
            HierarchyDirection.UP,
            IS_A_FILTER,
            concept_filter,
            standardise,
            closure_mode,
        )
        common = lineage[concept_a] & lineage[concept_b]
        recent = self._most_recent(common, IS_A_FILTER, concept_filter, closure_mode)
        own = self._standing_information_content(
            (concept_a, concept_b), concept_filter, standardise, closure_mode
        )
        scores = self._information_content(tuple(recent), concept_filter, closure_mode)
        best = max(sorted(recent), key=lambda concept_id: scores[concept_id], default=None)
        ancestor_ic = scores[best] if best is not None else 0.0
        jaccard = len(common) / len(lineage[concept_a] | lineage[concept_b])
        return ConceptSimilarity(
            concept_a=concept_a,
            concept_b=concept_b,
            common_ancestors=common,
            most_recent_common_ancestors=recent,
            jaccard=jaccard,
            ancestor_id=best,
            ancestor_information_content=ancestor_ic,
            information_content_a=own[concept_a],
            information_content_b=own[concept_b],
            phenodigm=math.sqrt(jaccard * ancestor_ic) if jaccard and ancestor_ic else 0.0,
        )
