"""Search from candidate concepts to the standard concepts they stand for."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.graph.model.edges import EdgeFilter
from omop_graph.graph.model.matches import LabelMatchKind
from omop_graph.graph.model.nodes import ConceptView, GroupRole
from omop_graph.graph.model.scope import ANY_STANDARD_CONCEPTS
from omop_graph.graph.paths import DEFAULT_PATH_FILTER, Node
from omop_graph.reasoning.resolvers import CandidateHit

if TYPE_CHECKING:
    from omop_graph.graph.kg import KnowledgeGraph


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueueItem:
    """
    A concept reached from a candidate, waiting to be processed.

    Attributes
    ----------
    node : Node
        The concept reached.
    candidate_index : int
        Position in the search's candidates of the candidate this item was reached from.
    iterations : int
        The number of edges walked from the candidate.
    role : GroupRole
        How the last step reached the concept, see :meth:`KnowledgeGraph.standardise`.
    predicate_id : str, optional
        The relationship of the last step, None for the candidate itself.
    """

    node: Node
    candidate_index: int
    iterations: int = 0
    role: GroupRole = GroupRole.TARGET
    predicate_id: str | None = None


@dataclass(frozen=True)
class StandardConcept:
    """
    A resolved Standard Concept resulting from a search.

    Attributes
    ----------
    concept_id : int
        The concept_id of the resolved standard concept.
    concept_name : str
        The name of the resolved standard concept.
    separation : int
        How far this standard concept is from where it needs to be, with a meaning that
        depends on whether ancestor targets were given to ``find_standard_paths``:
            - Targets given (ancestor-constrained grounding): this is the ancestor-
            hierarchy distance (via ``concept_ancestor.min_levels_of_separation``)
            from this concept to the required parent.
            - No targets given (unconstrained grounding): this is the hop count
            from the original found concept to the standard concept.
        This is the only distance field consumed by scoring (``scoring.py``'s parsimony penalty).
    original_id : int
        The concept_id of the original candidate that search started from.
    original_name : str
        The name of the original candidate concept.
    matched_concept_label : str
        The text (name or synonym) that the original candidate matched on.
    match_kind : LabelMatchKind
        How the original candidate was matched (exact, partial, full-text, embedding).
    synonym : bool
        Whether the original candidate matched via a synonym rather than the
        primary concept name.
    identity_hops : int, default 0
        The number of edges walked from the original candidate to reach this concept.
        Not used in scoring as of now.
    role : GroupRole
        Whether the last step reached it as a target or a fallback.
    predicate_id : str, optional
        The relationship of the last step, None when the candidate is standard itself.
    """

    concept_id: int
    concept_name: str
    separation: int
    original_id: int
    original_name: str
    matched_concept_label: str
    match_kind: LabelMatchKind
    synonym: bool
    identity_hops: int = 0
    role: GroupRole = GroupRole.TARGET
    predicate_id: str | None = None


def _passing(kg: KnowledgeGraph, through: ConceptFilter, concept_ids: set[int]) -> set[int]:
    """The concept_ids among concept_ids that through selects, all of them if it selects every concept_id."""
    return concept_ids if through.is_empty() else kg.within(concept_ids, through)


def _load_views(
    kg: KnowledgeGraph, views: dict[int, ConceptView], concept_ids: Iterable[int]
) -> None:
    """Add the views of the concepts in concept_ids that views lacks."""
    missing = {concept_id for concept_id in concept_ids if concept_id not in views}
    views.update((view.concept_id, view) for view in kg.concept_views(missing, sort=False))


def find_standard_paths(
    kg: KnowledgeGraph,
    targets: tuple[int, ...] | None,
    candidates: Sequence[CandidateHit],
    edge_filter: EdgeFilter = DEFAULT_PATH_FILTER,
    through: ConceptFilter = ANY_STANDARD_CONCEPTS,
    max_depth: int = 6,
    max_concepts: int | None = None,
) -> list[list[StandardConcept]]:
    """
    Search for the standard concepts reachable from each candidate, optionally verified
    against ancestor targets.

    Performs a breadth-first search from all candidates at once, with the same cost for
    every edge. Each wave takes the whole queue, and reads the edges, concepts and ancestors
    of the whole wave in single queries. A concept that is not standard steps to the standard
    concepts it stands for, by the rule of :meth:`KnowledgeGraph.standardise`. Only when it
    has none does the search continue to the concepts at the end of its edges that through
    selects. A standard concept is never expanded.

    Notes
    -----
    This function has two modes:

    1. When ``targets`` is provided, the standard concepts of each wave are checked against
    the targets with one batched concept_ancestor query. Standard concepts that satisfy at
    least one target ancestor constraint are recorded, and the others are dropped.

    2. When ``targets`` is None or empty, there is no ancestor to verify against: the
    first standard concept reached on each branch is accepted directly and not expanded
    further. This is a looser, unconstrained form of grounding. It "grounds" a
    candidate to its standard form without being able to disambiguate against a known
    hierarchy branch. See ``StandardConcept.separation`` for how distance is measured in
    this mode.

    Parameters
    ----------
    kg : KnowledgeGraph
        The graph instance.
    targets : tuple of int, optional
        Ancestor concept_ids to verify candidates against. A result is produced for
        each target that a reached standard concept is a genuine descendant of. When
        None or empty, no ancestor verification is performed (see above).
    candidates : Sequence of CandidateHit
        The initial search hits to start traversal from.
    edge_filter : EdgeFilter
        Which edges to traverse. Defaults to active edges within a domain. Callers
        in the grounding pipeline restrict it to ``PredicateKind.IDENTITY``, limiting
        traversal to Maps-to relationships between non-standard and standard concepts.
    through : ConceptFilter
        The concept_ids without a standard concept that the search may continue from,
        besides the candidate it starts at. The default selects the standard and
        classification concept_ids, so it continues only from classification concept_ids.
    max_depth : int
        Maximum min_levels_of_separation permitted in the concept_ancestor check when
        ``targets`` is given, or maximum identity-hop count permitted when ``targets``
        is None. Defaults to ``6``.
    max_concepts : int, optional
        Per-target cap on unique standard concepts collected for each candidate (or an
        overall cap when ``targets`` is None). Once every target of a candidate has reached
        this count, the search for that candidate stops.

    Returns
    -------
    list of list of StandardConcept
        For each candidate in order, its deduplicated standard concepts that satisfy at
        least one target ancestor constraint, or, when ``targets`` is None, every standard
        concept reached.

    Raises
    ------
    UnknownConceptError
        If a candidate is not a concept in the graph.
    """
    # Placeholder for the non-parent-ID grounding so the target accumulation works
    unconstrained_placeholder: int = 0

    kg.require_concepts(candidate.concept_id for candidate in candidates)
    views: dict[int, ConceptView] = {}
    _load_views(kg, views, (candidate.concept_id for candidate in candidates))

    queue = [
        QueueItem(
            node=Node(candidate.concept_id, bool(views[candidate.concept_id].standard_concept)),
            candidate_index=index,
            iterations=0,
        )
        for index, candidate in enumerate(candidates)
    ]
    # Per candidate, the shallowest iteration we have enqueued per concept to avoid
    # unbounded duplicate growth in high-degree neighborhoods.
    visited_min_iteration: list[dict[int, int]] = [
        {candidate.concept_id: 0} for candidate in candidates
    ]
    found_standard_concepts: list[dict[int, list[StandardConcept]]] = [
        {target_id: [] for target_id in targets} if targets else {unconstrained_placeholder: []}
        for _ in candidates
    ]

    def is_done(candidate_index: int) -> bool:
        if not max_concepts:
            return False
        found = found_standard_concepts[candidate_index]
        return all(len(concepts) >= max_concepts for concepts in found.values())

    def standard_concept_of(item: QueueItem, separation: int) -> StandardConcept:
        candidate = candidates[item.candidate_index]
        return StandardConcept(
            concept_id=item.node.concept_id,
            concept_name=views[item.node.concept_id].concept_name,
            separation=separation,
            original_id=candidate.concept_id,
            original_name=views[candidate.concept_id].concept_name,
            matched_concept_label=candidate.matched_concept_label,
            match_kind=candidate.match_kind,
            synonym=candidate.synonym,
            identity_hops=item.iterations,
            role=item.role,
            predicate_id=item.predicate_id,
        )

    while queue:
        # The whole queue is one wave, leaving out the candidates whose search is done.
        wave = [item for item in queue if not is_done(item.candidate_index)]
        queue = []

        dedup_standard_items: dict[tuple[int, int], QueueItem] = {}
        for item in wave:
            if item.node.is_standard:
                dedup_standard_items.setdefault((item.candidate_index, item.node.concept_id), item)
        standard_items = list(dedup_standard_items.values())
        expand_items = [item for item in wave if not item.node.is_standard]

        if targets:
            multi_ancestors = kg.get_potential_ancestors_batch(
                tuple({item.node.concept_id for item in standard_items}), targets
            )
            for item in standard_items:
                found = found_standard_concepts[item.candidate_index]
                for target_id, potential_ancestor in multi_ancestors.get(
                    item.node.concept_id, {}
                ).items():
                    if potential_ancestor.min_levels_of_separation > max_depth:
                        continue
                    if max_concepts and len(found[target_id]) >= max_concepts:
                        continue
                    found[target_id].append(
                        standard_concept_of(item, potential_ancestor.min_levels_of_separation)
                    )
        else:
            # Unconstrained: there is no ancestor to check, so accept the standard concept.
            for item in standard_items:
                found = found_standard_concepts[item.candidate_index][unconstrained_placeholder]
                if max_concepts and len(found) >= max_concepts:
                    continue
                found.append(standard_concept_of(item, item.iterations))

        # Expand: one query reads the edges of the whole wave.
        edges_by_subject: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
        subject_ids = {item.node.concept_id for item in expand_items}
        for subject_id, predicate_id, object_id in kg.relationships(
            subject_ids, edge_filter=edge_filter
        ):
            edges_by_subject[subject_id].append((predicate_id, object_id))
        reached_ids = {o for edges in edges_by_subject.values() for _, o in edges}
        _load_views(kg, views, reached_ids)
        if missing := sorted(reached_ids - views.keys()):
            logger.warning(
                "Skipped edges to %d concepts that do not exist: %s", len(missing), missing
            )
        standard_ids = {o for o in reached_ids if (v := views.get(o)) and v.standard_concept}
        continuing = _passing(kg, through, {o for o in reached_ids - standard_ids if o in views})

        for item in expand_items:
            next_iterations = item.iterations + 1
            # Early-stop for unconstrained mode, so the hops never exceed max_depth.
            if not targets and next_iterations > max_depth:
                continue
            visited = visited_min_iteration[item.candidate_index]
            edges = edges_by_subject[item.node.concept_id]
            steps = [
                (entry.concept_id, True, entry.role, entry.predicate_id)
                for entry in kg.standard_entries_of(edges, standard_ids)
            ] or [
                (object_id, False, GroupRole.TARGET, predicate_id)
                for predicate_id, object_id in edges
                if object_id in continuing
            ]
            for object_id, is_standard, role, predicate_id in steps:
                prev_best_iteration = visited.get(object_id)
                if prev_best_iteration is not None and prev_best_iteration <= next_iterations:
                    continue
                visited[object_id] = next_iterations
                queue.append(
                    QueueItem(
                        node=Node(concept_id=object_id, is_standard=is_standard),
                        candidate_index=item.candidate_index,
                        iterations=next_iterations,
                        role=role,
                        predicate_id=predicate_id,
                    )
                )

    # list comprehension for flattening + deduplication, keeping the order found
    return [
        list(dict.fromkeys(concept for concepts in found.values() for concept in concepts))
        for found in found_standard_concepts
    ]
