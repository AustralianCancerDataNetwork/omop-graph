import logging
from collections import defaultdict
from dataclasses import dataclass, field

from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS, left_out

logger = logging.getLogger(__name__)


@dataclass
class ParentStatistics:
    descendants: set[int] = field(default_factory=set)
    found: set[int] = field(default_factory=set)
    coverage: int = 0
    pollution: int = 0
    completeness: float = 0.0
    purity: float = 0.0
    max_depth: int = 0


def find_common_parents(
    seeds: list[int],
    kg: KnowledgeGraph,
    min_coverage: int = 2,
    max_up_depth: int | None = None,  # optional safety valve
    concept_filter: ConceptFilter | None = ACTIVE_CONCEPTS,
) -> dict[int, ParentStatistics]:
    """
    Find the parents that cover several seeds and how well each one fits them.

    Notes
    -----
    - This function is defined on standard concepts.
    - A parent is a concept above a seed in ``concept_ancestor``, which holds standard
    and classification concepts only
        - A parent in a source vocabulary, such as a concept of ICD10CM, is never returned.
        - A parent that concept_filter does not select is never returned.
    - A seed that is not standard has no ancestors there
        - We convert the non-standard seed to the standard concepts it maps to
        - A non-standard seed that maps to none has no parents.
    - The descendants of a parent are all concepts below it
        - They are read from ``concept_ancestor`` when the parent is standard
    - The pollution of a parent counts the descendants that the seeds do not account for
        - A descendant is accounted for if it is a seed or is below a seed
        - Any other descendant would be added by the parent without being asked for
    - The purity of a parent is its coverage divided by its coverage plus its pollution

    Parameters
    ----------
    seeds : list[int]
        The concepts to find parents for.
    kg : KnowledgeGraph
        The graph to read.
    min_coverage : int
        Keep the parents that cover at least this many seeds.
    max_up_depth : int, optional
        How many levels above the seeds to look, by the fewest levels of separation.
        Unlimited when not given.
    concept_filter : ConceptFilter, optional
        Report only the parents and count only the descendants it selects. The active concepts
        by default, and None selects every concept.

    Returns
    -------
    dict[int, ParentStatistics]
        The statistics of each parent, by its concept_id.

    Raises
    ------
    UnknownConceptError
        If a seed does not exist.
    """
    seed_set = set(seeds)
    stands_in = kg.standardise(seed_set)
    standard_seeds = {standard_id for targets in stands_in.values() for standard_id in targets}
    if unmapped := [seed for seed, targets in stands_in.items() if not targets]:
        logger.debug(
            "These seeds map to no standard concept, so they have no parents: %s.",
            left_out(unmapped),
        )
    if max_up_depth == 0:
        return {}
    ancestry = kg.ohdsi_ancestry(
        standard_seeds, concept_filter=concept_filter, max_levels=max_up_depth
    )
    candidates: defaultdict[int, ParentStatistics] = defaultdict(ParentStatistics)
    chosen = seed_set | standard_seeds
    for seed, targets in stands_in.items():
        for target in targets:
            for parent, levels in ancestry[target].items():
                candidates[parent].found.add(seed)
                candidates[parent].descendants.add(seed)
                candidates[parent].max_depth = max(candidates[parent].max_depth, levels.min_levels)

    standard_map = kg.standardise(candidates.keys())

    merged: defaultdict[int, ParentStatistics] = defaultdict(ParentStatistics)
    for parent, stats in candidates.items():
        for std_parent in standard_map[parent] or (parent,):
            merged[std_parent].descendants |= stats.descendants
            merged[std_parent].found |= stats.found
            merged[std_parent].max_depth = max(merged[std_parent].max_depth, stats.max_depth)

    for stats in merged.values():
        stats.coverage = len(stats.descendants)
    final = {parent: stats for parent, stats in merged.items() if stats.coverage >= min_coverage}

    below_parents = kg.ohdsi_ancestry(final, HierarchyDirection.DOWN, concept_filter)
    covered_by_seeds = chosen | {
        descendant
        for found in kg.ohdsi_ancestry(
            standard_seeds, HierarchyDirection.DOWN, concept_filter
        ).values()
        for descendant in found
    }
    for parent, stats in final.items():
        all_desc = set(below_parents[parent])
        stats.pollution = len(all_desc - covered_by_seeds)
        stats.descendants |= all_desc
        denom = stats.coverage + stats.pollution
        stats.purity = stats.coverage / denom if denom else 0.0
        stats.completeness = stats.coverage / max(len(seeds), 1)

    return final


def greedy_parent_cover(
    seeds: set[int],
    candidates: dict[int, ParentStatistics],
    *,
    target_coverage_ratio: float = 1.0,  # e.g. 0.95 for “good enough”
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.3,
    delta: float = 0.7,
    min_gain: int = 1,
) -> list[int]:
    remaining = set(seeds)
    selected: list[int] = []

    def score(c: ParentStatistics, gain: int) -> float:
        if gain <= 0:
            return -1.0
        return (
            (gain**alpha)
            * (c.purity**beta)
            / ((1 + c.pollution) ** gamma * (1 + c.max_depth) ** delta)
        )

    while remaining:
        covered = len(seeds) - len(remaining)
        if covered / max(1, len(seeds)) >= target_coverage_ratio:
            break

        best_id = None
        best_score = -1.0
        best_gain_set: set[int] = set()

        for cid, c in candidates.items():
            gain_set = c.found & remaining
            gain = len(gain_set)
            if gain < min_gain:
                continue

            s = score(c, gain)
            if s > best_score:
                best_score = s
                best_id = cid
                best_gain_set = gain_set

        if best_id is None:
            # cannot make progress under constraints
            break

        selected.append(best_id)
        remaining -= best_gain_set

    return selected


def relate_groups(groups: dict[int, ParentStatistics]) -> list[dict]:
    relations = []

    for c1, g1 in groups.items():
        for c2, g2 in groups.items():
            if c1 == c2:
                continue

            if g1.found <= g2.found:
                relations.append(
                    {
                        "type": "subsumed_by",
                        "from": c1,
                        "to": c2,
                        "overlap": len(g1.found),
                    }
                )

    return relations
