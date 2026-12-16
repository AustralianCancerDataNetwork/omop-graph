"""
Graph traversal algorithms.

This module provides generic algorithms for exploring the graph structure starting
from a set of seed nodes. It handles BFS expansion, depth limits, and execution tracing.

Scope
-----
Algorithms that explore the graph structure (e.g., "Find all neighbors within 3 hops").
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

# Local Application Imports
from omop_graph.graph.model.edges import DEFAULT_EDGE_FILTER, EdgeFilter, EdgeView

if TYPE_CHECKING:
    from omop_graph.graph.kg import KnowledgeGraph


class TerminationReason(StrEnum):
    """Why a traversal or a path search stopped."""

    MAX_NODES = "max_nodes"
    SOURCE_EQUALS_TARGET = "source_equals_target"
    SHORTEST_PATHS_FOUND = "shortest_paths_found"
    NO_PATH = "no_path"
    MAX_DEPTH = "max_depth"


@dataclass(frozen=True)
class Subgraph:
    """
    A subset of the graph consisting of a specific set of nodes and edges.

    Parameters
    ----------
    nodes : frozenset[int]
        The set of concept_ids included in this subgraph.
    edges : tuple[EdgeView, ...]
        The edges connecting these nodes.
    """

    nodes: frozenset[int]
    edges: tuple[EdgeView, ...]


@dataclass
class TraceStep:
    """
    A single step in a traversal trace, recording the state at one node expansion.

    Parameters
    ----------
    depth : int
        The depth at which this node was visited.
    node : int
        The concept_id of the node being expanded.
    expanded_edges : tuple[EdgeView, ...]
        The edges read from this node, outgoing in a walk from a seed and towards it in a search from the target.
    truncated : bool
        Whether the node has more edges than ``max_edges_per_node`` allowed, so some were left out.
    """

    depth: int
    node: int
    expanded_edges: tuple[EdgeView, ...]
    truncated: bool = False


@dataclass
class GraphTrace:
    """
    A record of a full graph traversal execution.

    Useful for debugging why a path was or wasn't found.

    Parameters
    ----------
    seeds : tuple[int, ...]
        The starting concept_ids.
    steps : list[TraceStep]
        The sequence of expansions performed.
    terminated_reason : TerminationReason, optional
        Why the traversal stopped, or None when it ran to its end.
    """

    seeds: tuple[int, ...]
    steps: list[TraceStep]
    terminated_reason: TerminationReason | None = None

    def summary(self, kg: KnowledgeGraph, max_steps: int = 10) -> str:
        """
        Generate a human-readable summary of the traversal.

        Parameters
        ----------
        kg : KnowledgeGraph
            Graph instance for name lookups.
        max_steps : int
            Number of steps to show before truncating.

        Returns
        -------
        str
            Summary string.
        """
        lines = [f"Seeds: {self.seeds}"]
        for _, step in enumerate(self.steps[:max_steps]):
            concept = kg.concept_view(step.node)
            cut = ", truncated" if step.truncated else ""
            lines.append(
                f"[depth={step.depth}] expanded {concept.concept_name} "
                f"({len(step.expanded_edges)} edges{cut})"
            )
        if len(self.steps) > max_steps:
            lines.append(f"... ({len(self.steps) - max_steps} more steps)")
        lines.append(f"Terminated: {self.terminated_reason}")
        return "\n".join(lines)


def traverse(
    kg: KnowledgeGraph,
    seeds: Iterable[int],
    *,
    edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
    max_depth: int,
    max_nodes: int | None,
    trace: bool,
    max_edges_per_node: int | None = None,
) -> tuple[Subgraph, GraphTrace | None]:
    """
    Perform a Breadth-First Search (BFS) traversal starting from seed nodes.

    When ``max_nodes`` is reached, which nodes fill the budget is deterministic
    because edges are read in key order. Queued nodes inside the budget are not
    expanded, so edges those later expansions could have found can be absent.
    When the seeds alone reach the budget, no seed is expanded and the result
    has no edges.

    With ``max_edges_per_node``, each node is expanded along its first edges only, in the order
    of the target concept id, so those with the highest ids are left out. This bounds the work
    a hub costs, whereas ``edge_filter`` decides which relationships are followed at all.

    Parameters
    ----------
    kg : KnowledgeGraph
        The graph instance to query.
    seeds : Iterable[int]
        The starting concept_ids.
    edge_filter : EdgeFilter, optional
        Which edges to follow. Defaults to ``DEFAULT_EDGE_FILTER``, which leaves out the
        metadata relationships. None follows every classified relationship.
    max_depth : int
        Maximum distance from seeds to explore.
    max_nodes : int, optional
        Stop after discovering this many unique nodes.
    trace : bool
        If True, return a GraphTrace object.
    max_edges_per_node : int, optional
        Follow at most this many edges from each node. A node with more is marked as truncated
        in its trace step. No bound when None.

    Returns
    -------
    tuple[Subgraph, GraphTrace | None]
        The resulting subgraph and optionally the execution trace.

    Raises
    ------
    ValueError
        If ``max_edges_per_node`` is less than 1.
    """
    if max_edges_per_node is not None and max_edges_per_node < 1:
        raise ValueError(f"max_edges_per_node must be at least 1, not {max_edges_per_node}.")
    # Deduplicate seeds while preserving order
    # (Python 3.7+ dict guarantees insertion order)
    unique_seeds = tuple(dict.fromkeys(seeds))

    # Seeds precede discovered neighbours in BFS order. Keep only the seeds
    # that fit the budget, matching the order in which the old visited set
    # reached its cap.
    budgeted_seeds = unique_seeds[: max(max_nodes, 1)] if max_nodes else unique_seeds
    discovered = set(budgeted_seeds)
    edges_out: list[EdgeView] = []
    trace_steps: list[TraceStep] = []

    # Queue stores (concept_id, depth)
    q = deque((s, 0) for s in budgeted_seeds)
    terminated: TerminationReason | None = None

    while q:
        node, depth = q.popleft()

        if max_nodes and len(discovered) >= max_nodes:
            terminated = TerminationReason.MAX_NODES
            break

        if depth >= max_depth:
            continue

        expanded: list[EdgeView] = []
        truncated = False
        with kg.session_factory() as session:
            # One edge more than the bound tells whether the node has more.
            edge_iter = kg.iter_edges(
                session=session,
                concept_ids=node,
                direction="out",
                edge_filter=edge_filter,
                ordered=True,
                limit=None if max_edges_per_node is None else max_edges_per_node + 1,
            )
            with closing(edge_iter):
                for edge in edge_iter:
                    if max_edges_per_node is not None and len(expanded) == max_edges_per_node:
                        truncated = True
                        break
                    if edge.object_id not in discovered:
                        discovered.add(edge.object_id)
                        q.append((edge.object_id, depth + 1))

                    expanded.append(edge)
                    edges_out.append(edge)
                    if max_nodes and len(discovered) >= max_nodes:
                        terminated = TerminationReason.MAX_NODES
                        break

        if trace:
            trace_steps.append(
                TraceStep(
                    depth=depth, node=node, expanded_edges=tuple(expanded), truncated=truncated
                )
            )
        if terminated == TerminationReason.MAX_NODES:
            break

    dedup = {(e.subject_id, e.predicate_id, e.object_id): e for e in edges_out}
    sg = Subgraph(nodes=frozenset(discovered), edges=tuple(dedup.values()))

    graph_trace = (
        GraphTrace(seeds=unique_seeds, steps=trace_steps, terminated_reason=terminated)
        if trace
        else None
    )

    return sg, graph_trace
