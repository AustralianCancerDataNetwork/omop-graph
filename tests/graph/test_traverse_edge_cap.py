"""The edge bound of ``traverse`` and of ``iter_edges`` on a database with a hub."""

from __future__ import annotations

import pytest
from fixtures.hub_cdm import CHILDREN, HIERARCHY, HUB, UNCLASSIFIED_TARGETS

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import EdgeFilter
from omop_graph.graph.traverse import traverse


def _read(kg: KnowledgeGraph, edge_filter: EdgeFilter | None, limit: int | None, ordered=True):
    with kg.session_factory() as session:
        return tuple(kg.iter_edges(session, HUB, "out", edge_filter, ordered=ordered, limit=limit))


def test_a_limit_keeps_the_edges_with_the_lowest_target_ids(hub_kg: KnowledgeGraph) -> None:
    edges = _read(hub_kg, HIERARCHY, limit=5)

    assert [e.object_id for e in edges] == list(CHILDREN[:5])


def test_a_limit_counts_only_classified_edges(hub_kg: KnowledgeGraph) -> None:
    assert set(UNCLASSIFIED_TARGETS) < set(range(HUB))

    edges = _read(hub_kg, None, limit=5)

    assert [e.object_id for e in edges] == list(CHILDREN[:5])


def test_a_limit_without_an_order_is_rejected(hub_kg: KnowledgeGraph) -> None:
    with pytest.raises(ValueError, match="ordered"):
        _read(hub_kg, HIERARCHY, limit=5, ordered=False)


def test_a_traversal_of_a_hub_follows_its_lowest_edges_and_says_it_cut_the_rest(
    hub_kg: KnowledgeGraph,
) -> None:
    subgraph, trace = traverse(
        hub_kg,
        [HUB],
        edge_filter=None,
        max_depth=2,
        max_nodes=None,
        trace=True,
        max_edges_per_node=5,
    )

    assert subgraph.nodes == frozenset({HUB, *CHILDREN[:5]})
    assert trace is not None
    assert [(step.node, step.truncated) for step in trace.steps] == [
        (HUB, True),
        *((child, False) for child in CHILDREN[:5]),
    ]
