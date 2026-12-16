"""How the edge reads fetch their rows: ``iter_edges`` in batches, ``edges`` in one go."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fixtures.cdm_builders import concept, edge, is_a_classification, sqlite_cdm
from sqlalchemy import event
from sqlalchemy.orm import sessionmaker

from omop_graph.extensions.relationship_classification import PredicateKind
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import EdgeFilter
from omop_graph.graph.traverse import traverse

HUB = 1000
CHILDREN = tuple(range(1001, 1041))
HIERARCHY = EdgeFilter(predicate_kinds=frozenset({PredicateKind.HIERARCHY}))


@pytest.fixture(scope="module")
def hub_kg() -> Iterator[KnowledgeGraph]:
    rows = [
        concept(HUB),
        *(concept(child) for child in CHILDREN),
        *is_a_classification(),
        *(edge(HUB, "Subsumes", child) for child in CHILDREN),
    ]
    with sqlite_cdm(rows) as sessions:
        yield KnowledgeGraph(sessions)


def _stream_flags(kg: KnowledgeGraph, read) -> list[bool]:
    """Whether each edge query that ``read`` runs asks for batched rows."""
    flags: list[bool] = []

    def record(conn, cursor, statement, parameters, context, executemany) -> None:
        if "concept_relationship" in statement:
            flags.append(bool(context.execution_options.get("stream_results")))

    with kg.session_factory() as session:
        engine = session.get_bind()
    event.listen(engine, "before_cursor_execute", record)
    try:
        read()
    finally:
        event.remove(engine, "before_cursor_execute", record)
    return flags


def _iter_all(kg: KnowledgeGraph) -> None:
    with kg.session_factory() as session:
        list(kg.iter_edges(session, HUB, "out", HIERARCHY, ordered=True))


def test_iter_edges_asks_for_its_rows_in_batches(hub_kg: KnowledgeGraph) -> None:
    assert _stream_flags(hub_kg, lambda: _iter_all(hub_kg)) == [True]


def test_edges_reads_its_rows_in_one_go(hub_kg: KnowledgeGraph) -> None:
    assert _stream_flags(hub_kg, lambda: hub_kg.edges(HUB, "out", HIERARCHY)) == [False]


def test_both_reads_return_the_same_edges(hub_kg: KnowledgeGraph) -> None:
    with hub_kg.session_factory() as session:
        iterated = tuple(hub_kg.iter_edges(session, HUB, "out", HIERARCHY, ordered=True))

    assert len(iterated) == len(CHILDREN)
    assert sorted(iterated, key=lambda e: e.object_id) == sorted(
        hub_kg.edges(HUB, "out", HIERARCHY), key=lambda e: e.object_id
    )


def test_a_traversal_of_a_hub_keeps_the_lowest_ids_that_fit_the_node_budget(
    hub_kg: KnowledgeGraph,
) -> None:
    subgraph, trace = traverse(
        hub_kg, [HUB], edge_filter=HIERARCHY, max_depth=2, max_nodes=6, trace=True
    )

    assert subgraph.nodes == frozenset({HUB, *CHILDREN[:5]})
    assert {e.object_id for e in subgraph.edges} == set(CHILDREN[:5])
    assert trace is not None
    assert trace.terminated_reason == "max_nodes"


@pytest.mark.postgresql
@pytest.mark.db_dialect
def test_on_postgresql_iter_edges_reads_through_a_server_side_cursor_and_edges_does_not(
    mock_cdm_engine: sa.Engine,
) -> None:
    kg = KnowledgeGraph(sessionmaker(bind=mock_cdm_engine))
    named: list[bool] = []

    def record(conn, cursor, statement, parameters, context, executemany) -> None:
        if "concept_relationship" in statement:
            named.append(getattr(cursor, "name", None) is not None)

    event.listen(mock_cdm_engine, "after_cursor_execute", record)
    try:
        with kg.session_factory() as session:
            list(kg.iter_edges(session, 900001, "out", EdgeFilter(active_only=False)))
        kg.edges(900001, "out", EdgeFilter(active_only=False))
    finally:
        event.remove(mock_cdm_engine, "after_cursor_execute", record)

    assert named == [True, False]
