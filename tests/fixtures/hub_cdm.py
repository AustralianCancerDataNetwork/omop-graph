"""A CDM with one hub concept that has many children, and relationships that are not classified."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy.orm import Session, sessionmaker

from fixtures.cdm_builders import concept, edge, is_a_classification, relationship, sqlite_cdm
from omop_graph.extensions.relationship_classification import PredicateKind
from omop_graph.graph.model.edges import EdgeFilter

HUB = 1000
CHILDREN = tuple(range(1001, 1041))
UNCLASSIFIED_TARGETS = tuple(range(990, 1000))
HIERARCHY = EdgeFilter(predicate_kinds=frozenset({PredicateKind.HIERARCHY}))


@contextmanager
def hub_cdm() -> Generator[sessionmaker[Session]]:
    """
    Yield a CDM where ``HUB`` subsumes every one of ``CHILDREN``.

    ``HUB`` also has a relationship without a classification to each of ``UNCLASSIFIED_TARGETS``,
    which have lower ids than the children.
    """
    rows = [
        concept(HUB),
        *(concept(child) for child in CHILDREN),
        *is_a_classification(),
        relationship("Unclassified", "Unclassified reverse"),
        *(edge(HUB, "Subsumes", child) for child in CHILDREN),
        *(edge(HUB, "Unclassified", target) for target in UNCLASSIFIED_TARGETS),
    ]
    with sqlite_cdm(rows) as sessions:
        yield sessions
