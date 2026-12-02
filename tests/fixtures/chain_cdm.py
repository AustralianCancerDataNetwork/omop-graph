"""A CDM where a stored relationship has a non-standard concept on the ``Is a`` chain at each end."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy.orm import Session, sessionmaker

from fixtures.cdm_builders import (
    ancestor,
    classified,
    concept,
    edge,
    edge_pair,
    relationship,
    relationship_class,
    sqlite_cdm,
)
from omop_graph.extensions.relationship_classification import (
    HierarchyDirection,
    PredicateKind,
)

HOLDER, HOLDER_MIDDLE, HOLDER_LEAF, FILLER, FILLER_MIDDLE, FILLER_TOP = range(600, 606)


@contextmanager
def chain_cdm() -> Generator[sessionmaker[Session]]:
    """
    Yield a CDM with HOLDER site FILLER.

    HOLDER_LEAF is a kind of HOLDER_MIDDLE, which is a kind of HOLDER, as the ``concept_ancestor``
    rows say too. FILLER is a kind of FILLER_MIDDLE, which is a kind of FILLER_TOP. Both middle
    concepts are valid and not standard.
    """
    rows = [
        concept(HOLDER),
        concept(HOLDER_MIDDLE, standard_concept=None),
        concept(HOLDER_LEAF),
        concept(FILLER),
        concept(FILLER_MIDDLE, standard_concept=None),
        concept(FILLER_TOP),
        relationship("Is a", "Subsumes"),
        relationship("Subsumes", "Is a"),
        relationship("Has finding site", "Finding site of"),
        relationship_class(PredicateKind.HIERARCHY, "Taxonomic - up"),
        relationship_class(PredicateKind.HIERARCHY, "Taxonomic - down"),
        relationship_class(PredicateKind.ATTRIBUTE, "Site"),
        classified(
            "Subsumes",
            PredicateKind.HIERARCHY,
            "Taxonomic - down",
            direction=HierarchyDirection.DOWN,
        ),
        classified(
            "Is a",
            PredicateKind.HIERARCHY,
            "Taxonomic - up",
            generalises=True,
            direction=HierarchyDirection.UP,
        ),
        classified("Has finding site", PredicateKind.ATTRIBUTE, "Site", generalises=True),
        *edge_pair(HOLDER_MIDDLE, "Is a", "Subsumes", HOLDER),
        *edge_pair(HOLDER_LEAF, "Is a", "Subsumes", HOLDER_MIDDLE),
        *edge_pair(FILLER, "Is a", "Subsumes", FILLER_MIDDLE),
        *edge_pair(FILLER_MIDDLE, "Is a", "Subsumes", FILLER_TOP),
        edge(HOLDER, "Has finding site", FILLER),
        *(ancestor(c, c, 0) for c in (HOLDER, HOLDER_MIDDLE, HOLDER_LEAF)),
        ancestor(HOLDER, HOLDER_MIDDLE),
        ancestor(HOLDER_MIDDLE, HOLDER_LEAF),
        ancestor(HOLDER, HOLDER_LEAF, 2),
    ]
    with sqlite_cdm(rows) as sessions:
        yield sessions
