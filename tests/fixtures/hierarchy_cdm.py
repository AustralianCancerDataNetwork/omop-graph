"""A small CDM where the strict ``Is a`` hierarchy differs from ``concept_ancestor``."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from omop_alchemy.cdm.model.vocabulary.concept_ancestor import Concept_Ancestor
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
    synonym,
)
from omop_graph.extensions.relationship_classification import (
    HierarchyDirection,
    PredicateKind,
)
from omop_graph.graph.model.language import OMOPLanguage

(
    DISEASE,
    CANCER,
    SMOKING_RELATED,
    LUNG_CANCER,
    RETIRED_PARENT,
    COHORT,
    LUNG,
    THORAX_ORGAN,
    LOOP_A,
    LOOP_B,
) = range(200, 210)
OUTDATED, OUTER_ROOT, SOURCE, SOURCE_TWO, ORPHAN, SOURCE_LUNG, HIDDEN, BEYOND = range(210, 218)
IN_SCOPE = 11


@contextmanager
def hierarchy_cdm(complete_ancestry: bool = False) -> Generator[sessionmaker[Session]]:
    """
    Yield the session factory of the small hierarchy CDM.

    Parameters
    ----------
    complete_ancestry : bool
        If True, ``concept_ancestor`` also holds the ancestry of every ``Is a`` edge between
        active standard concepts, as the OHDSI table does. By default it holds three rows.
    """
    rows = [
        *(concept(concept_id) for concept_id in range(DISEASE, LOOP_B + 1)),
        concept(OUTDATED, invalid_reason="U", standard_concept=None),
        concept(OUTER_ROOT),
        concept(HIDDEN, standard_concept=None),
        concept(BEYOND, standard_concept=None),
        *(
            concept(concept_id, standard_concept=None)
            for concept_id in (SOURCE, SOURCE_TWO, ORPHAN, SOURCE_LUNG)
        ),
        relationship("Is a", "Subsumes"),
        relationship("Subsumes", "Is a"),
        relationship("Has finding site", "Finding site of"),
        relationship("Maps to", "Mapped from"),
        relationship("Mapped from", "Maps to"),
        relationship_class(PredicateKind.IDENTITY, "Exact"),
        relationship_class(PredicateKind.HIERARCHY, "Taxonomic - up"),
        relationship_class(PredicateKind.HIERARCHY, "Taxonomic - down"),
        relationship_class(PredicateKind.ATTRIBUTE, "Site"),
        classified("Maps to", PredicateKind.IDENTITY, "Exact"),
        classified("Mapped from", PredicateKind.IDENTITY, "Exact"),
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
        classified("Finding site of", PredicateKind.ATTRIBUTE, "Site"),
        edge(SOURCE, "Maps to", LUNG_CANCER),
        edge(SOURCE_TWO, "Maps to", LUNG_CANCER),
        edge(SOURCE_TWO, "Maps to", LUNG),
        edge(SOURCE_LUNG, "Maps to", LUNG),
        edge(LUNG_CANCER, "Mapped from", SOURCE),
        *edge_pair(CANCER, "Is a", "Subsumes", DISEASE),
        *edge_pair(SMOKING_RELATED, "Is a", "Subsumes", DISEASE),
        *edge_pair(LUNG_CANCER, "Is a", "Subsumes", CANCER),
        *edge_pair(LUNG_CANCER, "Is a", "Subsumes", SMOKING_RELATED),
        *edge_pair(LUNG_CANCER, "Is a", "Subsumes", RETIRED_PARENT, invalid_reason="D"),
        *edge_pair(CANCER, "Is a", "Subsumes", OUTDATED),
        *edge_pair(CANCER, "Is a", "Subsumes", HIDDEN),
        *edge_pair(HIDDEN, "Is a", "Subsumes", OUTER_ROOT),
        *edge_pair(OUTDATED, "Is a", "Subsumes", BEYOND),
        *edge_pair(LUNG, "Is a", "Subsumes", THORAX_ORGAN),
        *edge_pair(LUNG_CANCER, "Has finding site", "Finding site of", LUNG),
        *edge_pair(LOOP_A, "Is a", "Subsumes", LOOP_B),
        *edge_pair(LOOP_B, "Is a", "Subsumes", LOOP_A),
        synonym(LUNG_CANCER, "Lung neoplasm", OMOPLanguage.ENGLISH),
        synonym(LUNG_CANCER, "Cancer de pulmon", OMOPLanguage.SPANISH),
        ancestor(DISEASE, LUNG_CANCER),
        ancestor(COHORT, LUNG_CANCER),
        Concept_Ancestor(
            ancestor_concept_id=OUTER_ROOT,
            descendant_concept_id=LUNG_CANCER,
            min_levels_of_separation=3,
            max_levels_of_separation=4,
        ),
        ancestor(LUNG_CANCER, LUNG_CANCER, 0),
    ]
    if complete_ancestry:
        rows += [
            ancestor(DISEASE, CANCER),
            ancestor(DISEASE, SMOKING_RELATED),
            ancestor(CANCER, LUNG_CANCER),
            ancestor(SMOKING_RELATED, LUNG_CANCER),
            ancestor(THORAX_ORGAN, LUNG),
            ancestor(OUTER_ROOT, CANCER, 2),
            ancestor(OUTDATED, CANCER, 2),
            ancestor(OUTDATED, LUNG_CANCER, 3),
            ancestor(COHORT, ORPHAN),
        ]
    with sqlite_cdm(rows) as sessions:
        yield sessions
