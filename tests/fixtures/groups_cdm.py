"""
A small CDM of source concepts with several targets, companions and targets in other domains.

The cases follow OMOP rows. SMOKER_SOURCE maps to two Observations and has a value, as the
SNOMED Ex-smoker does. ACCIDENT_SOURCE maps to an Observation and has a Device as its value,
as ICD10CM Y82.8 does. VALUE_ONLY_SOURCE has a value and no target. MEASURED is standard and
has a unit. BREECH_SOURCE, a Condition, maps to a Condition and to an Observation, as ICD10CM
10040 does. RETIRED_SOURCE has no ``Maps to`` and is replaced by a standard concept.
SMOKER_COPY shares the label, targets and value of SMOKER_SOURCE, as the upgraded SNOMED
Ex-smoker concepts do, and SMOKER_PLAIN shares them without the value. HISTORY_SOURCE maps to
HISTORY under its label, and HISTORY_RETIRED, also under that label, is replaced by it. Each
relationship is stored with its reverse, so the values and units point back to their sources.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy.orm import Session, sessionmaker

from fixtures.cdm_builders import (
    classified,
    concept,
    edge_pair,
    relationship,
    relationship_class,
    sqlite_cdm,
)
from omop_graph.extensions.relationship_classification import PredicateKind

SMOKER_SOURCE, HISTORY, NO_TOBACCO, SMOKER_VALUE = range(700, 704)
ACCIDENT_SOURCE, ACCIDENT, DEVICE, VALUE_ONLY_SOURCE = range(704, 708)
MEASURED, YEAR, BREECH_SOURCE, BREECH, BREECH_OBSERVATION, RETIRED_SOURCE = range(708, 714)
SMOKER_COPY, SMOKER_PLAIN, HISTORY_SOURCE, HISTORY_RETIRED = range(714, 718)

PAIRS = (
    ("Maps to", "Mapped from", PredicateKind.IDENTITY, "Near equivalence", None),
    ("Mapped from", "Maps to", PredicateKind.IDENTITY, "Near equivalence", None),
    ("Maps to value", "Value mapped from", PredicateKind.ASSOCIATION, "Value mapping", "Maps to"),
    (
        "Value mapped from",
        "Maps to value",
        PredicateKind.ASSOCIATION,
        "Value mapping",
        "Mapped from",
    ),
    ("Maps to unit", "Unit mapped from", PredicateKind.ASSOCIATION, "Value mapping", "Maps to"),
    (
        "Unit mapped from",
        "Maps to unit",
        PredicateKind.ASSOCIATION,
        "Value mapping",
        "Mapped from",
    ),
    ("Concept replaced by", "Concept replaces", PredicateKind.IDENTITY, "Version lineage", None),
    ("Concept replaces", "Concept replaced by", PredicateKind.IDENTITY, "Version lineage", None),
)
"""Each relationship with its reverse, kind, subkind and the relationship it is a companion of."""


@contextmanager
def groups_cdm() -> Generator[sessionmaker[Session]]:
    """Yield the session factory of the groups CDM."""
    rows = [
        concept(SMOKER_SOURCE, "Ex smoker term", standard_concept=None, domain_id="Observation"),
        concept(HISTORY, "History of event", domain_id="Observation"),
        concept(NO_TOBACCO, "Does not use tobacco", domain_id="Observation"),
        concept(SMOKER_VALUE, "Cigarette smoker", domain_id="Observation"),
        concept(
            ACCIDENT_SOURCE, "Device accident term", standard_concept=None, domain_id="Observation"
        ),
        concept(ACCIDENT, "Accident during care", domain_id="Observation"),
        concept(DEVICE, "Clinical equipment", domain_id="Device"),
        concept(
            VALUE_ONLY_SOURCE, "Value only term", standard_concept=None, domain_id="Observation"
        ),
        concept(MEASURED, "Screening", domain_id="Observation"),
        concept(YEAR, "year", domain_id="Unit"),
        concept(BREECH_SOURCE, "Breech term", standard_concept=None),
        concept(BREECH, "Breech delivery"),
        concept(BREECH_OBSERVATION, "Breech presentation", domain_id="Observation"),
        concept(RETIRED_SOURCE, "Retired term", standard_concept=None, domain_id="Observation"),
        concept(SMOKER_COPY, "Ex smoker term", standard_concept=None, domain_id="Observation"),
        concept(SMOKER_PLAIN, "Ex smoker term", standard_concept=None, domain_id="Observation"),
        concept(HISTORY_SOURCE, "History of event", standard_concept=None, domain_id="Observation"),
        concept(
            HISTORY_RETIRED, "History of event", standard_concept=None, domain_id="Observation"
        ),
        *(relationship(r, reverse) for r, reverse, *_ in PAIRS),
        *(relationship_class(kind, subkind) for kind, subkind in {(p[2], p[3]) for p in PAIRS}),
        *(
            classified(r, kind, subkind, companion_of=companion_of)
            for r, _, kind, subkind, companion_of in PAIRS
        ),
        *edge_pair(SMOKER_SOURCE, "Maps to", "Mapped from", HISTORY),
        *edge_pair(SMOKER_SOURCE, "Maps to", "Mapped from", NO_TOBACCO),
        *edge_pair(SMOKER_SOURCE, "Maps to value", "Value mapped from", SMOKER_VALUE),
        *edge_pair(ACCIDENT_SOURCE, "Maps to", "Mapped from", ACCIDENT),
        *edge_pair(ACCIDENT_SOURCE, "Maps to value", "Value mapped from", DEVICE),
        *edge_pair(VALUE_ONLY_SOURCE, "Maps to value", "Value mapped from", SMOKER_VALUE),
        *edge_pair(MEASURED, "Maps to unit", "Unit mapped from", YEAR),
        *edge_pair(BREECH_SOURCE, "Maps to", "Mapped from", BREECH),
        *edge_pair(BREECH_SOURCE, "Maps to", "Mapped from", BREECH_OBSERVATION),
        *edge_pair(RETIRED_SOURCE, "Concept replaced by", "Concept replaces", HISTORY),
        *edge_pair(SMOKER_COPY, "Maps to", "Mapped from", HISTORY),
        *edge_pair(SMOKER_COPY, "Maps to", "Mapped from", NO_TOBACCO),
        *edge_pair(SMOKER_COPY, "Maps to value", "Value mapped from", SMOKER_VALUE),
        *edge_pair(SMOKER_PLAIN, "Maps to", "Mapped from", HISTORY),
        *edge_pair(SMOKER_PLAIN, "Maps to", "Mapped from", NO_TOBACCO),
        *edge_pair(HISTORY_SOURCE, "Maps to", "Mapped from", HISTORY),
        *edge_pair(HISTORY_RETIRED, "Concept replaced by", "Concept replaces", HISTORY),
    ]
    with sqlite_cdm(rows) as sessions:
        yield sessions
