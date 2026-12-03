"""Shared test-helper primitives for vocab-schema fixtures."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from oa_configurator import ResolvedCDMDatabase, ResolvedDatabase
from oa_configurator.resolver import ResolvedModel, ResolvedProvider
from omop_alchemy.cdm.model.vocabulary import Concept, Concept_Class, Domain, Vocabulary
from sqlalchemy import event

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.paths import GraphPath, Node, PathStep

ATHENA_RELATIONSHIPS = Path(__file__).parent / "athena_relationships.csv"
"""Relationship id, name and reverse id of the Athena release v5.0 29-AUG-26.

Columns 1, 2 and 5 of the ``RELATIONSHIP.csv`` of that release.
"""


STORED_MODEL = "nomic-embed-text:v1.5"
"""The model that the resolved test model names."""


def resolved_model() -> ResolvedModel:
    """An embedding model resolved against a provider that is never contacted."""
    return ResolvedModel(
        name="test-model",
        provider=ResolvedProvider(
            name="test-provider", provider="ollama", base_url="http://localhost", api_key=None
        ),
        model=STORED_MODEL,
        embedding_dim=None,
        document_prefix=None,
        query_prefix=None,
        embeddings=True,
        tool_use=False,
        structured_output=False,
        extended_thinking=False,
        configuration={},
    )


def require_cdm(resolved: ResolvedDatabase | None) -> ResolvedCDMDatabase:
    """Narrow a resolved database to the CDM kind that the CDM session factory requires."""
    assert isinstance(resolved, ResolvedCDMDatabase)
    return resolved


def table_of(model: Any) -> sa.Table:
    """The Table a mapped class is bound to, narrowed from the declarative base's FromClause."""
    table = model.__table__
    assert isinstance(table, sa.Table)
    return table


# The minimal vocab bootstrap set every split/non-split fixture needs, in FK dependency order.
VOCAB_TABLES = tuple(table_of(model) for model in (Domain, Vocabulary, Concept_Class, Concept))


# The oaklib CURIEs of the relationships the oaklib tests use.
SITE = "OMOP_REL:Has%20finding%20site"
SITE_OF = "OMOP_REL:Finding%20site%20of"
MAPS_TO = "OMOP_REL:Maps%20to"
MAPPED_FROM = "OMOP_REL:Mapped%20from"
SUBSUMES = "OMOP_REL:Subsumes"


def curie(concept_id: int) -> str:
    """The oaklib CURIE of an OMOP concept."""
    return f"OMOP:{concept_id}"


@contextmanager
def recorded_statements(kg: KnowledgeGraph) -> Generator[list[str]]:
    """The SQL statements the database of a knowledge graph runs inside the block."""
    with kg.session_factory() as session:
        engine = session.get_bind()
    statements: list[str] = []

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", record)


def docs_macros() -> dict[str, Callable[[], str]]:
    """The macros of ``docs/mkdocs_macros.py``, by name, as the documentation build registers them."""
    path = Path(__file__).parents[2] / "docs" / "mkdocs_macros.py"
    spec = importlib.util.spec_from_file_location("mkdocs_macros", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    macros: dict[str, Callable[[], str]] = {}

    class Environment:
        @staticmethod
        def macro(function):
            macros[function.__name__] = function
            return function

    module.define_env(Environment())
    return macros


def graph_path(*steps: tuple[int, bool, str, int, bool]) -> GraphPath:
    """A path of steps given as the subject, its standardness, the predicate and the object."""
    return GraphPath(
        tuple(
            PathStep(Node(subject, subject_standard), predicate, Node(object_, object_standard))
            for subject, subject_standard, predicate, object_, object_standard in steps
        )
    )
