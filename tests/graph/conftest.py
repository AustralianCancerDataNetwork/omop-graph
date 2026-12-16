from __future__ import annotations

from collections.abc import Iterator

import pytest
from fixtures.hub_cdm import hub_cdm

from omop_graph.graph.kg import KnowledgeGraph


@pytest.fixture(scope="module")
def hub_kg() -> Iterator[KnowledgeGraph]:
    with hub_cdm() as sessions:
        yield KnowledgeGraph(sessions)
