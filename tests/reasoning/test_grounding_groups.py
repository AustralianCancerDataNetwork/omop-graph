"""Grounding returns one group per candidate, with its standard concepts and companions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
from fixtures.groups_cdm import (
    ACCIDENT,
    ACCIDENT_SOURCE,
    BREECH,
    BREECH_OBSERVATION,
    BREECH_SOURCE,
    DEVICE,
    HISTORY,
    HISTORY_RETIRED,
    HISTORY_SOURCE,
    NO_TOBACCO,
    SMOKER_COPY,
    SMOKER_PLAIN,
    SMOKER_SOURCE,
    SMOKER_VALUE,
    groups_cdm,
)

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import GROUNDING_FILTER, EdgeFilter
from omop_graph.graph.model.nodes import GroupEntry, GroupRole
from omop_graph.reasoning.grounding import (
    GroundedGroup,
    GroundingConstraints,
    ground_term,
)
from omop_graph.reasoning.resolvers.resolver_pipeline import ResolverPipeline
from omop_graph.reasoning.resolvers.resolvers import ExactLabelResolver


@pytest.fixture(scope="module")
def kg() -> Iterator[KnowledgeGraph]:
    with groups_cdm() as sessions:
        yield KnowledgeGraph(sessions)


def ground(
    kg: KnowledgeGraph,
    query: str,
    within_domain: bool = True,
    edge_filter=GROUNDING_FILTER,
    merge_same_groups: bool = False,
    max_candidates: int | None = None,
) -> list[GroundedGroup]:
    return ground_term(
        resolver_pipeline=ResolverPipeline(resolvers=(ExactLabelResolver(),)),
        kg=kg,
        query=query,
        query_embedding=None,
        constraints=GroundingConstraints(
            parent_ids=None,
            concept_filter=None,
            edge_filter=replace(edge_filter, within_domain=within_domain),
        ),
        max_candidates=max_candidates,
        merge_same_groups=merge_same_groups,
    )


def test_a_split_source_grounds_to_one_group_with_its_targets_and_companion(kg) -> None:
    (group,) = (g for g in ground(kg, "Ex smoker term") if g.concept_id == SMOKER_SOURCE)

    assert {(c.concept_id, c.role, c.predicate_id) for c in group.targets} == {
        (HISTORY, GroupRole.TARGET, "Maps to"),
        (NO_TOBACCO, GroupRole.TARGET, "Maps to"),
    }
    assert group.total_score == max(c.total_score for c in group.targets)
    assert group.companions == (GroupEntry(GroupRole.COMPANION, SMOKER_VALUE, "Maps to value"),)


def test_a_companion_outside_the_domain_of_its_source_follows_the_domain_rule(kg) -> None:
    (within,) = ground(kg, "Device accident term")
    (across,) = ground(kg, "Device accident term", within_domain=False)

    assert within.concept_id == across.concept_id == ACCIDENT_SOURCE
    assert [c.concept_id for c in within.targets] == [ACCIDENT]
    assert within.companions == ()
    assert across.companions == (GroupEntry(GroupRole.COMPANION, DEVICE, "Maps to value"),)


def test_a_target_outside_the_domain_of_its_source_follows_the_domain_rule(kg) -> None:
    (within,) = ground(kg, "Breech term")
    (across,) = ground(kg, "Breech term", within_domain=False)

    assert within.concept_id == across.concept_id == BREECH_SOURCE
    assert [c.concept_id for c in within.targets] == [BREECH]
    assert {c.concept_id for c in across.targets} == {BREECH, BREECH_OBSERVATION}


def test_a_source_with_only_a_companion_grounds_to_nothing(kg) -> None:
    assert ground(kg, "Value only term") == []


def test_grounding_refuses_an_edge_filter_beyond_identity(kg) -> None:
    with pytest.raises(ValueError, match="Maps to value"):
        ground(
            kg, "Ex smoker term", edge_filter=EdgeFilter(predicate_ids=frozenset({"Maps to value"}))
        )


def test_groups_are_kept_apart_unless_merged(kg) -> None:
    groups = ground(kg, "Ex smoker term")

    assert {g.concept_id for g in groups} == {SMOKER_SOURCE, SMOKER_COPY, SMOKER_PLAIN}
    assert all(g.merged_ids == () for g in groups)


def test_groups_with_the_same_targets_and_companions_merge(kg) -> None:
    groups = ground(kg, "Ex smoker term", merge_same_groups=True)

    (merged,) = (g for g in groups if g.companions)
    (plain,) = (g for g in groups if not g.companions)
    assert {merged.concept_id, *merged.merged_ids} == {SMOKER_SOURCE, SMOKER_COPY}
    assert (plain.concept_id, plain.merged_ids) == (SMOKER_PLAIN, ())


def test_a_standard_concept_and_its_source_merge_into_the_best_group(kg) -> None:
    groups = ground(kg, "History of event", merge_same_groups=True)

    target, fallback = groups
    assert (target.concept_id, target.merged_ids) == (HISTORY, (HISTORY_SOURCE,))
    assert target.total_score == ground(kg, "History of event")[0].total_score
    assert (fallback.concept_id, fallback.targets[0].role) == (HISTORY_RETIRED, GroupRole.FALLBACK)


def test_max_candidates_counts_merged_groups(kg) -> None:
    groups = ground(kg, "Ex smoker term", merge_same_groups=True, max_candidates=2)

    assert len(groups) == 2
