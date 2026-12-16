from __future__ import annotations

import pytest
from fixtures.mock_cdm import PARENT_CANCER_ID
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.reasoning.grounding import (
    GroundingConstraints,
    _query_text_with_context,
    ground_term,
    ranked_standard_concepts,
)
from omop_graph.reasoning.resolvers.resolver_pipeline import ResolverPipeline
from omop_graph.reasoning.resolvers.resolvers import (
    ExactLabelResolver,
    ExactSynonymResolver,
    PartialLabelResolver,
    PartialSynonymResolver,
)


class TestQueryTextWithContext:
    def test_no_context_returns_query_unchanged(self) -> None:
        assert _query_text_with_context("acute MI", None) == "acute MI"

    def test_empty_context_returns_query_unchanged(self) -> None:
        assert _query_text_with_context("acute MI", "") == "acute MI"

    def test_context_appended_with_blank_line_separator(self) -> None:
        result = _query_text_with_context("acute MI", "patient has a history of smoking")
        assert result == "acute MI\n\npatient has a history of smoking"


def _constraints() -> GroundingConstraints:
    return GroundingConstraints(
        parent_ids=(PARENT_CANCER_ID,),
        concept_filter=ConceptFilter(
            domains=("Condition",),
            vocabularies=("SNOMED",),
            require_standard=False,
        ),
        max_depth=6,
    )


def _unconstrained_constraints() -> GroundingConstraints:
    # max_depth is passed explicitly (like _constraints() above) so these tests don't
    # depend on OmopGraphConfig's package config being set up in the environment.
    return GroundingConstraints(
        parent_ids=None,
        concept_filter=ConceptFilter(
            domains=("Condition",),
            vocabularies=("SNOMED",),
            require_standard=False,
        ),
        max_depth=6,
    )


@pytest.mark.parametrize(
    "query,expected_concept_id",
    [
        pytest.param("Hodgkin's disease (clinical)", 4038835, id="exact-hodgkin"),
        pytest.param("Malignant neoplasm of ovary", 4181351, id="exact-ovary"),
        pytest.param("Acute myeloid leukaemia", 140352, id="synonym-aml"),
        pytest.param("Myelodysplasia", 138994, id="synonym-mds"),
    ],
)
def test_grounding_resolves_expected_standard_concepts(
    mock_cdm_kg: KnowledgeGraph,
    query: str,
    expected_concept_id: int,
) -> None:
    pipeline = ResolverPipeline(
        resolvers=(
            ExactLabelResolver(),
            ExactSynonymResolver(),
            PartialLabelResolver(),
            PartialSynonymResolver(),
        )
    )

    ranked = ground_term(
        resolver_pipeline=pipeline,
        kg=mock_cdm_kg,
        query=query,
        query_embedding=None,
        constraints=_constraints(),
        max_candidates=1,
    )

    assert ranked, f"Expected at least one grounding for: {query}"
    assert ranked[0].targets[0].concept_id == expected_concept_id


def test_grounding_maps_non_standard_candidate_via_relationships(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    pipeline = ResolverPipeline(resolvers=(ExactLabelResolver(),))

    ranked = ground_term(
        resolver_pipeline=pipeline,
        kg=mock_cdm_kg,
        query="Kidney carcinoma term",
        query_embedding=None,
        constraints=_constraints(),
        max_candidates=1,
    )

    assert ranked, "Expected non-standard concept to map to a valid standard concept"
    assert ranked[0].targets[0].concept_id == 196653


def test_grounding_rejects_concepts_outside_anchored_hierarchy(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    pipeline = ResolverPipeline(resolvers=(ExactLabelResolver(),))

    ranked = ground_term(
        resolver_pipeline=pipeline,
        kg=mock_cdm_kg,
        query="Meta concept",
        query_embedding=None,
        constraints=_constraints(),
        max_candidates=1,
    )

    assert ranked == []


def test_grounding_maps_non_standard_candidate_without_parent_ids(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    pipeline = ResolverPipeline(resolvers=(ExactLabelResolver(),))

    ranked = ground_term(
        resolver_pipeline=pipeline,
        kg=mock_cdm_kg,
        query="Kidney carcinoma term",
        query_embedding=None,
        constraints=_unconstrained_constraints(),
        max_candidates=1,
    )

    assert ranked, "Expected non-standard candidate to standardize without a parent anchor"
    best = ranked[0].targets[0]
    assert best.concept_id == 196653
    assert best.identity_hops == 1


def test_grounding_standard_candidate_without_parent_ids_is_zero_hop(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    pipeline = ResolverPipeline(resolvers=(ExactLabelResolver(),))

    ranked = ground_term(
        resolver_pipeline=pipeline,
        kg=mock_cdm_kg,
        query="Malignant tumor of kidney",
        query_embedding=None,
        constraints=_unconstrained_constraints(),
        max_candidates=1,
    )

    assert ranked, "Expected already-standard candidate to ground without a parent anchor"
    best = ranked[0].targets[0]
    assert (ranked[0].concept_id, best.concept_id) == (196653, 196653)
    assert best.identity_hops == 0
    assert best.separation == 0


def test_grounding_keeps_a_standard_concept_in_the_group_of_each_candidate_that_reaches_it(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    # "Malignant tumor of kidney" and the non-standard "Kidney carcinoma term" both
    # reach concept 196653, and "Mass of kidney" is concept 900999.
    pipeline = ResolverPipeline(resolvers=(PartialLabelResolver(),))

    groups = ground_term(
        resolver_pipeline=pipeline,
        kg=mock_cdm_kg,
        query="kidney",
        query_embedding=None,
        constraints=_constraints(),
    )
    ranked = ranked_standard_concepts(groups)

    reached = [c.concept_id for group in groups for c in group.targets]
    assert reached.count(196653) == 2
    assert sorted(c.concept_id for c in ranked) == [196653, 900999]
    assert [c.total_score for c in ranked] == sorted((c.total_score for c in ranked), reverse=True)
    assert [g.total_score for g in groups] == sorted((g.total_score for g in groups), reverse=True)


def test_grounding_without_parent_ids_ranks_every_standard_concept_reached(
    mock_cdm_kg: KnowledgeGraph,
) -> None:
    pipeline = ResolverPipeline(resolvers=(PartialLabelResolver(),))

    ranked = ranked_standard_concepts(
        ground_term(
            resolver_pipeline=pipeline,
            kg=mock_cdm_kg,
            query="kidney",
            query_embedding=None,
            constraints=_unconstrained_constraints(),
        )
    )

    ids = [c.concept_id for c in ranked]
    assert 196653 in ids
    assert len(ids) == len(set(ids))
    assert [c.total_score for c in ranked] == sorted((c.total_score for c in ranked), reverse=True)
