# Semantic Grounding

Grounding is the process of mapping a raw string to a **Standard OMOP Concept ID**, a concept of the standardised vocabulary.
Extracting standardised concepts from free text makes the information searchable and comparable across sources.
Traditional string matching fails on clinical free-text due to synonyms and ambiguity. By integrating **Database Constraints** and **Hierarchical Reasoning**, `omop-graph` ensures that an extraction of "Heart Attack" is correctly mapped to `OMOP:312327` (Acute myocardial infarction) and validated as a `Condition`.

!!! info

    The backbone of this capability is the [Knowledge Graph](../graph/kg.md)

## Approach overview

To accelerate the grounding to standard concepts, `omop-graph` makes use of:

- [pre-classified relationships](../graph/edges.md),
- [the virtual knowledge graph](../graph/kg.md)


!!! tip

    The following steps summarise the entire grounding approach and are found in `omop_graph.reasoning.grounding`

1. **Configuration**: Determine graph restrictions using [`GroundingConstraints`](#grounding-constraints)
    - `parent_ids`: OMOP Concept IDs that act as required ancestors — any valid result must be a descendant of at least one of these.
    - `concept_filter`: A [`ConceptFilter`](#conceptfilter) that filters the initial resolver query by domain, vocabulary, active status, and/or standard status.
    - `max_depth` / `predicate_kinds`: Control how far the ancestry check and the anchor walk may go, and along which relationship kinds.

2.  **Resolve**: Use the [`ResolverPipeline`](resolvers.md) to find any concepts (Standard or Non-Standard) matching the text.
3.  **Anchor**: For each candidate, find the nearest **Standard Concept**. This is required for Step 4, as `concept_ancestor` only holds standard and classification concepts.
    - If the candidate is already Standard, the hop count is 0.
    - If Non-Standard, follow `IDENTITY` relationship to the next standard concept.
    - With `parent_ids`, a standard concept that descends from none of them is followed on through its identity edges, so a deprecated standard concept reaches its replacement. `find_standard_paths` takes a `through` filter for the concepts the search continues from. It selects every standard and classification concept by default, valid or not, and a candidate is always walked from.
    - All candidates are searched together, one wave of edges at a time. Each wave reads its relationships, concepts and ancestors in single queries, so the queries made depend on the number of waves and not on the number of candidates.
4.  **Verify**: Check the `concept_ancestor` table to see if the Standard Anchor is a descendant of the required `parent_ids`. 
    - Requires [`GroundingConstraints`](#grounding-constraints) for accurate grounding/verification
    - `concept_ancestor` holds more than `Is a` ancestry, see [Two Kinds of Ancestry](../graph/kg.md#two-kinds-of-ancestry). A level of 0 between two different concepts counts, so a branded drug is below its clinical drug.
5.  **Scoring**: Apply the scoring algorithm to the resulting valid Standard Concepts
    - Details of scoring algorithm shown [here](#scoring)

Each check answers a different question. Lexical plausibility, whether the text resembles the concept, is decided by the resolvers and `LabelMatchKind`. Semantic admissibility, whether the concept is allowed at all, is decided by `GroundingConstraints`. Structural plausibility, whether the path to the standard concept is credible, is read from its `separation` (see [Scoring](#scoring)). A `PathProfile` does not take part in grounding. It explains a path found with `find_shortest_paths`, see [Paths](../graph/paths.md#explaining-a-path).

## Grounding Constraints

`GroundingConstraints` has four fields. `parent_ids` and `concept_filter` have no default, and either can be `None`:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `parent_ids` | `tuple[int, ...] \| None` | required | Only accept candidates that are descendants of these OMOP concept IDs (hierarchy validation via `concept_ancestor`). With `None` grounding runs unconstrained: candidates are standardised through identity edges but not checked against a hierarchy, which gives coverage but less disambiguation. |
| `concept_filter` | `ConceptFilter \| None` | required | Filters applied to the initial resolver query (concept IDs, domain, vocabulary and standard/active flags). It is a scope, so it must not set `limit`. |
| `max_depth` | `int` | `6` | With `parent_ids`, the largest `concept_ancestor` distance between a standard concept and a parent, and the identity hops to the standard concept are not capped. Without `parent_ids`, the largest number of identity hops from the candidate to a standard concept. |
| `predicate_kinds` | `frozenset[PredicateKind]` | `{IDENTITY}` | Relationship kinds followed when walking from a non-standard candidate to its standard anchor. Currently locked: `__post_init__` raises `ValueError` for any value other than exactly `frozenset({PredicateKind.IDENTITY})` — not yet configurable in practice, despite being a normal dataclass field. |

### ConceptFilter

`ConceptFilter`, provided by OMOP Alchemy, controls which concepts are even considered as candidates during the resolve step. All fields are optional and composable:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `concept_ids` | `tuple[int, ...]` | `None` | Restrict to a specific set of concept IDs. |
| `domains` | `tuple[str, ...]` | `None` | Restrict by OMOP Domain ID (e.g. `"Condition"`, `"Drug"`). |
| `vocabularies` | `tuple[str, ...]` | `None` | Restrict by Vocabulary ID (e.g. `"SNOMED"`, `"RxNorm"`). |
| `require_standard` | `bool` | `False` | When `True`, only standard concepts (`'S'`) are returned. |
| `include_classification` | `bool` | `False` | With `require_standard`, also admits classification concepts (`'C'`). |
| `require_active` | `bool` | `False` | When `True`, only concepts with an unset `invalid_reason` are returned. |

### Example

```python
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.extensions.relationship_classification import PredicateKind
from omop_graph.reasoning.grounding import GroundingConstraints, ground_term
from omop_graph.reasoning.resolvers import ResolverPipeline

constraints = GroundingConstraints(
    parent_ids=(441840,),  # 'Clinical finding': only accept descendants of this ancestor
    concept_filter=ConceptFilter(
        domains=("Condition",),
        vocabularies=("SNOMED",),
        require_standard=True,
    ),
    max_depth=6,
    predicate_kinds=frozenset({PredicateKind.IDENTITY}),
)

results = ground_term(
    resolver_pipeline=ResolverPipeline.with_all_resolvers(),
    kg=kg,
    query="chest pain",
    query_embedding=None,  # pass a precomputed vector, or None to skip embedding-based scoring
    constraints=constraints,
)
```

`ground_term` also accepts an optional `context: str | None` folded into the on-demand query-embedding text (used only when `query_embedding` is omitted and the KG has a write-capable embedding config); see [`ground_term`'s own docstring](../reference/ref_grounding.md) for details.

`max_candidates` caps the ranked results of all resolvers together. To cap each resolver on its own, call the resolvers one by one with `limit`, see [Resolvers](resolvers.md).

## Scoring
It usually happens that multiple viable candidates are extracted for each search term, especially if multiple resolvers are used. To rank these extracted concepts, we devised a scoring algorithm, which is detailed in the following:

### The Scoring Formula

The total score for a concept is calculated as:

$$
TotalScore = Relevance - ParsimonyPenalty + BroadnessBonus
$$

#### 1. Relevance
Relevance represents the initial semantic fit and is computed as **either** embedding similarity **or** textual similarity, chosen per candidate rather than globally — not both simultaneously for the same candidate:

- A candidate resolved by `EmbeddingResolver` (`match_kind == LabelMatchKind.EMBEDDING`) gets embedding cosine similarity.
- Every other candidate — resolved via exact/partial/full-text matching — always gets textual similarity, whether or not `omop-graph[emb]` is installed.

The two scoring modes:

- **Embedding Similarity**: Cosine similarity between the input text embedding and the concept embedding. Only applies to candidates resolved via `EmbeddingResolver`, which requires `omop-graph[emb]` and a configured `KnowledgeGraphEmbeddingConfiguration` — see the [Knowledge Graph docs](../graph/kg.md#embedding-configuration), [Resolver Pipelines](resolvers.md), and the [omop-emb documentation](https://australiancancerdatanetwork.github.io/omop-emb/) for setup.
- **Textual Similarity**: A custom token-overlap score that heavily penalizes missing words from the user's query but allows for "extra" descriptive words in the OMOP concept name. Used for every candidate not resolved via embeddings.

#### 2. Parsimony: Distance Penalty
OMOP is a deep hierarchy. A concept that is 1 hop away from your search term is more likely to be correct than one found 5 hops away.

- **Formula**: $\alpha \times separation$
- We apply a penalty for every "hop" in the graph required to reach a standard concept.

#### 3. Broadness Bonus
In clinical coding, we often prefer a specific match, but when choosing between two equally relevant concepts, the "Broadness" bonus rewards concepts that have a well-defined place in the hierarchy.

- **Formula**: $\beta \times \ln(1 + AncestorCount)$
- `AncestorCount` is the number of ancestors of the concept in `concept_ancestor`. A concept with many ancestors sits deep in a well-populated hierarchy, so the bonus helps "tie-break" by favoring well-established standard concepts, and the log scale keeps very high counts from dominating.

### Implementation
Scoring is performed in a batch operation to minimize database overhead:

```python
from omop_graph.reasoning.scoring import score_standard_concepts

scored = score_standard_concepts(
    text="Hodgkin lymphoma",
    standard_concepts=candidates,
    kg=kg,
    nearest_concept_matches=nearest_matches,  # optional; from omop-emb embedding index
)
ranked = sorted(scored, key=lambda s: s.total_score, reverse=True)
```
