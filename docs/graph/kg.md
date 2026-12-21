# Knowledge Graph Facade

The `KnowledgeGraph` class is the primary interface for interacting with the OMOP Common Data Model (CDM) as a graph. It implements a **Virtual Knowledge Graph (VKG)** layer, providing a high-level, object-oriented facade over relational database tables.

## Rationale

While the OMOP CDM is stored in a Relational Database Management System (RDBMS), its vocabulary structure (concepts, relationships, and hierarchies) is inherently graph-based. However, querying these structures using standard SQL often requires complex joins and recursive logic that can be difficult to maintain and interpret.

`omop-graph` bridges this gap by:

* **Virtualization:** Operating directly on existing RDBMS tables without requiring a separate graph database (like Neo4j), ensuring compatibility with standard OHDSI deployments.
* **Information Retrieval:** Enabling sophisticated graph traversal (parents, children, ancestors) and semantic search which are critical for concept grounding and medical entity linking.
* **Abstraction:** Providing a deterministic framework for validating medical logic through a Pythonic API, hiding the underlying SQL complexity.

---

## Key Features

* **SQLAlchemy Integration:** Efficiently manages database sessions and executes optimized queries against the CDM.
* **Cached state:** A graph assumes that the vocabulary tables do not change while it lives. It reads the [relationship classification](edges.md) when it is created, and keeps the predicates, vocabularies, valid domains, descendant counts, scope sizes, concept counts, scope statistics and group statistics after their first use. Create a new graph after loading a vocabulary release.
* **Semantic Predicates:** Resolves standard OMOP relationship IDs into rich `Predicate` objects that understand hierarchy and directionality, and selects edges with an `EdgeFilter`. See [here for more information](edges.md)
* **Flexible Search:** Supports exact matches, fuzzy `ILIKE` searches, and full-text search (bag-of-words) across concept names and synonyms. See [documentation for more information](../reasoning/resolvers.md)
* **Graph Traversal:** Methods to retrieve `edges`, `relationships`, `parents`, `children`, `ancestors`, `descendants`, `roots`, `leaves` and `singletons`, the `Is a` `closure` and `entailed_relationships` described below, and `ohdsi_ancestry`.
* **Large inputs and results:** Methods that take concept_ids send them to the database as one parameter, so any number of ids works. `entities`, `roots`, `leaves`, `singletons` and `relationships` without subjects or objects read through a server-side cursor and return generators, so they never hold the whole table in memory.
* **Standardisation and Mappings:** `standardise` finds the standard concepts a concept stands for, `standardisation_groups` adds the role and relationship of each, and the companions (see [Standardisation groups](#standardisation-groups)), `mappings` lists the mappings of concepts with their vocabularies, and `cardinalities` counts the cardinality of relationships from the valid relationships of the same id.
* **Structural similarity and statistics:** Common ancestors, information content, pairwise similarity and counts, see [Capabilities](#capabilities).
* **Embeddings:** Nearest concepts, stored vectors and cosine similarity over `omop-emb`, which is optional - see [Embedding Configuration](#embedding-configuration) and the [installation instructions](../usage/installation.md#embedding-rag).

---

### Basic Usage

The `KnowledgeGraph` takes a factory of sessions on the OMOP CDM. `cdm_session_factory()` builds one for the configured database; to build it yourself, pass the pair from `create_engines()` to `omop_alchemy.cross_database.cdm_sessionmaker`. Its sessions send each table to the database hosting it, so the graph works the same when the vocabulary lives on its own server.

```python
from omop_graph.db.session import cdm_session_factory
from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.matches import LabelMatchKind

kg = KnowledgeGraph(cdm_session_factory())  # the configured cdm_db

# Lookup a concept by its label
matches = kg.concept_lookup("Atrial Fibrillation", match_kind=LabelMatchKind.EXACT)
if matches:
    print(f"ID: {matches[0].matched_concept_id}, Name: {matches[0].matched_concept_label}")

    # Traverse the hierarchy
    parents = kg.parents(matches[0].matched_concept_id)
    print(f"Parent IDs: {parents}")
```

---

### Capabilities

`KnowledgeGraph` holds construction and the relationship classification, and takes its methods from capability mixins in `omop_graph.graph.capabilities`. Each mixin builds on the ones it lists, and the oaklib adapter only translates CURIEs and oaklib types around these methods. The table is generated from the mixins.

{{ graph_capabilities() }}

* A scope is a `ConceptFilter` that decides which concepts a method reports or counts, see [Scopes](#scopes).
* `closure`, `entailed_relationships` and `all_entailed_relationships` take `standardise=True`, so that a non-standard concept stands in for the standard concepts it maps to. A stand-in reports the entailed relationships of the standard concepts for itself, and not the mappings. With both subjects and objects, the stand-ins apply to the subjects. A concept that maps to several standard concepts stands in for all of them, and what it reaches is the union of what each reaches. `standardise` lists the standard concepts.
* `entailed_relationships` entails the relationships that generalise and returns the others as stored, first.
* `search` ranks the matches of the kinds you give, on concept names and then, if asked, synonyms, with the concepts you name as identifiers first.

#### Scopes

Every `concept_filter` a method takes is a scope, a membership rule that decides which concepts are reported or counted.

* A scope decides membership and never truncates. The methods that truncate take a `limit` parameter of their own: `entities`, `roots`, `leaves`, `singletons`, `obsolete_concepts`, `concept_lookup` and `search`. With a `limit`, the enumerators return the concepts with the lowest ids, so the same ones come back on every run.
* A scope that sets `concept_ids` restricts what is reported to those ids. The ids are sent to the database as one parameter, so any number of them works.
* A scope only filters what is reported. A walk still continues from the concept_ids it excludes, such as a valid non-standard concept_id between two standard ones, as long as `through` selects them, see [Two Kinds of Ancestry](#two-kinds-of-ancestry). A relationship asserted to a concept_id is reported whatever the scope. In `entailed_relationships`, a requested object the scope excludes gets only the relationships asserted to it, and a warning lists it.
* The methods that describe the stored graph, `ohdsi_ancestry`, `relationships` and `entailed_relationships`, default to no scope. The methods that walk, enumerate or compare concepts, such as `closure`, `reach`, `parents`, `ancestors`, `entities`, `roots`, `all_entailed_relationships` and the similarity methods, default to `ACTIVE_CONCEPTS`, the active concepts of every vocabulary, so two codes of one vocabulary compare through their own hierarchy. The counts, statistics and lookups default to `ALL_CONCEPTS`. The [OAK adapter](../oaklib/interface.md) lists the active standard and classification concepts, `STANDARD_CONCEPTS`, since those are the classes of the ontology it presents. Pass `STANDARD_CONCEPTS` to any method to report as the OHDSI tables do.
* The start of a walk is given, so a scope does not test it. A start outside the scope, such as a concept_id of `ICD10CM` under `STANDARD_CONCEPTS`, usually reaches nothing that the scope selects either. Change the scope, change the start, or pass `standardise=True` where the method has it. The scores that count a concept_id in the scope, such as the information content, require the concept_id to fall into it. What a scope leaves out is logged at debug level, see [Logging](#logging).
* `omop_graph.graph.model.scope` has the constants and the helpers that derive one scope from another, which keep the restrictions the scope already has.

#### Unknown concepts

The methods that work out a property of the concepts you give them, `closure`, `parents`, `children`, `ancestors`, `descendants`, `ohdsi_ancestry`, `standardise`, `information_content`, the similarity methods and `concept_view`, raise `UnknownConceptError` when a concept does not exist. The error lists every missing id, and `missing_concepts` finds them beforehand. The queries that select rows by id, `relationships`, `edges` and `mappings`, return no rows for an id that does not exist. The oaklib adapter checks its CURIEs once, leaves out those that name no concept and logs them.

#### Logging

What a scope leaves out of `closure` and `ohdsi_ancestry`, and the empty results that have a reason, are logged at debug level under `omop_graph`. They are an edge filter that selects no classified relationship, start concepts without `concept_ancestor` rows when the table is read, and seeds of `find_common_parents` that map to no standard concept. Each message gives how many concepts and the first few ids. The CLI turns them on with `-vv`, and in Python `OmopGraphConfig.configure_logging(verbosity=2)` or the standard `logging.getLogger("omop_graph").setLevel(logging.DEBUG)` does.

#### Structural similarity

Structural similarity compares two concepts by their place in the `Is a` hierarchy, which the methods always follow and so take no edge filter. It is read by `reach` in its `closure_mode` (see [Two Kinds of Ancestry](#two-kinds-of-ancestry)), and counts each concept as its own ancestor and descendant. The scope decides which concepts are reported and counted. The scores that use the information content require the two concepts to fall into it, or be standardised. Embedding similarity, by contrast, compares their stored vectors, see [Embeddings](#embedding-configuration).

```python
similarity = kg.pairwise_similarity(afib_id, flutter_id)
similarity.ancestor_id, similarity.jaccard, similarity.phenodigm
```

* The most recent common ancestors come from the ancestor sets alone. Only they and the two concepts have their descendants counted, so the cost does not grow with the number of common ancestors.
* The information content of a concept is `-log2(descendants / concepts in scope)`, with the descendants found by `reach` in the `closure_mode` given. The counts are cached for the life of the graph, for each mode. Counting the descendants of a broad concept is slow the first time on a full Athena release when the walk is used, and a pair whose only common ancestor is broad takes about as long.
* With the default `closure_mode`, `TABLE`, the ancestry is read from `concept_ancestor`, so RxNorm ingredients have their ATC classes and two drugs have common ancestors. The table has no rows for a non-standard concept, so one has no ancestry, and `standardise=True` stands it in for its standard concepts. `closure_mode=WALK` gives the strict `Is a` meaning, and walks a non-standard concept through its own `Is a` edges.

#### Statistics

`concept_counts` counts concepts by vocabulary, domain and deprecation, `relationship_counts` the active relationships by id, and `synonym_counts` the synonyms. `relationship_counts_by` and `synonym_counts_by` count them by vocabulary or domain, and `group_statistics` joins both per group. `concept_counts`, `scope_statistics` and `group_statistics` keep their results for the life of the graph, while `relationship_counts` and `synonym_counts` count again on each call. The database counts them, and a scope that selects every concept counts the relationship table without joining the concepts. On a full Athena release the counts over every concept are quick, and counting by vocabulary or domain is slow for the first group, since it counts every group together.

---

### Two Kinds of Ancestry

The graph reads ancestry from two sources, and they differ:

| | Source | Holds |
|---|---|---|
| `ohdsi_ancestry`, `reach`, `parents`, `children`, `ancestors`, `descendants`, the similarity methods, `roots`, `leaves` and `singletons` with `closure_mode=TABLE`, the default, and the ancestor checks of [grounding](../reasoning/grounding.md) | OMOP's `concept_ancestor` table | The ancestry OHDSI builds, which holds more than `Is a`. Only standard and classification ancestors and standard descendants. Level 0 between two different concepts counts as ancestry. |
| `closure`, the methods above with `closure_mode=WALK`, `find_shortest_paths`, `find_standard_paths`, `entailed_relationships` and the OAK graphs | The edges an `EdgeFilter` selects, `Is a` and `Subsumes` for the methods with a fixed question | Strict `Is a` ancestors and descendants, including concepts that are not standard. The hierarchy is assumed acyclic, as it is in the OMOP vocabularies, and `closure` ends on a cycle without repeating a concept. |

One rule decides which source a method reads:

* `closure_mode` chooses the source, `TABLE` by default, on every method that asks a hierarchy question the table can also answer. `WALK` follows the edges.
* `edge_filter` chooses the edges and applies to `WALK` only. `None` means all edges.
* A method whose relationship is fixed (`parents`, `children`, `ancestors`, `descendants`, `reach` and the similarity methods) takes only `closure_mode`. `WALK` follows `Is a` going up and `Subsumes` going down.
* A method where you choose the relationship (`roots`, `leaves`, `singletons`) takes both. `TABLE` with an `edge_filter` is refused.
* `closure`, `find_shortest_paths`, `find_standard_paths`, `edges` and entailment take only an `EdgeFilter` and always walk, since the table has no edges or paths.

The table is read through omop-alchemy's `ancestry_select`. A concept is never reported as its own ancestor or descendant, except by `ohdsi_ancestry`, `get_potential_ancestor` and `get_potential_ancestors_batch` with `include_self=True`, which read the row from a concept to itself that only standard and classification concepts have. `max_levels=0` reads the rows at level 0 between different concepts, such as a branded drug under its clinical drug, and a walk of 0 edges reaches nothing.

`ancestry_page` reads one page of the ancestors or descendants of a concept with the total, through omop-alchemy's `ancestry_page`, ordered by the fewest levels of separation and then by concept. `concept_set_page` resolves a concept set expression of omop-alchemy `ConceptSetItem`s to one page of its members with the total, through omop-alchemy's `concept_set_page`. The members are `(expanded(included) - expanded(excluded)) | listed`, so an exclusion never removes a listed concept, which ATLAS does. Both apply `concept_filter` before paging and raise `UnknownConceptError` for a concept that does not exist.

The [OAK adapter](../oaklib/interface.md) reads the table for `ancestors` and `descendants` when no predicates are given, and calls `closure` with the edges of the predicates when they are.

OHDSI builds `concept_ancestor` from every relationship that the `relationship` table flags as defining ancestry. It follows only valid relationships between active concepts, and passes through a concept that is valid but not standard. It then adds the ATC classes of drugs with steps of its own. So besides `Is a` the table holds the drug product structure (`Has marketed form`, `Constitutes`), therapeutic links (`May be treated by`), SPL labels and panels. The `closure` walk with the default `through` follows the same rule for the `Is a` edges only, so a concept that is reachable only through a deprecated one is not reached.

Within the standard and classification concepts, every concept that the walk reaches from a standard concept is in the table, and the table has a little more, since it follows the other relationships that define ancestry. Under the default scope, which also selects non-standard concepts, the walk reaches some that the table lacks, so the two can differ slightly in some scopes. The table answers in a single query where the walk takes much longer for the broadest concepts, and specific concepts are fast in both.

`closure` always follows the edges of its edge filter, which is the strict `Is a` meaning that entailment and the OAK graphs use, since a graph needs the edges between the concepts it holds. It takes a `through` filter for the concepts between the start and the end, `ACTIVE_CONCEPTS` by default. A concept that `through` does not select can be reported, but the walk does not continue from it. `ConceptFilter()` continues from every concept, and `find_shortest_paths` and `find_standard_paths` take a `through` too. Use `ohdsi_ancestry` for the OHDSI meaning, and for the levels of separation, `min_levels_of_separation` and `max_levels_of_separation`, which `closure` does not return. For example Metformin has no `Is a` ancestors but several ancestors in `concept_ancestor`, ATC classes such as "Biguanides". `closure` walks one query for a whole batch of concepts, and takes an `EdgeFilter` to follow other relationships:

```python
from omop_graph.graph.model.edges import SUBSUMES_FILTER, ClosureMode

# strict Is a ancestors
kg.closure([concept_id])[concept_id]
# strict Is a descendants
kg.closure([concept_id], SUBSUMES_FILTER)[concept_id]
# the ancestors read from the table, or walked as Is a
kg.ancestors(concept_id)
kg.ancestors(concept_id, closure_mode=ClosureMode.WALK)
# OHDSI ancestors with their levels
kg.ohdsi_ancestry([concept_id])[concept_id]
```

`closure` reads a relationship row as `subject -relationship-> object`, always from the first concept to the second, so the edge filter alone decides the direction. OMOP stores every fact twice, as a relationship and its reverse. Take A (`Malignant neoplasm of lung`) and B (`Neoplasm of lung`). They are stored as `A -Is a-> B` and `B -Subsumes-> A`. `IS_A_FILTER` follows `Is a` and reaches the ancestors of A, and `SUBSUMES_FILTER` follows `Subsumes` and reaches the descendants of B. The classification labels each Hierarchy relationship `up` when its arrows point to the parent and `down` when they point to the child, and the two filters are built from it. A relationship that is not in a hierarchy, such as `Has finding site`, has no direction, and `closure` follows exactly the relationships the filter selects. `max_levels` stops the walk after that many edges. The table is read by the fewest levels of separation.

`parents`, `children`, `ancestors` and `descendants` are calls of `reach` for one concept, for one level or all. They read the table by default and take `closure_mode=ClosureMode.WALK` for the strict `Is a` hierarchy. They take a `concept_filter`, which only filters what they report. The start is not tested against it.

A concept that is not standard has no rows in `concept_ancestor`, so its ancestry is empty in `TABLE` mode. Pass `standardise=True` on `closure`, `reach` and the methods above to read what its replacement has. A non-standard concept, such as an ICD10CM code, has `Is a` ancestors in its own vocabulary, but none in `concept_ancestor` or in the standard hierarchy. `kg.standardise([concept_id])` maps it to the standard concepts at the end of its identity edges such as `Maps to`, which can be several. `kg.standard_concept` returns the one standard concept, and raises when there are several. A classification concept with a `Maps to` stands for its target in the same way, as an ATC class stands for its ingredient. Only a standard concept is a valid target. `standardise=True` compares the standard concepts that codes map to, not the codes themselves, so a parent and its child that map to the same standard concept, such as ICD10CM E11 and E11.9, score 1.0.

---

### Embedding Configuration

To enable semantic similarity and RAG-based retrieval, pass a `KnowledgeGraphEmbeddingConfiguration` when initialising the graph. This requires the optional `omop-emb` package, see the [installation guide](../usage/installation.md#embedding-rag).

!!! info "omop-emb documentation"
    `omop-emb` manages all embedding storage, backends, and retrieval. Full documentation, including backend setup, CLI reference, FAISS sidecar, and configuration, is available at [australiancancerdatanetwork.github.io/omop-emb](https://australiancancerdatanetwork.github.io/omop-emb/).

`KnowledgeGraphEmbeddingConfiguration` is a complete configuration: `backend` (an already-constructed `omop_emb.EmbeddingBackend`) and `resolved_model` (an `oa_configurator.ResolvedModel`) are both required fields, not Optional. omop-graph never resolves either itself: the caller (the actual CLI/entry-point boundary, e.g. omop-spires) resolves the vector store and the model, builds the backend, and passes both in here. `model_name`/`provider_type` are plain properties reading straight off `resolved_model` (`.model`/`.provider.provider`); there's nothing to pass for them separately.

```python
from oa_configurator import Resolver
from omop_emb.backends import open_vector_store_writer
from omop_graph.db.session import cdm_session_factory
from omop_graph.graph.kg import KnowledgeGraph, KnowledgeGraphEmbeddingConfiguration
from omop_emb.config import MetricType

resolver = Resolver.from_active_config()
resolved_vector_store = resolver.resolve_vector_store(
    "vector_store"
)  # a [vector_stores.*] entry name
resolved_model = resolver.resolve_model("embedding-model")  # a [models.*] entry name
backend = open_vector_store_writer(resolved_vector_store)

emb_config = KnowledgeGraphEmbeddingConfiguration(
    metric_type=MetricType.COSINE,
    backend=backend,
    resolved_model=resolved_model,
    # write defaults to False
)
kg = KnowledgeGraph(cdm_session_factory(), emb_config=emb_config)
```

See [omop-llm: Asymmetric Embeddings](https://AustralianCancerDataNetwork.github.io/omop-llm/usage/asymmetric-embeddings/) and [oa-configurator: `[models.<name>]`](https://AustralianCancerDataNetwork.github.io/OA_Configurator/config-reference/#modelsname) for how a model (provider, connection details, embedding dimension, and asymmetric-prefix configuration) gets registered under a name in the first place, and [oa-configurator: `[vector_stores.<name>]`](https://AustralianCancerDataNetwork.github.io/OA_Configurator/config-reference/#vector_storesname) for the storage backend side.

#### Read-only vs write-capable

`write=False` (the default) gives a read-only interface over already-computed embeddings, including the case where the caller supplies an already-computed `query_embedding` directly (see `annotate_text(query_embedding=...)`), so the KG never needs to call a model at all. Set `write=True` to enable generating and persisting embeddings on demand, using the same required `resolved_model`.

```python
emb_config = KnowledgeGraphEmbeddingConfiguration(
    metric_type=MetricType.COSINE,
    backend=backend,
    resolved_model=resolved_model,
    write=True,
)
kg = KnowledgeGraph(cdm_session_factory(), emb_config=emb_config)
```

`faiss_cache_dir` (optional `str`) is read-only-path-only: a directory to cache FAISS index files, passed straight through to `EmbeddingReaderInterface`.

#### What the graph offers

Embeddings are optional, and every method that needs them raises a typed error instead of returning `None`. All errors derive from `EmbeddingError`, in `omop_graph.graph.capabilities.embeddings`.

| Error | Raised when |
| --- | --- |
| `MissingExtensionError` | `omop-emb` is not installed. It is also an `ImportError`. |
| `EmbeddingsNotConfiguredError` | The graph has no `emb_config`. |
| `EmbeddingWriterRequiredError` | The method embeds text or computes embeddings, and the configuration is read-only. |
| `EmbeddingBackendNotWritableError` | The configuration has `write=True`, and the backend cannot write embeddings. |
| `EmbeddingModelNotRegisteredError` | The configured model is not registered in the vector store. |
| `MissingEmbeddingError` | `embedding_similarity` is asked for a concept with no stored vector. |

Code that degrades gracefully asks first: `kg.has_embeddings` is true when `omop-emb` is installed and a configuration is set, and `kg.can_embed_text` when the configuration can also write.

```python
matches = kg.nearest_concepts(vector, concept_filter=ConceptFilter(domains=("Condition",)), k=10)
matches = kg.nearest_concepts(concept_id)  # through its stored vector
matches = kg.nearest_concepts("kidney cancer")  # needs write=True
kg.embedding_similarity(concept_a, concept_b)  # cosine of the stored vectors
```

Vector search returns standard concepts when the scope requires them. It cannot return classification concepts, so `include_classification` has no effect on it.

#### Concepts the CDM lacks

The vector store and the CDM are separate databases, so the store can hold vectors for concepts the CDM has no row for, for example a vocabulary that was embedded but never installed at your site. Such a concept is of no use to the graph, since nothing else can be read about it.

`nearest_concepts` therefore leaves them out by default (`cdm_concepts_only=True`), and does so before choosing the nearest `k`. Without that, they would take places among the `k` nearest and be dropped afterwards, so a search could return fewer than `k` matches, or none, while real matches exist.

The first search builds the list of stored concepts the CDM lacks, once per graph. It takes seconds for a store of millions of concepts. If there are any, the graph logs a warning with their number, and a DuckDB store with an HNSW index then scans every vector instead of using the index. Pass `cdm_concepts_only=False` to search the whole store, or when the `concept_filter` already names concepts of the CDM, as similarity scoring does. A change to the CDM after that is only picked up by a new graph, or by `kg.emb.refresh_cdm_scope()`.

#### Fallback embedding calculation

When some concepts in the OMOP DB have not been pre-indexed, similarity scoring will silently skip them. Setting `compute_missing_embeddings=True` instructs grounding to compute and persist the embeddings of any missing concepts before it scores them. `embedding_similarity` never writes, and raises `MissingEmbeddingError` for a concept without a vector. `embed_concepts` is the explicit write.

!!! warning
    `compute_missing_embeddings=True` requires `write=True`. This is validated at construction and raises `ValueError` immediately if `write` is `False`.

```python
emb_config = KnowledgeGraphEmbeddingConfiguration(
    metric_type=MetricType.COSINE,
    backend=backend,
    resolved_model=resolved_model,
    write=True,
    compute_missing_embeddings=True,
)
kg = KnowledgeGraph(cdm_session_factory(), emb_config=emb_config)
```

| `compute_missing_embeddings` | `write` | Behaviour |
|---|---|---|
| `True` | `False` | `ValueError` at construction as it is invalid combination |
| `False` | any | Log at INFO and skip missing concepts in scoring |
| `True` | `True` | Compute embeddings, persist to DB, then score |

### Standardisation groups

`standardisation_groups` returns, for each concept, a `StandardisationGroup` of `GroupEntry` rows, each with the concept reached, the relationship that reached it and its `GroupRole`:

| Role | Concept |
|---|---|
| `TARGET` | the end of a `Maps to` that is standard, or the concept itself when it is standard |
| `FALLBACK` | the standard end of another edge of the filter, such as `Concept replaced by`, only when there is no target |
| `COMPANION` | the end of a companion of `Maps to`, such as `Maps to value` (see [Classification of Edges](edges.md)) |

```python
group = kg.standardisation_groups([4310250])[4310250]  # SNOMED Ex-smoker
group.targets  # (903651, 1340204), what standardise returns
group.companions  # (GroupEntry(COMPANION, 903657, 'Maps to value'),), Cigarette smoker
```

* A companion is never a target. A target says what the source is, and a companion says something about it.
* Companions are listed next to the targets and never paired with one, because OMOP stores each as its own edge from the source. A source with several targets and a companion does not say which target the companion goes with.
* The companions are read with the validity, date and domain conditions of the `EdgeFilter`, and only when it follows `Maps to`. With `within_domain=True` a target or companion in another domain is left out, so a source that maps to several concepts can keep only some of them.
* A concept with a companion and no target has a group without standard concepts, and `standardise` returns nothing for it.
* `companions` reads the companions alone.
* `mappings` and `cardinalities` take a `concept_filter`. An edge is listed, or counted in the cardinality, only when the filter selects both of its concepts. Without one every stored edge counts.
