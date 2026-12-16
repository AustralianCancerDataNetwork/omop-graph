# OAK Lib Interface

The `omop-graph` library provides an adapter for the [Ontology Access Kit (OAK)](https://incatools.github.io/ontology-access-kit/introduction.html). This allows researchers to interact with an OMOP CDM database using the same standardized Pythonic interface used for OBO, OWL, and other semantic web formats.

---

## Overview

The OAK implementation translates OMOP-specific concepts (Domains, Vocabularies, and concept_ids) into the standardized **CURIE** (Compact URI) format and implements the OAK interfaces for labels and metadata, relationships and entailment, graph traversal, mappings, searching, and text annotation. The adapter only reads: vocabularies are loaded with `omop-alchemy`, and embeddings with `omop-emb`.

### Terms
* `concept_id` is the identifier the OMOP CDM gives a concept. It is unique.
* `concept_code` is the identifier the vocabulary itself uses for a concept, such as `E11.9` in `ICD10CM`. The OMOP CDM does not keep it unique within a `vocabulary_id`.
* A `vocabulary_id:concept_code`, such as `SNOMED:44054006`, names a concept_id through its concept_code.

### Compliance Status
The adapter implements the oaklib interfaces below and raises `OMOPUnsupportedError`, with the reason, for the methods that have no OMOP meaning. These tables are generated from the code, and a test reads the oaklib sources and checks that every method that raises `NotImplementedError` in an implemented interface is implemented, listed here, or guarded by a check the adapter always passes.

{{ oaklib_compliance() }}

A method of an interface that is not implemented, such as `dump`, raises `OMOPUnsupportedError` with the reason of its interface. Each of them could be added as a feature later, and `DumperInterface` is the one with a use.

---

## Core Components

!!! info
    
    The components are found in `omop_graph.oaklib_interface`

### `OMOPAlchemyImplementation` 
The primary adapter class that inherits from multiple OAK interfaces:

* **`BasicOntologyInterface`**: Labels (also in other languages), aliases, ontologies, deprecation and replacements, relationships, and the roots, leaves and singletons of the hierarchy.
* **`MappingProviderInterface`**: SSSOM mappings from the identity and mapping relationships, see [Mappings](#mappings).
* **`OboGraphInterface`**: Nodes, `ancestors`, `descendants`, graphs and paths, see [Walking the hierarchy](#walking-the-hierarchy).
* **`RelationGraphInterface`**: Relationships that follow from the stored ones through the `Is a` hierarchy, see [Entailed relationships](#entailed-relationships).
* **`SearchInterface`**: Term-based searching across labels, synonyms and identifiers, see [Searching and Traversal](#searching-and-traversal).
* **`SemanticSimilarityInterface`**: Common ancestors, information content and pairwise similarity from the `Is a` hierarchy, see [Similarity and embeddings](#similarity-and-embeddings).
* **`EmbeddingProviderInterface`**: The closure models, and the stored `omop-emb` model when the graph has an embedding configuration.
* **`SkosInterface`**: The concepts as a SKOS vocabulary, see [SKOS](#skos).
* **`SubsetterInterface`**: `gap_fill_relationships` and `extract_gap_filled_graph` over the entailed relationships.
* **`SummaryStatisticsInterface`**: Counts of concepts, edges and synonyms, see [Summary statistics](#summary-statistics).
* **`TextAnnotatorInterface`**: Grounds raw text to concept_ids with the [grounding pipeline](../reasoning/grounding.md), see [Text Annotation](#text-annotation-grounding).

### Identifiers
| What | CURIE |
| --- | --- |
| A concept | `OMOP:<concept_id>`, for example `OMOP:313217`. A `vocabulary_id:concept_code`, such as `SNOMED:49436004`, is accepted as input. |
| `Is a` | `rdfs:subClassOf` |
| Any other relationship | `OMOP_REL:<relationship_id>`, percent-encoded, for example `OMOP_REL:Has%20finding%20site` |
| An ontology | `OMOP:<vocabulary_concept_id>`, one for each vocabulary |
| A category | `OMOP:<domain_concept_id>`, the domain of the concept |

* A relationship is shown from the child to the parent: for hierarchy relationships only the upward direction (`Is a`) is listed, and the children of a concept are the subjects of the relationships into it. The downward direction (`Subsumes`) can be asked for by name.
* A vocabulary_id that is not a valid CURIE prefix, such as `Nebraska Lexicon`, is written `Nebraska_Lexicon` in CURIEs, and either spelling is accepted as input, including in `id_prefixes`.
* A concept_code is percent-encoded in a CURIE, so the concept_code `[iU]/L` of the `UCUM` vocabulary_id is `UCUM:%5BiU%5D%2FL`.
* A `vocabulary_id:concept_code` names the valid concept_id when only one has that concept_code. When several do, it names none and a warning lists their `OMOP:<concept_id>` CURIEs, which are always unambiguous.
* A CURIE that names no concept is left out of the result instead of raising, and one info message names them. A predicate that names no OMOP relationship matches nothing and is named once, in a debug message when it is another ontology's, such as `BFO:0000050`, and in a warning when it has the `OMOP_REL` prefix, since it is then probably a typo.
* `prefix_map` holds the oaklib defaults, `OMOP` and `OMOP_REL`. A vocabulary has no URI, since its name does not say whether it means what a registry prefix of the same name means, as `JAX` does not. Its CURIEs such as `LOINC:94762-2` are still valid, and `curie_to_uri` returns `None` for them.
* `entities`, `roots`, `leafs` and `singletons` list active standard and classification concepts, and the walks report them. In OHDSI the standard concept carries the meaning and a non-standard concept is an alias that maps to it, so the adapter presents the concepts that carry meaning as its classes and exposes `Maps to` as a close match. Which concepts you start from is your choice, and a start outside this scope, such as a concept of `ICD10CM`, usually gives nothing. Pass `concept_filter=ConceptFilter(...)` to the constructor to change the scope, or `standardise=True` to stand it in for its standard concepts.
* `roots`, `leafs` and `singletons` take the parents and children from the predicates you name. If no concept has an edge for a predicate, such as `BFO:0000050` (part of), then no concept has a parent through it, so every concept is a root.
* An empty `subjects`, `objects` or `predicates` selects nothing, also in the walks, and only `None` selects everything. `None` means `rdfs:subClassOf` in the walks.
* `entities(filter_obsoletes=False)` lists the concepts of `entities()` and the deprecated concepts of the filter's vocabularies and domains, whatever their standardness. The deprecated ones are what `obsoletes` yields. With an explicit `concept_filter` argument, the filter is used as given and `filter_obsoletes` does not apply. `limit` keeps the first entities, concepts in the order of their ids.

### Entailed relationships
Entailed relationships are the ones that follow from the stored ones through the `Is a` hierarchy. A stored relationship is carried in two directions:

* The object moves up. Lung cancer `Has finding site` Lung also gives Lung cancer `Has finding site` Thoracic organ, since Lung `Is a` Thoracic organ.
* The subject moves down. Small cell lung cancer `Is a` Lung cancer, so it also has the finding site Lung, and Thoracic organ.

| Stored | Entailed |
| --- | --- |
| Lung cancer `Has finding site` Lung | Lung cancer `Has finding site` Thoracic organ |
| Lung `Is a` Thoracic organ | Small cell lung cancer `Has finding site` Lung |
| Small cell lung cancer `Is a` Lung cancer | Small cell lung cancer `Has finding site` Thoracic organ |
| Lung cancer `Is a` Cancer | Lung cancer `Is a` Disease |
| Cancer `Is a` Disease | |

Only some relationships are carried along, see [Generalising Relationships](../graph/edges.md#generalising-relationships):

* Carried along: `Is a`, and relationships such as `Has finding site`, `Has method` and `May treat`.
* Reported as stored only: the reverse of those (`Finding site of`), mappings and lineage (`Maps to`, `Concept replaced by`), `Subsumes`, and any relationship the data could not decide.

How the entailment is implemented:

* oaklib has largely subsumed `RelationGraphInterface` into `BasicOntologyInterface`, so the entailment is implemented on `OMOPBasicOntologyInterface` as `relationships(include_entailed=True)`. The `RelationGraphInterface` methods wrap it.
* oaklib applies this to every relationship. The adapter applies it only to those that generalise. The other relation graph rules have nothing to act on here, since OMOP has no relationship hierarchy, declares no transitive relationships and stores both directions of each.
* Only `Is a` between active concepts is followed, not the other ancestry in `concept_ancestor` such as ATC or SPL classes, which `kg.ohdsi_ancestry` reads.
* Only concepts within the adapter's `concept_filter` are reported as entailed objects, and for incoming relationships as entailed subjects, though the walk passes through the other active concepts.
* For a concept near the top of a hierarchy the incoming direction returns very many relationships, since each subtype below it is a subject.

### Walking the hierarchy
`ancestors`, `descendants` and the graphs built on them take one query for all start concepts. With predicates they follow the edges of those predicates, so `[rdfs:subClassOf]` follows the `Is a` edges alone. Without predicates, `ancestors` and `descendants` read the ancestors and descendants in the adapter's `closure_mode`. With the default, `TABLE`, they read `concept_ancestor`, which also holds the drug product structure, the ATC classes and the other relationships that define ancestry, and has no rows for a non-standard concept. A drug with ancestors in `concept_ancestor` but no `Is a` edge has them without predicates and none with `[subClassOf]`. `OMOPAlchemyImplementation(closure_mode=ClosureMode.WALK)` follows the `Is a` edges without predicates instead. The graphs always follow edges, and the `Is a` edges without predicates. oaklib follows every predicate when none are given, but over all OMOP relationships a walk reaches most of the vocabulary within a few hops.

A row of `concept_relationship` reads `subject -relationship-> object`, and OMOP stores every fact twice, as a relationship and its reverse. `rdfs:subClassOf` is `Is a`, and the reverse of `Is a` is `Subsumes`. In oaklib, `ancestors` follows a predicate outgoing from the start and `descendants` follows it incoming to the start. The graph reads rows left to right only, so `descendants` replaces each relationship by its reverse and reads that. With A, Malignant neoplasm of lung, and B, Neoplasm of lung, stored as `A -Is a-> B` and `B -Subsumes-> A`:

1. `ancestors(A, [subClassOf])` reads `A -Is a-> B` and returns B.
2. `descendants(B, [subClassOf])` uses the reverse relationship and reads `B -Subsumes-> A`, so it returns A.
3. `ancestors(B, [Subsumes])` would return the children of B, and is refused.
4. `descendants(A, [Subsumes])` would read `Is a` and return the parents of A, and is refused.

The refusal is a `ValueError` that names the predicate to pass instead. It applies to a relationship in a hierarchy, which has a direction, and also with `method=ENTAILMENT` and in the graph methods. A relationship that is not in a hierarchy is accepted both ways, and `descendants` follows its reverse. With S, Lung structure, `descendants(S, [Has finding site])` reads `Finding site of` and returns the conditions that have S as their site.

```python
adapter.ancestors("OMOP:258369", reflexive=False)
adapter.ancestors("OMOP:258369", predicates=["rdfs:subClassOf", "OMOP_REL:Has%20finding%20site"])
```

* `ancestors` and `descendants` report only concepts within the adapter's `concept_filter`, though a walk passes through the other active concepts. `ancestor_graph` and `descendant_graph` keep every concept on the walk so the graph stays connected.
* A walk follows only edges between active concepts, as OHDSI does when it builds `concept_ancestor`. A deprecated concept has no `ancestors` or `descendants` of its own and is never on a walk, so look up its replacement first or use `standardise=True`.
* A non-standard concept is outside the adapter's concepts, so its `ancestors` are empty with `reflexive=False`. With `OMOPAlchemyImplementation(standardise=True)` it stands in for the standard concepts it maps to, which can be several: its walks include those concepts and their ancestors, and its entailed relationships are theirs that generalise, reported for the concept itself. Mappings and lineage of the standard concepts are not lent to it, and `standardise` applies likewise to the similarity methods, while `hierarchical_parents` stays literal. This is off by default because the result holds concepts that no stored edge connects to the concept.
* `hierarchical_parents` is one `Is a` step and `ancestors` follows `Is a` to the top. A parent outside the adapter's `concept_filter` is replaced by its own parents, repeatedly, so climbing the parents reaches the `Is a` ancestors, which are the `ancestors` of a standard concept less what only `concept_ancestor` holds, such as cohort and drug ancestry. The ancestors of `concept_ancestor` within one level, which include level 0, such as a branded drug under its clinical drug, and hold classification and cohort ancestry too, are `kg.parents`. The children of a concept are `relationships(objects=[...], predicates=["rdfs:subClassOf"])`.
* What the scope leaves out of a walk, what the hop of `hierarchical_parents` replaces, and a predicate that `descendants` cannot reverse are logged at debug level, see [Logging](../graph/kg.md#logging).
* `paths` finds shortest paths only, and `shortest=False` raises `OMOPUnsupportedError`.
* `nodes`, `edges` and `as_obograph` enumerate the whole graph and are unbounded on a full vocabulary. `edges` lists only the relationships between the concepts that `nodes` lists, so a relationship to a deprecated concept is left out.
* `descendants` of a concept near the top of a hierarchy return very many concepts.

### Mappings
`sssom_mappings` serves the OMOP mappings as SSSOM, with the looked up concept as the subject. Both ends are named as their vocabulary names them, such as `ICD10CM:E11.9` and `SNOMED:44054006`, so `runoak normalize` and `runoak mappings -M` find the vocabulary by the prefix. A concept_code that several concept_ids share is named by the `OMOP:<concept_id>` CURIE instead, which is always unambiguous. Both forms are accepted wherever a concept is given. The cross-reference of a concept, `oio:hasDbXref`, is the exception: its subject is always the `OMOP` CURIE, since its object is already the `vocabulary_id:concept_code`. In one call a concept can be `ICD10CM:C301` on its mappings and `OMOP:301` on its cross-reference.

| OMOP relationship | SSSOM predicate |
| --- | --- |
| Identity, exact equivalence (`SNOMED - LOINC eq`, the relationships OMOP tags as equivalent) | `skos:exactMatch` when one to one over all of them, otherwise `skos:closeMatch` |
| Identity, near equivalence (`Maps to`, `Mapped from`, `Has standard brand`) | `skos:closeMatch` |
| Association, mapping (`ICDO - SNOMED`) | `skos:relatedMatch` |
| Concept `vocabulary_id` and `concept_code` | `oio:hasDbXref` |

* `Maps to` is a close match even when it is one to one. It says which standard concept stands for the non-standard concept, and that concept is often broader or narrower than it.
* Version lineage such as `Concept replaced by` is not a mapping, and neither is a concept mapped to itself or the value family such as `Maps to value`, which only completes a `Maps to`.
* `skos:exactMatch` is transitive, so a concept exact to two concepts would make them exact to each other. An exact equivalence is therefore `skos:exactMatch` only when its subject has one object and its object one subject over all the exact equivalence relationships together, each pair counted once. RxNorm 40160975 has `RxNorm - SNOMED eq` and `RxNorm - VAProd eq`, one to one under each, so both are `skos:closeMatch`.
* Every mapping states its `mapping_cardinality`, `1:1`, `1:n`, `n:1` or `n:n`, and its `cardinality_scope` is `predicate_id`: it is counted over the valid mappings written with the same SKOS predicate, each pair once. The `skos:closeMatch` of a concept are its near equivalences and its exact equivalences that are not one to one. The counts come from the connected database, so on a subset of the CDM they are relative to the rows that subset holds. Written to a file, sssom moves the scope to the header, since every mapping has the same one.
* Each mapping is labelled with the names of its two concepts, so `runoak normalize` prints them. A cross-reference is labelled with the concept only, since its object is a `vocabulary_id:concept_code`.
* OMOP stores each pair in both directions, so a standard concept has a mapping to every source concept that maps to it. Without concepts, `sssom_mappings` lists both directions of each pair.
* The justification is `semapv:UnspecifiedMatching`, since OMOP does not record how a mapping was made. The date is when the relationship became valid, and is left out when it is Athena's placeholder `1970-01-01`. The comment names the OMOP relationship. The `subject_source` and `object_source` are the CURIEs of the vocabulary concepts of the two vocabularies, as `ontologies` lists them.
* A `source` or a concept_code CURIE can use a vocabulary_id that is not a valid CURIE prefix, such as `Nebraska Lexicon`. In a CURIE it is written `Nebraska_Lexicon`. Either spelling, or the CURIE of the vocabulary concept, is accepted as a `source`.
* The cross-reference is a mapping only, so it is not in `entity_alias_map`. It can be looked up from the concept or from `vocabulary_id:concept_code`.
* Mappings are not limited to the adapter's `concept_filter`.
* `get_transitive_mappings_by_curie` follows `Maps to` from a non-standard concept to the standard concepts it maps to, as `skos:closeMatch`, and a standard concept has none. OMOP maps many concepts to one and stores each mapping in both directions, so following them both ways would join every concept that shares a target, and the result would be most of a vocabulary. `get_mapping_clusters` is unsupported since it would load about 20 million mappings.

### SKOS
`broader` and `narrower` are the `Is a` parents and children, and `exact` and `related` are the targets of the `skos:exactMatch` and `skos:relatedMatch` mappings of [Mappings](#mappings). `concepts` lists the entities of the adapter.

* The interface has no method for close matches, and `Maps to` is a close match, so `exact` does not return the standard concept of a non-standard concept. Use `sssom_mappings` or `get_transitive_mappings_by_curie` for that.
* `broader` replaces a parent outside the adapter's `concept_filter` by its own parents, as `hierarchical_parents` does, and `narrower` replaces a child outside it by its own children, so `narrower` is the inverse of `broader`.
* `exact` and `related` name the other end in one of two ways:
  * `vocabulary_id:concept_code` (e.g. `LOINC:C318`), when it names the `concept_id` of the other end. It does so in two cases:
    * The other end is the only `concept_id` with that `vocabulary_id` and `concept_code`.
    * The other end is the only valid `concept_id` with that `vocabulary_id` and `concept_code`.
  * `OMOP:<concept_id>`, when `vocabulary_id:concept_code` would not name the `concept_id` of the other end. This happens in two cases:
    * No `concept_id` with that `vocabulary_id` and `concept_code` is valid, or several are.
    * The other end is retired and another `concept_id` with them is valid.
* `broader`, `narrower` and `concepts` always give `OMOP:<concept_id>`.
* `Is a` is the closest relationship to `skos:broader` in OMOP, but it is a subclass relationship, which `skos:broader` does not require.

### Similarity and embeddings
The similarity methods wrap [the graph's](../graph/kg.md#structural-similarity), and follow `rdfs:subClassOf` only, so a `predicates` argument must be empty or name it. Information content is computed from the hierarchy, so scores cannot be loaded or set.

* `embedding_models()` lists the oaklib `closure` and `closure_ic` models, built from the ancestry, and the model of the graph's embedding configuration when it has one. That stored model is `default_embedding_model`, and otherwise the default is oaklib's `closure` model.
* The stored model serves `entity_embeddings`, `embedding_similarity` and the nearest searches through the vector index of `omop-emb`. Embedding a text, and so `nearest_entities_to_text`, needs `write=True`, and raises `EmbeddingWriterRequiredError` otherwise.
* The closure models are not searched without `candidates`, since that would compare against every concept. They cannot embed a text, so `text_embedding` and `nearest_entities_to_text` raise `OMOPUnsupportedError` for them, and for a graph with no embedding store. A model that `embedding_models()` does not list raises it too.
* `owl:Thing` has an information content of 0.0 and is its own only ancestor.

### Summary statistics
The counts come from the database, where oaklib's default would read every concept and relationship.

* The counts describe the adapter's view. Concepts are those of the adapter's `concept_filter` and its deprecated concepts. Edges are the active ones of the exposed relationships whose subject is in the adapter's vocabularies and domains. Synonyms are those of the concepts counted, and the distinct names are counted over them.
* Groups are made by `omop:vocabulary` or `omop:domain`. Branches below roots and entailed edges are not counted, and raise `ValueError`.
* On a full Athena release the whole count is quick, and the first group by vocabulary or domain is slow, since every group is counted in one pass and kept.

### Resource Management
The adapter resolves its database through oa-configurator; there is no URL-based construction.

* **`OMOPOntologyResource`**: The oaklib resource for the `omop` scheme. Its `slug` names a `[databases.*]` entry; no slug resolves `OmopGraphConfig.cdm_db`.
* **`resolved=`**: Pass an already-resolved `ResolvedCDMDatabase` to build the engines from it directly. A separate `vocab_connection` produces a second, vocabulary-only engine.
* **`kg=`**: Pass an existing `KnowledgeGraph` to use its engines as-is.

---

## Usage Examples

### Initializing the Adapter
Select the adapter through oaklib with an oa-configurator database name:

```python
from oaklib import get_adapter

# Named [databases.*] entry
adapter = get_adapter("omop:cdm_db")

# Or OmopGraphConfig.cdm_db
adapter = get_adapter("omop:")

# Use standard OAK methods
label = adapter.label("OMOP:44819488")
print(f"Label: {label}")
```

Or construct it from an already-resolved database:

```python
from omop_graph.db.session import resolve_cdm_database
from omop_graph.oaklib_interface.omop_implementation import OMOPAlchemyImplementation

adapter = OMOPAlchemyImplementation(resolved=resolve_cdm_database("cdm_db"))
```

The constructor also takes an existing `KnowledgeGraph` as `kg`, a `concept_filter` for the concepts the adapter lists, and `standardise` (see [Walking the hierarchy](#walking-the-hierarchy)).

### Searching and Traversal
Since the adapter implements the `SearchInterface`, you can perform standardized searches:

```python
# Search for concepts matching a term
for curie in adapter.basic_search("Atrial Fibrillation"):
    print(f"Found: {curie}")

# Direct parents (returns CURIEs)
for parent in adapter.hierarchical_parents("OMOP:313217"):
    print(f"Parent CURIE: {parent}")
```

`basic_search` returns the best matches first and honours `limit`:

* Labels are always searched, aliases with the `ALIAS` property, and identifiers (an `OMOP` CURIE or `vocabulary_id:concept_code`) with `IDENTIFIER` or `MAPPED_IDENTIFIER`.
* The order is identifier, exact label, labels starting with the term (`STARTS_WITH` syntax or `is_partial`), then labels containing it (`is_partial`), then full-text matches (`is_fuzzy`, only where the database has the index). Within a kind, standard and active concepts come first.
* Matching is case-insensitive, and `%`, `_` and `\` in the term match themselves. Deprecated concepts are left out unless `include_obsoletes_in_results` is set.
* The adapter's `concept_filter` narrows the vocabularies and domains searched, but not standardness.
* `categories`, `cursor`, `is_complete` and the `REPLACEMENT_IDENTIFIER` and `COMMENT` properties have no effect. An info message names the ones that were set.
* Regular expression, SQL and Lucene syntax raise `ValueError` when the method is called.

### Text Annotation (Grounding)
The whole text is grounded as one term, which requires to set `matches_whole_text=True`. Spans within a longer text are not annotated, and a configuration without `matches_whole_text` (including no configuration) raises `OMOPUnsupportedError`. A parent, vocabulary or domain that does not exist raises `ValueError` when the method is called, not when the result is read.

```python
from oaklib.datamodels.text_annotator import TextAnnotationConfiguration

config = TextAnnotationConfiguration(matches_whole_text=True, limit=5)

for annotation in adapter.annotate_text("atrial fibrillation", configuration=config):
    print(f"Match: {annotation.object_label} ({annotation.object_id})")
```

* Each annotation is one standard concept the text means, best first. An annotation cannot say which concepts belong together, so SNOMED "Ex-smoker" (4310250) yields "History of event" and "Currently doesn't use tobacco or its derivatives" as two annotations, and the value "Cigarette smoker" of its `Maps to value` not at all. `ground_term` returns the groups with their roles, companions, fallbacks and scores, see [Groups](../reasoning/grounding.md#groups).
* `confidence` is not set, since grounding scores are not on the 0 to 1 scale it requires.
* `annotate_text` yields nothing when the text does not ground, as a sentence such as `"patient has cancer"` usually does not.
* `limit` caps the number of annotations, and `token_exclusion_list` drops tokens from the text before grounding.
* `sources`, `categories`, `model` and `include_aliases` have no effect. An info message names the ones that were set.

---
