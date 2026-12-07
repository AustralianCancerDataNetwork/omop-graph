"""The basic ontology interface over the OMOP knowledge graph."""

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from functools import cached_property
from itertools import islice
from typing import ClassVar, overload

from oaklib.datamodels.vocabulary import (
    DEPRECATED_PREDICATE,
    HAS_DBXREF,
    HAS_EXACT_SYNONYM,
    INVERSE_OF,
    LABEL_PREDICATE,
    OWL_CLASS,
    OWL_META_CLASSES,
    OWL_OBJECT_PROPERTY,
    OWL_THING,
    OWL_VERSION_INFO,
    TERM_REPLACED_BY,
)
from oaklib.interfaces.basic_ontology_interface import (
    ALIAS_MAP,
    METADATA_MAP,
    BasicOntologyInterface,
)
from oaklib.types import CURIE, PRED_CURIE
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.graph.kg import KnowledgeGraph
from omop_graph.graph.model.edges import (
    IS_A_FILTER,
    ClosureMode,
    EdgeFilter,
    Predicate,
)
from omop_graph.graph.model.language import OMOPLanguage
from omop_graph.graph.model.nodes import ConceptView, Standardness
from omop_graph.graph.model.scope import (
    ACTIVE_CONCEPTS,
    STANDARD_CONCEPTS,
    every_concept,
    left_out,
    narrowed_to_vocabularies,
    restricted_to_ids,
)
from omop_graph.oaklib_interface.base import OMOPBaseInterface
from omop_graph.oaklib_interface.codec import OMOPMetadataKey
from omop_graph.oaklib_interface.unsupported import unsupported

logger = logging.getLogger(__name__)


class OMOPBasicOntologyInterface(OMOPBaseInterface, BasicOntologyInterface):
    """
    Mixin implementing the basic ontology interface over an OMOP knowledge graph.

    Concepts are ``owl:Class`` entities and relationships are ``owl:ObjectProperty``
    entities, both addressed by CURIE. Each vocabulary is an ontology, identified by the
    CURIE of its vocabulary concept.

    Parameters
    ----------
    kg : KnowledgeGraph
        The OMOP Knowledge Graph instance.
    concept_filter : ConceptFilter
        The concepts the adapter enumerates. Defaults to active standard and
        classification concepts. ``limit`` and ``concept_ids`` are rejected because they
        would silently truncate every enumeration.
    standardise : bool
        If True, a non-standard concept stands in for the standard concepts it maps to
        when walking the hierarchy and entailing relationships. Its walks include those
        concepts and their ancestors, and its entailed relationships are theirs, reported
        for the concept itself. Off by default, since the result then holds concepts that
        no stored edge connects to the concept.
    closure_mode : ClosureMode
        Where ``ancestors`` and ``descendants`` read from when no predicates are given, see
        :class:`ClosureMode`. ``TABLE`` reads ``concept_ancestor``, which also holds drug and
        cohort ancestry, and ``WALK`` follows the ``Is a`` edges. A call with predicates, and
        the graphs, always walk the edges.

    Raises
    ------
    ValueError
        If ``concept_filter`` sets ``limit`` or ``concept_ids``.
    """

    def __init__(
        self,
        *args,
        kg: KnowledgeGraph,
        concept_filter: ConceptFilter = STANDARD_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        **kwargs,
    ):
        if concept_filter.limit is not None or concept_filter.concept_ids is not None:
            raise ValueError("The adapter's concept_filter must not set limit or concept_ids.")
        super().__init__(*args, kg=kg, **kwargs)
        self.concept_filter = concept_filter
        self.standardise = standardise
        self.closure_mode = closure_mode

    @cached_property
    def predicates_by_curie(self) -> dict[PRED_CURIE, Predicate]:
        """The classified relationships, keyed by their predicate CURIE."""
        return {
            self.codec.predicate_curie(predicate.relationship_id): predicate
            for predicate in self.kg.predicates()
        }

    def predicate(self, curie: CURIE) -> Predicate | None:
        """
        The classified relationship a predicate CURIE names.

        ``Is a`` is found as ``rdfs:subClassOf`` and as ``OMOP_REL:Is%20a``.

        Parameters
        ----------
        curie : CURIE
            The predicate CURIE.

        Returns
        -------
        Predicate | None
            The relationship, or None when the CURIE names no classified relationship.
        """
        relationship_id = self.codec.parse_predicate(curie)
        return self.kg.find_predicate(relationship_id) if relationship_id else None

    def _scope(
        self, filter_obsoletes: bool, id_prefixes: Iterable[str] | None = None
    ) -> ConceptFilter:
        """
        The adapter's concept filter with the oaklib enumeration arguments applied.

        ``filter_obsoletes`` replaces the adapter's choice. ``id_prefixes`` narrows the
        vocabularies, each named by its ``vocabulary_id`` or its CURIE prefix. The ``OMOP``
        prefix is every concept's own prefix, so naming it does not narrow.
        """
        concept_filter = replace(self.concept_filter, require_active=filter_obsoletes)
        if not id_prefixes or any(map(self.codec.is_omop_prefix, id_prefixes)):
            return concept_filter
        return narrowed_to_vocabularies(
            concept_filter, (self.codec.vocabulary_id(prefix) for prefix in id_prefixes)
        )

    @cached_property
    def _population(self) -> ConceptFilter:
        """The concepts the adapter exposes: those its ``concept_filter`` selects, active ones only."""
        return self._scope(filter_obsoletes=True)

    def _resolve_concepts(
        self, curies: Iterable[CURIE], *, verify: bool = True
    ) -> dict[CURIE, int]:
        """
        Concept ids of the CURIEs that name a concept, each CURIE once, others left out.

        A CURIE that names no concept, or an ``OMOP`` CURIE of a concept that does not
        exist, is left out and one info message names them, except the CURIEs of
        relationships and ``owl:Thing``, which name no concept by design. Verifying costs one
        query.
        A caller that reads the concepts anyway passes ``verify=False`` and takes the
        absent ones from what it reads.
        """
        curies = list(dict.fromkeys(curies))
        resolved = {
            curie: concept_id
            for curie in curies
            if (concept_id := self.codec.resolve_concept(curie)) is not None
        }
        if verify and resolved:
            missing = set(self.kg.missing_concepts(resolved.values()))
            resolved = {
                curie: concept_id
                for curie, concept_id in resolved.items()
                if concept_id not in missing
            }
        left_out = [
            curie
            for curie in curies
            if curie not in resolved and curie != OWL_THING and self.predicate(curie) is None
        ]
        if left_out:
            logger.info("%d CURIEs name no concept, such as %s.", len(left_out), left_out[:3])
        return resolved

    def _resolve_pair(self, first: CURIE, second: CURIE) -> tuple[int, int] | None:
        """The concept ids of two CURIEs in order, which may be one concept, or None if either is missing."""
        ids = self._resolve_concepts([first, second])
        return (ids[first], ids[second]) if first in ids and second in ids else None

    @staticmethod
    def _spellings(resolved: dict[CURIE, int]) -> dict[int, list[CURIE]]:
        """Every CURIE that was asked for, by the concept it names."""
        spellings: dict[int, list[CURIE]] = defaultdict(list)
        for curie, concept_id in resolved.items():
            spellings[concept_id].append(curie)
        return spellings

    @overload
    def _concept_ids(self, curies: Iterable[CURIE]) -> tuple[int, ...]: ...

    @overload
    def _concept_ids(self, curies: None) -> None: ...

    def _concept_ids(self, curies: Iterable[CURIE] | None) -> tuple[int, ...] | None:
        """
        The distinct ids of the CURIEs that name a concept, or None for no restriction.

        No id is left when none of the CURIEs names a concept, so nothing then matches.
        """
        if curies is None:
            return None
        return tuple(dict.fromkeys(self._resolve_concepts(curies).values()))

    def _relationship_ids(self, predicates: Iterable[PRED_CURIE] | None) -> frozenset[str]:
        """The relationship ids of the predicates, those the adapter exposes when None."""
        if predicates is None:
            return self.kg.default_relationship_ids
        return self.codec.relationship_ids(predicates)

    def _concept_views(self, curies: Iterable[CURIE]) -> dict[CURIE, ConceptView]:
        """The concept views of the CURIEs that name an existing concept, others left out."""
        ids = self._resolve_concepts(curies, verify=False)
        views = {
            view.concept_id: view for view in self.kg.concept_views(tuple(ids.values()), sort=False)
        }
        return {curie: views[cid] for curie, cid in ids.items() if cid in views}

    def ontologies(self) -> Iterable[CURIE]:
        """Yield one ontology per vocabulary, as the CURIE of its vocabulary concept."""
        yield from (self.codec.vocabulary_curie(v.vocabulary_id) for v in self.kg.vocabularies())

    def ontology_metadata_map(self, ontology: CURIE) -> METADATA_MAP:
        """
        Name, version and reference of a vocabulary. Empty when ontology is not one.
        """
        for vocabulary in self.kg.vocabularies():
            if self.codec.vocabulary_curie(vocabulary.vocabulary_id) != ontology:
                continue
            metadata: METADATA_MAP = {
                "id": [ontology],
                LABEL_PREDICATE: [vocabulary.vocabulary_name],
                OMOPMetadataKey.VOCABULARY_ID.value: [vocabulary.vocabulary_id],
            }
            if vocabulary.vocabulary_version:
                metadata[OWL_VERSION_INFO] = [vocabulary.vocabulary_version]
            if vocabulary.vocabulary_reference:
                metadata[OMOPMetadataKey.VOCABULARY_REFERENCE.value] = [
                    vocabulary.vocabulary_reference
                ]
            return metadata
        return {}

    def ontology_versions(self, ontology: CURIE) -> Iterable[str]:
        """The version of a vocabulary, when it has one."""
        return iter(self.ontology_metadata_map(ontology).get(OWL_VERSION_INFO, []))

    def defined_bys(  # ty: ignore[invalid-method-override]
        self, entities: Iterable[CURIE]
    ) -> Iterable[tuple[CURIE, CURIE | None]]:
        """
        Yield each entity with the ontology of its vocabulary. Relationships and unknown
        entities have none.
        """
        entities = list(entities)
        views = self._concept_views(entities)
        for entity in entities:
            view = views.get(entity)
            yield entity, self.codec.vocabulary_curie(view.vocabulary_id) if view else None

    def obsoletes(self, include_merged: bool = True) -> Iterable[CURIE]:
        """
        Yield the deprecated concepts, within the adapter's vocabularies and domains.

        Standardness is not required, so every concept listed here is also listed by
        ``entities(filter_obsoletes=False)``.

        Parameters
        ----------
        include_merged : bool
            If True, include the concepts updated into a replacement (``invalid_reason``
            ``U``) besides the deleted ones (``D``).
        """
        for cid in self.kg.obsolete_concepts(include_merged, every_concept(self._population)):
            yield self.codec.concept_curie(cid)

    def dangling(self, curies: Iterable[CURIE] | None = None) -> Iterable[CURIE]:
        """
        Yield the CURIEs that name no concept or relationship.

        Foreign keys keep relationships from pointing at missing concepts, so nothing is
        dangling when curies is None.
        """
        if curies is None:
            return
        curies = list(curies)
        known = {curie for curie, _ in self.owl_types(curies)}
        yield from (curie for curie in curies if curie not in known)

    def owl_types(self, entities: Iterable[CURIE]) -> Iterable[tuple[CURIE, CURIE]]:
        """Yield ``owl:Class`` for each concept and ``owl:ObjectProperty`` for each relationship."""
        entities = list(entities)
        for entity in entities:
            if self.predicate(entity) is not None:
                yield entity, OWL_OBJECT_PROPERTY
        for entity in self._concept_views(entities):
            yield entity, OWL_CLASS

    def terms_categories(self, curies: Iterable[CURIE]) -> Iterable[tuple[CURIE, CURIE]]:
        """Yield each concept with the CURIE of the concept that stands for its domain."""
        domain_ids = self.kg.domain_concept_ids()
        for curie, view in self._concept_views(curies).items():
            if view.domain_id in domain_ids:
                yield curie, self.codec.concept_curie(domain_ids[view.domain_id])

    def subsets(self) -> Iterable[CURIE]:
        """OMOP defines no subsets."""
        return iter(())

    def subset_members(self, subset: CURIE) -> Iterable[CURIE]:
        """OMOP defines no subsets."""
        return iter(())

    def definition(self, curie: CURIE, lang: str | None = None) -> str | None:
        """OMOP has no text definitions."""
        return None

    def definitions(
        self,
        curies: Iterable[CURIE],
        include_metadata: bool = False,
        include_missing: bool = False,
        lang: str | None = None,
    ) -> Iterator[tuple]:
        """
        OMOP has no text definitions, so nothing is yielded unless include_missing is set.

        With include_missing each CURIE is yielded with no definition, and with
        include_metadata also with empty metadata.
        """
        if include_missing:
            for curie in curies:
                yield (curie, None, {}) if include_metadata else (curie, None)

    def comments(
        self, curies: Iterable[CURIE], allow_none: bool = True, lang: str | None = None
    ) -> Iterable[tuple[CURIE, str | None]]:
        """OMOP has no comments, so each CURIE gets None when allow_none is set."""
        if allow_none:
            for curie in curies:
                yield curie, None

    def languages(self) -> Iterable[str]:
        """The ISO 639-1 codes of the languages that synonyms are written in."""
        for language in self.kg.synonym_languages():
            yield language.code

    def entities(
        self,
        filter_obsoletes: bool = True,
        owl_type: str | None = None,
        *,
        concept_filter: ConceptFilter | None = None,
        limit: int | None = None,
    ) -> Iterable[CURIE]:
        """
        Iterate over the concepts, or the relationships, of the graph.

        Parameters
        ----------
        filter_obsoletes : bool
            If True, the concepts the adapter's ``concept_filter`` selects, active ones
            only. With the default filter these are the active standard and
            classification concepts. If False, the deprecated concepts of the filter's
            vocabularies and domains are listed too, whatever their standardness, which
            are the ones ``obsoletes`` yields.
        owl_type : str | None
            ``owl:Class`` or None for concepts, ``owl:ObjectProperty`` for relationships
            as predicate CURIEs. The other OWL types have no entities here and yield nothing.
        concept_filter : ConceptFilter | None
            Replaces the adapter's ``concept_filter`` for this call and is used as given,
            so ``filter_obsoletes`` does not apply. A scope that must not set ``limit``.
        limit : int | None
            The most entities to yield. Concepts come in the order of their ids.

        Returns
        -------
        Iterable[CURIE]
            Concept or predicate identifiers.

        Raises
        ------
        ValueError
            At the call, if ``owl_type`` is not an OWL type.
        """
        if owl_type is not None and owl_type not in OWL_META_CLASSES:
            raise ValueError(
                f"{owl_type!r} is not an OWL type; expected one of {OWL_META_CLASSES}."
            )
        return islice(self._entities(filter_obsoletes, owl_type, concept_filter, limit), limit)

    def _entities(
        self,
        filter_obsoletes: bool,
        owl_type: str | None,
        concept_filter: ConceptFilter | None,
        limit: int | None,
    ) -> Iterator[CURIE]:
        """Yield the concepts, or the relationships, of the graph."""
        if owl_type == OWL_OBJECT_PROPERTY:
            yield from self.predicates_by_curie
            return
        if owl_type not in (None, OWL_CLASS):
            return

        for cid in self.kg.entities(concept_filter or self._scope(filter_obsoletes=True), limit):
            yield self.codec.concept_curie(cid)
        if concept_filter is None and not filter_obsoletes:
            yield from self.obsoletes()

    def _enumerate(
        self,
        build: Callable[..., Iterable[int]],
        predicates: Iterable[PRED_CURIE] | None,
        concept_filter: ConceptFilter,
    ) -> Iterator[CURIE]:
        """Yield the concepts build selects, from the table or over the named predicates."""
        if predicates is None:
            found = build(concept_filter, closure_mode=ClosureMode.TABLE)
        else:
            found = build(
                concept_filter,
                EdgeFilter(predicate_ids=self.codec.relationship_ids(predicates)),
                closure_mode=ClosureMode.WALK,
            )
        for cid in found:
            yield self.codec.concept_curie(cid)

    def roots(
        self,
        predicates: list[PRED_CURIE] | None = None,
        ignore_owl_thing: bool = True,
        filter_obsoletes: bool = True,
        annotated_roots: bool = False,
        id_prefixes: list[str] | None = None,
    ) -> Iterable[CURIE]:
        """
        Yield the concepts without a parent.

        Without predicates the parents come from the ``concept_ancestor`` closure, which
        is OMOP's own ancestry. With them, a parent is the target of an edge of one of the
        predicates. If no concept has an edge for a predicate, or no predicate is named, then
        no concept has a parent through it, so every concept is a root. ``ignore_owl_thing`` and
        ``annotated_roots`` have no effect.
        ``id_prefixes`` are vocabulary ids or CURIE prefixes.
        """
        return self._enumerate(
            self.kg.roots, predicates, self._scope(filter_obsoletes, id_prefixes)
        )

    def leafs(
        self,
        predicates: list[PRED_CURIE] | None = None,
        ignore_owl_nothing: bool = True,
        filter_obsoletes: bool = True,
    ) -> Iterable[CURIE]:
        """Yield the concepts without a child. See :meth:`roots` for predicates."""
        return self._enumerate(self.kg.leaves, predicates, self._scope(filter_obsoletes))

    def singletons(
        self, predicates: list[PRED_CURIE] | None = None, filter_obsoletes: bool = True
    ) -> Iterable[CURIE]:
        """Yield the concepts without a parent or a child. See :meth:`roots` for predicates."""
        return self._enumerate(self.kg.singletons, predicates, self._scope(filter_obsoletes))

    def label(self, curie: CURIE, lang: str | None = None) -> str | None:
        """The label of a concept or relationship, or None when it does not exist."""
        return next(iter(self.labels([curie], allow_none=True, lang=lang)))[1]

    def labels(  # ty: ignore[invalid-method-override]
        self, curies: Iterable[CURIE], allow_none: bool = True, lang: str | None = None
    ) -> Iterable[tuple[CURIE, str | None]]:
        """
        Yield each CURIE with its label, looking up all concepts in one query.

        Returns None for a missing label, which oaklib allows although it annotates a string.

        The label is the concept name, or the relationship name. For another language than
        ``default_language`` it is the first synonym in that language, which OMOP does not
        rank, so concepts without one get None. Relationships are only named in the
        default language.
        """
        curies = list(curies)
        if lang is None or lang == self.default_language:
            names = {
                curie: predicate.name for curie in curies if (predicate := self.predicate(curie))
            }
            names |= {
                curie: view.concept_name for curie, view in self._concept_views(curies).items()
            }
        else:
            names = self._translations(self._resolve_concepts(curies), lang)
        for curie in curies:
            if curie in names or allow_none:
                yield curie, names.get(curie)

    def _translations(self, concept_ids: dict[CURIE, int], lang: str) -> dict[CURIE, str]:
        """The first synonym of each concept in lang, by name."""
        language = OMOPLanguage.from_code(lang)
        if language is None:
            return {}
        by_concept = self.kg.translations(concept_ids.values(), language)
        return {curie: by_concept[cid] for curie, cid in concept_ids.items() if cid in by_concept}

    def multilingual_labels(  # ty: ignore[invalid-method-override]
        self,
        curies: Iterable[CURIE],
        allow_none: bool = True,
        langs: list[str] | None = None,
    ) -> Iterable[tuple[CURIE, str | None, str | None]]:
        """
        Yield each concept name with no language tag, then its synonyms in other languages
        with theirs, restricted to langs when given.
        """
        curies = list(curies)
        views = self._concept_views(curies)
        ids = {curie: view.concept_id for curie, view in views.items()}
        synonyms = self.kg.synonyms(tuple(dict.fromkeys(ids.values())))
        spellings = self._spellings(ids)
        for curie in curies:
            view = views.get(curie)
            if view is None:
                if allow_none:
                    yield curie, None, None
                continue
            if langs is None or self.default_language in langs:
                yield curie, view.concept_name, None
        for synonym in synonyms:
            language = OMOPLanguage.from_concept_id(synonym.language_concept_id)
            if language is None or language.code == self.default_language:
                continue
            if langs is None or language.code in langs:
                for curie in spellings.get(synonym.concept_id, ()):
                    yield curie, synonym.name, language.code

    def curies_by_label(self, label: str) -> list[CURIE]:
        """
        Retrieve CURIEs that match the exact label.
        """
        # Prefer exact concept_name matches
        cids = self.kg.concept_ids_by_label(label.strip())
        return [self.codec.concept_curie(cid) for cid in cids]

    def relationships(
        self,
        subjects: Iterable[CURIE] | None = None,
        predicates: Iterable[PRED_CURIE] | None = None,
        objects: Iterable[CURIE] | None = None,
        include_tbox: bool = True,
        include_abox: bool = True,
        include_entailed: bool = False,
        exclude_blank: bool = True,
        invert: bool = False,
    ) -> Iterator[tuple[CURIE, PRED_CURIE, CURIE]]:
        """
        Query relationships between concepts.

        Every OMOP relationship links two concepts, so it is a TBox statement and
        ``include_tbox=False`` yields nothing. There are no individuals and no blank
        nodes, so ``include_abox`` and ``exclude_blank`` have no effect.

        Parameters
        ----------
        subjects : Iterable[CURIE] | None
            Subject CURIEs to filter on.
        predicates : Iterable[PRED_CURIE] | None
            Predicate (relationship) IDs to filter on. None selects the exposed
            relationships and an empty collection selects nothing, as for subjects and
            objects.
        objects : Iterable[CURIE] | None
            Object CURIEs to filter on.
        include_tbox : bool
            If False, yield nothing.
        include_abox : bool
            Ignored.
        include_entailed : bool
            If True, also yield the relationships that follow through the strict ``Is a``
            hierarchy, see :meth:`omop_graph.graph.kg.KnowledgeGraph.entailed_relationships`.
            This applies to the relationships that generalise, and the others are yielded
            as stored. Without subjects and objects this streams the relationships of
            every concept.
        exclude_blank : bool
            Ignored.
        invert : bool
            If True, swaps subjects and objects in the query and result.

        Yields
        ------
        Tuple[CURIE, PRED_CURIE, CURIE]
            Triples (subject, predicate, object).

        """
        if not include_tbox:
            return

        subject_ids = self._concept_ids(subjects)
        object_ids = self._concept_ids(objects)
        predicate_ids = self._relationship_ids(predicates)
        if not predicate_ids:
            return

        triples: Iterable[tuple[int, str, int]]
        edge_filter = EdgeFilter(predicate_ids=predicate_ids)
        if not include_entailed:
            triples = self.kg.relationships(
                subject_ids, objects=object_ids, edge_filter=edge_filter, invert=invert
            )
        else:
            if subject_ids is None and object_ids is None:
                entailed = self.kg.all_entailed_relationships(
                    edge_filter, self._population, self.standardise
                )
            else:
                if invert:
                    subject_ids, object_ids = object_ids, subject_ids
                entailed = self.kg.entailed_relationships(
                    subject_ids, object_ids, edge_filter, self._population, self.standardise
                )
            triples = ((o, p, s) if invert else (s, p, o) for s, p, o in entailed)
        yield from self.triple_curies(triples)

    def relationships_metadata(
        self, relationships: Iterable[tuple[CURIE, PRED_CURIE, CURIE]], **kwargs
    ) -> Iterator[tuple[tuple[CURIE, PRED_CURIE, CURIE], list[tuple[PRED_CURIE, str]]]]:
        """
        Yield each relationship with the validity dates and ``invalid_reason`` of its edge.

        Deprecated edges are included. A relationship without an edge, such as an entailed
        one, has no metadata.
        """
        relationships = list(relationships)
        concept_ids = self._resolve_concepts({c for s, _, o in relationships for c in (s, o)})
        edges = {
            (edge.subject_id, edge.predicate_id, edge.object_id): edge
            for edge in self.kg.edges_between(
                {concept_ids[s] for s, _, _ in relationships if s in concept_ids},
                {concept_ids[o] for _, _, o in relationships if o in concept_ids},
                EdgeFilter(
                    predicate_ids=self.codec.relationship_ids(p for _, p, _ in relationships),
                    active_only=False,
                ),
            )
        }
        for relationship in relationships:
            s, p, o = relationship
            edge = edges.get(
                (concept_ids.get(s), self.codec.parse_predicate(p), concept_ids.get(o))
            )
            metadata: list[tuple[PRED_CURIE, str]] = []
            if edge is not None:
                metadata = [
                    (OMOPMetadataKey.VALID_START_DATE.value, f"{edge.valid_start_date}"),
                    (OMOPMetadataKey.VALID_END_DATE.value, f"{edge.valid_end_date}"),
                ]
                if edge.invalid_reason:
                    metadata.append((OMOPMetadataKey.INVALID_REASON.value, edge.invalid_reason))
            yield relationship, metadata

    def _all_relationships(self) -> Iterator[tuple[CURIE, PRED_CURIE, CURIE]]:
        """Stream every active edge of the exposed relationships, without loading them all."""
        yield from self.triple_curies(
            self.kg.relationships(
                None, edge_filter=EdgeFilter(predicate_ids=self.kg.default_relationship_ids)
            )
        )

    def _all_entailed_relationships(self) -> Iterator[tuple[CURIE, PRED_CURIE, CURIE]]:
        """Stream the entailed relationships of every concept, for the exposed relationships."""
        yield from self.triple_curies(
            self.kg.all_entailed_relationships(
                EdgeFilter(predicate_ids=self.kg.default_relationship_ids),
                self._population,
                self.standardise,
            )
        )

    _NO_EDGE_INDEX: ClassVar[str] = (
        "Building the edge index loads every concept relationship into memory. "
        "Use relationships(), with include_entailed for entailed ones, and filters instead."
    )

    @property
    @unsupported(_NO_EDGE_INDEX, attribute=True)
    def edge_index(self): ...

    @property
    @unsupported(_NO_EDGE_INDEX, attribute=True)
    def entailed_edge_index(self): ...

    def hierarchical_parents(self, curie: CURIE, isa_only: bool = False) -> list[CURIE]:
        """
        The targets of the active ``Is a`` edges of a concept, one step up.

        A parent outside the adapter's ``concept_filter`` is replaced by its own parents,
        repeatedly. Climbing the parents reaches the ``Is a`` ancestors of the concept, and
        ``ancestors`` adds those only ``concept_ancestor`` holds, such as cohort ancestry.
        ``isa_only`` has no effect, since ``Is a`` is the only hierarchical relationship.
        The ancestors of ``concept_ancestor`` within one level, which include level 0 and
        hold classification and cohort ancestry too, are :meth:`KnowledgeGraph.parents`.
        """
        cid = self._resolve_concepts([curie]).get(curie)
        if cid is None:
            return []
        return [
            self.codec.concept_curie(parent) for parent in self._reported_steps(cid, IS_A_FILTER)
        ]

    def _reported_steps(self, concept_id: int, edge_filter: EdgeFilter) -> tuple[int, ...]:
        """
        The concepts one ``Is a`` step from a concept, within the adapter's ``concept_filter``.

        ``IS_A_FILTER`` steps to the parents and ``SUBSUMES_FILTER`` to the children. A step
        that the scope excludes is replaced by its own steps in the same direction,
        repeatedly, so that the parents and the children are each other's inverse.
        """
        reported: dict[int, None] = {}
        seen = {concept_id}
        step = self.kg.closure([concept_id], edge_filter, ACTIVE_CONCEPTS, max_levels=1)
        neighbours = tuple(sorted(step[concept_id]))
        while neighbours:
            seen.update(neighbours)
            in_scope = set(self.kg.entities(restricted_to_ids(self.concept_filter, neighbours)))
            reported.update(dict.fromkeys(n for n in neighbours if n in in_scope))
            hidden = [n for n in neighbours if n not in in_scope]
            if hidden:
                logger.debug(
                    "The concept_filter does not select %s, which are replaced by their own "
                    "neighbours.",
                    left_out(hidden),
                )
            further = (
                self.kg.closure(hidden, edge_filter, ACTIVE_CONCEPTS, max_levels=1)
                if hidden
                else {}
            )
            neighbours = tuple(sorted(set().union(*further.values()) - seen))
        return tuple(reported)

    def entity_alias_map(self, curie: CURIE) -> ALIAS_MAP:
        """
        Get a map of alias types to alias values.
        """
        view = self._concept_views([curie]).get(curie)
        if view is None:
            return {}

        m = defaultdict(list)

        m[LABEL_PREDICATE].append(view.concept_name)

        for s in self.kg.synonyms_for_concept(view.concept_id):
            m[HAS_EXACT_SYNONYM].append(s)

        return m

    def entity_metadata_map(self, curie: CURIE) -> METADATA_MAP:
        """
        Retrieve the metadata of a concept or relationship.

        A relationship has its name and the CURIE of its reverse relationship as
        ``owl:inverseOf``. A deprecated concept is ``owl:deprecated`` and names its
        replacements as ``IAO:0100001``. Empty for an unknown CURIE.
        """
        return self._metadata_maps([curie]).get(curie, {})

    def _metadata_maps(self, curies: Iterable[CURIE]) -> dict[CURIE, METADATA_MAP]:
        """
        The metadata of each CURIE that names a concept or relationship, see
        :meth:`entity_metadata_map`, read for all of them together.
        """
        curies = list(dict.fromkeys(curies))
        maps: dict[CURIE, METADATA_MAP] = {}
        for curie in curies:
            predicate = self.predicate(curie)
            if predicate is not None:
                maps[curie] = {"id": [curie], LABEL_PREDICATE: [predicate.name]}
                if predicate.reverse_id:
                    maps[curie][INVERSE_OF] = [self.codec.predicate_curie(predicate.reverse_id)]

        views = self._concept_views(curie for curie in curies if curie not in maps)
        deprecated = tuple(view.concept_id for view in views.values() if not view.is_active)
        replacements = self.kg.replacements(deprecated)

        for curie, cv in views.items():
            m: METADATA_MAP = defaultdict(list)

            # required
            m["id"].append(curie)
            m[LABEL_PREDICATE].append(cv.concept_name)

            # core OMOP metadata
            m[OMOPMetadataKey.CONCEPT_ID.value].append(f"{cv.concept_id}")
            m[OMOPMetadataKey.DOMAIN.value].append(cv.domain_id)
            m[OMOPMetadataKey.VOCABULARY.value].append(cv.vocabulary_id)
            m[OMOPMetadataKey.CONCEPT_CLASS.value].append(cv.concept_class_id)
            m[OMOPMetadataKey.CONCEPT_CODE.value].append(cv.concept_code)

            if cv.standardness is not Standardness.NONE:
                m[OMOPMetadataKey.STANDARD_CONCEPT.value].append(cv.standardness.value)

            # validity
            m[OMOPMetadataKey.VALID_START_DATE.value].append(f"{cv.valid_start_date}")
            m[OMOPMetadataKey.VALID_END_DATE.value].append(f"{cv.valid_end_date}")

            if cv.invalid_reason:
                m[OMOPMetadataKey.INVALID_REASON.value].append(cv.invalid_reason)

            if not cv.is_active:
                m[DEPRECATED_PREDICATE].append("true")
                if replacements[cv.concept_id]:
                    m[TERM_REPLACED_BY].extend(
                        self.codec.concept_curie(replacement)
                        for replacement in replacements[cv.concept_id]
                    )

            # vocabulary-qualified identifier (important!)
            m[HAS_DBXREF].append(self.codec.code_curie(cv.vocabulary_id, cv.concept_code))
            maps[curie] = dict(m)
        return maps
