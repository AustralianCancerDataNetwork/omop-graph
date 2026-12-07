"""The OBO graph interface over the OMOP knowledge graph."""

import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator

from oaklib.datamodels.obograph import (
    BasicPropertyValue,
    Edge,
    Graph,
    Meta,
    Node,
    NodeTypeEnum,
    SynonymPropertyValue,
    XrefPropertyValue,
)
from oaklib.datamodels.vocabulary import (
    DEPRECATED_PREDICATE,
    HAS_DBXREF,
    HAS_EXACT_SYNONYM,
    IS_A,
    OWL_THING,
    TERM_REPLACED_BY,
)
from oaklib.interfaces.obograph_interface import GraphTraversalMethod, OboGraphInterface
from oaklib.types import CURIE, PRED_CURIE

from omop_graph.extensions.relationship_classification import HierarchyDirection
from omop_graph.graph.model.edges import EdgeFilter
from omop_graph.graph.model.language import OMOPLanguage
from omop_graph.graph.model.scope import ACTIVE_CONCEPTS
from omop_graph.oaklib_interface.base import as_list
from omop_graph.oaklib_interface.basic_ontology import OMOPBasicOntologyInterface
from omop_graph.oaklib_interface.unsupported import unsupported

logger = logging.getLogger(__name__)


class OMOPOboGraphInterface(OMOPBasicOntologyInterface, OboGraphInterface):
    """
    Mixin implementing the OBO graph interface over an OMOP knowledge graph.

    With predicates, ``ancestors`` and ``descendants`` walk the edges of those predicates.
    With no predicates they read the ancestors or descendants in ``closure_mode``, by default
    the OHDSI ancestry in the ``concept_ancestor`` table. oaklib reads no predicates as all
    predicates, which in OMOP reaches most of the vocabulary within a few hops. Only
    concept_ids within the adapter's ``concept_filter`` are reported. The graphs returned
    by ``ancestor_graph`` and ``descendant_graph`` always walk the edges, and with no
    predicates the ``Is a`` edges. They keep every concept_id on the walk, so they stay
    connected through concept_ids outside the scope.

    The scope defaults to the active standard and classification concepts. In OHDSI the
    standard concept carries the meaning and a non-standard concept is an alias that maps to
    it, so the adapter presents the concepts that carry meaning as its classes. A start
    outside the scope, such as a concept of ICD10CM, is not tested against it. It reports
    nothing when what it reaches is outside the scope too. Change the ``concept_filter``,
    change the start, or use ``standardise`` to stand it in for its standard concepts.

    Notes
    -----
    A row of ``concept_relationship`` reads ``subject -relationship-> object``, and OMOP
    stores every fact twice, as a relationship and its reverse. ``rdfs:subClassOf`` is
    ``Is a``, and the reverse of ``Is a`` is ``Subsumes``. In oaklib, ``ancestors`` follows
    a predicate outgoing from the start and ``descendants`` follows it incoming to the
    start. The walk in our graph reads rows left to right only, so an incoming walk has to
    use the reverse relationship of each relationship instead.

    ``nodes``, ``edges`` and ``as_obograph`` enumerate the whole graph and are unbounded on
    a full vocabulary.

    Examples
    --------
    Take A, Malignant neoplasm of lung, and B, Neoplasm of lung, stored as ``A -Is a-> B`` and
    ``B -Subsumes-> A``.

    1. ``ancestors(A, [subClassOf])``

       - Schematic: ``A -subClassOf-> ?`` (outgoing)
       - Reverse relationship: no
       - Relationship read: ``Is a``, ``A -Is a-> B``
       - Returns B, the parent

    2. ``descendants(B, [subClassOf])``

       - Schematic: ``B <-subClassOf- ?`` (incoming)
       - Reverse relationship: yes, ``Is a`` is replaced by ``Subsumes``
       - Relationship read: ``Subsumes``, ``B -Subsumes-> A``
       - Returns A, the child

    3. ``ancestors(B, [Subsumes])``

       - Schematic: ``B -Subsumes-> ?`` (outgoing)
       - Reverse relationship: no
       - Relationship read: ``Subsumes``, ``B -Subsumes-> A``
       - Refused, since it would return the child and ``Subsumes`` leads down

    4. ``descendants(A, [Subsumes])``

       - Schematic: ``A <-Subsumes- ?`` (incoming)
       - Reverse relationship: yes, ``Subsumes`` is replaced by ``Is a``
       - Relationship read: ``Is a``, ``A -Is a-> B``
       - Refused, since it would return the parent and ``Is a`` leads up

    A Hierarchy relationship that would make the method return the wrong side is refused
    with a ``ValueError`` that names the relationship to pass instead. A relationship that
    is not in a hierarchy has no direction and is accepted.

    The reverse relationship is used in the same way whatever relationship a predicate
    names. With S, Lung structure, ``descendants(S, [Has finding site])`` reads
    ``Finding site of`` and returns the conditions that have S as their site.
    """

    def _traversal_predicates(self, predicates: Iterable[PRED_CURIE] | None) -> list[PRED_CURIE]:
        """The predicates to walk: those given, ``rdfs:subClassOf`` for None, and none for []."""
        return [IS_A] if predicates is None else list(predicates)

    def node(
        self,
        curie: CURIE,
        strict: bool = False,
        include_metadata: bool = False,
        expand_curies=False,
    ) -> Node | None:
        """
        Look up a concept or relationship as an OBO graph node.

        Parameters
        ----------
        curie : CURIE
            Concept or predicate CURIE.
        strict : bool
            If True, raise when the entity does not exist.
        include_metadata : bool
            If True, add the synonyms, cross-reference, deprecation and replacements of a
            concept.
        expand_curies : bool
            If True, the node id is a URI.

        Returns
        -------
        Node | None
            The node, or None for an unknown CURIE.

        Raises
        ------
        ValueError
            If ``strict`` is True and the entity does not exist.
        """
        node = self._nodes([curie], include_metadata, expand_curies).get(curie)
        if node is None and strict:
            raise ValueError(f"Node {curie} does not exist")
        return node

    def nodes(self, expand_curies=False) -> Iterator[Node]:
        """
        Yield a node, with its metadata, for every concept in scope.

        The concepts are read in batches, so the number of queries does not grow with the
        number of concepts.
        """
        for batch in self.kg.batches(self.entities()):
            yield from self._nodes(batch, True, expand_curies).values()

    def _nodes(
        self, curies: Iterable[CURIE], include_metadata: bool, expand_curies: bool
    ) -> dict[CURIE, Node]:
        """The node of each CURIE that names a concept or relationship, read together."""
        curies = list(dict.fromkeys(curies))
        metadata = self._metadata_maps(curies) if include_metadata else {}
        synonyms: dict[CURIE, list[dict | SynonymPropertyValue]] = defaultdict(list)
        if include_metadata:
            for curie, spv in self.synonym_property_values(curies):
                synonyms[curie].append(spv)
        views = self._concept_views(curie for curie in curies if self.predicate(curie) is None)
        nodes: dict[CURIE, Node] = {}
        for curie in curies:
            node_id = (self.curie_to_uri(curie) or curie) if expand_curies else curie
            predicate = self.predicate(curie)
            if predicate is not None:
                nodes[curie] = Node(id=node_id, lbl=predicate.name, type=NodeTypeEnum.PROPERTY.text)
            elif curie in views:
                nodes[curie] = Node(
                    id=node_id, lbl=views[curie].concept_name, type=NodeTypeEnum.CLASS.text
                )
                if include_metadata:
                    nodes[curie].meta = Meta(
                        synonyms=synonyms[curie],
                        xrefs=[
                            XrefPropertyValue(val=xref)
                            for xref in metadata[curie].get(HAS_DBXREF, [])
                        ],
                        basicPropertyValues=[
                            BasicPropertyValue(pred=TERM_REPLACED_BY, val=replacement)
                            for replacement in metadata[curie].get(TERM_REPLACED_BY, [])
                        ],
                        deprecated=True if DEPRECATED_PREDICATE in metadata[curie] else None,
                    )
        return nodes

    def edges(self, expand_curies=False) -> Iterator[Edge]:
        """
        Yield the relationships between the concepts that :meth:`nodes` yields.

        An OBO graph is closed, so a relationship with an end outside the adapter's scope,
        such as a deprecated concept, is left out.
        """
        members = set(self.entities())
        for subject, predicate, object_ in self.relationships():
            if subject not in members or object_ not in members:
                continue
            is_a = predicate == IS_A
            if expand_curies:
                subject = self.curie_to_uri(subject)
                predicate = self.curie_to_uri(predicate) or predicate
                object_ = self.curie_to_uri(object_)
            if subject is not None and object_ is not None:
                yield Edge(sub=subject, pred="is_a" if is_a else predicate, obj=object_)

    def synonym_property_values(
        self, subject: CURIE | Iterable[CURIE]
    ) -> Iterator[tuple[CURIE, SynonymPropertyValue]]:
        """
        Yield each synonym of the concepts as an exact synonym, tagged with its language.

        OMOP does not scope synonyms, so all are exact. The language is the ISO 639-1 code,
        or None for a language concept that has none.
        """
        curies = as_list(subject)
        ids = self._resolve_concepts(curies)
        spellings = self._spellings(ids)
        for synonym in self.kg.synonyms(tuple(dict.fromkeys(ids.values()))):
            language = OMOPLanguage.from_concept_id(synonym.language_concept_id)
            for curie in spellings[synonym.concept_id]:
                yield (
                    curie,
                    SynonymPropertyValue(
                        pred=HAS_EXACT_SYNONYM.removeprefix("oio:"),
                        val=synonym.name,
                        lang=language.code if language else None,
                    ),
                )

    def _reached(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: Iterable[PRED_CURIE] | None,
        reverse_relationships: bool,
        scoped: bool,
        strict: bool = False,
    ) -> dict[CURIE, list[CURIE]]:
        """
        Map each start CURIE to the CURIEs reached from it, in one query per batch.

        With no predicates it reads :meth:`KnowledgeGraph.reach` in the adapter's
        ``closure_mode``. With predicates it calls :meth:`KnowledgeGraph.closure`, which
        reads ``subject -relationship-> object`` rows from left to right only. To find the concepts that have an edge into a start, which is
        what ``descendants`` asks for, each relationship is replaced by its reverse
        relationship, so that ``closure`` still reads left to right. For
        ``rdfs:subClassOf``, which is ``Is a``, the reverse is ``Subsumes``.

        Parameters
        ----------
        start_curies : CURIE | list[CURIE]
            The concepts to start from.
        predicates : Iterable[PRED_CURIE] | None
            The predicates to follow, ``rdfs:subClassOf`` for None. An empty list follows nothing.
        reverse_relationships : bool
            If True, replace each relationship by its reverse before calling ``closure``, so
            that it finds the concepts with an edge into each start, as ``descendants`` does.
            If False, follow the relationships as given, so that it finds the concepts each
            start has an edge to, as ``ancestors`` does.
        scoped : bool
            If True, report only the concepts within the adapter's scope. If False, report
            every active concept.
        strict : bool
            If True, always walk the edges, which a graph needs to stay connected, and with
            no predicates the ``Is a`` edges, instead of reading the adapter's ``closure_mode``.

        Returns
        -------
        dict[CURIE, list[CURIE]]
            Every start that names a concept mapped to the CURIEs reached from it, in order.
        """
        starts = as_list(start_curies)
        ids = self._resolve_concepts(starts)
        scope = self._population if scoped else ACTIVE_CONCEPTS
        if predicates is None and not strict:
            reached = self.kg.reach(
                ids.values(),
                HierarchyDirection.DOWN if reverse_relationships else HierarchyDirection.UP,
                scope,
                self.closure_mode,
                self.standardise,
            )
        else:
            reached = self.kg.closure(
                ids.values(),
                self._left_to_right_filter(predicates, reverse_relationships),
                scope,
                self.standardise,
            )
        return {
            curie: [self.codec.concept_curie(other) for other in sorted(reached[concept_id])]
            for curie, concept_id in ids.items()
        }

    def _left_to_right_filter(
        self, predicates: Iterable[PRED_CURIE] | None, reverse_relationships: bool
    ) -> EdgeFilter:
        """The filter ``closure`` follows left to right: the relationships of the predicates, or their reverses."""
        self._require_direction(predicates, reverse_relationships)
        relationship_ids = self.codec.relationship_ids(self._traversal_predicates(predicates))
        if reverse_relationships:
            relationship_ids = self._reverse_of(relationship_ids)
        return EdgeFilter(predicate_ids=relationship_ids)

    def _require_direction(
        self, predicates: Iterable[PRED_CURIE] | None, reverse_relationships: bool
    ) -> None:
        """
        Raise if a Hierarchy predicate would make the walk return the wrong side.

        The relationship that is read is the predicate's own, or its reverse when
        reverse_relationships. A walk of ``ancestors`` must read relationships that lead
        up, and one of ``descendants`` relationships that lead down. A relationship
        without a direction is accepted.

        Parameters
        ----------
        predicates : Iterable[PRED_CURIE] | None
            The predicates the caller passed.
        reverse_relationships : bool
            True for ``descendants``, which reads the reverse of each predicate.

        Raises
        ------
        ValueError
            If a Hierarchy relationship leads the wrong way. The message names the
            predicate that was passed and the one to pass instead.
        """
        method = "descendants" if reverse_relationships else "ancestors"
        promised = HierarchyDirection.DOWN if reverse_relationships else HierarchyDirection.UP
        for relationship_id in sorted(
            self.codec.relationship_ids(self._traversal_predicates(predicates))
        ):
            passed = self.kg.find_predicate(relationship_id)
            if passed is None or passed.reverse_id is None:
                continue
            read = self.kg.find_predicate(passed.reverse_id) if reverse_relationships else passed
            if read is None or read.direction is None or read.direction is promised:
                continue
            returns = "parents" if read.direction is HierarchyDirection.UP else "children"
            raise ValueError(
                f"{method} was given {self.codec.predicate_curie(relationship_id)}, which would "
                f"return the {returns}. Pass {self.codec.predicate_curie(passed.reverse_id)} "
                f"instead, the same relationship in the form that leads the other way."
            )

    def _reverse_of(self, relationship_ids: Iterable[str]) -> frozenset[str]:
        """The reverse relationship of each classified relationship that has one."""
        reverses: set[str] = set()
        without: list[str] = []
        for relationship_id in relationship_ids:
            predicate = self.kg.find_predicate(relationship_id)
            if predicate is not None and predicate.reverse_id:
                reverses.add(predicate.reverse_id)
            else:
                without.append(relationship_id)
        if without:
            logger.debug(
                "descendants follows nothing for %s, which have no classified reverse "
                "relationship.",
                sorted(without),
            )
        return frozenset(reverses)

    @staticmethod
    def _reached_members(reached: dict[CURIE, list[CURIE]]) -> dict[CURIE, None]:
        """The starts and the concepts reached from them, each once, in order."""
        members = dict.fromkeys(reached)
        for others in reached.values():
            members.update(dict.fromkeys(others))
        return members

    def _walk(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None,
        reflexive: bool,
        method: GraphTraversalMethod | None,
        reverse_relationships: bool,
    ) -> Iterator[CURIE]:
        """Yield the concepts reached from the starts, with the starts when reflexive."""
        starts = as_list(start_curies)
        if method == GraphTraversalMethod.ENTAILMENT:
            predicates = self._traversal_predicates(predicates)
            # Validate here as it doesn't go through _reached
            self._require_direction(predicates, reverse_relationships)
            walker = super().descendants if reverse_relationships else super().ancestors
            yield from walker(starts, predicates, reflexive, method)
            return
        reached = self._reached(starts, predicates, reverse_relationships, scoped=True)
        found = self._reached_members(reached)
        if not reflexive:
            for curie in reached:
                found.pop(curie, None)
        elif OWL_THING in starts and not reverse_relationships:
            found[OWL_THING] = None
        yield from found

    def ancestors(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None = None,
        reflexive: bool = True,
        method: GraphTraversalMethod | None = None,
    ) -> Iterable[CURIE]:
        """
        Yield the concepts reached from the start concepts by the predicates, in one query.

        Parameters
        ----------
        start_curies : CURIE | list[CURIE]
            Concepts to start from.
        predicates : list[PRED_CURIE] | None
            The predicates to follow. Defaults to ``rdfs:subClassOf``, the strict ``Is a``
            hierarchy, where oaklib follows every predicate. An empty list follows nothing.
        reflexive : bool
            If True, include the starting concepts, and ``owl:Thing`` when it is one,
            which has no other ancestor. If False, no starting concept is yielded, also
            one that is an ancestor of another, as oaklib does.
        method : GraphTraversalMethod | None
            ``ENTAILMENT`` reads the entailed relationships instead of walking.

        Yields
        ------
        CURIE
            Concepts reached within the adapter's scope. A start that names no concept
            is left out.

        Raises
        ------
        ValueError
            If a Hierarchy predicate leads the wrong way for the method, see the class notes.

        Notes
        -----
        Follows the predicates outgoing from each start, with the relationships as given. See the class notes,
        case 1.
        """
        yield from self._walk(
            start_curies, predicates, reflexive, method, reverse_relationships=False
        )

    def descendants(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None = None,
        reflexive: bool = True,
        method: GraphTraversalMethod | None = None,
    ) -> Iterable[CURIE]:
        """
        Yield the concepts that reach the start concepts by the predicates, in one query.

        Parameters
        ----------
        start_curies : CURIE | list[CURIE]
            Concepts to start from.
        predicates : list[PRED_CURIE] | None
            The predicates whose edges lead into the start concepts. Defaults to
            ``rdfs:subClassOf``, the strict ``Is a`` hierarchy, where oaklib follows every
            predicate. An empty list follows nothing.
        reflexive : bool
            If True, include the starting concepts. If False, no starting concept is
            yielded, also one that is a descendant of another, as oaklib does.
        method : GraphTraversalMethod | None
            ``ENTAILMENT`` reads the entailed relationships instead of walking.

        Yields
        ------
        CURIE
            Concepts with an edge of the predicates into a start concept, within the
            adapter's scope. A start that names no concept is left out.

        Raises
        ------
        ValueError
            If a Hierarchy predicate leads the wrong way for the method, see the class notes.

        Notes
        -----
        Follows the predicates incoming to each start, by reading the reverse relationship of
        each outgoing from it. See the class notes, case 2.
        """
        yield from self._walk(
            start_curies, predicates, reflexive, method, reverse_relationships=True
        )

    @unsupported(
        "Listing every path between two concepts is unbounded in the Is a hierarchy. "
        "Ask for the shortest paths, which is the default.",
        when="shortest=False",
        applies=lambda self, shortest, **_: not shortest,
    )
    def paths(
        self,
        start_curies: CURIE | list[CURIE],
        target_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None = None,
        predicate_weights: dict[PRED_CURIE, float] | None = None,
        shortest: bool = True,
        directed: bool = False,
    ) -> Iterator[tuple[CURIE, CURIE, CURIE]]:
        """
        Yield the shortest paths between the start and the target concepts.

        Raises
        ------
        OMOPUnsupportedError
            If shortest is False, since every path between two concepts is unbounded.
        """
        return super().paths(
            start_curies,
            target_curies,
            predicates,  # ty: ignore[invalid-argument-type]
            predicate_weights,  # ty: ignore[invalid-argument-type]
            shortest,
            directed,
        )

    def _graph(self, triples: Iterable[tuple[CURIE, PRED_CURIE, CURIE]], nodes=()) -> Graph:
        """Build a graph, naming all its concepts and predicates with one lookup per kind."""
        triples = list(triples)
        concepts = dict.fromkeys([*nodes, *(s for s, _, _ in triples), *(o for _, _, o in triples)])
        predicates = dict.fromkeys(p for _, p, _ in triples)
        labels = dict(self.labels([*concepts, *predicates]))
        graph_nodes: list[Node | dict] = [
            Node(id=curie, lbl=labels.get(curie), type=NodeTypeEnum.CLASS.text)
            for curie in concepts
        ]
        graph_nodes += [
            Node(id=p, lbl=labels.get(p), type=NodeTypeEnum.PROPERTY.text) for p in predicates
        ]
        edges: list[Edge | dict] = [Edge(sub=s, pred=p, obj=o) for s, p, o in triples]
        return Graph(id="omop", nodes=graph_nodes, edges=edges)

    def _walked(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None,
        reverse_relationships: bool,
    ) -> tuple[list[tuple[CURIE, PRED_CURIE, CURIE]], dict[CURIE, None]]:
        """The edges between the starts and the concepts reached from them, and those concepts."""
        starts = as_list(start_curies)
        predicates = self._traversal_predicates(predicates)
        reached = self._reached(
            starts, predicates, reverse_relationships, scoped=False, strict=True
        )
        members = self._reached_members(reached)
        triples = list(self.relationships(subjects=members, objects=members, predicates=predicates))
        return triples, members

    def _walked_graph(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None,
        reverse_relationships: bool,
    ) -> Graph:
        """The starts, the concepts reached from them, and the edges between those."""
        triples, members = self._walked(start_curies, predicates, reverse_relationships)
        return self._graph(triples, nodes=members)

    def ancestor_graph(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None = None,
        method: GraphTraversalMethod | None = None,
        **kwargs,
    ) -> Graph:
        """
        Build the graph of the start concepts, their ancestors and the edges between them.

        The predicates default to ``rdfs:subClassOf``, and the graph includes ancestors
        outside the adapter's scope so it stays connected.

        Notes
        -----
        The walk follows the predicates outgoing from each start, as :meth:`ancestors` does.
        """
        if method == GraphTraversalMethod.ENTAILMENT:
            # Validate here as it doesn't go through _reached
            self._require_direction(predicates, reverse_relationships=False)
            return super().ancestor_graph(
                start_curies, self._traversal_predicates(predicates), method, **kwargs
            )
        return self._walked_graph(start_curies, predicates, reverse_relationships=False)

    def descendant_graph(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None = None,
    ) -> Graph:
        """
        Build the graph of the start concepts, their descendants and the edges between them.

        Notes
        -----
        The walk follows the predicates incoming to each start, as :meth:`descendants` does.
        """
        return self._walked_graph(start_curies, predicates, reverse_relationships=True)

    def walk_up_relationship_graph(
        self,
        start_curies: CURIE | list[CURIE],
        predicates: list[PRED_CURIE] | None = None,
    ) -> Iterable[tuple[CURIE, PRED_CURIE, CURIE]]:
        """Yield the edges of the ancestor graph."""
        triples, _ = self._walked(start_curies, predicates, reverse_relationships=False)
        yield from triples
