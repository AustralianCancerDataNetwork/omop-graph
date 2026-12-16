"""Mappings between concepts of different vocabularies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Iterable, Sequence

from omop_alchemy.cdm.query import ConceptFilter
from omop_alchemy.statements import stream
from sqlalchemy.orm import Session

# Local Application Imports
from ...extensions.relationship_classification import PredicateSubkind
from ..model.edges import (
    DEFAULT_EDGE_FILTER,
    MAPS_TO_RELATIONSHIP_ID,
    REPLACED_BY_RELATIONSHIP_ID,
    EdgeFilter,
    MappingStrength,
)
from ..model.nodes import (
    HeldMapping,
    MappingCardinality,
    MappingView,
)
from ..queries import (
    q_distinct_ends,
    q_mappings,
    q_shared_ends,
)
from .hierarchy import HierarchyMixin

Triple = tuple[int, str, int]
"""A relationship as (subject_id, predicate_id, object_id)."""


class MappingsMixin(HierarchyMixin):
    """Mappings between concepts of different vocabularies."""

    def mappings(
        self,
        concept_ids: Iterable[int] | None = None,
        edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
        source: str | None = None,
        concept_filter: ConceptFilter | None = None,
    ) -> Generator[MappingView, None, None]:
        """
        Yield the edges starting from concepts, with the vocabularies of both ends.

        Edges from a concept to itself and edges without a classification are left out.
        Without concept_ids every edge is read through a server-side cursor.

        Parameters
        ----------
        concept_ids : Iterable[int] | None
            Concepts to start from, or None for all.
        edge_filter : EdgeFilter, optional
            Which edges to return. Defaults to ``DEFAULT_EDGE_FILTER``, which leaves out the
            metadata relationships. None selects every classified relationship.
        source : str, optional
            Only edges with this vocabulary on either side.
        concept_filter : ConceptFilter, optional
            Only edges whose two concepts it selects. None selects every edge stored.

        Yields
        ------
        MappingView
            The edges, each with the vocabularies of both ends.
        """
        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is None:
            return
        if concept_ids is None:
            statements = [
                stream(stmt) for stmt in q_mappings(None, resolved, source, concept_filter)
            ]
        else:
            statements = list(
                q_mappings(tuple(dict.fromkeys(concept_ids)), resolved, source, concept_filter)
            )
        with self.session_factory() as session:
            for stmt in statements:
                for row in session.execute(stmt):
                    if row.predicate_id in self._relationship_mapping:
                        yield MappingView(**row._asdict())

    def cardinalities(
        self, edges: Iterable[Triple], concept_filter: ConceptFilter | None = None
    ) -> dict[Triple, MappingCardinality]:
        """
        Count the cardinality of relationships, each over the valid relationships of its id.

        Parameters
        ----------
        edges : Iterable[tuple[int, str, int]]
            The relationships, as (subject_id, predicate_id, object_id).
        concept_filter : ConceptFilter, optional
            Count only the relationships whose two concepts it selects. None counts all.

        Returns
        -------
        dict[tuple[int, str, int], MappingCardinality]
            The cardinality of each relationship. On a subset of the CDM it is relative to
            the rows that subset holds.
        """
        triples = list(dict.fromkeys(edges))
        with self.session_factory() as session:
            subjects_of_object = self._shared_ends(session, triples, False, concept_filter)
            objects_of_subject = self._shared_ends(session, triples, True, concept_filter)
        return {
            (subject_id, predicate_id, object_id): MappingCardinality.of(
                subjects_of_object.get((object_id, predicate_id), 0),
                objects_of_subject.get((subject_id, predicate_id), 0),
            )
            for subject_id, predicate_id, object_id in triples
        }

    @staticmethod
    def _shared_ends(
        session: Session,
        edges: Sequence[Triple],
        at_subject: bool,
        concept_filter: ConceptFilter | None,
    ) -> dict[tuple[int, str], int]:
        """
        Count the valid relationships that share an end with the edges, once per concept.

        Parameters
        ----------
        session : Session
            The session to count with.
        edges : Sequence[tuple[int, str, int]]
            The edges whose concepts and relationship ids are counted.
        at_subject : bool
            Count by the subject of the edges, or by their object if False.
        concept_filter : ConceptFilter, optional
            Count only the relationships whose two concepts it selects.

        Returns
        -------
        dict[tuple[int, str], int]
            The count of each concept and relationship id.
        """
        if not edges:
            return {}
        concepts = {subject_id if at_subject else object_id for subject_id, _, object_id in edges}
        predicates = {predicate_id for _, predicate_id, _ in edges}
        return {
            (found.concept_id, found.relationship_id): found.n
            for found in session.execute(
                q_shared_ends(concepts, predicates, at_subject, concept_filter)
            )
        }

    def held_mappings(self, edges: Iterable[Triple]) -> dict[Triple, HeldMapping]:
        """
        Find the strength each mapping holds among all the mappings of its concepts.

        An exact equivalence holds only when it is one to one over all the exact equivalence
        relationships together, since a concept equivalent to two concepts would make them
        equivalent to each other. Otherwise it holds as close. The cardinality is counted
        over the valid mappings that hold the same strength, each pair once.

        Parameters
        ----------
        edges : Iterable[tuple[int, str, int]]
            Mapping relationships, as (subject_id, predicate_id, object_id). The ids are those
            of :meth:`mapping_predicates`.

        Returns
        -------
        dict[tuple[int, str, int], HeldMapping]
            The strength and cardinality of each mapping.
        """
        strengths = self.mapping_predicates()
        triples = list(dict.fromkeys(edges))
        ids_of = {
            strength: frozenset(r for r, found in strengths.items() if found is strength)
            for strength in MappingStrength
        }
        exact = ids_of[MappingStrength.EXACT]
        result: dict[Triple, HeldMapping] = {}
        with self.session_factory() as session:
            exact_rows = [row for row in triples if strengths[row[1]] is MappingStrength.EXACT]
            subjects_of, objects_of = self._distinct_ends(session, exact_rows, exact, frozenset())
            for row in exact_rows:
                if subjects_of.get(row[2]) == 1 and objects_of.get(row[0]) == 1:
                    result[row] = HeldMapping(MappingStrength.EXACT, MappingCardinality.ONE_TO_ONE)
            for strength, guarded_ids in (
                (MappingStrength.CLOSE, exact),
                (MappingStrength.RELATED, frozenset()),
            ):
                rows = [
                    row
                    for row in triples
                    if row not in result
                    and (
                        strengths[row[1]] is strength
                        or (
                            strength is MappingStrength.CLOSE
                            and strengths[row[1]] is MappingStrength.EXACT
                        )
                    )
                ]
                subjects_of, objects_of = self._distinct_ends(
                    session, rows, ids_of[strength], guarded_ids
                )
                for row in rows:
                    result[row] = HeldMapping(
                        strength,
                        MappingCardinality.of(
                            subjects_of.get(row[2], 0), objects_of.get(row[0], 0)
                        ),
                    )
        return result

    @staticmethod
    def _distinct_ends(
        session: Session,
        edges: Sequence[Triple],
        predicate_ids: frozenset[str],
        guarded_ids: frozenset[str],
    ) -> tuple[dict[int, int], dict[int, int]]:
        """
        Count the subjects of each object and the objects of each subject of the edges.

        See :func:`q_distinct_ends` for the relationships counted.

        Returns
        -------
        tuple[dict[int, int], dict[int, int]]
            The distinct subjects by object, and the distinct objects by subject.
        """
        if not edges:
            return {}, {}

        def count(at_subject: bool) -> dict[int, int]:
            ends = {row[0] if at_subject else row[2] for row in edges}
            stmt = q_distinct_ends(ends, at_subject, predicate_ids, guarded_ids)
            return dict(session.execute(stmt).tuples().all())

        return count(False), count(True)

    def mapping_predicates(self) -> dict[str, MappingStrength]:
        """
        Return the strength of each relationship that is a mapping, by relationship id.

        Returns
        -------
        dict[str, MappingStrength]
            The strength of each mapping relationship.
        """
        return {
            relationship_id: strength
            for relationship_id, mapping in self._relationship_mapping.items()
            if (
                strength := MappingStrength.of(
                    PredicateSubkind(mapping.predicate_kind, mapping.predicate_subkind)
                )
            )
        }

    def standard_mappings(
        self, concept_ids: Iterable[int], strength: MappingStrength | None = None
    ) -> dict[int, tuple[int, ...]]:
        """
        Find the standard concepts each concept maps to.

        By default only ``Maps to`` is followed, the relationship OMOP defines for
        standardising, whatever its strength. With a strength, every mapping relationship of
        that strength is followed instead. The chain ends at a standard concept, so a
        standard concept maps to none. Only one step is taken from a non-standard concept,
        see :meth:`standardise`.

        Parameters
        ----------
        concept_ids : Iterable[int]
            Concepts to look up.
        strength : MappingStrength, optional
            Follow the mapping relationships of this strength instead of ``Maps to``.

        Returns
        -------
        dict[int, tuple[int, ...]]
            Every requested concept mapped to its standard concepts in ascending order,
            empty when it has none or is standard itself.

        Raises
        ------
        UnknownConceptError
            If a requested concept does not exist.
        """
        followed = (
            frozenset({MAPS_TO_RELATIONSHIP_ID})
            if strength is None
            else frozenset(
                relationship_id
                for relationship_id, kind in self.mapping_predicates().items()
                if kind is strength
            )
        )
        return {
            concept_id: tuple(other for other in reached if other != concept_id)
            for concept_id, reached in self.standardise(
                concept_ids, EdgeFilter(predicate_ids=followed)
            ).items()
        }

    def replacements(self, concept_ids: Iterable[int]) -> dict[int, tuple[int, ...]]:
        """
        Find the concepts that replace each concept, by its ``Concept replaced by`` edges.

        Parameters
        ----------
        concept_ids : Iterable[int]
            The concepts to find replacements for.

        Returns
        -------
        dict[int, tuple[int, ...]]
            Every requested concept mapped to its replacements, empty when it has none.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        found: dict[int, list[int]] = defaultdict(list)
        for edge in self.edges(
            ids,
            direction="out",
            edge_filter=EdgeFilter(predicate_ids=frozenset({REPLACED_BY_RELATIONSHIP_ID})),
        ):
            found[edge.subject_id].append(edge.object_id)
        return {concept_id: tuple(found[concept_id]) for concept_id in ids}
