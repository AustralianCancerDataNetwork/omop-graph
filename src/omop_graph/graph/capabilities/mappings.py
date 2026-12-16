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
        by_predicate: dict[str, list[Triple]] = defaultdict(list)
        for triple in triples:
            by_predicate[triple[1]].append(triple)
        counted: dict[Triple, MappingCardinality] = {}
        with self.session_factory() as session:
            for predicate_id, rows in by_predicate.items():
                counted |= self._counted(
                    session, rows, frozenset({predicate_id}), concept_filter=concept_filter
                )
        return {triple: counted[triple] for triple in triples}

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
            Mapping relationships, as (subject_id, predicate_id, object_id).

        Returns
        -------
        dict[tuple[int, str, int], HeldMapping]
            The strength and cardinality of each mapping.

        Raises
        ------
        ValueError
            If a relationship is not one of :meth:`mapping_predicates`.
        """
        strengths = self.mapping_predicates()
        triples = list(dict.fromkeys(edges))
        if unknown := sorted({predicate_id for _, predicate_id, _ in triples} - strengths.keys()):
            raise ValueError(f"These relationships are not mappings: {unknown}.")
        ids_of = {
            strength: frozenset(r for r, found in strengths.items() if found is strength)
            for strength in MappingStrength
        }
        exact = ids_of[MappingStrength.EXACT]
        held = {triple: strengths[triple[1]] for triple in triples}
        result: dict[Triple, HeldMapping] = {}
        with self.session_factory() as session:
            exact_rows = [
                triple for triple, found in held.items() if found is MappingStrength.EXACT
            ]
            for triple, cardinality in self._counted(session, exact_rows, exact).items():
                if cardinality is MappingCardinality.ONE_TO_ONE:
                    result[triple] = HeldMapping(MappingStrength.EXACT, cardinality)
                else:
                    held[triple] = MappingStrength.CLOSE
            # The relationship ids counted for each strength, and those counted only where
            # they are not one to one, as an exact equivalence that holds as close.
            pools = {
                MappingStrength.CLOSE: (ids_of[MappingStrength.CLOSE], exact),
                MappingStrength.RELATED: (ids_of[MappingStrength.RELATED], frozenset()),
            }
            for strength, (predicate_ids, guarded_ids) in pools.items():
                rows = [triple for triple, found in held.items() if found is strength]
                result |= {
                    triple: HeldMapping(strength, cardinality)
                    for triple, cardinality in self._counted(
                        session, rows, predicate_ids, guarded_ids
                    ).items()
                }
        return {triple: result[triple] for triple in triples}

    @staticmethod
    def _counted(
        session: Session,
        edges: Sequence[Triple],
        predicate_ids: frozenset[str],
        guarded_ids: frozenset[str] = frozenset(),
        concept_filter: ConceptFilter | None = None,
    ) -> dict[Triple, MappingCardinality]:
        """
        Count the cardinality of each edge over the relationships of predicate_ids.

        See :func:`q_distinct_ends` for the relationships counted.

        Parameters
        ----------
        session : Session
            The session to count with.
        edges : Sequence[tuple[int, str, int]]
            The edges to count for.
        predicate_ids : frozenset[str]
            The relationship ids counted.
        guarded_ids : frozenset[str]
            The relationship ids counted only where they are not one to one among themselves.
        concept_filter : ConceptFilter, optional
            Count only the relationships whose two concepts it selects.

        Returns
        -------
        dict[tuple[int, str, int], MappingCardinality]
            The cardinality of each edge.
        """
        if not edges:
            return {}

        def count(at_subject: bool) -> dict[int, int]:
            ends = {row[0] if at_subject else row[2] for row in edges}
            stmt = q_distinct_ends(ends, at_subject, predicate_ids, guarded_ids, concept_filter)
            return dict(session.execute(stmt).tuples().all())

        subjects_of, objects_of = count(False), count(True)
        return {
            (subject_id, predicate_id, object_id): MappingCardinality.of(
                subjects_of.get(object_id, 0), objects_of.get(subject_id, 0)
            )
            for subject_id, predicate_id, object_id in edges
        }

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
