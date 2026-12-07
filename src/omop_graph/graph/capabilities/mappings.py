"""Mappings between concepts of different vocabularies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Iterable, Sequence

from sqlalchemy import Row
from sqlalchemy.orm import Session

from ...extensions.relationship_classification import PredicateSubkind

# Local Application Imports
from .._streaming import stream
from ..model.edges import (
    DEFAULT_EDGE_FILTER,
    MAPS_TO_RELATIONSHIP_ID,
    REPLACED_BY_RELATIONSHIP_ID,
    EdgeFilter,
    MappingStrength,
)
from ..model.nodes import (
    MappingCardinality,
    MappingView,
)
from ..queries import (
    q_mappings,
    q_shared_ends,
)
from .hierarchy import HierarchyMixin


class MappingsMixin(HierarchyMixin):
    """Mappings between concepts of different vocabularies."""

    def mappings(
        self,
        concept_ids: Iterable[int] | None = None,
        edge_filter: EdgeFilter | None = DEFAULT_EDGE_FILTER,
        source: str | None = None,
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

        Yields
        ------
        MappingView
            The edges, each with the vocabularies of both ends and its cardinality.
        """
        resolved = self._resolve_edge_filter(edge_filter)
        if resolved is None:
            return
        if concept_ids is None:
            statements = [stream(stmt) for stmt in q_mappings(None, resolved, source)]
        else:
            ids = tuple(dict.fromkeys(concept_ids))
            statements = [
                stmt for batch in self.batches(ids) for stmt in q_mappings(batch, resolved, source)
            ]
        with self.session_factory() as session, self.session_factory() as counting:
            for stmt in statements:
                for rows in self.batches(session.execute(stmt)):
                    mapped = [row for row in rows if row.predicate_id in self._relationship_mapping]
                    subjects_of_object = self._shared_ends(counting, mapped, at_subject=False)
                    objects_of_subject = self._shared_ends(counting, mapped, at_subject=True)
                    for row in mapped:
                        yield MappingView(
                            **row._asdict(),
                            cardinality=MappingCardinality.of(
                                subjects_of_object.get((row.object_id, row.predicate_id), 0),
                                objects_of_subject.get((row.subject_id, row.predicate_id), 0),
                            ),
                        )

    @staticmethod
    def _shared_ends(
        session: Session, rows: Sequence[Row], at_subject: bool
    ) -> dict[tuple[int, str], int]:
        """
        Count the valid relationships that share an end with the rows, once per concept.

        Parameters
        ----------
        session : Session
            The session to count with.
        rows : Sequence[Row]
            Rows of :func:`q_mappings`, whose concepts and relationship ids are counted.
        at_subject : bool
            Count by the subject of the rows, or by their object if False.

        Returns
        -------
        dict[tuple[int, str], int]
            The count of each concept and relationship id.

        Notes
        -----
        These counts complete the rows of :func:`q_mappings`, which leaves the cardinality out.
        Counted inside that statement, a concept's relationships are counted again for each of
        its rows, or the planner joins the counts badly, so the work grows with the square of
        the mappings of a concept that has many. Counted here, each concept is counted once per
        batch of rows, so the work grows with the rows.
        """
        if not rows:
            return {}
        concepts = {row.subject_id if at_subject else row.object_id for row in rows}
        predicates = {row.predicate_id for row in rows}
        return {
            (found.concept_id, found.relationship_id): found.n
            for found in session.execute(q_shared_ends(concepts, predicates, at_subject))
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
