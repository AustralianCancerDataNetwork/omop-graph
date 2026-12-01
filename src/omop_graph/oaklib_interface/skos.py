"""The SKOS interface over the OMOP knowledge graph."""

from collections.abc import Iterable, Iterator
from typing import cast

from oaklib.datamodels.vocabulary import IS_A, SKOS_EXACT_MATCH, SKOS_RELATED_MATCH
from oaklib.interfaces.skos_interface import SkosInterface
from oaklib.types import CURIE, PRED_CURIE

from omop_graph.graph.model.scope import restricted_to_ids
from omop_graph.oaklib_interface.mapping_provider import OMOPMappingProviderInterface


class OMOPSkosInterface(OMOPMappingProviderInterface, SkosInterface):
    """
    Mixin presenting the concepts as a SKOS vocabulary.

    The broader and narrower concepts are the ``Is a`` parents and children within the
    adapter's ``concept_filter``, and the exact and related concepts are the targets of
    the exact and related mappings of :meth:`sssom_mappings`.

    Notes
    -----
    The interface has no method for close matches, and ``Maps to`` is a close match, so
    :meth:`exact` does not return the standard concept of a source code. Use
    :meth:`sssom_mappings` or :meth:`get_transitive_mappings_by_curie` for that. A parent
    outside the adapter's scope is replaced by its own parents in :meth:`broader`, as in
    :meth:`hierarchical_parents`, but a child outside it is left out of :meth:`narrower`.
    """

    def concepts(self) -> Iterable[CURIE]:
        """Yield the concepts within the adapter's ``concept_filter``."""
        return self.entities()

    def broader(self, curie: CURIE) -> Iterable[CURIE]:
        """Yield the ``Is a`` parents of a concept, see :meth:`hierarchical_parents`."""
        return self.hierarchical_parents(curie)

    def narrower(self, curie: CURIE) -> Iterable[CURIE]:
        """Yield the concepts that are a direct kind of a concept, within the scope."""
        children = {
            subject: None
            for subject, _, _ in self.relationships(objects=[curie], predicates=[IS_A])
        }
        ids = self._resolve_concepts(list(children))
        in_scope = set(self.kg.entities(restricted_to_ids(self.concept_filter, ids.values())))
        for subject, concept_id in ids.items():
            if concept_id in in_scope:
                yield subject

    def _matches(self, curie: CURIE, predicate: PRED_CURIE) -> Iterator[CURIE]:
        """Yield the targets of the mappings of a concept with this SKOS predicate."""
        seen: set[CURIE] = set()
        for mapping in self.sssom_mappings([curie]):
            target = cast(CURIE, mapping.object_id)
            if mapping.predicate_id == predicate and target not in seen:
                seen.add(target)
                yield target

    def exact(self, curie: CURIE) -> Iterable[CURIE]:
        """
        Yield the targets of the ``skos:exactMatch`` mappings of a concept.

        These are the relationships OMOP tags as equivalent, when one to one.
        """
        return self._matches(curie, SKOS_EXACT_MATCH)

    def related(self, curie: CURIE) -> Iterable[CURIE]:
        """Yield the targets of the ``skos:relatedMatch`` mappings of a concept."""
        return self._matches(curie, SKOS_RELATED_MATCH)
