"""The SKOS interface over the OMOP knowledge graph."""

from collections.abc import Iterable, Iterator
from typing import cast

from oaklib.datamodels.vocabulary import SKOS_EXACT_MATCH, SKOS_RELATED_MATCH
from oaklib.interfaces.skos_interface import SkosInterface
from oaklib.types import CURIE, PRED_CURIE

from omop_graph.graph.model.edges import SUBSUMES_FILTER
from omop_graph.oaklib_interface.mapping_provider import OMOPMappingProviderInterface


class OMOPSkosInterface(OMOPMappingProviderInterface, SkosInterface):
    """
    Mixin presenting the concepts as a SKOS vocabulary.

    The broader and narrower concepts are the ``Is a`` parents and children within the
    adapter's ``concept_filter``, and the exact and related concepts are the targets of
    the exact and related mappings of :meth:`sssom_mappings`. A parent or child outside the
    scope is replaced by its own parents or children, so :meth:`narrower` is the inverse
    of :meth:`broader`. The exact and related concepts are named by their
    ``vocabulary_id:concept_code``, such as ``LOINC:C318``, and the others by ``OMOP:`` and
    the concept_id.

    Notes
    -----
    The interface has no method for close matches, and ``Maps to`` is a close match, so
    :meth:`exact` does not return the standard concept of a non-standard concept. Use
    :meth:`sssom_mappings` or :meth:`get_transitive_mappings_by_curie` for that.
    """

    def concepts(self) -> Iterable[CURIE]:
        """Yield the concepts within the adapter's ``concept_filter``."""
        return self.entities()

    def broader(self, curie: CURIE) -> Iterable[CURIE]:
        """Yield the ``Is a`` parents of a concept, see :meth:`hierarchical_parents`."""
        return self.hierarchical_parents(curie)

    def narrower(self, curie: CURIE) -> Iterable[CURIE]:
        """Yield the ``Is a`` children of a concept, the inverse of :meth:`broader`."""
        cid = self._resolve_concepts([curie]).get(curie)
        if cid is None:
            return
        for child in self._reported_steps(cid, SUBSUMES_FILTER):
            yield self.codec.concept_curie(child)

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
