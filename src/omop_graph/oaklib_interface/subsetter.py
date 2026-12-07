"""The subsetter interface over the OMOP knowledge graph."""

from collections.abc import Iterator

from oaklib.interfaces.subsetter_interface import SubsetterInterface
from oaklib.types import CURIE, PRED_CURIE

from omop_graph.graph.model.edges import EdgeFilter
from omop_graph.oaklib_interface.basic_ontology import OMOPBasicOntologyInterface
from omop_graph.oaklib_interface.unsupported import unsupported


class OMOPSubsetterInterface(OMOPBasicOntologyInterface, SubsetterInterface):
    """
    Mixin that connects a set of concepts through their entailed relationships.

    Gap filling follows :meth:`omop_graph.graph.kg.KnowledgeGraph.gap_filled_relationships`.
    An ontology subset cannot be extracted, since it would need an in-memory ontology.
    """

    @unsupported(
        "Extracting a subset ontology needs an in-memory ontology. "
        "Use gap_fill_relationships, or extract_gap_filled_graph for a graph."
    )
    def extract_subset_ontology(self, *args, **kwargs):
        """Not supported, the subset would need an in-memory ontology."""

    def gap_fill_relationships(
        self, seed_curies: list[CURIE], predicates: list[PRED_CURIE] | None = None
    ) -> Iterator[tuple[CURIE, PRED_CURIE, CURIE]]:
        """
        Yield the non-redundant relationships that connect the seed concepts.

        Parameters
        ----------
        seed_curies : list[CURIE]
            The concepts to connect.
        predicates : list[PRED_CURIE] | None
            Only these predicates, every exposed relationship when None, and nothing when
            empty.
        """
        yield from self.triple_curies(
            self.kg.gap_filled_relationships(
                self._concept_ids(seed_curies),
                EdgeFilter(predicate_ids=self._relationship_ids(predicates)),
            )
        )
