from typing import ClassVar

from oa_configurator import ResolvedCDMDatabase
from oaklib.interfaces import (
    MappingProviderInterface,
    OboGraphInterface,
    RelationGraphInterface,
    SearchInterface,
    TextAnnotatorInterface,
)
from oaklib.interfaces.basic_ontology_interface import (
    BasicOntologyInterface,
)
from oaklib.interfaces.embedding_provider_interface import EmbeddingProviderInterface
from oaklib.interfaces.semsim_interface import SemanticSimilarityInterface
from oaklib.interfaces.skos_interface import SkosInterface
from oaklib.interfaces.subsetter_interface import SubsetterInterface
from oaklib.interfaces.summary_statistics_interface import SummaryStatisticsInterface
from oaklib.resource import OntologyResource
from omop_alchemy.cdm.query import ConceptFilter

from omop_graph.db.session import cdm_session_factory, resolve_cdm_database
from omop_graph.graph.kg import KnowledgeGraph, KnowledgeGraphEmbeddingConfiguration
from omop_graph.graph.model.edges import ClosureMode
from omop_graph.graph.model.scope import STANDARD_CONCEPTS
from omop_graph.oaklib_interface.basic_ontology import OMOPBasicOntologyInterface
from omop_graph.oaklib_interface.embeddings import OMOPEmbeddingProviderInterface
from omop_graph.oaklib_interface.mapping_provider import OMOPMappingProviderInterface
from omop_graph.oaklib_interface.obograph import OMOPOboGraphInterface
from omop_graph.oaklib_interface.omop_resource import OMOPOntologyResource
from omop_graph.oaklib_interface.relation_graph import OMOPRelationGraphInterface
from omop_graph.oaklib_interface.search import OMOPSearchInterface
from omop_graph.oaklib_interface.similarity import OMOPSemanticSimilarityInterface
from omop_graph.oaklib_interface.skos import OMOPSkosInterface
from omop_graph.oaklib_interface.subsetter import OMOPSubsetterInterface
from omop_graph.oaklib_interface.summary_statistics import OMOPSummaryStatisticsInterface
from omop_graph.oaklib_interface.text_annotator import OMOPTextAnnotatorInterface
from omop_graph.oaklib_interface.unsupported import NotClaimedMixin, ReadOnlyMixin
from omop_graph.render import bind_default_renderers


class OMOPAlchemyImplementation(
    ReadOnlyMixin,
    NotClaimedMixin,
    OMOPSkosInterface,
    OMOPMappingProviderInterface,
    OMOPOboGraphInterface,
    OMOPRelationGraphInterface,
    OMOPSearchInterface,
    OMOPSemanticSimilarityInterface,
    OMOPEmbeddingProviderInterface,
    OMOPSubsetterInterface,
    OMOPSummaryStatisticsInterface,
    OMOPBasicOntologyInterface,
    OMOPTextAnnotatorInterface,
    SearchInterface,
    SemanticSimilarityInterface,
    EmbeddingProviderInterface,
    SubsetterInterface,
    SummaryStatisticsInterface,
    TextAnnotatorInterface,
    MappingProviderInterface,
    OboGraphInterface,
    RelationGraphInterface,
    SkosInterface,
    BasicOntologyInterface,
):
    """
    A :class:`OntologyInterface` implementation wrapping a SQL Relational Database
    conforming to the OMOP CDM.

    Select it through oaklib with an oa-configurator database name, or omit
    the name to use ``OmopGraphConfig.cdm_db``:

    >>> from oaklib import get_adapter
    >>> adapter = get_adapter("omop:cdm_db")

    or construct it directly from an already-resolved database:

    >>> from omop_graph.db.session import resolve_cdm_database
    >>> adapter = OMOPAlchemyImplementation(resolved=resolve_cdm_database())

    Parameters
    ----------
    resource : OntologyResource | None, optional
        The oaklib resource. Its ``slug`` names the ``[databases.*]`` entry to
        resolve; ``None`` resolves ``OmopGraphConfig.cdm_db``. Ignored when
        ``resolved`` or ``kg`` is given.
    resolved : ResolvedCDMDatabase | None, optional
        An already-resolved CDM database to build the engines from with
        ``create_cdm_engines()``, without registering schema claims. Ignored
        when ``kg`` is given.
    kg : KnowledgeGraph | None, optional
        An existing Knowledge Graph, used as-is. The caller owns whatever
        engine it wraps.
    kg_emb_config : KnowledgeGraphEmbeddingConfiguration | None, optional
        Embedding configuration forwarded to the ``KnowledgeGraph`` constructor.
        Ignored when ``kg`` is given.
    concept_filter : ConceptFilter, optional
        The concepts the adapter enumerates. Defaults to active standard and
        classification concepts.
    standardise : bool, optional
        If True, a non-standard concept stands in for the standard concepts it maps to
        when walking the hierarchy and entailing relationships. Defaults to False.
    closure_mode : ClosureMode, optional
        Where the ancestors and descendants of a standard concept are read from, see
        :class:`ClosureMode`. Defaults to ``TABLE``.
    """

    # oaklib's class_resolver keys plugins by class name; this adds the "omop:" scheme.
    synonyms: ClassVar[tuple[str, ...]] = ("omop",)

    def __init__(
        self,
        resource: OntologyResource | None = None,
        *,
        resolved: ResolvedCDMDatabase | None = None,
        kg: KnowledgeGraph | None = None,
        kg_emb_config: KnowledgeGraphEmbeddingConfiguration | None = None,
        concept_filter: ConceptFilter = STANDARD_CONCEPTS,
        standardise: bool = False,
        closure_mode: ClosureMode = ClosureMode.TABLE,
        **kwargs,
    ):
        if resource is None:
            resource = OMOPOntologyResource()
        if kg is None:
            if resolved is None:
                resolved = resolve_cdm_database(resource.slug)
            kg = KnowledgeGraph(
                cdm_session_factory(resolved=resolved),
                emb_config=kg_emb_config,
            )
            bind_default_renderers(kg)

        super().__init__(
            resource=resource,
            kg=kg,
            concept_filter=concept_filter,
            standardise=standardise,
            closure_mode=closure_mode,
            **kwargs,
        )
