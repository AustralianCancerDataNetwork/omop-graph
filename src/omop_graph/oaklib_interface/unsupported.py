"""The ``unsupported`` marker for oaklib methods the OMOP adapter cannot support, and its error."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any, NamedTuple

READ_ONLY = (
    "The OMOP adapter only reads. Vocabulary data is written by loading Athena releases "
    "with the omop-alchemy CLI, and embeddings by omop-emb."
)
"""The reason of every method that edits or saves."""

_NO_FILE_EDITING = (
    "Editing, comparing, merging and generating ontology files do not apply, since "
    "vocabularies enter OMOP through Athena loads."
)
_NO_ASSOCIATIONS = "Associations would be clinical table content, which is a different scope."

NOT_CLAIMED: dict[str, str] = {
    "MetadataInterface": "OMOP has no definitions, contributors or creators, and no annotated statements, "
    "so every method would be empty.",
    "SkosInterface": "It fits OMOP, with Is a as broader and narrower and the mappings as exact and "
    "related, but nothing in oaklib uses it and the methods already exist as "
    "hierarchical_parents, descendants and sssom_mappings.",
    "ValidatorInterface": "Its OBO lint checks have no OMOP meaning.",
    "OwlInterface": "OMOP has no axioms and no OWL reasoner.",
    "RdfInterface": "OMOP has no triple store.",
    "OboLegacyInterface": "It handles OBO shorthand identifiers.",
    "PatcherInterface": _NO_FILE_EDITING,
    "DifferInterface": _NO_FILE_EDITING,
    "MergeInterface": _NO_FILE_EDITING,
    "DumperInterface": (
        "A dump writes every concept and relationship, which is millions of each in an Athena "
        "release, more than fits in memory. Use ancestor_graph or descendant_graph for the "
        "graph around some concepts."
    ),
    "OntologyGenerationInterface": _NO_FILE_EDITING,
    "TaxonConstraintInterface": "OMOP has no taxa.",
    "AssociationProviderInterface": _NO_ASSOCIATIONS,
    "ClassEnrichmentCalculationInterface": _NO_ASSOCIATIONS,
    "UsagesInterface": "It reports usages of a term in other ontologies.",
}
"""The oaklib interfaces the adapter does not implement, with the reason, keyed by class name."""


class Unsupported(NamedTuple):
    """
    What :func:`unsupported` records on a method.

    Parameters
    ----------
    reason : str
        Why the method is not supported, and what to use instead.
    when : str, optional
        The arguments for which it is not supported, such as ``shortest=False``. None when
        the method is not supported at all.
    """

    reason: str
    when: str | None


class OMOPUnsupportedError(NotImplementedError):
    """
    A method with no OMOP equivalent, carrying the reason it was marked with.

    Parameters
    ----------
    method : Callable
        A method marked with :func:`unsupported`, which raises it.
    """

    def __init__(self, method: Any):
        marker: Unsupported = method.__unsupported__
        name = method.__name__ + (f"({marker.when})" if marker.when else "")
        super().__init__(f"{name} is not supported by the OMOP adapter. {marker.reason}")
        self.method = method


class OMOPUnsupportedPropertyError(OMOPUnsupportedError, AttributeError):
    """
    A property with no OMOP equivalent.

    It is also an ``AttributeError``, so ``hasattr`` and ``inspect.getmembers`` treat the
    property as absent and do not raise.
    """


def unsupported(
    reason: str,
    when: str | None = None,
    *,
    applies: Callable[..., bool] | None = None,
    attribute: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Mark a method of an oaklib interface that the adapter cannot support.

    The docs and the compliance tests find the methods marked with it.

    Parameters
    ----------
    reason : str
        Why it is not supported, and what to use instead.
    when : str, optional
        The arguments for which it is not supported, such as ``shortest=False``. It is
        given together with applies, and names the condition in the message and the docs.
        Without it the method is not supported at all.
    applies : Callable, optional
        The condition itself. It is called with every argument of the call by keyword,
        ``self`` and the defaults included, and the method raises
        :class:`OMOPUnsupportedError` when it returns True.
    attribute : bool
        If True, the method is the getter of a property and always raises
        :class:`OMOPUnsupportedPropertyError`.

    Returns
    -------
    Callable
        The decorator.

    Raises
    ------
    ValueError
        If only one of when and applies is given.
    """
    if (when is None) != (applies is None):
        raise ValueError("when and applies are given together.")

    def mark(function: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(function)
        error = OMOPUnsupportedPropertyError if attribute else OMOPUnsupportedError

        @wraps(function)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            if applies is None:
                raise error(guarded)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if applies(**bound.arguments):
                raise error(guarded)
            return function(*args, **kwargs)

        marked: Any = guarded
        marked.__unsupported__ = Unsupported(reason, when)
        return guarded

    return mark


class ReadOnlyMixin:
    """Raises :class:`OMOPUnsupportedError` for every oaklib method that edits or saves."""

    @unsupported(READ_ONLY)
    def set_label(self, *args, **kwargs): ...

    @unsupported(READ_ONLY)
    def create_entity(self, *args, **kwargs): ...

    @unsupported(READ_ONLY)
    def delete_entity(self, *args, **kwargs): ...

    @unsupported(READ_ONLY)
    def save(self, *args, **kwargs): ...

    @unsupported(READ_ONLY)
    def clone(self, *args, **kwargs): ...

    @unsupported("OMOP has no query language that oaklib can pass through.")
    def query(self, *args, **kwargs): ...

    @unsupported(READ_ONLY)
    def load_graph(self, *args, **kwargs): ...


class NotClaimedMixin:
    """
    Raises :class:`OMOPUnsupportedError` for the methods of an interface in :data:`NOT_CLAIMED`.

    These are the methods that the ``runoak`` commands call without checking that the
    adapter implements their interface. Without them the command fails with a bare
    ``AttributeError``.
    """

    @unsupported(NOT_CLAIMED["DumperInterface"])
    def dump(self, *args, **kwargs): ...

    @unsupported(NOT_CLAIMED["AssociationProviderInterface"])
    def associations(self, *args, **kwargs): ...

    @unsupported(NOT_CLAIMED["ValidatorInterface"])
    def validate(self, *args, **kwargs): ...

    @unsupported(NOT_CLAIMED["ValidatorInterface"])
    def validate_definitions(self, *args, **kwargs): ...

    @unsupported(NOT_CLAIMED["ValidatorInterface"])
    def validate_mappings(self, *args, **kwargs): ...

    @unsupported(NOT_CLAIMED["ValidatorInterface"])
    def validate_synonyms(self, *args, **kwargs): ...
