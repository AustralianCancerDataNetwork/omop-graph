"""The shared state and chunked reading every capability builds on."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from typing import ClassVar

from sqlalchemy.orm import Session

# Local Application Imports
from ...extensions.relationship_classification import (
    RelationshipMappingElement,
)


class GraphCore:
    """The session factory, the relationship classification and chunked reading."""

    LOOKUP_BATCH_SIZE: ClassVar[int] = 5_000
    """Most items handled together when a whole scope is read in chunks."""

    session_factory: Callable[[], Session]
    _relationship_mapping: dict[str, RelationshipMappingElement]

    @classmethod
    def batches[T](cls, ids: Iterable[T]) -> Iterator[tuple[T, ...]]:
        """
        Split items into tuples of at most ``LOOKUP_BATCH_SIZE``, in order.

        Used to read a whole scope in chunks, so that memory does not grow with the number
        of concepts. The items can be concept_ids or the CURIEs of an adapter.

        Notes
        -----
        **Use it when** the items are unbounded, such as every concept in a scope or every
        edge, and the caller yields its results chunk by chunk, so that each chunk is
        released before the next is read.

        **Do not use it when** the caller passes its own list and returns every result at once.
        The result holds everything anyway, so chunks only add queries. A list of any
        length binds as one parameter, see ``omop_alchemy.statements.in_values``.

        **Do not use it only to fetch one large result in pieces**.
        ``omop_alchemy.statements.stream`` does that, and a consumer that stops early stops
        the reading.

        Parameters
        ----------
        ids : Iterable[T]
            The items to split.

        Returns
        -------
        Iterator[tuple[T, ...]]
            The batches, each of at most ``LOOKUP_BATCH_SIZE`` items.
        """
        return batched(ids, cls.LOOKUP_BATCH_SIZE)
