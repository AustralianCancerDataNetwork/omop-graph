"""Concept views, lookup by concept_code and the check that concept_ids exist."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from omop_alchemy.cdm.query import ConceptFilter
from sqlalchemy.exc import NoResultFound

# Local Application Imports
from ..model.nodes import (
    ConceptView,
)
from ..queries import (
    q_concept_view,
    q_concept_views,
    q_concepts_by_code,
    q_duplicated_concept_codes,
    q_entities,
)
from ._core import GraphCore


class UnknownConceptError(KeyError):
    """
    Raised when a method that works out a property of concepts is given concepts that do not exist.

    Parameters
    ----------
    concept_ids : Iterable[int]
        Every requested concept that does not exist.
    """

    def __init__(self, concept_ids: Iterable[int]):
        self.concept_ids = tuple(concept_ids)
        super().__init__(f"These concepts do not exist: {list(self.concept_ids)}")

    def __str__(self) -> str:
        return str(self.args[0])


class ConceptsMixin(GraphCore):
    """Concept views and enumeration of concepts."""

    def concept_view(self, concept_id: int) -> ConceptView:
        """
        Retrieve a single concept view by ID.

        Parameters
        ----------
        concept_id : int
            The concept_id.

        Returns
        -------
        ConceptView
            The immutable view of the concept.
        """
        with self.session_factory() as session:
            try:
                row = session.execute(q_concept_view(concept_id)).one()
            except NoResultFound:
                raise UnknownConceptError([concept_id]) from None
        return ConceptView.from_row(row)

    def missing_concepts(self, concept_ids: Iterable[int]) -> tuple[int, ...]:
        """
        Find the concepts among concept_ids that do not exist.

        Parameters
        ----------
        concept_ids : Iterable[int]
            The concepts to look for.

        Returns
        -------
        tuple[int, ...]
            The ids with no concept, in the order given and each once.
        """
        ids = tuple(dict.fromkeys(concept_ids))
        with self.session_factory() as session:
            found = {
                row[0]
                for row in self._rows_in_batches(
                    session, lambda batch: q_entities(ConceptFilter(concept_ids=batch)), ids
                )
            }
        return tuple(concept_id for concept_id in ids if concept_id not in found)

    def require_concepts(self, concept_ids: Iterable[int]) -> None:
        """
        Check that every one of concept_ids exists.

        Parameters
        ----------
        concept_ids : Iterable[int]
            The concepts that must exist.

        Raises
        ------
        UnknownConceptError
            Naming every concept that does not exist.
        """
        if missing := self.missing_concepts(concept_ids):
            raise UnknownConceptError(missing)

    def concept_views(
        self, concept_ids: Iterable[int], sort: bool = True
    ) -> tuple[ConceptView, ...]:
        """
        Retrieve the views of several concepts, however many.

        Parameters
        ----------
        concept_ids : Iterable[int]
            concept_ids.
        sort : bool
            If True, the views of each batch of ``LOOKUP_BATCH_SIZE`` ids are ordered by
            match quality: standard concepts first, then active ones, then shorter names.

        Returns
        -------
        tuple[ConceptView, ...]
            The views of the concepts that exist, each once.
        """
        with self.session_factory() as session:
            return tuple(
                ConceptView.from_row(row)
                for row in self._rows_in_batches(
                    session,
                    lambda batch: q_concept_views(batch, sort=sort),
                    dict.fromkeys(concept_ids),
                )
            )

    def duplicated_concept_codes(
        self, codes: Iterable[tuple[str, str]] | None = None
    ) -> dict[tuple[str, str], int | None]:
        """
        Find the (vocabulary_id, concept_code) pairs shared by more than one concept_id.

        concept_id is the OMOP CDM identifier. concept_code is the identifier the
        vocabulary itself uses. The OMOP CDM does not keep concept_code unique within a
        vocabulary_id.

        For each pair, it finds the valid concept_id it points to. If no valid, or several valid
        concept_id exist, the pair identifies no single concept_id.

        Parameters
        ----------
        codes : Iterable[tuple[str, str]] | None
            The (vocabulary_id, concept_code) pairs to check, or None to check all pairs.
            If not provided, all concept_ids have to be read once.

        Returns
        -------
        dict[tuple[str, str], int | None]
            One key for each (vocabulary_id, concept_code) pair shared by more than one
            concept_id. The value is the valid concept_id the pair points to, or None if no
            concept_id with the pair is valid, or several are.
        """
        with self.session_factory() as session:
            if codes is None:
                return self._resolved_codes(session.execute(q_duplicated_concept_codes()))
            by_vocabulary: dict[str, dict[str, None]] = {}
            for vocabulary_id, concept_code in codes:
                by_vocabulary.setdefault(vocabulary_id, {})[concept_code] = None
            return self._resolved_codes(
                row
                for vocabulary_id, concept_codes in by_vocabulary.items()
                for batch in self.batches(concept_codes)
                for row in session.execute(q_duplicated_concept_codes(vocabulary_id, batch))
            )

    @staticmethod
    def _resolved_codes(rows: Iterable[Any]) -> dict[tuple[str, str], int | None]:
        """The valid concept_id of each pair, None unless exactly one concept_id with it is valid."""
        return {
            (row.vocabulary_id, row.concept_code): int(row.valid_id)
            if row.valid_count == 1
            else None
            for row in rows
        }

    def concepts_by_code(self, vocabulary_id: str, concept_code: str) -> dict[int, bool]:
        """
        Look up every concept_id with a vocabulary_id and concept_code.

        The OMOP CDM does not keep concept_code unique within a vocabulary_id, so there can
        be several.

        Parameters
        ----------
        vocabulary_id : str
            The vocabulary_id (e.g., 'SNOMED', 'RxNorm').
        concept_code : str
            The identifier the vocabulary itself uses.

        Returns
        -------
        dict[int, bool]
            Whether each matching concept_id is valid, in ascending order. Empty when no
            concept_id has the concept_code.
        """
        with self.session_factory() as session:
            rows = session.execute(q_concepts_by_code(vocabulary_id, concept_code))
            return {int(row.concept_id): bool(row.is_valid) for row in rows}
