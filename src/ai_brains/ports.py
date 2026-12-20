"""Abstract ports (interfaces) for AI brains.

The core of AI brains depends only on these protocols, never on concrete
storage, embedding or LLM implementations. Adapters live in
``ai_brains.adapters`` and satisfy these protocols structurally.

Three ports are defined:

* :class:`MemoryStore` persists memory items and their embeddings outside
  the LLM context (FR2, FR10). Implementations include the SQLite and
  PostgreSQL stores.
* :class:`Embedder` turns text into fixed-dimension vectors. Each embedder
  exposes a stable ``id`` and ``dim`` so vectors can be tagged with their
  origin and the backend can be swapped safely (NFR3).
* :class:`LLMAdapter` is a model-agnostic text completion interface used for
  optional summarisation and extraction (NFR1). A deterministic offline
  adapter must always be available.
"""

from __future__ import annotations

import builtins
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from ai_brains.domain import MemoryItem

__all__ = [
    "MemoryStore",
    "VectorBatch",
    "Embedder",
    "LLMAdapter",
    "embedder_signature",
]


@dataclass(frozen=True)
class VectorBatch:
    """Everything needed to score a set of memories without loading them.

    Row ``i`` of every field describes the same memory. ``importance`` holds
    the stored importance and ``last_accessed`` the last access time as Unix
    seconds (UTC), so the service can compute the full hybrid score with array
    maths and load only the winning items (NFR2).
    """

    ids: builtins.list[str]
    matrix: np.ndarray
    importance: np.ndarray
    last_accessed: np.ndarray

    @classmethod
    def empty(cls) -> "VectorBatch":
        return cls([], np.zeros((0, 0), dtype=np.float32), np.zeros(0), np.zeros(0))


@runtime_checkable
class MemoryStore(Protocol):
    """Persistence port for memory items and their embeddings.

    Implementations must give the same observable behaviour regardless of the
    underlying database (FR10). All datetimes are timezone-aware UTC.
    """

    def add(self, item: MemoryItem) -> None:
        """Insert a new memory item.

        Raises an error if an item with the same id already exists.
        """
        ...

    def get(self, id: str) -> MemoryItem | None:
        """Return the item with ``id``, or ``None`` when it does not exist."""
        ...

    def update(self, item: MemoryItem) -> None:
        """Replace the stored state of an existing item (matched by id)."""
        ...

    def delete(self, id: str) -> None:
        """Hard-delete a single item. Deleting a missing id is a no-op."""
        ...

    def list(
        self, namespace: str, include_archived: bool = False
    ) -> builtins.list[MemoryItem]:
        """Return every item in ``namespace``.

        Archived items are excluded unless ``include_archived`` is true.
        """
        ...

    def vectors(
        self,
        namespaces: builtins.list[str],
        *,
        embedder_id: str | None = None,
        kinds: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
    ) -> tuple[builtins.list[str], np.ndarray]:
        """Return ids and a stacked embedding matrix for active items.

        Only non-archived items that have an embedding are returned. When
        ``embedder_id`` is given, only vectors produced by that embedder are
        included, so vectors from different embedders are never mixed (NFR3).
        ``kinds`` keeps only items of the given kinds, and ``tags`` only items
        carrying every given tag (case-insensitive). Stores should apply these
        filters in the database, so filtered retrieval stays fast (NFR2).

        Stores may also offer ``get_many(ids)`` to fetch several items at once,
        and ``vector_batch(...)`` (same arguments, returning a
        :class:`VectorBatch`) to score memories exactly without loading them.
        The service uses them when present and falls back otherwise.

        The matrix has shape ``(len(ids), dim)`` with dtype ``float32``. When
        no vectors match, an empty list and an array of shape ``(0, 0)`` are
        returned.
        """
        ...

    def delete_namespace(self, namespace: str) -> int:
        """Hard-delete every item in ``namespace`` and return the count (SEC3)."""
        ...

    def count(self, namespace: str, include_archived: bool = False) -> int:
        """Return the number of items in ``namespace``."""
        ...

    def close(self) -> None:
        """Release any underlying connection."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Text embedding port.

    ``id`` must uniquely identify the embedding model and its configuration,
    and ``dim`` is the vector dimension. Both are persisted with every vector.
    """

    @property
    def id(self) -> str:
        """Stable identifier of the embedding model and configuration."""
        ...

    @property
    def dim(self) -> int:
        """Dimension of the vectors produced by :meth:`embed`."""
        ...

    def embed(self, texts: builtins.list[str]) -> np.ndarray:
        """Embed ``texts`` and return an array of shape ``(len(texts), dim)``.

        Vectors should be L2-normalised so cosine similarity reduces to a dot
        product. An empty input returns an array of shape ``(0, dim)``.
        """
        ...


@runtime_checkable
class LLMAdapter(Protocol):
    """Model-agnostic text completion port (NFR1)."""

    def complete(self, prompt: str) -> str:
        """Return a completion for ``prompt``."""
        ...


def embedder_signature(embedder: Embedder) -> str:
    """Return a compact identifier combining embedder id and dimension.

    Useful for tagging stored vectors so a later embedder swap can be detected
    without corrupting existing data (NFR3).
    """
    return f"{embedder.id}:{int(embedder.dim)}"
