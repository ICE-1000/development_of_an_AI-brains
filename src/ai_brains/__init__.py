"""AI brains: a self-hostable, model-agnostic long-term memory layer for LLM agents.

The LLM stays stateless. AI brains decides what gets written, where it is
stored, how it is retrieved into a token-budgeted context window, and when it
is forgotten or reinforced.

Public names are loaded lazily on first access. This keeps ``import ai_brains``
lightweight and avoids pulling in optional dependencies until they are used.
Examples of such dependencies are ``psycopg`` for PostgreSQL and ``fastapi``
for the REST API.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

# Maps each public name to the submodule that defines it.
_EXPORTS: dict[str, str] = {
    # domain
    "MemoryKind": "ai_brains.domain",
    "MemoryItem": "ai_brains.domain",
    "ScoredMemory": "ai_brains.domain",
    "RetrievalTrace": "ai_brains.domain",
    # ports
    "MemoryStore": "ai_brains.ports",
    "Embedder": "ai_brains.ports",
    "LLMAdapter": "ai_brains.ports",
    # adapters
    "SQLiteMemoryStore": "ai_brains.adapters",
    "PostgresMemoryStore": "ai_brains.adapters",
    "HashingEmbedder": "ai_brains.adapters",
    "EchoLLM": "ai_brains.adapters",
    # service
    "MemoryService": "ai_brains.service",
    # config
    "Settings": "ai_brains.config",
}

__all__ = [
    "__version__",
    "MemoryKind",
    "MemoryItem",
    "ScoredMemory",
    "RetrievalTrace",
    "MemoryStore",
    "Embedder",
    "LLMAdapter",
    "SQLiteMemoryStore",
    "PostgresMemoryStore",
    "HashingEmbedder",
    "EchoLLM",
    "MemoryService",
    "Settings",
]

if TYPE_CHECKING:  # pragma: no cover - static typing only
    from ai_brains.adapters import (
        EchoLLM,
        HashingEmbedder,
        PostgresMemoryStore,
        SQLiteMemoryStore,
    )
    from ai_brains.config import Settings
    from ai_brains.domain import (
        MemoryItem,
        MemoryKind,
        RetrievalTrace,
        ScoredMemory,
    )
    from ai_brains.ports import Embedder, LLMAdapter, MemoryStore
    from ai_brains.service import MemoryService


def __getattr__(name: str) -> Any:
    """Resolve public names lazily from their defining submodules."""
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module 'ai_brains' has no attribute {name!r}")
    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
