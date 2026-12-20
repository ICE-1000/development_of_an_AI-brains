"""SQLite-backed implementation of the ``MemoryStore`` port.

This is the default storage backend for AI brains. It keeps memory items and
their embeddings in a single local SQLite file, so memory survives process
restarts (FR2). Embeddings are stored as packed float32 blobs together with
the embedder id and dimension, so the embedding backend can be swapped
without corrupting existing data (NFR3).

Schema changes are applied through an ordered list of migrations. The
current version is recorded in the ``schema_version`` table. Access grants
and the audit log live in the same database file, but the security component
creates and manages those tables on the connection exposed as ``conn``.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
import threading
from dataclasses import dataclass
from collections import Counter, OrderedDict
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ai_brains.domain import MemoryItem, MemoryKind
from ai_brains.ports import VectorBatch

__all__ = ["SQLiteMemoryStore"]


# Each migration is a list of SQL statements. The index in this list plus one
# is the schema version that the migration produces. Never edit a migration
# that has shipped: append a new one instead.
_MIGRATIONS: tuple[tuple[str, ...], ...] = (
    # v1: core memory table.
    (
        """
        CREATE TABLE IF NOT EXISTS memory_items (
            id               TEXT PRIMARY KEY,
            namespace        TEXT NOT NULL,
            kind             TEXT NOT NULL,
            content          TEXT NOT NULL,
            tags             TEXT NOT NULL DEFAULT '[]',
            importance       REAL NOT NULL DEFAULT 0.5,
            strength         REAL NOT NULL DEFAULT 1.0,
            created_at       TEXT NOT NULL,
            last_accessed_at TEXT NOT NULL,
            access_count     INTEGER NOT NULL DEFAULT 0,
            source_ref       TEXT,
            embedding        BLOB,
            embedding_dim    INTEGER,
            embedder_id      TEXT NOT NULL DEFAULT '',
            archived         INTEGER NOT NULL DEFAULT 0
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_memory_items_namespace
            ON memory_items (namespace, archived)
        """,
    ),
    # v2: speed up vector loading filtered by embedder, and time-ordered listing.
    (
        """
        CREATE INDEX IF NOT EXISTS ix_memory_items_ns_embedder
            ON memory_items (namespace, embedder_id, archived)
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_memory_items_ns_created
            ON memory_items (namespace, created_at)
        """,
    ),
)

_COLUMNS = (
    "id",
    "namespace",
    "kind",
    "content",
    "tags",
    "importance",
    "strength",
    "created_at",
    "last_accessed_at",
    "access_count",
    "source_ref",
    "embedding",
    "embedding_dim",
    "embedder_id",
    "archived",
)
_SELECT_COLUMNS = ", ".join(_COLUMNS)


# --------------------------------------------------------------------------- #
# Encoding helpers
# --------------------------------------------------------------------------- #


def _utc(value: datetime) -> datetime:
    """Return ``value`` as a timezone-aware UTC datetime."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _encode_dt(value: datetime) -> str:
    return _utc(value).isoformat()


def _decode_dt(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return _utc(raw)
    return _utc(datetime.fromisoformat(str(raw)))


def _encode_embedding(embedding: Sequence[float] | None) -> tuple[bytes | None, int | None]:
    """Pack an embedding into float32 bytes and return it with its dimension."""
    if embedding is None:
        return None, None
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None, None
    return arr.tobytes(), int(arr.size)


def _decode_embedding(blob: Any, dim: int | None) -> np.ndarray | None:
    """Unpack float32 bytes into a 1-D numpy array, validating the dimension."""
    if blob is None:
        return None
    arr = np.frombuffer(bytes(blob), dtype=np.float32)
    if dim is not None and arr.size != int(dim):
        # Corrupt or truncated vector: treat as missing rather than crash retrieval.
        return None
    return arr.copy()


#: Ids per query in get_many, comfortably below SQLite's bound-parameter limit.
_ID_CHUNK = 500

#: Columns that decide whether an item belongs in a vector batch, or change its
#: vector. An update that changes any of them invalidates the vector cache.
_BATCH_KEY_COLUMNS = ("namespace", "kind", "tags", "archived", "embedder_id", "embedding")


@dataclass
class _CachedBatch:
    batch: VectorBatch
    index: dict[str, int]
    data_version: int


def _kind_values(kinds: Iterable[Any] | None) -> builtins.list[str]:
    """Normalise a kinds filter (enum members or strings) to stored values."""
    values = (str(getattr(k, "value", k)).strip().lower() for k in (kinds or ()))
    return sorted({v for v in values if v})


def _tag_values(tags: Iterable[Any] | None) -> builtins.list[str]:
    """Normalise a tags filter to distinct, lowercase, non-empty strings."""
    values = (str(t).strip().lower() for t in (tags or ()) if t is not None)
    return sorted({v for v in values if v})


def _encode_tags(tags: Iterable[str] | None) -> str:
    if not tags:
        return "[]"
    return json.dumps([str(t) for t in tags])


def _decode_tags(raw: Any) -> builtins.list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, (list, tuple)):
        return [str(t) for t in raw]
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if isinstance(value, list):
        return [str(t) for t in value]
    return []


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


class SQLiteMemoryStore:
    """``MemoryStore`` implementation on top of a local SQLite database."""

    def __init__(
        self, path: str, *, auto_migrate: bool = True, vector_cache_size: int = 4
    ) -> None:
        """Open (and by default migrate) the database at ``path``.

        ``vector_cache_size`` is how many vector batches (one per distinct
        namespaces/embedder/filter combination) are kept in memory between
        queries; ``0`` disables the cache. See :meth:`vector_batch`.
        """
        self.path = str(path)
        self._vector_cache_size = max(0, int(vector_cache_size))
        self._vector_cache: OrderedDict[tuple[Any, ...], _CachedBatch] = OrderedDict()
        if self.path != ":memory:" and not self.path.startswith("file:"):
            parent = Path(self.path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn: sqlite3.Connection = sqlite3.connect(
            self.path,
            check_same_thread=False,
            isolation_level=None,  # autocommit; transactions are explicit
            uri=self.path.startswith("file:"),
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        # A 64 MiB page cache keeps a namespace's vectors in memory between
        # queries; the ~2 MiB default forces a re-read of every page (NFR2).
        self.conn.execute("PRAGMA cache_size = -65536")
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")
        if auto_migrate:
            self.migrate()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def migrate(self) -> None:
        """Apply every pending schema migration, in order, idempotently."""
        with self._lock:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version ("
                " version INTEGER PRIMARY KEY,"
                " applied_at TEXT NOT NULL)"
            )
            current = self._current_version()
            for index, statements in enumerate(_MIGRATIONS, start=1):
                if index <= current:
                    continue
                self.conn.execute("BEGIN IMMEDIATE")
                try:
                    for sql in statements:
                        self.conn.execute(sql)
                    self.conn.execute(
                        "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                        (index, _encode_dt(datetime.now(timezone.utc))),
                    )
                except Exception:
                    self.conn.execute("ROLLBACK")
                    raise
                self.conn.execute("COMMIT")

    def _current_version(self) -> int:
        row = self.conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
        return int(row["v"]) if row is not None and row["v"] is not None else 0

    def schema_version(self) -> int:
        with self._lock:
            return self._current_version()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> SQLiteMemoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # Row mapping
    # ------------------------------------------------------------------ #

    @staticmethod
    def _params(item: MemoryItem) -> dict[str, Any]:
        blob, dim = _encode_embedding(item.embedding)
        kind = item.kind.value if isinstance(item.kind, MemoryKind) else str(item.kind)
        return {
            "id": item.id,
            "namespace": item.namespace,
            "kind": kind,
            "content": item.content,
            "tags": _encode_tags(item.tags),
            "importance": float(item.importance),
            "strength": float(item.strength),
            "created_at": _encode_dt(item.created_at),
            "last_accessed_at": _encode_dt(item.last_accessed_at),
            "access_count": int(item.access_count),
            "source_ref": item.source_ref,
            "embedding": blob,
            "embedding_dim": dim,
            "embedder_id": item.embedder_id or "",
            "archived": 1 if item.archived else 0,
        }

    @staticmethod
    def _row_to_item(row: sqlite3.Row | dict[str, Any]) -> MemoryItem:
        data = dict(row)
        vec = _decode_embedding(data.get("embedding"), data.get("embedding_dim"))
        return MemoryItem(
            id=str(data["id"]),
            namespace=str(data["namespace"]),
            kind=MemoryKind(data["kind"]),
            content=str(data["content"]),
            tags=_decode_tags(data.get("tags")),
            importance=float(data["importance"]),
            strength=float(data["strength"]),
            created_at=_decode_dt(data["created_at"]),
            last_accessed_at=_decode_dt(data["last_accessed_at"]),
            access_count=int(data["access_count"]),
            source_ref=data.get("source_ref"),
            # MemoryItem converts the array to a list in one vectorised step.
            embedding=vec,
            embedder_id=str(data.get("embedder_id") or ""),
            archived=bool(data["archived"]),
        )

    # ------------------------------------------------------------------ #
    # MemoryStore API
    # ------------------------------------------------------------------ #

    def add(self, item: MemoryItem) -> None:
        params = self._params(item)
        placeholders = ", ".join(f":{c}" for c in _COLUMNS)
        with self._lock:
            try:
                self.conn.execute(
                    f"INSERT INTO memory_items ({_SELECT_COLUMNS}) VALUES ({placeholders})",
                    params,
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"memory item {item.id!r} already exists") from exc
            self._vector_cache.clear()

    def get(self, id: str) -> MemoryItem | None:
        with self._lock:
            row = self.conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM memory_items WHERE id = ?", (id,)
            ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def get_many(self, ids: Iterable[str]) -> builtins.list[MemoryItem]:
        """Fetch several items in as few queries as possible; missing ids are skipped."""
        wanted = list(dict.fromkeys(str(i) for i in ids))
        items: builtins.list[MemoryItem] = []
        for start in range(0, len(wanted), _ID_CHUNK):
            chunk = wanted[start:start + _ID_CHUNK]
            marks = ", ".join("?" for _ in chunk)
            with self._lock:
                rows = self.conn.execute(
                    f"SELECT {_SELECT_COLUMNS} FROM memory_items WHERE id IN ({marks})", chunk
                ).fetchall()
            items.extend(self._row_to_item(r) for r in rows)
        return items

    def update(self, item: MemoryItem) -> None:
        params = self._params(item)
        assignments = ", ".join(f"{c} = :{c}" for c in _COLUMNS if c != "id")
        with self._lock:
            before = None
            if self._vector_cache:
                cur = self.conn.cursor()
                cur.row_factory = None
                before = cur.execute(
                    f"SELECT {', '.join(_BATCH_KEY_COLUMNS)} FROM memory_items WHERE id = ?",
                    (item.id,),
                ).fetchone()
            cur = self.conn.execute(
                f"UPDATE memory_items SET {assignments} WHERE id = :id", params
            )
            if cur.rowcount == 0:
                raise KeyError(f"memory item {item.id!r} not found")
            if self._vector_cache:
                after = tuple(params[c] for c in _BATCH_KEY_COLUMNS)
                if before is None or tuple(before) != after:
                    # Batch membership or a vector may have changed.
                    self._vector_cache.clear()
                else:
                    # Only scoring scalars changed (e.g. a retrieval touch):
                    # patch them into the cached batches instead of reloading.
                    accessed = _utc(item.last_accessed_at or item.created_at).timestamp()
                    for cached in self._vector_cache.values():
                        row = cached.index.get(item.id)
                        if row is not None:
                            cached.batch.importance[row] = float(item.importance)
                            cached.batch.last_accessed[row] = accessed

    def delete(self, id: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM memory_items WHERE id = ?", (id,))
            self._vector_cache.clear()

    def vectors(
        self,
        namespaces: builtins.list[str],
        *,
        embedder_id: str | None = None,
        kinds: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
    ) -> tuple[builtins.list[str], np.ndarray]:
        """Return ids and a 2-D float32 matrix of non-archived embeddings.

        Only vectors of a single dimension are returned. When ``embedder_id`` is
        given, only vectors produced by that embedder are considered; otherwise
        the most common dimension wins and mismatched vectors are skipped.
        ``kinds`` keeps only items of those kinds. ``tags`` keeps only items
        carrying every given tag, compared case-insensitively (SQLite folds
        ASCII letters only). Both filters run in SQL, so filtered retrieval
        never loads full items.
        """
        batch = self.vector_batch(namespaces, embedder_id=embedder_id, kinds=kinds, tags=tags)
        return batch.ids, batch.matrix

    def vector_batch(
        self,
        namespaces: builtins.list[str],
        *,
        embedder_id: str | None = None,
        kinds: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
    ) -> VectorBatch:
        """Like :meth:`vectors`, plus each row's importance and last access time.

        Recent batches are cached in memory, so repeated retrieval does not
        re-read every vector from disk. The cache is cleared by this store's
        adds and deletes, patched in place by updates that only change
        importance or access time, and discarded whenever another connection
        or process commits to the database (``PRAGMA data_version``). The
        returned matrix is read-only because it may be shared.
        """
        if not namespaces:
            return VectorBatch.empty()
        key = (
            tuple(sorted(set(namespaces))),
            embedder_id,
            tuple(_kind_values(kinds)),
            tuple(_tag_values(tags)),
        )
        with self._lock:
            version = self.conn.execute("PRAGMA data_version").fetchone()[0]
            cached = self._vector_cache.get(key)
            if cached is not None and cached.data_version == version:
                self._vector_cache.move_to_end(key)
                return cached.batch
            if cached is not None:
                self._vector_cache.clear()  # another connection wrote
            batch = self._load_vector_batch(namespaces, embedder_id, kinds, tags)
            batch.matrix.setflags(write=False)
            if self._vector_cache_size:
                index = {memory_id: row for row, memory_id in enumerate(batch.ids)}
                self._vector_cache[key] = _CachedBatch(batch, index, version)
                while len(self._vector_cache) > self._vector_cache_size:
                    self._vector_cache.popitem(last=False)
            return batch

    def _load_vector_batch(
        self,
        namespaces: builtins.list[str],
        embedder_id: str | None,
        kinds: Iterable[str] | None,
        tags: Iterable[str] | None,
    ) -> VectorBatch:
        ns_marks = ", ".join("?" for _ in namespaces)
        # Unix seconds computed by SQLite, so Python never parses timestamps.
        sql = (
            "SELECT id, embedding, embedding_dim, importance, "
            "(julianday(last_accessed_at) - 2440587.5) * 86400.0 FROM memory_items "
            f"WHERE namespace IN ({ns_marks}) AND archived = 0 AND embedding IS NOT NULL"
        )
        args: builtins.list[Any] = list(namespaces)
        if embedder_id is not None:
            sql += " AND embedder_id = ?"
            args.append(embedder_id)
        kind_values = _kind_values(kinds)
        if kind_values:
            sql += f" AND kind IN ({', '.join('?' for _ in kind_values)})"
            args.extend(kind_values)
        for tag in _tag_values(tags):
            sql += (
                " AND EXISTS (SELECT 1 FROM json_each(memory_items.tags)"
                " WHERE lower(json_each.value) = ?)"
            )
            args.append(tag)
        with self._lock:
            cur = self.conn.cursor()
            cur.row_factory = None  # plain tuples
            rows = cur.execute(sql, args).fetchall()
        # Sort in Python: an SQL ORDER BY would sort the embedding blobs too.
        rows.sort(key=lambda r: r[0])

        # Keep rows whose blob length matches their recorded dimension
        # (anything else is corrupt or truncated and is treated as missing).
        valid = [
            row for row in rows if row[1] is not None and row[2] and len(row[1]) == int(row[2]) * 4
        ]
        if not valid:
            return VectorBatch.empty()
        target_dim = Counter(int(row[2]) for row in valid).most_common(1)[0][0]
        chosen = [row for row in valid if int(row[2]) == target_dim]
        # Decode every vector in one pass instead of one array per row.
        matrix = (
            np.frombuffer(b"".join(bytes(row[1]) for row in chosen), dtype=np.float32)
            .reshape(len(chosen), target_dim)
            .copy()
        )
        return VectorBatch(
            ids=[str(row[0]) for row in chosen],
            matrix=matrix,
            importance=np.fromiter((row[3] for row in chosen), dtype=np.float64, count=len(chosen)),
            last_accessed=np.fromiter((row[4] for row in chosen), dtype=np.float64, count=len(chosen)),
        )

    def delete_namespace(self, namespace: str) -> int:
        with self._lock:
            cur = self.conn.execute(
                "DELETE FROM memory_items WHERE namespace = ?", (namespace,)
            )
            self._vector_cache.clear()
        return int(cur.rowcount)

    def count(self, namespace: str, include_archived: bool = False) -> int:
        sql = "SELECT COUNT(*) AS n FROM memory_items WHERE namespace = ?"
        if not include_archived:
            sql += " AND archived = 0"
        with self._lock:
            row = self.conn.execute(sql, (namespace,)).fetchone()
        return int(row["n"]) if row is not None else 0

    def list(self, namespace: str, include_archived: bool = False) -> builtins.list[MemoryItem]:
        sql = f"SELECT {_SELECT_COLUMNS} FROM memory_items WHERE namespace = ?"
        if not include_archived:
            sql += " AND archived = 0"
        sql += " ORDER BY created_at, id"
        with self._lock:
            rows = self.conn.execute(sql, (namespace,)).fetchall()
        return [self._row_to_item(r) for r in rows]
