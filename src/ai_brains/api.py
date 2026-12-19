"""FastAPI REST interface for AI brains.

Every route except ``/health`` requires an API key. The key is sent either as
an ``X-API-Key`` header or as ``Authorization: Bearer <key>``. Each key maps
to one agent. The service layer enforces namespace access (SEC2) and records
audit entries (SEC3). This module only translates between HTTP and the
``MemoryService`` facade.

The service is expected to expose these methods. All arguments are keyword
arguments, and ``agent_id`` is always the authenticated agent:

* ``authenticate(api_key) -> str | None``
* ``ingest(agent_id, namespace, content, role, kind, tags, importance,
  source_ref, metadata) -> list[MemoryItem]``
* ``query(agent_id, query, namespaces, k, kinds, tags) -> list[ScoredMemory]``
* ``build_context(agent_id, query, namespaces, k, token_budget, kinds, tags)
  -> tuple[str, RetrievalTrace]``
* ``feedback(agent_id, memory_ids, positive, weight) -> list[MemoryItem]``
* ``forget(agent_id, memory_ids, hard) -> int``
* ``delete_namespace(agent_id, namespace) -> int``
* ``export(agent_id, namespace, include_archived) -> list[MemoryItem] | dict``
* ``grant(agent_id, namespace, grantee, permission) -> None``
* ``consolidate(agent_id, namespace, hard_delete) -> dict | Any``

Exceptions from the service map to HTTP status codes:

* ``PermissionError`` returns 403.
* ``LookupError`` (including ``KeyError``) returns 404.
* ``ValueError`` and ``TypeError`` return 400.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ai_brains.service import AuthenticationError, ServiceError

__all__ = ["create_app", "app", "get_service", "require_agent"]

API_PREFIX = "/v1"


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #


class IngestRequest(BaseModel):
    content: str = Field(..., min_length=1, description="Message text to remember.")
    namespace: str | None = Field(None, description="Target namespace; defaults to the agent's own.")
    role: str = Field("user", description="Speaker role, e.g. 'user' or 'agent'.")
    kind: str | None = Field(None, description="Force a memory kind: episodic, semantic or procedural.")
    tags: list[str] = Field(default_factory=list)
    importance: float | None = Field(None, ge=0.0, le=1.0)
    source_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    namespaces: list[str] | None = Field(None, description="Namespaces to search; defaults to all readable.")
    k: int = Field(10, ge=1, le=500)
    kinds: list[str] | None = None
    tags: list[str] | None = None


class ContextRequest(QueryRequest):
    token_budget: int | None = Field(None, ge=1, description="Overrides the configured token budget.")


class FeedbackRequest(BaseModel):
    memory_ids: list[str] = Field(..., min_length=1)
    positive: bool = True
    weight: float = Field(1.0, gt=0.0, le=10.0)


class ForgetRequest(BaseModel):
    memory_ids: list[str] = Field(..., min_length=1)
    hard: bool = Field(True, description="Hard delete (True) or archive (False).")


class GrantRequest(BaseModel):
    namespace: str
    grantee: str = Field(..., description="Agent id receiving access.")
    permission: str = Field("read", pattern="^(read|write)$")


class ConsolidateRequest(BaseModel):
    namespace: str | None = None
    hard_delete: bool = Field(
        False,
        description=(
            "Delete faded memories. When false, the configured forget_action applies, "
            "which by default keeps everything and only reports what has faded."
        ),
    )


# --------------------------------------------------------------------------- #
# Serialisation helpers
# --------------------------------------------------------------------------- #


def _plain(value: Any) -> Any:
    """Convert domain values into JSON-friendly primitives."""
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):  # numpy arrays / scalars
        return value.tolist()
    return value


def serialize_item(item: Any, *, include_embedding: bool = False) -> dict[str, Any]:
    """Serialise a MemoryItem, omitting the embedding unless asked for it."""
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        data = {f.name: getattr(item, f.name) for f in dataclasses.fields(item)}
    elif isinstance(item, BaseModel):
        data = item.model_dump()
    elif isinstance(item, dict):
        data = dict(item)
    else:
        data = dict(vars(item))
    if not include_embedding:
        data.pop("embedding", None)
    return _plain(data)


def serialize_scored(scored: Any) -> dict[str, Any]:
    return {
        "item": serialize_item(scored.item),
        "similarity": float(scored.similarity),
        "recency": float(scored.recency),
        "importance": float(scored.importance),
        "score": float(scored.score),
        "included": bool(scored.included),
        "reason": scored.reason,
    }


def serialize_trace(trace: Any) -> dict[str, Any]:
    if hasattr(trace, "to_dict"):
        return _plain(trace.to_dict())
    return {
        "query": trace.query,
        "namespaces": list(trace.namespaces),
        "candidates": [serialize_scored(c) for c in trace.candidates],
        "token_budget": int(trace.token_budget),
        "tokens_used": int(trace.tokens_used),
    }


def _serialize_result(value: Any) -> Any:
    """Serialise an arbitrary service result (report objects, dicts, items)."""
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        return _plain(value.to_dict())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return serialize_item(value)
    if isinstance(value, BaseModel):
        return _plain(value.model_dump())
    return _plain(value)


# --------------------------------------------------------------------------- #
# Service resolution and auth dependencies
# --------------------------------------------------------------------------- #


def _default_service_factory() -> Any:
    """Build a MemoryService from environment config via the service module."""
    from ai_brains import service as service_module

    for name in ("build_service", "create_service", "make_service"):
        factory = getattr(service_module, name, None)
        if callable(factory):
            return factory()
    cls = getattr(service_module, "MemoryService", None)
    if cls is not None:
        for name in ("from_settings", "from_config", "from_env"):
            ctor = getattr(cls, name, None)
            if callable(ctor):
                return ctor()
    raise RuntimeError("ai_brains.service exposes no usable MemoryService factory")


def get_service(request: Request) -> Any:
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        factory: Callable[[], Any] = getattr(
            request.app.state, "service_factory", _default_service_factory
        )
        svc = factory()
        request.app.state.service = svc
    return svc


ServiceDep = Annotated[Any, Depends(get_service)]


def _extract_key(x_api_key: str | None, authorization: str | None) -> str | None:
    if x_api_key:
        return x_api_key.strip()
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()
    return None


def require_agent(
    svc: ServiceDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """Resolve the authenticated agent id from the request's API key."""
    key = _extract_key(x_api_key, authorization)
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not key:
        raise unauthorized
    try:
        agent_id = svc.authenticate(api_key=key)
    except AuthenticationError:
        raise unauthorized from None
    if not agent_id:
        raise unauthorized
    return str(agent_id)


AgentDep = Annotated[str, Depends(require_agent)]


def _error_detail(exc: BaseException) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc) or exc.__class__.__name__


@contextmanager
def _service_errors() -> Iterator[None]:
    """Translate service exceptions into HTTP errors."""
    try:
        yield
    except HTTPException:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_error_detail(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_error_detail(exc)) from exc
    except AuthenticationError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=_error_detail(exc)) from exc
    except (ValueError, TypeError, ServiceError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_error_detail(exc)) from exc


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


def _scope(svc: Any, agent_id: str, namespaces: list[str] | None) -> tuple[str | None, list[str]]:
    """Map a request's ``namespaces`` list onto the service's primary + shared namespaces.

    With no namespaces given, search every namespace the agent can read: its own
    plus any it has been granted.
    """
    names = [n.strip() for n in (namespaces or []) if n and n.strip()]
    if names:
        return names[0], names[1:]
    return None, list(svc.readable_namespaces(agent_id))


def _build_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)

    @router.post("/ingest", status_code=status.HTTP_201_CREATED)
    def ingest(body: IngestRequest, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            items = svc.ingest(
                body.content,
                body.role,
                body.namespace or agent_id,
                agent=agent_id,
                kind=body.kind,
                tags=list(body.tags),
                importance=body.importance,
                source_ref=body.source_ref,
                metadata=dict(body.metadata),
            )
        items = list(items or [])
        return {"items": [serialize_item(i) for i in items], "count": len(items)}

    @router.post("/query")
    def query(body: QueryRequest, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            namespace, shared = _scope(svc, agent_id, body.namespaces)
            results = svc.query(
                body.query,
                namespace,
                agent=agent_id,
                shared=shared,
                k=body.k,
                kinds=body.kinds,
                tags=body.tags,
            )
        results = list(results or [])
        return {"results": [serialize_scored(r) for r in results], "count": len(results)}

    @router.post("/context")
    def context(body: ContextRequest, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            namespace, shared = _scope(svc, agent_id, body.namespaces)
            result = svc.build_context(
                body.query,
                namespace,
                agent=agent_id,
                shared=shared,
                budget=body.token_budget,
                k=body.k,
                kinds=body.kinds,
                tags=body.tags,
            )
        return {
            "context": result.text,
            "turn_id": result.turn_id,
            "memory_ids": list(result.memory_ids),
            "tokens_used": int(result.tokens_used),
            "token_budget": int(result.token_budget),
            "trace": serialize_trace(result.trace) if result.trace is not None else None,
        }

    @router.post("/feedback")
    def feedback(body: FeedbackRequest, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            items = svc.feedback(
                list(body.memory_ids),
                body.positive,
                agent=agent_id,
                weight=body.weight,
            )
        items = list(items or [])
        return {"items": [serialize_item(i) for i in items], "count": len(items)}

    @router.post("/forget")
    def forget(body: ForgetRequest, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            result = svc.forget(list(body.memory_ids), agent=agent_id, hard=body.hard)
        forgotten = list(result.get("forgotten", []))
        return {
            "removed": len(forgotten),
            "forgotten": forgotten,
            "missing": list(result.get("missing", [])),
            "hard": body.hard,
        }

    @router.delete("/namespaces/{namespace}")
    def delete_namespace(namespace: str, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            result = svc.delete_namespace(namespace, agent=agent_id)
        return {
            "namespace": namespace,
            "removed": int(result.get("deleted", 0)),
            "grants_removed": int(result.get("grants_removed", 0)),
        }

    @router.get("/namespaces/{namespace}/export")
    def export(
        namespace: str,
        svc: ServiceDep,
        agent_id: AgentDep,
        include_archived: Annotated[bool, Query()] = False,
    ) -> Any:
        with _service_errors():
            result = svc.export_namespace(
                namespace, agent=agent_id, include_archived=include_archived
            )
        return _plain(result)

    @router.post("/grants")
    def grant(body: GrantRequest, svc: ServiceDep, agent_id: AgentDep) -> dict[str, Any]:
        with _service_errors():
            result = svc.grant(body.namespace, body.grantee, body.permission, agent=agent_id)
        return {**_plain(result), "granted": True}

    @router.post("/consolidate")
    def consolidate(body: ConsolidateRequest, svc: ServiceDep, agent_id: AgentDep) -> Any:
        with _service_errors():
            # hard_delete forces deletion; otherwise the configured forget_action applies.
            result = svc.consolidate(
                body.namespace, agent=agent_id, action="delete" if body.hard_delete else None
            )
        return {"result": _serialize_result(result)}

    return router


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #


def create_app(
    service: Any | None = None,
    *,
    service_factory: Callable[[], Any] | None = None,
) -> FastAPI:
    """Create the FastAPI application.

    ``service`` injects a ready MemoryService (useful in tests). Otherwise the
    service is built lazily on first request using ``service_factory`` or the
    default factory from ``ai_brains.service``.
    """
    application = FastAPI(title="AI Brains", version="1.0.0")
    application.state.service = service
    application.state.service_factory = service_factory or _default_service_factory

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # Register each route on the app itself. Recent FastAPI versions keep an
    # included router as one opaque entry in ``app.routes``, which hides the
    # individual routes from tooling that inspects them.
    application.router.routes.extend(_build_router().routes)
    return application


app = create_app()
