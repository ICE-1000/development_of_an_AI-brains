"""Typer command-line interface for AI brains.

The CLI is a thin layer over :class:`ai_brains.service.MemoryService`. It is
meant for local use and maintenance: ingesting interactions, querying memory,
building context blocks, sending feedback, forgetting items, running
consolidation, exporting a namespace and hard-deleting a namespace.

All commands print JSON to stdout so their output can be piped into other
tools. Errors go to stderr and exit with a non-zero status.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

import typer

app = typer.Typer(
    name="ai-brains",
    help="AI brains: a self-hostable long-term memory layer for LLM agents.",
    no_args_is_help=True,
    add_completion=False,
)

DEFAULT_NAMESPACE_ENV = "AI_BRAINS_NAMESPACE"
DEFAULT_AGENT_ENV = "AI_BRAINS_AGENT"


# --------------------------------------------------------------------------- #
# Serialisation helpers
# --------------------------------------------------------------------------- #


def _to_jsonable(value: Any) -> Any:
    """Convert service results into JSON-serialisable structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_jsonable(v) for v in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _to_jsonable(to_dict())
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_jsonable(model_dump())
    tolist = getattr(value, "tolist", None)  # numpy arrays and scalars
    if callable(tolist):
        return _to_jsonable(tolist())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _to_jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if hasattr(value, "__dict__"):
        return {
            k: _to_jsonable(v)
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
    return str(value)


def _dumps(value: Any, pretty: bool = True) -> str:
    return json.dumps(
        _to_jsonable(value),
        indent=2 if pretty else None,
        ensure_ascii=False,
        sort_keys=False,
    )


def _emit(value: Any, pretty: bool = True) -> None:
    typer.echo(_dumps(value, pretty=pretty))


def _fail(message: str, code: int = 1) -> None:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=code)


# --------------------------------------------------------------------------- #
# Service wiring
# --------------------------------------------------------------------------- #


def _load_settings() -> Any:
    from ai_brains import config as config_module

    for name in ("get_settings", "load_settings"):
        factory = getattr(config_module, name, None)
        if callable(factory):
            return factory()
    settings_cls = getattr(config_module, "Settings", None)
    if settings_cls is None:
        raise RuntimeError("ai_brains.config does not expose Settings")
    return settings_cls()


def _build_service() -> Any:
    """Create a MemoryService using the configured storage backend."""
    from ai_brains import service as service_module

    settings = _load_settings()
    for name in ("build_service", "create_service", "make_service"):
        factory = getattr(service_module, name, None)
        if callable(factory):
            return _call_flexible(factory, settings=settings)
    service_cls = getattr(service_module, "MemoryService", None)
    if service_cls is None:
        raise RuntimeError("ai_brains.service does not expose MemoryService")
    for name in ("from_settings", "from_config"):
        factory = getattr(service_cls, name, None)
        if callable(factory):
            return factory(settings)
    return service_cls(settings)


def _call_flexible(func: Callable[..., Any], **kwargs: Any) -> Any:
    """Call ``func`` passing only the keyword arguments it accepts.

    ``None`` values are dropped so the service keeps its own defaults.
    """
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return func(**kwargs)
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return func(**kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return func(**accepted)


def _invoke(service: Any, names: tuple[str, ...], **kwargs: Any) -> Any:
    for name in names:
        method = getattr(service, name, None)
        if callable(method):
            return _call_flexible(method, **kwargs)
    raise NotImplementedError(
        f"MemoryService does not support this operation (looked for: {', '.join(names)})"
    )


def _close(service: Any) -> None:
    close = getattr(service, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # pragma: no cover - best effort cleanup
            pass


def _run(operation: Callable[[Any], Any], pretty: bool = True) -> None:
    """Build the service, run ``operation`` and print its result as JSON."""
    try:
        service = _build_service()
    except Exception as exc:
        _fail(f"could not initialise memory service: {exc}")
        return
    try:
        result = operation(service)
    except typer.Exit:
        raise
    except KeyError as exc:
        _fail(f"not found: {exc}")
        return
    except PermissionError as exc:
        _fail(f"access denied: {exc}", code=3)
        return
    except Exception as exc:
        _fail(str(exc))
        return
    finally:
        _close(service)
    if result is not None:
        _emit(result, pretty=pretty)


def _resolve_namespace(namespace: Optional[str]) -> str:
    return namespace or os.environ.get(DEFAULT_NAMESPACE_ENV) or "default"


def _resolve_agent(agent: Optional[str]) -> Optional[str]:
    return agent or os.environ.get(DEFAULT_AGENT_ENV) or None


def _split_csv(values: Optional[list[str]]) -> Optional[list[str]]:
    if not values:
        return None
    out: list[str] = []
    for value in values:
        out.extend(part.strip() for part in value.split(",") if part.strip())
    return out or None


def _parse_metadata(pairs: Optional[list[str]]) -> Optional[dict[str, str]]:
    if not pairs:
        return None
    metadata: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise typer.BadParameter(f"metadata must be key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        metadata[key.strip()] = value.strip()
    return metadata


_KINDS = ("episodic", "semantic", "procedural")


def _validate_kinds(kinds: Optional[list[str]]) -> Optional[list[str]]:
    parsed = _split_csv(kinds)
    if parsed is None:
        return None
    lowered = [k.lower() for k in parsed]
    bad = [k for k in lowered if k not in _KINDS]
    if bad:
        raise typer.BadParameter(
            f"unknown kind(s): {', '.join(bad)}; expected one of {', '.join(_KINDS)}"
        )
    return lowered


# --------------------------------------------------------------------------- #
# Common options
# --------------------------------------------------------------------------- #

NamespaceOpt = typer.Option(
    None,
    "--namespace",
    "-n",
    help=f"Target namespace (env {DEFAULT_NAMESPACE_ENV}, default 'default').",
)
AgentOpt = typer.Option(
    None,
    "--agent",
    "-a",
    help=f"Acting agent id (env {DEFAULT_AGENT_ENV}).",
)
PrettyOpt = typer.Option(True, "--pretty/--compact", help="Pretty-print JSON output.")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command()
def ingest(
    content: Optional[str] = typer.Argument(
        None, help="Message text. Reads stdin when omitted or '-'."
    ),
    role: str = typer.Option("user", "--role", "-r", help="Speaker role: user or agent."),
    namespace: Optional[str] = NamespaceOpt,
    agent: Optional[str] = AgentOpt,
    kind: Optional[str] = typer.Option(
        None, "--kind", "-k", help="Force memory kind: episodic, semantic or procedural."
    ),
    tags: Optional[list[str]] = typer.Option(
        None, "--tag", "-t", help="Tag (repeatable or comma separated)."
    ),
    importance: Optional[float] = typer.Option(
        None, "--importance", min=0.0, max=1.0, help="Override importance score."
    ),
    source_ref: Optional[str] = typer.Option(None, "--source", help="Source reference."),
    metadata: Optional[list[str]] = typer.Option(
        None, "--meta", "-m", help="Metadata key=value (repeatable)."
    ),
    extract: bool = typer.Option(
        False, "--extract/--no-extract", help="Use the LLM adapter for extraction."
    ),
    pretty: bool = PrettyOpt,
) -> None:
    """Ingest an interaction and store the extracted memory items."""
    if content is None or content == "-":
        content = sys.stdin.read()
    content = content.strip()
    if not content:
        _fail("content is empty")
    kinds = _validate_kinds([kind]) if kind else None
    meta = _parse_metadata(metadata)

    def op(service: Any) -> Any:
        items = _invoke(
            service,
            ("ingest",),
            content=content,
            text=content,
            role=role,
            namespace=_resolve_namespace(namespace),
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            kind=kinds[0] if kinds else None,
            tags=_split_csv(tags),
            importance=importance,
            source_ref=source_ref,
            metadata=meta,
            extract=extract,
            use_llm=extract,
        )
        return {"items": items}

    _run(op, pretty=pretty)


@app.command()
def query(
    text: str = typer.Argument(..., help="Query text."),
    namespace: Optional[str] = NamespaceOpt,
    agent: Optional[str] = AgentOpt,
    shared: Optional[list[str]] = typer.Option(
        None, "--shared", "-s", help="Additional shared namespaces to read."
    ),
    k: int = typer.Option(5, "--top-k", "-k", min=1, help="Number of memories."),
    kinds: Optional[list[str]] = typer.Option(None, "--kind", help="Kind filter."),
    tags: Optional[list[str]] = typer.Option(None, "--tag", "-t", help="Tag filter."),
    pretty: bool = PrettyOpt,
) -> None:
    """Retrieve the top-k memories using hybrid scoring."""
    kind_filter = _validate_kinds(kinds)
    ns = _resolve_namespace(namespace)
    namespaces = [ns] + [s for s in (_split_csv(shared) or []) if s != ns]

    def op(service: Any) -> Any:
        return _invoke(
            service,
            ("query", "retrieve", "search"),
            query=text,
            text=text,
            namespace=ns,
            namespaces=namespaces,
            shared=_split_csv(shared),
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            k=k,
            top_k=k,
            kinds=kind_filter,
            tags=_split_csv(tags),
        )

    _run(op, pretty=pretty)


@app.command()
def context(
    text: str = typer.Argument(..., help="Current user turn / query."),
    namespace: Optional[str] = NamespaceOpt,
    agent: Optional[str] = AgentOpt,
    shared: Optional[list[str]] = typer.Option(
        None, "--shared", "-s", help="Additional shared namespaces to read."
    ),
    budget: Optional[int] = typer.Option(
        None, "--budget", "-b", min=1, help="Token budget (defaults to config)."
    ),
    k: Optional[int] = typer.Option(None, "--top-k", "-k", min=1, help="Candidate count."),
    kinds: Optional[list[str]] = typer.Option(None, "--kind", help="Kind filter."),
    tags: Optional[list[str]] = typer.Option(None, "--tag", "-t", help="Tag filter."),
    trace: bool = typer.Option(True, "--trace/--no-trace", help="Include retrieval trace."),
    text_only: bool = typer.Option(
        False, "--text-only", help="Print only the context block as plain text."
    ),
    pretty: bool = PrettyOpt,
) -> None:
    """Build a token-budgeted context block with an explainable trace."""
    kind_filter = _validate_kinds(kinds)
    ns = _resolve_namespace(namespace)
    namespaces = [ns] + [s for s in (_split_csv(shared) or []) if s != ns]

    def op(service: Any) -> Any:
        result = _invoke(
            service,
            ("context", "build_context"),
            query=text,
            text=text,
            namespace=ns,
            namespaces=namespaces,
            shared=_split_csv(shared),
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            token_budget=budget,
            budget=budget,
            k=k,
            top_k=k,
            kinds=kind_filter,
            tags=_split_csv(tags),
        )
        data = _to_jsonable(result)
        if text_only:
            block = data.get("context") or data.get("text") or data.get("block") if isinstance(data, dict) else data
            typer.echo(block if isinstance(block, str) else _dumps(block, pretty))
            return None
        if not trace and isinstance(data, dict):
            data.pop("trace", None)
        return data

    _run(op, pretty=pretty)


@app.command()
def feedback(
    memory_ids: list[str] = typer.Argument(..., help="Memory ids used in the turn."),
    positive: bool = typer.Option(
        ..., "--positive/--negative", help="Outcome of the turn."
    ),
    weight: Optional[float] = typer.Option(
        None, "--weight", "-w", min=0.0, help="Reinforcement magnitude."
    ),
    agent: Optional[str] = AgentOpt,
    namespace: Optional[str] = NamespaceOpt,
    pretty: bool = PrettyOpt,
) -> None:
    """Reinforce or weaken memories based on outcome feedback."""
    ids = _split_csv(memory_ids) or []

    def op(service: Any) -> Any:
        return _invoke(
            service,
            ("feedback",),
            memory_ids=ids,
            ids=ids,
            positive=positive,
            outcome="positive" if positive else "negative",
            weight=weight,
            delta=weight,
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            namespace=namespace,
        )

    _run(op, pretty=pretty)


@app.command()
def forget(
    memory_ids: list[str] = typer.Argument(..., help="Memory ids to forget."),
    hard: bool = typer.Option(
        False, "--hard/--archive", help="Hard delete instead of archiving."
    ),
    agent: Optional[str] = AgentOpt,
    namespace: Optional[str] = NamespaceOpt,
    pretty: bool = PrettyOpt,
) -> None:
    """Archive or permanently delete specific memories."""
    ids = _split_csv(memory_ids) or []

    def op(service: Any) -> Any:
        return _invoke(
            service,
            ("forget",),
            memory_ids=ids,
            ids=ids,
            hard=hard,
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            namespace=namespace,
        )

    _run(op, pretty=pretty)


@app.command()
def consolidate(
    namespace: Optional[str] = NamespaceOpt,
    agent: Optional[str] = AgentOpt,
    threshold: Optional[float] = typer.Option(
        None, "--threshold", min=0.0, max=1.0, help="Strength threshold override."
    ),
    delete: bool = typer.Option(
        False, "--delete/--archive", help="Delete weak items instead of archiving."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report without changing data."),
    pretty: bool = PrettyOpt,
) -> None:
    """Run decay and forgetting over a namespace."""

    def op(service: Any) -> Any:
        return _invoke(
            service,
            ("consolidate",),
            namespace=_resolve_namespace(namespace),
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            threshold=threshold,
            delete=delete,
            hard=delete,
            dry_run=dry_run,
        )

    _run(op, pretty=pretty)


@app.command()
def export(
    namespace: Optional[str] = NamespaceOpt,
    agent: Optional[str] = AgentOpt,
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write to file instead of stdout."
    ),
    include_archived: bool = typer.Option(
        True, "--include-archived/--active-only", help="Include archived items."
    ),
    include_embeddings: bool = typer.Option(
        False, "--embeddings/--no-embeddings", help="Include raw embedding vectors."
    ),
    pretty: bool = PrettyOpt,
) -> None:
    """Export every memory in a namespace as JSON."""
    ns = _resolve_namespace(namespace)

    def op(service: Any) -> Any:
        data = _invoke(
            service,
            ("export", "export_namespace"),
            namespace=ns,
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
            include_archived=include_archived,
            include_embeddings=include_embeddings,
        )
        if output is None:
            return data
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(_dumps(data, pretty=pretty), encoding="utf-8")
        return {"namespace": ns, "written_to": str(output)}

    _run(op, pretty=pretty)


@app.command("delete-namespace")
def delete_namespace(
    namespace: str = typer.Argument(..., help="Namespace to permanently delete."),
    agent: Optional[str] = AgentOpt,
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    pretty: bool = PrettyOpt,
) -> None:
    """Hard-delete every memory in a namespace (irreversible)."""
    if not yes:
        typer.confirm(
            f"Permanently delete all memories in namespace {namespace!r}?",
            abort=True,
        )

    def op(service: Any) -> Any:
        deleted = _invoke(
            service,
            ("delete_namespace",),
            namespace=namespace,
            agent_id=_resolve_agent(agent),
            agent=_resolve_agent(agent),
        )
        if isinstance(deleted, int):
            return {"namespace": namespace, "deleted": deleted}
        return deleted

    _run(op, pretty=pretty)


@app.command()
def grant(
    agent_id: str = typer.Argument(..., help="Agent receiving access."),
    namespace: str = typer.Argument(..., help="Namespace to share."),
    granted_by: Optional[str] = typer.Option(
        None, "--by", help="Agent granting access (namespace owner)."
    ),
    revoke: bool = typer.Option(False, "--revoke", help="Revoke instead of grant."),
    pretty: bool = PrettyOpt,
) -> None:
    """Grant (or revoke) read access to a shared namespace."""

    def op(service: Any) -> Any:
        names = ("revoke", "revoke_access") if revoke else ("grant", "grant_access")
        result = _invoke(
            service,
            names,
            agent_id=agent_id,
            namespace=namespace,
            granted_by=_resolve_agent(granted_by),
            actor=_resolve_agent(granted_by),
        )
        return result if result is not None else {
            "agent_id": agent_id,
            "namespace": namespace,
            "status": "revoked" if revoke else "granted",
        }

    _run(op, pretty=pretty)


@app.command("create-key")
def create_key(
    agent_id: str = typer.Argument(..., help="Agent the new API key maps to."),
    pretty: bool = PrettyOpt,
) -> None:
    """Create an API key for an agent. The key is shown only once."""

    def op(service: Any) -> Any:
        key = _invoke(
            service,
            ("create_api_key", "issue_api_key", "create_key"),
            agent_id=agent_id,
        )
        if isinstance(key, str):
            return {"agent_id": agent_id, "api_key": key}
        return key

    _run(op, pretty=pretty)


@app.command()
def audit(
    namespace: Optional[str] = typer.Option(
        None, "--namespace", "-n", help="Filter by namespace."
    ),
    limit: int = typer.Option(50, "--limit", "-l", min=1, help="Maximum entries."),
    pretty: bool = PrettyOpt,
) -> None:
    """Show recent audit log entries."""

    def op(service: Any) -> Any:
        return _invoke(
            service,
            ("audit_log", "audit", "list_audit"),
            namespace=namespace,
            limit=limit,
        )

    _run(op, pretty=pretty)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload (development)."),
) -> None:
    """Run the REST API with uvicorn."""
    try:
        import uvicorn
    except ImportError:  # pragma: no cover
        _fail("uvicorn is not installed")
        return
    try:
        from ai_brains import api as api_module
    except Exception as exc:
        _fail(f"could not import REST API: {exc}")
        return
    if hasattr(api_module, "app"):
        uvicorn.run("ai_brains.api:app", host=host, port=port, reload=reload)
    elif callable(getattr(api_module, "create_app", None)):
        uvicorn.run(
            "ai_brains.api:create_app",
            host=host,
            port=port,
            reload=reload,
            factory=True,
        )
    else:
        _fail("ai_brains.api exposes neither 'app' nor 'create_app'")


@app.command()
def info(pretty: bool = PrettyOpt) -> None:
    """Show the effective configuration (secrets masked)."""
    try:
        settings = _load_settings()
    except Exception as exc:
        _fail(f"could not load settings: {exc}")
        return
    data = _to_jsonable(settings)
    if isinstance(data, dict):
        for key in list(data):
            lowered = key.lower()
            if any(s in lowered for s in ("key", "secret", "password", "token", "dsn", "url")):
                if data[key] and "budget" not in lowered:
                    data[key] = "***"
    _emit(data, pretty=pretty)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
