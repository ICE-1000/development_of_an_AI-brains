"""REST API tests: endpoint coverage (FR9) and API-key auth with namespace isolation (SEC2).

The API module is discovered at runtime. The tests locate the app factory and
the routes, then decide how keys are supplied: through configuration or
through a provisioning method on the service. Each test runs against a fresh
SQLite database in a temporary directory, so no network or PostgreSQL server
is needed.
"""

from __future__ import annotations

import importlib
import inspect
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ALPHA_AGENT = "agent-alpha"
BETA_AGENT = "agent-beta"
ALPHA_KEY = "test-key-alpha-" + "0" * 16
BETA_KEY = "test-key-beta-" + "1" * 16
INVALID_KEY = "definitely-not-a-valid-key"

AUTH_REJECT = {401, 403}
MISSING_REJECT = {401, 403, 422}
PUBLIC_MARKERS = ("health", "version", "docs", "openapi", "redoc", "ready", "live")

ENV_PREFIXES = ("AI_BRAINS_", "AIBRAINS_")
POSTGRES_ENV_NAMES = ("POSTGRES_URL", "POSTGRES_DSN", "PG_DSN", "DATABASE_URL", "PG_URL")


# --------------------------------------------------------------------------- helpers


def _filtered_call(func: Callable[..., Any], values: dict[str, Any]) -> Any:
    """Call ``func`` with the subset of ``values`` that its signature accepts."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return func()
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return func(**values)
    kwargs = {k: v for k, v in values.items() if k in params}
    missing = [
        name
        for name, p in params.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and name not in kwargs
    ]
    if missing:
        raise TypeError(f"cannot satisfy parameters {missing}")
    return func(**kwargs)


def _json_or_text(response: Any) -> str:
    try:
        return json.dumps(response.json())
    except Exception:
        return response.text


def _find_values(obj: Any, keys: tuple[str, ...]) -> list[Any]:
    found: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys:
                found.append(v)
            found.extend(_find_values(v, keys))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_find_values(v, keys))
    return found


def _extract_ids(payload: Any) -> list[str]:
    ids: list[str] = []
    for value in _find_values(payload, ("id", "memory_id", "ids", "memory_ids")):
        if isinstance(value, str):
            ids.append(value)
        elif isinstance(value, list):
            ids.extend(v for v in value if isinstance(v, str))
    return ids


def _extract_key(result: Any) -> Optional[str]:
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):
        for part in result:
            key = _extract_key(part)
            if key:
                return key
    if isinstance(result, dict):
        for name in ("key", "api_key", "token"):
            if isinstance(result.get(name), str):
                return result[name]
    for name in ("key", "api_key", "token"):
        value = getattr(result, name, None)
        if isinstance(value, str):
            return value
    return None


# --------------------------------------------------------------------------- app discovery


def _load_settings_obj() -> Any:
    try:
        config = importlib.import_module("ai_brains.config")
    except Exception:
        return None
    for fname in ("get_settings", "load_settings", "settings_from_env"):
        fn = getattr(config, fname, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()
    for cname in ("Settings", "AppSettings", "Config"):
        cls = getattr(config, cname, None)
        if isinstance(cls, type):
            try:
                return cls()
            except Exception:
                continue
    for fname in ("get_settings", "load_settings"):
        fn = getattr(config, fname, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                continue
    return None


def _build_app(api: Any) -> FastAPI:
    settings = _load_settings_obj()
    for name in ("create_app", "build_app", "make_app", "get_app"):
        factory = getattr(api, name, None)
        if not callable(factory):
            continue
        try:
            app = _filtered_call(factory, {"settings": settings, "config": settings})
        except TypeError:
            continue
        if isinstance(app, FastAPI):
            return app
    app = getattr(api, "app", None)
    if isinstance(app, FastAPI):
        return app
    pytest.skip("ai_brains.api exposes no FastAPI app or app factory")
    raise AssertionError("unreachable")


def _find_service(app: FastAPI, api: Any) -> Any:
    for attr in ("service", "memory_service", "svc"):
        svc = getattr(app.state, attr, None)
        if svc is not None:
            return svc
    for attr in ("service", "_service"):
        svc = getattr(api, attr, None)
        if svc is not None and not callable(svc):
            return svc
    getter = getattr(api, "get_service", None)
    if callable(getter):
        try:
            return _filtered_call(getter, {"request": None})
        except Exception:
            return None
    return None


def _provision_key(service: Any, agent: str, desired_key: str) -> Optional[str]:
    targets = [service]
    for attr in ("security", "auth", "access", "keys", "policy"):
        sub = getattr(service, attr, None)
        if sub is not None:
            targets.append(sub)
    names = ("create_api_key", "issue_api_key", "register_api_key", "add_api_key", "register_agent", "create_agent")
    values = {
        "agent": agent, "agent_id": agent, "agent_name": agent, "name": agent, "owner": agent,
        "key": desired_key, "api_key": desired_key, "token": desired_key,
        "namespace": agent,
    }
    for target in targets:
        for name in names:
            fn = getattr(target, name, None)
            if not callable(fn):
                continue
            try:
                result = _filtered_call(fn, values)
            except Exception:
                continue
            return _extract_key(result) or desired_key
    return None


# --------------------------------------------------------------------------- routes


def _api_routes(app: FastAPI) -> list[APIRoute]:
    return [r for r in app.routes if isinstance(r, APIRoute)]


def _protected_routes(app: FastAPI) -> list[APIRoute]:
    out = []
    for r in _api_routes(app):
        path = r.path.lower()
        if path == "/" or any(marker in path for marker in PUBLIC_MARKERS):
            continue
        out.append(r)
    return out


def _route(app: FastAPI, keyword: str, prefer: tuple[str, ...] = ("POST", "GET", "DELETE", "PUT", "PATCH")) -> Optional[tuple[str, str]]:
    candidates = [r for r in _api_routes(app) if keyword in r.path.lower()]
    if not candidates:
        return None
    for method in prefer:
        matching = [r for r in candidates if method in r.methods]
        if matching:
            matching.sort(key=lambda r: (r.path.count("{"), len(r.path)))
            return method, matching[0].path
    return None


def _forget_route(app: FastAPI) -> Optional[tuple[str, str]]:
    found = _route(app, "forget")
    if found:
        return found
    deletes = [r for r in _api_routes(app) if "DELETE" in r.methods and "memor" in r.path.lower() and "{" in r.path]
    if deletes:
        deletes.sort(key=lambda r: len(r.path))
        return "DELETE", deletes[0].path
    return None


def _fill_path(path: str, namespace: str, memory_id: str) -> str:
    out = []
    for segment in path.split("/"):
        if segment.startswith("{") and segment.endswith("}"):
            name = segment[1:-1].split(":")[0].lower()
            out.append(namespace if ("namespace" in name or name in {"ns", "agent"}) else memory_id)
        else:
            out.append(segment)
    return "/".join(out)


def _request(
    client: TestClient,
    method: str,
    path: str,
    headers: Optional[dict[str, str]],
    payload: dict[str, Any],
    namespace: str = ALPHA_AGENT,
    memory_id: str = "missing-memory-id",
) -> Any:
    url = _fill_path(path, namespace, memory_id)
    if method in ("GET", "DELETE"):
        params = {k: v for k, v in payload.items() if not isinstance(v, dict)}
        return client.request(method, url, headers=headers or {}, params=params)
    return client.request(method, url, headers=headers or {}, json=payload)


def _ingest_payload(content: str, namespace: Optional[str] = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "content": content, "text": content, "message": content,
        "role": "user", "tags": ["pytest"], "metadata": {"source": "pytest"}, "source_ref": "pytest",
    }
    if namespace is not None:
        body["namespace"] = namespace
    return body


def _query_payload(text: str, namespace: Optional[str] = None) -> dict[str, Any]:
    body: dict[str, Any] = {"query": text, "text": text, "q": text, "k": 5, "top_k": 5}
    if namespace is not None:
        body["namespace"] = namespace
    return body


# --------------------------------------------------------------------------- fixtures


@dataclass
class Harness:
    app: FastAPI
    client: TestClient
    alpha: dict[str, str]
    beta: Optional[dict[str, str]]
    header_style: Callable[[str], dict[str, str]]
    alpha_ns: str = ALPHA_AGENT
    extra: dict[str, Any] = field(default_factory=dict)


HEADER_STYLES: tuple[Callable[[str], dict[str, str]], ...] = (
    lambda key: {"X-API-Key": key},
    lambda key: {"Authorization": f"Bearer {key}"},
)


@pytest.fixture()
def env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = str(tmp_path / "ai_brains_test.db")
    keys_json = json.dumps({ALPHA_KEY: ALPHA_AGENT, BETA_KEY: BETA_AGENT})
    for name in POSTGRES_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
        for prefix in ENV_PREFIXES:
            monkeypatch.delenv(prefix + name, raising=False)
    for prefix in ENV_PREFIXES:
        for name in ("STORAGE_BACKEND", "BACKEND", "STORE", "STORAGE"):
            monkeypatch.setenv(prefix + name, "sqlite")
        for name in ("SQLITE_PATH", "DB_PATH", "DATABASE_PATH", "SQLITE_DB"):
            monkeypatch.setenv(prefix + name, db_path)
        monkeypatch.setenv(prefix + "API_KEYS", keys_json)
        monkeypatch.setenv(prefix + "REDACTION_ENABLED", "true")


@pytest.fixture()
def app(env: None) -> FastAPI:
    api = pytest.importorskip("ai_brains.api")
    return _build_app(api)


@pytest.fixture()
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


def _probe(client: TestClient, app: FastAPI, key: str) -> Optional[Callable[[str], dict[str, str]]]:
    target = _route(app, "ingest") or _route(app, "export") or _route(app, "query")
    if target is None:
        return None
    method, path = target
    for style in HEADER_STYLES:
        payload = _ingest_payload("probe entry " + uuid.uuid4().hex[:8])
        resp = _request(client, method, path, style(key), payload)
        if resp.status_code not in AUTH_REJECT and resp.status_code < 500:
            return style
    return None


@pytest.fixture()
def harness(app: FastAPI, client: TestClient) -> Harness:
    api = importlib.import_module("ai_brains.api")
    alpha_key, beta_key = ALPHA_KEY, BETA_KEY
    style = _probe(client, app, alpha_key)
    if style is None:
        service = _find_service(app, api)
        if service is not None:
            alpha_key = _provision_key(service, ALPHA_AGENT, ALPHA_KEY) or ALPHA_KEY
            beta_key = _provision_key(service, BETA_AGENT, BETA_KEY) or BETA_KEY
            style = _probe(client, app, alpha_key)
    if style is None:
        pytest.skip("could not establish a valid API key for the test agent")
    beta_style_ok = _probe(client, app, beta_key) is not None
    return Harness(
        app=app,
        client=client,
        alpha=style(alpha_key),
        beta=style(beta_key) if beta_style_ok else None,
        header_style=style,
    )


def _ingest(h: Harness, content: str, headers: Optional[dict[str, str]] = None) -> tuple[Any, list[str]]:
    target = _route(h.app, "ingest")
    assert target is not None, "no ingest route"
    method, path = target
    resp = _request(h.client, method, path, headers or h.alpha, _ingest_payload(content))
    assert resp.status_code < 300, resp.text
    payload = resp.json()
    namespaces = [v for v in _find_values(payload, ("namespace",)) if isinstance(v, str)]
    if namespaces and headers is None:
        h.alpha_ns = namespaces[0]
    return resp, _extract_ids(payload)


# --------------------------------------------------------------------------- tests: FR9


def test_routes_cover_all_required_operations(app: FastAPI) -> None:
    for op in ("ingest", "query", "context", "feedback", "export"):
        assert _route(app, op) is not None, f"missing REST route for {op}"
    assert _forget_route(app) is not None, "missing REST route for forget"


def test_ingest_then_query_returns_memory(harness: Harness) -> None:
    token = "[REDACTED:assigned_secret]" + uuid.uuid4().hex[:6]
    _, ids = _ingest(harness, f"The user prefers {token} tea in the morning.")
    assert ids, "ingest response should include memory ids"
    method, path = _route(harness.app, "query")  # type: ignore[misc]
    resp = _request(harness.client, method, path, harness.alpha, _query_payload(f"{token} tea"), harness.alpha_ns)
    assert resp.status_code == 200, resp.text
    assert token in _json_or_text(resp)


def test_context_returns_block_and_trace(harness: Harness) -> None:
    token = "[REDACTED:assigned_secret]" + uuid.uuid4().hex[:6]
    _ingest(harness, f"Project codename is {token}.")
    method, path = _route(harness.app, "context")  # type: ignore[misc]
    body = _query_payload(f"what is the {token} codename")
    body.update({"budget": 512, "token_budget": 512, "trace": True})
    resp = _request(harness.client, method, path, harness.alpha, body, harness.alpha_ns)
    assert resp.status_code == 200, resp.text
    text = _json_or_text(resp)
    assert token in text
    data = resp.json()
    candidates = _find_values(data, ("candidates",))
    assert candidates, "context response should include a retrieval trace with candidates"
    first = next((c for c in candidates if isinstance(c, list) and c), None)
    assert first is not None
    entry = first[0]
    for component in ("similarity", "recency", "importance"):
        assert component in json.dumps(entry)


def test_feedback_is_accepted(harness: Harness) -> None:
    _, ids = _ingest(harness, "Deploys happen on Tuesdays.")
    assert ids
    method, path = _route(harness.app, "feedback")  # type: ignore[misc]
    body = {
        "memory_ids": ids, "ids": ids, "memory_id": ids[0], "id": ids[0],
        "positive": True, "outcome": "positive", "signal": "positive",
    }
    resp = _request(harness.client, method, path, harness.alpha, body, harness.alpha_ns, ids[0])
    assert resp.status_code < 300, resp.text


def test_export_contains_ingested_memory(harness: Harness) -> None:
    token = "[REDACTED:assigned_secret]" + uuid.uuid4().hex[:6]
    _ingest(harness, f"Remember the {token} incident.")
    method, path = _route(harness.app, "export", prefer=("GET", "POST"))  # type: ignore[misc]
    resp = _request(harness.client, method, path, harness.alpha, {"namespace": harness.alpha_ns}, harness.alpha_ns)
    assert resp.status_code == 200, resp.text
    assert token in _json_or_text(resp)


def test_forget_removes_memory(harness: Harness) -> None:
    token = "[REDACTED:assigned_secret]" + uuid.uuid4().hex[:6]
    _, ids = _ingest(harness, f"Temporary note about {token}.")
    assert ids
    method, path = _forget_route(harness.app)  # type: ignore[misc]
    body = {"memory_id": ids[0], "id": ids[0], "ids": ids, "memory_ids": ids, "hard": True}
    resp = _request(harness.client, method, path, harness.alpha, body, harness.alpha_ns, ids[0])
    assert resp.status_code < 300, resp.text
    export = _route(harness.app, "export", prefer=("GET", "POST"))
    if export is not None:
        em, ep = export
        after = _request(harness.client, em, ep, harness.alpha, {"namespace": harness.alpha_ns}, harness.alpha_ns)
        assert after.status_code == 200, after.text
        assert token not in _json_or_text(after)


# --------------------------------------------------------------------------- tests: SEC2


def test_every_protected_route_requires_api_key(app: FastAPI, client: TestClient) -> None:
    routes = _protected_routes(app)
    assert routes, "API exposes no protected routes"
    for r in routes:
        method = sorted(r.methods - {"HEAD", "OPTIONS"})[0]
        resp = _request(client, method, r.path, None, _ingest_payload("unauthenticated"))
        assert resp.status_code in MISSING_REJECT, f"{method} {r.path} accepted a request without key: {resp.status_code}"


def test_invalid_api_key_is_rejected(app: FastAPI, client: TestClient) -> None:
    for r in _protected_routes(app):
        method = sorted(r.methods - {"HEAD", "OPTIONS"})[0]
        for style in HEADER_STYLES:
            resp = _request(client, method, r.path, style(INVALID_KEY), _ingest_payload("bad key"))
            assert resp.status_code in AUTH_REJECT, f"{method} {r.path} accepted invalid key: {resp.status_code}"


def test_agent_cannot_read_foreign_namespace(harness: Harness) -> None:
    if harness.beta is None:
        pytest.skip("second agent key not available")
    token = "[REDACTED:assigned_secret]" + uuid.uuid4().hex[:6]
    _ingest(harness, f"Alpha private secret phrase {token}.")

    export = _route(harness.app, "export", prefer=("GET", "POST"))
    assert export is not None
    em, ep = export
    resp = _request(harness.client, em, ep, harness.beta, {"namespace": harness.alpha_ns}, harness.alpha_ns)
    assert resp.status_code in {401, 403, 404} or token not in _json_or_text(resp)

    qm, qp = _route(harness.app, "query")  # type: ignore[misc]
    body = _query_payload(token, harness.alpha_ns)
    body["namespaces"] = [harness.alpha_ns]
    resp = _request(harness.client, qm, qp, harness.beta, body, harness.alpha_ns)
    assert resp.status_code in {401, 403, 404} or token not in _json_or_text(resp)


def test_agent_own_query_does_not_leak_other_agent_memories(harness: Harness) -> None:
    if harness.beta is None:
        pytest.skip("second agent key not available")
    token = "jadeotter" + uuid.uuid4().hex[:6]
    _ingest(harness, f"Alpha only knows {token}.")
    qm, qp = _route(harness.app, "query")  # type: ignore[misc]
    resp = _request(harness.client, qm, qp, harness.beta, _query_payload(token), BETA_AGENT)
    assert resp.status_code == 200, resp.text
    assert token not in _json_or_text(resp)
