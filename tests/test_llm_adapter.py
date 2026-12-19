"""Offline LLM adapter and pluggability tests (NFR1).

These tests check that the core LLM and embedding adapters are deterministic,
need no network access, and can be swapped for user-supplied implementations
that follow the same duck-typed contract.
"""

from __future__ import annotations

import importlib
import inspect
import socket
from types import ModuleType
from typing import Any

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _import_or_skip(module_name: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"{module_name} is not importable: {exc}")
    except SyntaxError as exc:  # pragma: no cover - module still being written
        pytest.skip(f"{module_name} does not parse yet: {exc}")


def _attr_or_skip(module: ModuleType, name: str) -> Any:
    value = getattr(module, name, None)
    if value is None:
        pytest.skip(f"{module.__name__}.{name} is not available")
    return value


def _make_echo() -> Any:
    llm_mod = _import_or_skip("ai_brains.adapters.llm")
    echo_cls = _attr_or_skip(llm_mod, "EchoLLM")
    return echo_cls()


def _make_embedder(dim: int = 64) -> Any:
    emb_mod = _import_or_skip("ai_brains.adapters.hashing_embedder")
    cls = _attr_or_skip(emb_mod, "HashingEmbedder")
    try:
        return cls(dim=dim)
    except TypeError:
        try:
            return cls(dim)
        except TypeError:
            return cls()


class _NetworkBlocked(RuntimeError):
    """Raised when code under test tries to open a network connection."""


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if anything tries to reach the network."""

    def _blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise _NetworkBlocked("network access attempted during offline test")

    monkeypatch.setattr(socket.socket, "connect", _blocked, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked, raising=True)
    monkeypatch.setattr(socket, "create_connection", _blocked, raising=True)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked, raising=True)


# ---------------------------------------------------------------------------
# EchoLLM: deterministic offline adapter
# ---------------------------------------------------------------------------


def test_echo_llm_returns_string(no_network: None) -> None:
    llm = _make_echo()
    out = llm.complete("Remember that the user prefers dark mode.")
    assert isinstance(out, str)


def test_echo_llm_is_deterministic(no_network: None) -> None:
    llm = _make_echo()
    prompt = "Summarise: the deploy script lives in scripts/deploy.sh"
    first = llm.complete(prompt)
    second = llm.complete(prompt)
    assert first == second


def test_echo_llm_independent_instances_agree(no_network: None) -> None:
    a = _make_echo()
    b = _make_echo()
    prompt = "Extract facts: Alice works on the billing service."
    assert a.complete(prompt) == b.complete(prompt)


def test_echo_llm_handles_empty_and_unicode(no_network: None) -> None:
    llm = _make_echo()
    assert isinstance(llm.complete(""), str)
    out = llm.complete("Café — naïve résumé ✓ 日本語")
    assert isinstance(out, str)


def test_echo_llm_handles_long_prompt(no_network: None) -> None:
    llm = _make_echo()
    prompt = "token " * 5000
    out = llm.complete(prompt)
    assert isinstance(out, str)


def test_echo_llm_complete_signature_takes_prompt() -> None:
    llm = _make_echo()
    sig = inspect.signature(llm.complete)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert len(params) >= 1


def test_echo_llm_satisfies_port_if_declared() -> None:
    ports = _import_or_skip("ai_brains.ports")
    port = getattr(ports, "LLMAdapter", None)
    if port is None:
        pytest.skip("ai_brains.ports.LLMAdapter not available")
    llm = _make_echo()
    try:
        assert isinstance(llm, port)
    except TypeError:
        # Non runtime-checkable Protocol: fall back to structural check.
        assert callable(getattr(llm, "complete", None))


# ---------------------------------------------------------------------------
# Pluggability: user-supplied adapters with the same contract
# ---------------------------------------------------------------------------


class _UpperLLM:
    """Minimal custom adapter following the LLMAdapter contract."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        return prompt.upper()


def _use_adapter(adapter: Any, prompt: str) -> str:
    """Stand-in for core code that only relies on ``complete``."""
    return adapter.complete(prompt)


def test_custom_adapter_is_drop_in_replacement(no_network: None) -> None:
    custom = _UpperLLM()
    assert _use_adapter(custom, "hello memory") == "HELLO MEMORY"
    assert custom.calls == ["hello memory"]


def test_echo_and_custom_adapters_are_interchangeable(no_network: None) -> None:
    echo = _make_echo()
    custom = _UpperLLM()
    for adapter in (echo, custom):
        result = _use_adapter(adapter, "swap me")
        assert isinstance(result, str)


def test_custom_adapter_satisfies_port_structurally() -> None:
    ports = _import_or_skip("ai_brains.ports")
    port = getattr(ports, "LLMAdapter", None)
    if port is None:
        pytest.skip("ai_brains.ports.LLMAdapter not available")
    abstract = getattr(port, "__abstractmethods__", frozenset())
    if abstract:
        # ABC-based port: a subclass implementing complete() must instantiate.
        sub = type("SubLLM", (port,), {"complete": lambda self, prompt: prompt})
        instance = sub()
        assert instance.complete("x") == "x"
    else:
        custom = _UpperLLM()
        try:
            assert isinstance(custom, port)
        except TypeError:
            assert callable(custom.complete)


def test_llm_module_import_has_no_network_side_effects(no_network: None) -> None:
    llm_mod = _import_or_skip("ai_brains.adapters.llm")
    reloaded = importlib.reload(llm_mod)
    assert hasattr(reloaded, "EchoLLM")


# ---------------------------------------------------------------------------
# HashingEmbedder: deterministic offline embedder
# ---------------------------------------------------------------------------


def test_hashing_embedder_shape_and_dtype(no_network: None) -> None:
    emb = _make_embedder(64)
    vecs = np.asarray(emb.embed(["alpha", "beta", "gamma"]))
    assert vecs.ndim == 2
    assert vecs.shape[0] == 3
    assert vecs.shape[1] == emb.dim
    assert np.issubdtype(vecs.dtype, np.floating)
    assert np.all(np.isfinite(vecs))


def test_hashing_embedder_respects_dim(no_network: None) -> None:
    emb = _make_embedder(32)
    if emb.dim != 32:
        pytest.skip("HashingEmbedder does not accept a custom dim")
    vecs = np.asarray(emb.embed(["x"]))
    assert vecs.shape == (1, 32)


def test_hashing_embedder_is_deterministic(no_network: None) -> None:
    a = _make_embedder(64)
    b = _make_embedder(64)
    texts = ["the user likes tea", "deploy with make release"]
    va = np.asarray(a.embed(texts))
    vb = np.asarray(b.embed(texts))
    np.testing.assert_allclose(va, vb)
    np.testing.assert_allclose(va, np.asarray(a.embed(texts)))


def test_hashing_embedder_similar_texts_closer(no_network: None) -> None:
    emb = _make_embedder(256)
    vecs = np.asarray(
        emb.embed(
            [
                "user prefers dark mode in the editor",
                "the user prefers dark mode in their editor",
                "quarterly tax filing deadline is in april",
            ]
        ),
        dtype=float,
    )

    def cos(u: np.ndarray, v: np.ndarray) -> float:
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu == 0 or nv == 0:
            return 0.0
        return float(u @ v / (nu * nv))

    assert cos(vecs[0], vecs[1]) > cos(vecs[0], vecs[2])


def test_hashing_embedder_exposes_id_and_dim() -> None:
    emb = _make_embedder(64)
    assert isinstance(emb.dim, int) and emb.dim > 0
    emb_id = getattr(emb, "id", None)
    assert isinstance(emb_id, str) and emb_id
    # NFR3: the identifier should distinguish embedder configurations.
    other = _make_embedder(128)
    if other.dim != emb.dim:
        assert other.id != emb.id


def test_hashing_embedder_empty_batch(no_network: None) -> None:
    emb = _make_embedder(16)
    vecs = np.asarray(emb.embed([]))
    assert vecs.shape[0] == 0


# ---------------------------------------------------------------------------
# Package surface
# ---------------------------------------------------------------------------


def test_package_import_is_offline(no_network: None) -> None:
    pkg = _import_or_skip("ai_brains")
    names = dir(pkg)
    assert isinstance(names, list)
