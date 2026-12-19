"""CLI command tests (FR9).

The CLI is exercised through Typer's ``CliRunner``. The service layer is
replaced with a recording fake, so these tests check the command surface
(argument parsing, dispatch and output formatting) without depending on a
particular storage backend.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from ai_brains import cli

runner = CliRunner()


# --------------------------------------------------------------------------- #
# Helpers / fakes
# --------------------------------------------------------------------------- #


def _get_app() -> typer.Typer:
    app = getattr(cli, "app", None)
    if app is None:
        pytest.skip("ai_brains.cli does not expose a Typer 'app'")
    return app


class FlexResult(dict):
    """A dict that also supports attribute access, so the CLI can treat it
    either as a mapping or as a domain object."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc

    def to_dict(self) -> dict[str, Any]:
        return dict(self)


CONTEXT_TEXT = "## Relevant memories\n- user prefers tea"


def _memory(content: str = "user prefers tea") -> FlexResult:
    return FlexResult(
        id="mem-1",
        namespace="agent-a",
        kind="semantic",
        content=content,
        tags=["prefs"],
        importance=0.7,
        strength=1.0,
        archived=False,
    )


def _trace() -> FlexResult:
    return FlexResult(
        query="what does the user drink?",
        namespaces=["agent-a"],
        candidates=[
            FlexResult(
                item=_memory(),
                similarity=0.9,
                recency=0.8,
                importance=0.7,
                score=0.82,
                included=True,
                reason="within budget",
            )
        ],
        token_budget=256,
        tokens_used=12,
    )


class RecordingService:
    """Accepts any method name and records the call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)

        def method(*args: Any, **kwargs: Any) -> Any:
            recorded = dict(kwargs)
            if args:
                recorded["__args__"] = list(args)
            self.calls.append((name, recorded))
            return self._result_for(name)

        return method

    @staticmethod
    def _result_for(name: str) -> Any:
        lname = name.lower()
        if "context" in lname:
            block = FlexResult(
                text=CONTEXT_TEXT,
                context=CONTEXT_TEXT,
                block=CONTEXT_TEXT,
                prompt=CONTEXT_TEXT,
                tokens_used=12,
                token_budget=256,
                trace=_trace(),
            )
            return block
        if any(k in lname for k in ("query", "retrieve", "search", "list")):
            return [
                FlexResult(
                    {
                        **_memory(),
                        "item": _memory(),
                        "similarity": 0.9,
                        "recency": 0.8,
                        "importance": 0.7,
                        "score": 0.82,
                        "included": True,
                        "reason": "top-k",
                    }
                )
            ]
        if "ingest" in lname or "add" in lname or "write" in lname:
            return [_memory()]
        if "export" in lname:
            return FlexResult(namespace="agent-a", items=[_memory()])
        if any(k in lname for k in ("forget", "delete", "consolidate", "purge")):
            return FlexResult(deleted=1, archived=0, count=1)
        if "feedback" in lname or "reinforce" in lname:
            return FlexResult(updated=1, ids=["mem-1"])
        return FlexResult(ok=True)

    def all_values(self) -> list[Any]:
        values: list[Any] = []
        for _, kwargs in self.calls:
            for value in kwargs.values():
                if isinstance(value, (list, tuple)):
                    values.extend(value)
                else:
                    values.append(value)
        return values


@pytest.fixture()
def fake_service(monkeypatch: pytest.MonkeyPatch) -> RecordingService:
    service = RecordingService()
    monkeypatch.setattr(cli, "_build_service", lambda *a, **k: service)
    return service


def _contains(values: list[Any], needle: str) -> bool:
    for value in values:
        if isinstance(value, str) and needle in value:
            return True
        if isinstance(value, dict) and any(
            isinstance(v, str) and needle in v for v in value.values()
        ):
            return True
    return False


# --------------------------------------------------------------------------- #
# Command surface
# --------------------------------------------------------------------------- #


def test_help_lists_core_commands() -> None:
    app = _get_app()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    out = result.output.lower()
    for command in ("ingest", "query", "context", "feedback", "forget", "export"):
        assert command in out, f"command {command!r} missing from CLI help"


@pytest.mark.parametrize(
    "command", ["ingest", "query", "context", "feedback", "forget", "export"]
)
def test_each_command_has_help(command: str) -> None:
    app = _get_app()
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
    assert "usage" in result.output.lower()


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #


def test_ingest_passes_content_to_service(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app,
        ["ingest", "I prefer green tea", "--namespace", "agent-a", "--tag", "prefs"],
    )
    assert result.exit_code == 0, result.output
    assert fake_service.calls, "service was not called"
    assert _contains(fake_service.all_values(), "I prefer green tea")


def test_ingest_reads_stdin_when_content_omitted(
    fake_service: RecordingService,
) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["ingest", "--namespace", "agent-a"], input="message from stdin\n"
    )
    assert result.exit_code == 0, result.output
    assert _contains(fake_service.all_values(), "message from stdin")


def test_ingest_reads_stdin_with_dash(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["ingest", "-", "--namespace", "agent-a"], input="dash stdin text"
    )
    assert result.exit_code == 0, result.output
    assert _contains(fake_service.all_values(), "dash stdin text")


def test_ingest_rejects_invalid_kind(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["ingest", "hello", "--namespace", "agent-a", "--kind", "bogus-kind"]
    )
    assert result.exit_code != 0


def test_ingest_rejects_out_of_range_importance(
    fake_service: RecordingService,
) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["ingest", "hello", "--namespace", "agent-a", "--importance", "1.5"]
    )
    assert result.exit_code != 0
    assert not fake_service.calls


# --------------------------------------------------------------------------- #
# query
# --------------------------------------------------------------------------- #


def test_query_outputs_results(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["query", "what does the user drink?", "--namespace", "agent-a", "-k", "3"]
    )
    assert result.exit_code == 0, result.output
    assert fake_service.calls
    assert _contains(fake_service.all_values(), "what does the user drink?")
    assert "user prefers tea" in result.output


def test_query_rejects_zero_top_k(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["query", "anything", "--namespace", "agent-a", "--top-k", "0"]
    )
    assert result.exit_code != 0
    assert not fake_service.calls


def test_query_requires_text() -> None:
    app = _get_app()
    result = runner.invoke(app, ["query"])
    assert result.exit_code != 0


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #


def test_context_text_only_prints_block(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app,
        [
            "context",
            "what does the user drink?",
            "--namespace",
            "agent-a",
            "--budget",
            "256",
            "--text-only",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "user prefers tea" in result.output
    assert _contains(fake_service.all_values(), "what does the user drink?")


def test_context_with_trace_includes_components(
    fake_service: RecordingService,
) -> None:
    app = _get_app()
    result = runner.invoke(
        app,
        ["context", "what does the user drink?", "--namespace", "agent-a", "--trace"],
    )
    assert result.exit_code == 0, result.output
    out = result.output.lower()
    assert "similarity" in out or "user prefers tea" in out


def test_context_rejects_zero_budget(fake_service: RecordingService) -> None:
    app = _get_app()
    result = runner.invoke(
        app, ["context", "q", "--namespace", "agent-a", "--budget", "0"]
    )
    assert result.exit_code != 0
    assert not fake_service.calls


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


class _Colour(enum.Enum):
    RED = "red"


@dataclass
class _Point:
    x: int
    when: datetime
    colour: _Colour


def test_dumps_produces_valid_json_for_rich_values() -> None:
    value = {
        "point": _Point(1, datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc), _Colour.RED),
        "items": [1, 2.5, "x", None],
    }
    for pretty in (True, False):
        text = cli._dumps(value, pretty=pretty)
        assert isinstance(text, str)
        decoded = json.loads(text)
        assert decoded["items"] == [1, 2.5, "x", None]
        assert decoded["point"]["x"] == 1
        assert "2024-01-02" in decoded["point"]["when"]
        assert decoded["point"]["colour"] == "red"


def test_to_jsonable_handles_datetime_and_enum() -> None:
    now = datetime(2024, 5, 6, 7, 8, 9, tzinfo=timezone.utc)
    converted = cli._to_jsonable({"t": now, "c": _Colour.RED, "l": (1, 2)})
    json.dumps(converted)  # must not raise
    assert "2024-05-06" in converted["t"]
    assert converted["c"] == "red"
    assert list(converted["l"]) == [1, 2]


def test_emit_writes_json_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    cli._emit({"hello": "world"}, pretty=False)
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip()) == {"hello": "world"}


def test_fail_exits_with_nonzero_code() -> None:
    with pytest.raises((typer.Exit, SystemExit)) as excinfo:
        cli._fail("boom", code=3)
    exc = excinfo.value
    code = getattr(exc, "exit_code", getattr(exc, "code", None))
    assert code == 3


def test_split_csv() -> None:
    assert cli._split_csv(None) is None
    assert cli._split_csv(["a,b", "c", " d , e "]) == ["a", "b", "c", "d", "e"]


def test_parse_metadata() -> None:
    assert cli._parse_metadata(None) is None
    assert cli._parse_metadata(["k=v", "source=chat"]) == {"k": "v", "source": "chat"}


def test_parse_metadata_rejects_malformed_pair() -> None:
    with pytest.raises((typer.BadParameter, typer.Exit, SystemExit, ValueError)):
        cli._parse_metadata(["missing-separator"])


def test_validate_kinds_accepts_known_kinds() -> None:
    assert cli._validate_kinds(None) is None
    result = cli._validate_kinds(["episodic", "SEMANTIC", "procedural"])
    assert result is not None
    assert [k.lower() for k in result] == ["episodic", "semantic", "procedural"]


def test_validate_kinds_rejects_unknown_kind() -> None:
    with pytest.raises((typer.BadParameter, typer.Exit, SystemExit, ValueError)):
        cli._validate_kinds(["imaginary"])


def test_resolve_namespace_passes_explicit_value_through() -> None:
    assert cli._resolve_namespace("team-shared") == "team-shared"


def test_resolve_agent_passes_explicit_value_through() -> None:
    assert cli._resolve_agent("agent-x") == "agent-x"


def test_call_flexible_drops_unknown_kwargs() -> None:
    def func(a: int, b: int = 2) -> tuple[int, int]:
        return a, b

    assert cli._call_flexible(func, a=1, unknown="ignored") == (1, 2)
    assert cli._call_flexible(func, a=1, b=5) == (1, 5)


def test_call_flexible_passes_everything_to_var_kwargs() -> None:
    def func(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    assert cli._call_flexible(func, a=1, b="x") == {"a": 1, "b": "x"}


def test_invoke_uses_first_available_method_name() -> None:
    class Service:
        def build_context(self, query: str) -> str:
            return f"ctx:{query}"

    result = cli._invoke(Service(), ("context", "build_context"), query="hi", extra=1)
    assert result == "ctx:hi"


def test_invoke_fails_when_no_method_exists() -> None:
    class Empty:
        pass

    with pytest.raises((typer.Exit, SystemExit, AttributeError, NotImplementedError)):
        cli._invoke(Empty(), ("nope", "also_nope"))


def test_close_calls_service_close() -> None:
    service = RecordingService()
    cli._close(service)
    assert service.closed is True


def test_close_tolerates_service_without_close() -> None:
    cli._close(object())  # must not raise


def test_run_builds_service_and_closes_it(
    fake_service: RecordingService, capsys: pytest.CaptureFixture[str]
) -> None:
    cli._run(lambda svc: {"answer": 42}, pretty=False)
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip()) == {"answer": 42}
    assert fake_service.closed is True
