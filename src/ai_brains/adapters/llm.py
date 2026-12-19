"""LLM adapters for AI brains.

Two implementations of the ``LLMAdapter`` port live here:

* ``EchoLLM``: a deterministic, offline adapter. It needs no network access and
  is the default, so the core works without any external service (NFR1).
* ``OpenAICompatibleLLM``: an optional adapter that talks to any HTTP endpoint
  implementing the OpenAI ``/chat/completions`` API, such as OpenAI, vLLM,
  Ollama, LM Studio or llama.cpp server.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx

from ai_brains.ports import LLMAdapter

__all__ = ["EchoLLM", "LLMError", "OpenAICompatibleLLM"]


class LLMError(RuntimeError):
    """Raised when an LLM backend fails or returns an unusable response."""


class EchoLLM(LLMAdapter):
    """Deterministic offline adapter that echoes its input.

    It returns the prompt with surrounding whitespace removed. If ``max_chars``
    is set, the output is truncated to that many characters. The same input
    always produces the same output, which makes it suitable for tests and for
    air-gapped deployments.
    """

    id: str = "echo"

    def __init__(self, max_chars: int | None = None) -> None:
        if max_chars is not None and max_chars <= 0:
            raise ValueError("max_chars must be a positive integer or None")
        self.max_chars = max_chars

    def complete(self, prompt: str) -> str:
        text = prompt.strip()
        if self.max_chars is not None and len(text) > self.max_chars:
            text = text[: self.max_chars].rstrip()
        return text

    def __repr__(self) -> str:
        return f"EchoLLM(max_chars={self.max_chars!r})"


class OpenAICompatibleLLM(LLMAdapter):
    """Adapter for OpenAI-compatible ``/chat/completions`` HTTP endpoints.

    The API key is optional because many self-hosted servers do not require
    one. The key is never included in ``repr`` output or in error messages.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = 512,
        timeout: float = 30.0,
        extra_headers: dict[str, str] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must not be empty")
        if not model:
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer or None")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = [REDACTED:assigned_secret]
        self.timeout = timeout
        self._api_key = api_key

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if extra_headers:
            headers.update(extra_headers)
        self._headers = headers

        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    @property
    def id(self) -> str:
        return f"openai-compatible:{self.model}"

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _build_payload(self, prompt: str) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        return payload

    @staticmethod
    def _extract_text(data: Any) -> str:
        try:
            choices = data["choices"]
            first = choices[0]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response did not contain any choices") from exc

        message = first.get("message") if isinstance(first, dict) else None
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                ]
                return "".join(parts).strip()

        # Legacy completions-style response.
        text = first.get("text") if isinstance(first, dict) else None
        if isinstance(text, str):
            return text.strip()

        raise LLMError("LLM response did not contain text content")

    def complete(self, prompt: str) -> str:
        try:
            response = self._client.post(
                self.endpoint,
                json=self._build_payload(prompt),
                headers=self._headers,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"LLM request timed out after {self.timeout}s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            raise LLMError(
                f"LLM endpoint returned HTTP {response.status_code}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("LLM endpoint returned invalid JSON") from exc

        return self._extract_text(data)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatibleLLM:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleLLM(base_url={self.base_url!r}, model={self.model!r}, "
            f"api_key={'***' if self._api_key else None})"
        )
