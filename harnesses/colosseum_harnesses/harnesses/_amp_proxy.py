"""The counting model proxy between AMP1's agent and the model provider.

It serves both of AMP's model wires the benchmark uses: Anthropic Messages
(``/v1/messages``, Claude) and OpenAI chat completions (``/chat/completions``,
GPT, through AMP's own ``OpenAIChatClient``).

AMP1's agent process sends every model request here instead of to the
provider (its model profile's ``endpoint``). The proxy adds the API key, which
therefore never reaches the agent process or the code the model writes, counts
every generation request against the benchmark's call budget (retries
included), and records endpoint failures.

When the budget is spent, or once the episode is over, a request is refused
with HTTP 429 and a body that names a budget: AMP's model clients (every wire:
``amp.agents.llm.base.budget_exhausted`` runs before any client's own error
handling) treat that as ``BudgetExhausted``, which is never retried, and the
agent ends at once.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager, suppress
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

BUDGET_DETAIL = "LLM call budget exhausted"
#: The refusal's message. AMP's client recognises a spent budget by HTTP 402/403/429 and the word
#: "budget" in the body (amp.agents.llm.base.budget_exhausted).
_REFUSED = "harness-bench refused the request: LLM call budget exhausted"
_CLOSED = "harness-bench refused the request: the episode is over (no call budget left for it)"
_START_TIMEOUT_S = 30.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class StandingNotes:
    """Text added to the conversation AMP's agent sends, where it first went and in every later request.

    AMP's agent keeps its conversation to itself and has no hook for news from outside, so a
    note (a task message) is written into the request body on its way upstream: at the end of
    the newest message of the first request after the note arrived (the tool results, or the
    first or a nudging user turn, that the model reads next), and onto that same message again
    in every later request, as if the agent had sent it there itself. AMP's message list only
    grows, so the message is found again by the ids of the tool results in it, else by its
    position. Both wires: Anthropic Messages (a text block after the user turn's tool results)
    and OpenAI chat completions (a text part of the tool message, or text of the user message).
    """

    def __init__(self) -> None:
        #: (position, tool-result ids, text) of every note placed so far.
        self._placed: list[tuple[int, tuple[str, ...], str]] = []

    @property
    def placed(self) -> list[str]:
        return [text for _, _, text in self._placed]

    @staticmethod
    def _ids(message: Any) -> tuple[str, ...]:
        if not isinstance(message, dict):
            return ()
        if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
            return (message["tool_call_id"],)
        content = message.get("content")
        if not isinstance(content, list):
            return ()
        return tuple(str(b.get("tool_use_id")) for b in content
                     if isinstance(b, dict) and b.get("type") == "tool_result")

    @staticmethod
    def _append(message: dict, text: str) -> None:
        content = message.get("content")
        if isinstance(content, list):
            content.append({"type": "text", "text": text})
        elif isinstance(content, str) and content:
            message["content"] = f"{content}\n\n{text}"
        else:
            message["content"] = text

    def _target(self, messages: list, position: int, ids: tuple[str, ...]) -> dict | None:
        if 0 <= position < len(messages) and self._ids(messages[position]) == ids:
            return messages[position]
        if ids:
            for message in messages:
                if self._ids(message) == ids:
                    return message
        if 0 <= position < len(messages):
            return messages[position]
        return None

    def apply(self, body: dict, new: list[str]) -> dict:
        """``body`` with every note placed so far, and ``new`` placed on its newest message.

        ``new`` must be empty when the body has no messages (see :meth:`can_place`).
        """
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            assert not new, "no message to place the notes on"
            return body
        if new:
            position = len(messages) - 1
            self._placed.append((position, self._ids(messages[position]), "\n".join(new)))
        for position, ids, text in self._placed:
            target = self._target(messages, position, ids)
            if target is not None:
                self._append(target, text)
        return body

    @staticmethod
    def can_place(body: dict) -> bool:
        messages = body.get("messages")
        return isinstance(messages, list) and bool(messages) and isinstance(messages[-1], dict)


class _ThreadServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self):  # signal handlers belong to the main thread
        yield


class ModelProxy:
    """Forwards model requests upstream with the key added, and counts them."""

    #: Paths whose POSTs are model requests (generation), as opposed to e.g. token counting.
    GENERATION = ("/messages", "/chat/completions")
    _DROPPED = {"host", "content-length", "authorization", "x-api-key", "connection", "accept-encoding"}

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        wire: str,
        budget: int,
        on_exhausted: Callable[[], None],
        episode_over: Callable[[], bool] | None = None,
        rewrite: Callable[[dict], dict] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.wire = wire
        self.budget = int(budget)
        self.on_exhausted = on_exhausted
        #: Asked before each model request: whether the agent has already marked its episode over.
        self.episode_over = episode_over
        #: Applied to each generation request's JSON body before it goes upstream.
        self.rewrite = rewrite
        self.calls = 0
        self.exhausted = False
        #: Set once the episode is over: later requests are refused and not counted.
        self.closed = False
        self.refused_after_close = 0
        #: Endpoint failures since the last successful model request.
        self.failures: list[str] = []
        self.log: list[dict[str, Any]] = []
        self.app = Starlette(routes=[Route("/{path:path}", self._handle, methods=["GET", "POST"])])
        self._client: httpx.AsyncClient | None = None
        self._server: _ThreadServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def only_failures(self) -> bool:
        """Whether the endpoint has failed every request since the last one it answered."""
        return bool(self.failures)

    # -- serving --
    def start(self) -> None:
        self.port = free_port()
        self._server = _ThreadServer(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning",
                           access_log=False, lifespan="on")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True, name="amp-model-proxy")
        self._thread.start()
        deadline = time.monotonic() + _START_TIMEOUT_S
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("could not start the model proxy")
            time.sleep(0.01)

    def close(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)
        client, self._client = self._client, None
        if client is not None:
            with suppress(Exception):
                asyncio.run(client.aclose())

    # -- forwarding --
    def _upstream(self, path: str) -> str:
        path = "/" + path.lstrip("/")
        if path.startswith("/v1/") and self.base_url.endswith("/v1"):
            path = path[3:]
        return self.base_url + path

    def _headers(self, request: Request) -> dict[str, str]:
        headers = {key: value for key, value in request.headers.items() if key.lower() not in self._DROPPED}
        # The body is relayed as raw bytes without its Content-Encoding, so ask for it
        # uncompressed (httpx would otherwise offer gzip, deflate and zstd on its own).
        headers["accept-encoding"] = "identity"
        if self.api_key:
            if self.wire == "messages":
                headers["x-api-key"] = self.api_key
            else:
                headers["authorization"] = f"Bearer {self.api_key}"
        return headers

    def _refusal(self, message: str) -> JSONResponse:
        if self.wire == "messages":
            body = {"type": "error", "error": {"type": "rate_limit_error", "message": message}}
        else:
            body = {"error": {"message": message, "type": "insufficient_quota", "code": "budget_exhausted"}}
        return JSONResponse(body, status_code=429)

    async def _handle(self, request: Request) -> Response:
        path = request.path_params["path"]
        generation = request.method == "POST" and ("/" + path.rstrip("/")).endswith(self.GENERATION)
        if generation:
            if not self.closed and self.episode_over is not None and self.episode_over():
                self.closed = True
            if self.closed:
                self.refused_after_close += 1
                return self._refusal(_CLOSED)
            if self.calls >= self.budget:
                if not self.exhausted:
                    self.exhausted = True
                    self.on_exhausted()
                return self._refusal(_REFUSED)
            self.calls += 1
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=30.0))
        body = await request.body()
        if generation and self.rewrite is not None:
            with suppress(ValueError, TypeError, AttributeError):
                body = json.dumps(self.rewrite(json.loads(body))).encode()
        started = time.monotonic()
        entry: dict[str, Any] = {"call": self.calls if generation else None, "path": "/" + path,
                                 "request_bytes": len(body)}
        try:
            upstream = await self._client.send(
                self._client.build_request(request.method, self._upstream(path), content=body,
                                           headers=self._headers(request), params=request.query_params),
                stream=True,
            )
        except httpx.HTTPError as exc:
            message = f"LLM request failed: connection error: {type(exc).__name__}: {exc}"
            self.failures.append(message)
            entry.update(status=None, error=message, seconds=round(time.monotonic() - started, 2))
            self.log.append(entry)
            return JSONResponse({"type": "error", "error": {"type": "api_error", "message": message}},
                                status_code=502)
        if upstream.status_code >= 500 or upstream.status_code in (408, 429, 529):
            self.failures.append(f"LLM request rejected: upstream HTTP {upstream.status_code}")
        elif generation and upstream.status_code < 400:
            self.failures.clear()
        entry.update(status=upstream.status_code)
        log = self.log

        async def body_stream():
            size = 0
            try:
                async for chunk in upstream.aiter_raw():
                    size += len(chunk)
                    yield chunk
            finally:
                await upstream.aclose()
                entry.update(response_bytes=size, seconds=round(time.monotonic() - started, 2))
                log.append(entry)

        headers = {k: v for k, v in upstream.headers.items()
                   if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding")}
        return StreamingResponse(body_stream(), status_code=upstream.status_code, headers=headers)
