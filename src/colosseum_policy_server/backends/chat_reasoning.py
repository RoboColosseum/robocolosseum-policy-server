"""Decide whether reasoning stays on each assistant turn of a Chat Completions conversation.

Kimi K3.1 Pro always thinks, and Moonshot refuses a request whose earlier assistant tool-call
turns lost their ``reasoning_content``. Qwen4 (Alibaba's Qwen Cloud) thinks by default and
also expects its reasoning passed back as-is (``preserve_thinking``). Inspect's chat client sends
every provider's reasoning back, so this wrapper rebuilds the message the agent stores in its
history: with the reply's reasoning fields for these models, without them for the others.
Through OpenRouter the reasoning comes as ``reasoning_details``, which goes back unmodified.

It also adds the cached prompt tokens Moonshot reports at the top level of ``usage``, which the
chat client does not read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from inspect_robots_agent._llm import AssistantMessage

REASONING_FIELDS = ('reasoning_content', 'reasoning_details')


@dataclass(frozen=True)
class ReasoningMessage(AssistantMessage):
    """An assistant turn that carries the provider's reasoning fields back into the history."""

    reasoning: dict[str, Any] = field(default_factory=dict)

    def raw(self) -> dict[str, Any]:
        return {**super().raw(), **self.reasoning}


def _usage(payload: Any) -> dict[str, int] | None:
    usage = payload.get('usage') if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return None
    result = {}
    for source, target in (('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens')):
        if isinstance(usage.get(source), int):
            result[target] = usage[source]
    details = usage.get('prompt_tokens_details')
    cached = details.get('cached_tokens') if isinstance(details, dict) else usage.get('cached_tokens')
    if isinstance(cached, int):
        result['cache_read_input_tokens'] = cached
    return result or None


class ReasoningChatClient:
    """Wraps Inspect's ``ChatClient``; same ``complete()``, reasoning kept only when ``keep``."""

    def __init__(self, inner: Any, *, keep: bool = True) -> None:
        http = getattr(inner, '_http', None)
        if http is None or not hasattr(inner, 'complete'):
            raise ValueError('reasoning passthrough needs the Chat Completions client')
        self._inner = inner
        self._keep = keep
        self._reply: dict[str, Any] | None = None
        http.event_hooks.setdefault('response', []).append(self._record)

    def _record(self, response: Any) -> None:
        if response.status_code != 200 or not response.request.url.path.endswith('/chat/completions'):
            return
        response.read()
        try:
            self._reply = response.json()
        except ValueError:
            self._reply = None

    def complete(self, messages, tools, temperature=None, reasoning_effort=None):
        self._reply = None
        message = self._inner.complete(messages, tools, temperature=temperature,
                                       reasoning_effort=reasoning_effort)
        reply = self._reply if isinstance(self._reply, dict) else {}
        try:
            choice = reply['choices'][0]['message']
        except (KeyError, IndexError, TypeError):
            choice = {}
        reasoning = {name: choice[name] for name in REASONING_FIELDS
                     if self._keep and isinstance(choice.get(name), (str, list)) and choice[name]}
        return ReasoningMessage(content=message.content, tool_calls=message.tool_calls,
                                usage={**(_usage(reply) or {}), **(message.usage or {})} or None,
                                reasoning=reasoning)

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
