"""Watch the provider replies of one trial: add up token usage and notice refused calls.

The pinned Inspect agent keeps usage only for Anthropic's Messages API, and CaP-X keeps none, so
the counts are read from the providers' HTTP replies. Only reported numbers are used: a reply
without usage is not counted, and nothing is estimated.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

FIELDS = ('calls', 'input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens')
# Statuses that may mean the API key expired, was revoked or ran out of credit.
REFUSED_STATUSES = frozenset({400, 401, 402, 403, 429})
MAX_REFUSALS = 10  # per trial, in case a provider puts something unique in its error code


def _count(source: Any, name: str) -> int | None:
    value = source.get(name) if isinstance(source, Mapping) else None
    return value if type(value) is int and value >= 0 else None


def _split(total_input: int, output: int, read: int | None, write: int | None = None) -> dict[str, int]:
    """Take the cached part out of an input count that includes it."""
    read, write = read or 0, write or 0
    return {'input_tokens': max(total_input - read - write, 0), 'output_tokens': output,
            'cache_read_tokens': read, 'cache_write_tokens': write}


def normalize(path: str, usage: Any) -> dict[str, int] | None:
    """Convert one reply's usage object, by API path, or return None when it has no counts."""
    if path.endswith('/messages'):  # Anthropic: input_tokens already excludes cached tokens
        fresh, output = _count(usage, 'input_tokens'), _count(usage, 'output_tokens')
        if fresh is None or output is None:
            return None
        return {'input_tokens': fresh, 'output_tokens': output,
                'cache_read_tokens': _count(usage, 'cache_read_input_tokens') or 0,
                'cache_write_tokens': _count(usage, 'cache_creation_input_tokens') or 0}
    if path.endswith('/responses'):
        total, output = _count(usage, 'input_tokens'), _count(usage, 'output_tokens')
        details = usage.get('input_tokens_details') if isinstance(usage, Mapping) else None
    elif path.endswith('/chat/completions'):
        total, output = _count(usage, 'prompt_tokens'), _count(usage, 'completion_tokens')
        details = usage.get('prompt_tokens_details') if isinstance(usage, Mapping) else None
    else:
        return None
    if total is None or output is None:
        return None
    # xAI and Gemini leave reasoning out of completion_tokens but include it in total_tokens.
    output = max(output, (_count(usage, 'total_tokens') or 0) - total)
    read = _count(details, 'cached_tokens')
    if read is None:  # Moonshot reports it at the top level
        read = _count(usage, 'cached_tokens')
    return _split(total, output, read, _count(details, 'cache_write_tokens'))


def _error_kind(reply: Any) -> tuple:
    """The provider's error code, type, status and message, to tell refusals apart. Never log it.

    The message matters: Gemini uses one code for a rate limit and for used-up credit, and Anthropic
    one type for a bad request and a low balance.
    """
    if isinstance(reply, list) and reply:  # Gemini's OpenAI-compatible API wraps the error in a list
        reply = reply[0]
    if not isinstance(reply, Mapping):
        return ()
    error = reply.get('error')
    if isinstance(error, Mapping):
        reply, message = error, error.get('message')
    else:  # xAI sends the message itself as `error`
        message = error if isinstance(error, str) else reply.get('message')
    return (*(value if isinstance(value, (str, int)) else None
              for value in (reply.get('code'), reply.get('type'), reply.get('status'))),
            _message_kind(message))


def _message_kind(message: Any) -> str:
    """The message without words that hold digits (limits, waiting times, request IDs)."""
    if not isinstance(message, str):
        return ''
    return ' '.join(word for word in message.lower().split()
                    if not any(char.isdigit() for char in word))[:200]


class UsageMeter:
    """Totals for one trial. Attach it to the session's LLM client before the first call.

    `on_refused(status, reply)` is called from the model call's thread, once for each status,
    provider error code and message, with the parsed JSON reply or None. It must return at once.
    """

    def __init__(self, on_refused: Callable[[int, Any], None] | None = None) -> None:
        self.totals = dict.fromkeys(FIELDS, 0)
        self._on_refused = on_refused
        self._refusals: set[tuple] = set()

    def attach(self, client: Any) -> bool:
        """Watch a client's replies. Returns False when it exposes no usage."""
        if hasattr(client, 'on_usage'):  # AgyClient
            client.on_usage = self.add_agy
            return True
        hooks = getattr(getattr(client, '_http', None), 'event_hooks', None)
        if not isinstance(hooks, dict):
            return False
        hooks.setdefault('response', []).append(self._record)
        return True

    def _record(self, response: Any) -> None:
        if response.status_code in REFUSED_STATUSES:
            response.read()  # kept by httpx, so the client can still read or stream it
            try:
                self._refused(response)
            except Exception:  # reporting must never fail a model call
                pass
            return
        # Reading a streamed answer here would hold it back until it is complete.
        if response.status_code != 200 or 'text/event-stream' in response.headers.get('content-type', ''):
            return
        # A failed read must reach the client, which retries it as it would without this hook.
        response.read()
        try:
            self._add(normalize(response.request.url.path, response.json().get('usage')))
        except Exception:  # accounting must never fail a model call
            pass

    def _refused(self, response: Any) -> None:
        try:
            reply = response.json()
        except (ValueError, RecursionError):
            reply = None
        self.refused(response.status_code, reply)

    def refused(self, status: int, reply: Any) -> None:
        """Note one refused call; also for a client whose HTTP replies cannot be watched."""
        if self._on_refused is None:
            return
        kind = (status, *_error_kind(reply))
        if kind not in self._refusals and len(self._refusals) < MAX_REFUSALS:
            self._refusals.add(kind)
            self._on_refused(status, reply)

    def add_agy(self, usage: Any) -> None:
        """Antigravity CLI: input includes cache reads and output includes thinking."""
        total, output = _count(usage, 'input_tokens'), _count(usage, 'output_tokens')
        if total is not None and output is not None:
            self._add(_split(total, output, _count(usage, 'cache_read_tokens')))

    def _add(self, counts: Mapping[str, int] | None) -> None:
        if counts is not None:
            self.totals['calls'] += 1
            for name, value in counts.items():
                self.totals[name] += value
