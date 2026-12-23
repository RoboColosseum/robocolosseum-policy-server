"""Add up the token usage that LLM providers report during one trial.

The pinned Inspect agent keeps usage only for Anthropic's Messages API, and CaP-X keeps none, so
the counts are read from the providers' HTTP replies. Only reported numbers are used: a reply
without usage is not counted, and nothing is estimated.
"""
from __future__ import annotations

from typing import Any, Mapping

FIELDS = ('calls', 'input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens')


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


class UsageMeter:
    """Totals for one trial. Attach it to the session's LLM client before the first call."""

    def __init__(self) -> None:
        self.totals = dict.fromkeys(FIELDS, 0)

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
        if response.status_code != 200:
            return
        # A failed read must reach the client, which retries it as it would without this hook.
        response.read()
        try:
            self._add(normalize(response.request.url.path, response.json().get('usage')))
        except Exception:  # accounting must never fail a model call
            pass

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
