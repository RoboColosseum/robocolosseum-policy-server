"""Messages a task sends to the harness mid-trial, for harnesses that run their own loop.

Some tasks change the goal while the harness works ("Change of plan: put the
cube on the blue square instead"). The words come from the task template, in
simulation through :mod:`harness_bench.sim.messages` and on the real robot when
the operator fires a scripted intervention; nobody can type into the channel.
Inspect Robots hands them to the policy in ``observation.extra["operator_messages"]``
as ``{"t": step, "text": ..., "source": ...}`` records, and keeps handing the
same records over until the policy reports a model call. The baseline and
CaP-X show them to their model as an "operator feedback" line.

The other harnesses run their own loop and never read that field, so each
adapter keeps an :class:`OperatorInbox`: it takes the records from every
observation it is given, once each, and the adapter puts the waiting lines
into the next thing its harness's model reads (a tool result, an observation
reply, a new user turn), in the same wording the baseline uses.
"""

from __future__ import annotations

import threading
from typing import Any

#: The baseline's own wording (``inspect_robots.policy_adapter.operator_lines``).
FORMAT = "operator feedback (step {step}): {text}"


class OperatorInbox:
    """Task messages not yet shown to the model. Safe to fill and drain from different threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: set[tuple[int, str]] = set()
        self._waiting: list[str] = []
        self._shown: list[str] = []

    def take(self, observation: Any) -> None:
        """Collect the messages in ``observation`` that have not been collected before."""
        extra = getattr(observation, "extra", None) or {}
        records = extra.get("operator_messages")
        if not isinstance(records, list):
            return
        with self._lock:
            for record in records:
                if not isinstance(record, dict):
                    continue
                step, text = record.get("t"), record.get("text")
                if not isinstance(step, int) or not isinstance(text, str) or (step, text) in self._seen:
                    continue
                self._seen.add((step, text))
                self._waiting.append(FORMAT.format(step=step, text=text))

    def drain(self) -> list[str]:
        """The lines waiting to be shown, oldest first; they count as shown from now on."""
        with self._lock:
            lines, self._waiting = self._waiting, []
            self._shown.extend(lines)
            return lines

    def pending(self) -> bool:
        with self._lock:
            return bool(self._waiting)

    @property
    def shown(self) -> list[str]:
        """Every line handed to the model so far, for the trial's record."""
        with self._lock:
            return list(self._shown)

    def reset(self) -> None:
        """Forget everything: a new trial starts."""
        with self._lock:
            self._seen.clear()
            self._waiting.clear()
            self._shown.clear()
