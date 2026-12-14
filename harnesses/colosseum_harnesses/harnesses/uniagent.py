"""Entry point for the uni-robot-agent harness on bimanual YAM and SO-101.

uni-robot-agent runs in its own environment (``.venv-uni``, made by
``scripts/setup_uni_env.sh``). This module imports nothing from it until the
harness is actually asked for, so the registry can list it from any
environment. The implementation is in ``_uniagent_impl``.
"""

from __future__ import annotations

from typing import Any

_SETUP_HINT = (
    "the uni-robot-agent harness needs its own environment; create it with "
    "scripts/setup_uni_env.sh and run from .venv-uni"
)


def _implementation() -> Any:
    try:
        from colosseum_harnesses.harnesses import _uniagent_impl
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"uni_robot_agent", "placo", "inspect_robots_capx"}:
            raise RuntimeError(_SETUP_HINT) from exc
        raise
    return _uniagent_impl


def uni_agent_policy(**settings: Any) -> Any:
    """Registry factory for the ``uni_agent`` policy."""
    return _implementation().UniAgentYamPolicy(**settings)


def __getattr__(name: str) -> Any:
    if name in {"UniAgentYamPolicy", "SETTINGS", "ROBOTS"}:
        return getattr(_implementation(), name)
    raise AttributeError(name)
