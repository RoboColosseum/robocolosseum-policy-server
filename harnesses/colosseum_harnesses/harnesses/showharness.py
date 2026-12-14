"""Entry point for the Show-Harness harness on bimanual YAM and SO-101.

Show-Harness runs in its own environment (``.venv-show``, made by
``scripts/setup_show_env.sh``). This module imports nothing from it until the
harness is actually asked for, so the registry can list it from any
environment. The implementation is in ``_showharness_impl``.
"""

from __future__ import annotations

from typing import Any

_SETUP_HINT = (
    "the Show-Harness harness needs its own environment; create it with "
    "scripts/setup_show_env.sh and run from .venv-show"
)


def _implementation() -> Any:
    try:
        from colosseum_harnesses.harnesses import _showharness_impl
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"core", "plugins", "interpreters", "cv2", "placo", "inspect_robots_capx"}:
            raise RuntimeError(_SETUP_HINT) from exc
        raise
    return _showharness_impl


def show_harness_policy(**settings: Any) -> Any:
    """Registry factory for the ``show_harness`` policy."""
    return _implementation().ShowHarnessYamPolicy(**settings)


def __getattr__(name: str) -> Any:
    if name in {"ShowHarnessYamPolicy", "SETTINGS"}:
        return getattr(_implementation(), name)
    raise AttributeError(name)
