"""Entry point for the AMP1 harness on bimanual YAM and on SO-101: ``amp1_basic``.

harness-bench also registers ``amp1_full`` (depth, intrinsics and camera poses
on every camera). A RoboColosseum YAM Client streams depth for the head camera
only and no camera poses, and an SO-101 Client none, so only ``amp1_basic`` is
offered here;
``_amp_impl`` keeps both configurations unchanged.

AMP runs in its own environment (``.venv-amp``, made by
``scripts/setup_amp_env.sh``). This module imports nothing from it until a
harness is actually asked for, so the registry can list them from any
environment. The implementation is in ``_amp_impl`` (policy, link backend,
episode runner), ``_amp_yam`` and ``_amp_so101`` (each robot as AMP declares
it), ``_amp_proxy``
(the counting model proxy) and ``_amp_launch`` (AMP's processes).
"""

from __future__ import annotations

from typing import Any

_SETUP_HINT = (
    "the AMP1 harnesses need their own environment; create it with "
    "scripts/setup_amp_env.sh and run from .venv-amp"
)


def _implementation() -> Any:
    try:
        from colosseum_harnesses.harnesses import _amp_impl
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"amp", "httpx", "uvicorn", "starlette"}:
            raise RuntimeError(_SETUP_HINT) from exc
        raise
    return _amp_impl


def amp1_basic_policy(**settings: Any) -> Any:
    """Registry factory for ``amp1_basic``: RGB and proprioception only (contract sensors)."""
    return _implementation().Amp1YamPolicy(config="basic", **settings)


def __getattr__(name: str) -> Any:
    if name in {"Amp1YamPolicy", "SETTINGS", "CONFIGS"}:
        return getattr(_implementation(), name)
    raise AttributeError(name)
