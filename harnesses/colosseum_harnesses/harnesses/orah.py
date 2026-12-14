"""ORAH, the Open Robot Agent Harness (third_party/orah), on a RoboColosseum SO-101.

The implementation lives in :mod:`colosseum_harnesses.harnesses._orah_impl`,
imported on first use, so building the factory does not import ORAH.
"""

from __future__ import annotations

from typing import Any


def orah_policy(**settings: Any) -> Any:
    """ORAH for the assigned model: ``llm``, ``max_llm_calls``, the key and ORAH's rig settings."""
    from colosseum_harnesses.harnesses._orah_impl import OrahPolicy

    return OrahPolicy(**settings)
