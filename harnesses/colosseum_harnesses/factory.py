"""Build a harness by name, as harness-bench's ``harnesses.factory`` does.

From harness-bench, only the harnesses that run on what a RoboColosseum YAM
Client sends (three RGB cameras and the joint state; harness-bench's
"contract" sensor tier) are here: ``show_harness``, ``uni_agent`` and
``amp1_basic``. ``orah`` (ORAH, not part of harness-bench) runs on a
RoboColosseum SO-101 (one arm, an overview and a wrist camera). harness-bench's
others need more:

* ``hexashell``, ``amp1_full`` and ``agp``: aligned depth and intrinsics on all
  three cameras and every camera's pose (the "calibrated" tier). The Client
  streams depth for the head camera only and no camera poses.
* ``ora``: the calibrated tier plus a fourth, overhead camera.
* ``baseline`` and ``capx_yam``: they run on the contract tier, but this
  server already serves the same two Inspect Robots policies natively
  (``inspect_agent`` and ``inspect_capx``).
"""

from __future__ import annotations

from typing import Any

#: Harness name -> the virtual environment (under ``harnesses/``) it runs in.
ENVIRONMENTS: dict[str, str] = {
    "show_harness": ".venv-show",
    "uni_agent": ".venv-uni",
    "amp1_basic": ".venv-amp",
    "orah": ".venv-orah",
}


def make_policy(
    name: str,
    llm: Any,
    *,
    llm_calls: int,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env: dict[str, str] | None = None,
    settings: dict[str, Any] | None = None,
) -> Any:
    """Instantiate harness ``name`` for the assigned model with the session's call budget."""
    merged: dict[str, Any] = {**(settings or {}), "llm": llm, "max_llm_calls": llm_calls}
    merged.update(base_url=base_url, api_key_env=api_key_env, env=env)
    if name == "show_harness":
        from colosseum_harnesses.harnesses.showharness import show_harness_policy

        calibration = merged.pop("calibration", None)
        if calibration is not None:
            # The rig's own measurements (harness-bench's defaults were measured in simulation).
            # Through the implementation, which puts Show-Harness on sys.path first.
            from colosseum_harnesses.harnesses import showharness

            Calibration = showharness._implementation().Calibration
            if not isinstance(calibration, dict):
                raise ValueError("show_harness calibration must be a mapping of Calibration fields")
            values = dict(calibration)
            if "begin_joints" in values:
                values["begin_joints"] = tuple(float(v) for v in values["begin_joints"])
            merged["calibration"] = Calibration(**values)
        return show_harness_policy(**merged)
    if name == "uni_agent":
        from colosseum_harnesses.harnesses.uniagent import uni_agent_policy

        return uni_agent_policy(**merged)
    if name == "amp1_basic":
        from colosseum_harnesses.harnesses.amp import amp1_basic_policy

        return amp1_basic_policy(**merged)
    if name == "orah":
        from colosseum_harnesses.harnesses.orah import orah_policy

        return orah_policy(**merged)
    raise ValueError(f"unknown harness {name!r}; known: {sorted(ENVIRONMENTS)}")
