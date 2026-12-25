"""Entry point of AMP1's processes: ``python -m colosseum_harnesses.harnesses._amp_launch ROLE ...``.

Each of AMP's three processes (robot server, gateway, agent) is started through
here, from the AMP environment, so that two things hold whatever AMP's code
paths do:

* AMP's DROID robot assets (``amp/geometry/assets/droid_robot.tlf`` and
  ``robot_spheres.json``, licensed CC BY-NC-SA) are never read: an audit hook
  refuses to open them, and a process that tried would fail loudly. The YAM is
  declared with the station model's own meshes.
  The robot server's start-up planner for DROID (built before any robot is
  declared, and replaced once the YAM is) is therefore never built.
* The harness definitions are read from this trial's copy of AMP's
  ``harnesses`` directory (where the overlay harness is generated), never
  from, or into, the ``third_party/ml-amp`` checkout.

Roles::

    server  CONFIG_JSON            python -m amp.robot_server --config CONFIG_JSON
    gateway CONFIG_JSON [ARGS...]  python -m amp.gateway --config CONFIG_JSON ARGS...
    agent   HARNESS_ROOT EP_DIR    python -m amp.agents.run EP_DIR, harnesses from HARNESS_ROOT
"""

from __future__ import annotations

import os
import sys

#: Files of AMP's that this port must not use (CC BY-NC-SA).
FORBIDDEN = ("droid_robot.tlf", "robot_spheres.json")


def _guard(event: str, args: tuple) -> None:
    if event != "open" or not args:
        return
    path = args[0]
    if isinstance(path, int):
        return
    try:
        text = os.fsdecode(path)
    except TypeError:
        return
    if os.path.basename(text) in FORBIDDEN and "assets" in text:
        raise PermissionError(f"harness-bench: AMP's DROID asset {text} must not be used")


class _NoDroidPlanner:
    """Stands in for the planner AMP's robot server builds for DROID before any robot is declared.

    Building it reads the DROID gripper asset. The YAM backend declares its robot in its first
    request, and the server then builds the planner for the YAM; this one is never used.
    """

    planner = "builtin"

    def planner_state(self) -> dict:
        return {"name": self.planner, "ready": False, "reason": "no robot declared yet"}

    def __getattr__(self, name: str):
        raise RuntimeError("harness-bench: no DROID planner (declare the robot first)")


def _patch_server() -> None:
    from amp.robot_server import planning_service

    make = planning_service.PlanningService._make_planner

    def make_planner(self, emb):  # type: ignore[no-untyped-def]
        return _NoDroidPlanner() if emb is None else make(self, emb)

    planning_service.PlanningService._make_planner = make_planner


def main(argv: list[str]) -> int:
    sys.addaudithook(_guard)
    if not argv:
        raise SystemExit(__doc__)
    role, rest = argv[0], argv[1:]
    if role == "server":
        from amp.robot_server.__main__ import main as server_main

        _patch_server()

        server_main(["--config", rest[0], *rest[1:]])
        return 0
    if role == "gateway":
        from amp.gateway.__main__ import main as gateway_main

        gateway_main(["--config", rest[0], *rest[1:]])
        return 0
    if role == "agent":
        from amp.agents.run import main as agent_main
        from amp.harnesses.registry import Registry

        root, ep_dir = rest
        return agent_main([ep_dir], registry=Registry(root))
    raise SystemExit(f"unknown role {role!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
