"""One harness session, driven by the Policy Server over a socket.

The Policy Server (``colosseum_policy_server.backends.harness``) starts this
module with the Python of the harness's own environment, because each harness
needs dependencies that collide with the others' and with the server's:

    <harness venv>/bin/python -m colosseum_harnesses.worker --fd N

``N`` is the worker's end of a socket pair. Requests and replies are Python
objects sent with :class:`multiprocessing.connection.Connection` (both ends are
local processes of the same user), one reply per request:

``{"op": "start", ...}``
    Build the harness for the assigned model and its settings. Reply ``{"ok": True}``.
``{"op": "bind", "cameras", "instruction"}``
    With the first observation: bind the harness to the rig's contract
    (:mod:`colosseum_harnesses.embodiment`) and reset it with the instruction.
    Reply ``{"ok": True}``.
``{"op": "act", "step", "instruction", "joint_pos", "images"}``
    One observation. Reply ``{"actions": (n, action_dim) array, "control_hz"}``, or
    ``{"terminal": {"kind", "reason"}}`` when the harness ends the trial
    (``done`` or ``give_up``).
``{"op": "close"}``
    Reply ``{"transcript": ...}`` (the adapter's own record) and exit.

Any failure is replied as ``{"error": text, "kind": ...}``: ``"infrastructure"``
for an Inspect Robots ``PolicyError`` (the model API failed; harness-bench counts
that as an infrastructure error, not a harness failure), ``"crash"`` otherwise.
Harness output goes to stdout/stderr, which the server writes to a log file;
the socket carries only the protocol.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import traceback
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from colosseum_harnesses import embodiment
from colosseum_harnesses.core.model import llm_for
from colosseum_harnesses.factory import ENVIRONMENTS, make_policy


class Session:
    def __init__(self) -> None:
        self.policy: Any = None
        self.name = ""
        self.contract: dict[str, Any] = {}
        self.bound = False

    def start(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.policy is not None:
            raise RuntimeError("the worker runs one session")
        name = str(request["harness"])
        if name not in ENVIRONMENTS:
            raise ValueError(f"unknown harness {name!r}")
        llm = llm_for(str(request["model_id"]), str(request["effort"]))
        api_key = str(request["api_key"])
        base_url = request.get("base_url") or None
        policy = make_policy(
            name,
            llm,
            llm_calls=int(request["max_llm_calls"]),
            base_url=base_url,
            api_key_env=llm.api_key_env,
            # Only the Client's key for the assigned provider: the adapters' proxies add it to
            # each model request, and nothing from the host's environment is used.
            env={llm.api_key_env: api_key},
            settings=dict(request.get("settings") or {}),
        )
        self.policy, self.name, self.contract = policy, name, request
        return {"ok": True}

    def bind(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.policy is None or self.bound:
            raise RuntimeError("bind needs a started, unbound harness")
        contract = self.contract
        self.policy.bind(embodiment.embodiment_info(
            labels=contract["labels"], low=contract["low"], high=contract["high"],
            max_step=contract["max_step"], control_hz=contract["control_hz"],
            cameras=request["cameras"], docs=contract.get("docs"), robot=str(contract.get("robot", "yam")),
        ))
        on_trial_start = getattr(self.policy, "on_trial_start", None)
        if callable(on_trial_start):
            on_trial_start("colosseum", 0, str(contract["log_dir"]), str(contract["log_id"]))
        from inspect_robots.scene import Scene

        self.policy.reset(Scene(id=str(contract["log_id"]), instruction=str(request["instruction"])))
        self.bound = True
        return {"ok": True}

    def act(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self.bound:
            raise RuntimeError("act before bind")
        observation = embodiment.observation(
            joint_pos=request["joint_pos"], images=request["images"],
            instruction=str(request["instruction"]), step=int(request["step"]),
        )
        chunk = self.policy.act(observation)
        if chunk.terminal is not None:
            return {"terminal": {"kind": str(chunk.terminal.kind), "reason": str(chunk.terminal.reason)}}
        actions = np.asarray([np.asarray(action.data, dtype=np.float64) for action in chunk.actions])
        return {"actions": actions, "control_hz": chunk.control_hz}

    def close(self) -> dict[str, Any]:
        policy, self.policy = self.policy, None
        if policy is None:
            return {"transcript": None}
        transcript = None
        try:
            if hasattr(policy, "transcript"):
                transcript = policy.transcript()
        finally:
            _close(policy)
        return {"transcript": transcript}


def _close(policy: Any) -> None:
    try:
        policy.close()
    except Exception:  # noqa: BLE001 - closing must not hide the reply
        traceback.print_exc()


def _error_kind(exc: BaseException) -> str:
    try:
        from inspect_robots.errors import PolicyError
    except ImportError:  # pragma: no cover - every harness environment has Inspect Robots
        return "crash"
    return "infrastructure" if isinstance(exc, PolicyError) else "crash"


def serve(connection: Connection) -> None:
    session = Session()
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            op = request.get("op") if isinstance(request, dict) else None
            try:
                if op == "start":
                    reply = session.start(request)
                elif op == "bind":
                    reply = session.bind(request)
                elif op == "act":
                    reply = session.act(request)
                elif op == "close":
                    connection.send(session.close())
                    return
                else:
                    raise ValueError(f"unknown request {op!r}")
            except Exception as exc:  # noqa: BLE001 - every failure is replied, then the session goes on
                traceback.print_exc()
                reply = {"error": f"{type(exc).__name__}: {exc}", "kind": _error_kind(exc)}
            connection.send(reply)
            if _TERMINATING:
                return
    finally:
        if session.policy is not None:
            _close(session.policy)


_TERMINATING = []


def _terminate(signum: int, frame: Any) -> None:
    # The adapters turn any BaseException inside act() into a PolicyError after shutting their
    # trial down, so serve() also checks this flag and exits after its reply.
    if not _TERMINATING:
        _TERMINATING.append(signum)
        raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fd", type=int, required=True, help="the worker's end of the socket pair")
    args = parser.parse_args(argv)
    os.set_inheritable(args.fd, False)
    # The server stops a worker that is still inside act() (the Client's deadline passed, or it
    # left) with SIGTERM. Exit through serve()'s cleanup, so the harness's close() stops the
    # processes it started in sessions of their own (AMP's server, gateway and agent; the
    # uni-robot-agent session), which would otherwise outlive the worker.
    signal.signal(signal.SIGTERM, _terminate)
    connection = Connection(args.fd)
    try:
        serve(connection)
    finally:
        connection.close()
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
