"""One uni-robot-agent session, run inside the sandbox.

This file is copied into the sandbox on its own and run with ``python -I``, so
it imports only the standard library and ``uni_robot_agent``. It is started by
``_uniagent_impl`` with one argument, a JSON file that names:

* ``env_socket`` / ``model_socket``: unix sockets for the environment service
  and the model endpoint, served by the evaluator outside the sandbox. The
  sandbox has no network of its own; each socket is offered to the session as
  a port on the sandbox's loopback interface.
* ``agent``: the planner settings (backend, model, provider profile, effort).
* ``integration`` / ``extra_rules`` (optional): the integration's name and the
  robot's sentences for the system prompt; default the YAM ones below (the
  SO-101 has its own, from ``_uniagent_impl.ROBOTS``).
* ``output_dir``: where uni-robot-agent writes its run directory.
* ``result_file``: where the outcome is written when the session ends.

The integration registered here is uni-robot-agent's own generic one for
prepared simulation episodes (``build_simulation_spec``) with the clean tool
profile; the only additions are a few sentences on the robot (on YAM, that the
two arms each report poses in their own base frame; on SO-101, that its one
five-joint arm cannot reach every orientation), and the task's mid-trial
messages (see :func:`operator_view`).
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import traceback
import types
from copy import deepcopy
from pathlib import Path

INTEGRATION = "harness_bench_yam"
#: Key under which the environment's state metadata carries the task's messages
#: (every line handed over so far), and under which a tool result shows the new ones.
OPERATOR_KEY = "operator_feedback"
FRAME_RULE = (
    " Each arm's poses are in that arm's own base frame, named by its control_frame;"
    " the two base frames are not registered to each other, so a position read from"
    " one arm cannot be used as a target for the other."
)


class _Shown:
    """The operator lines already put in front of the model during this session."""

    lock = threading.Lock()
    lines: list[str] = []


def _take_operator_lines(value) -> list[str]:
    """Remove every ``metadata[OPERATOR_KEY]`` list from ``value`` (in place) and return its lines."""
    found: list[str] = []
    if isinstance(value, dict):
        metadata = value.get("metadata")
        if isinstance(metadata, dict) and OPERATOR_KEY in metadata:
            lines = metadata.pop(OPERATOR_KEY)
            found += [line for line in lines if isinstance(line, str)] if isinstance(lines, list) else []
        for item in value.values():
            found += _take_operator_lines(item)
    elif isinstance(value, list):
        for item in value:
            found += _take_operator_lines(item)
    return found


def operator_view(view):
    """Wrap a model view so the task's mid-trial messages reach the model, each once.

    The environment (outside the sandbox) puts every message line it has been
    handed so far into its state metadata, and the state rides along in every
    tool result. This view takes the lines out of the state and shows the ones
    the model has not seen yet as a top-level ``operator_feedback`` list of the
    result (in the baseline's wording), so each message enters the agent's
    conversation exactly once, in the first tool result after it arrives, and
    stays there as history.
    """
    if getattr(view, "operator_view", False):
        return view

    def wrapped(payload, *args, **kwargs):
        payload = deepcopy(payload)
        lines = _take_operator_lines(payload)
        result = view(payload, *args, **kwargs)
        with _Shown.lock:
            new = [line for line in dict.fromkeys(lines) if line not in _Shown.lines]
            _Shown.lines += new
        return {OPERATOR_KEY: new, **result} if new else result

    wrapped.operator_view = True
    return wrapped


def clean_tools():
    """uni-robot-agent's clean tool modules, with :func:`operator_view` on their results."""
    from dataclasses import replace

    from uni_robot_agent.integrations.gripper import CLEAN_TOOLS
    from uni_robot_agent.tools import clean

    # The initial observation in the first prompt goes through ``clean.result_view`` directly.
    clean.result_view = operator_view(clean.result_view)
    return tuple(replace(module, model_view=operator_view(module.model_view)) if module.model_view else module
                 for module in CLEAN_TOOLS)


def register_integration(name: str = INTEGRATION, rules: str = FRAME_RULE) -> None:
    """Make the integration loadable by name, as if it were shipped in the package."""
    module = types.ModuleType(f"uni_robot_agent.integrations.{name}")
    spec: list = []

    def get_integration_spec():
        if not spec:
            from uni_robot_agent.integrations.simulation import build_simulation_spec

            spec.append(build_simulation_spec(name, tool_profiles={"clean": clean_tools()}, extra_rules=rules))
        return spec[0]

    module.get_integration_spec = get_integration_spec
    sys.modules[module.__name__] = module


def _pump(source: socket.socket, sink: socket.socket) -> None:
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass
    for sock, how in ((sink, socket.SHUT_WR), (source, socket.SHUT_RD)):
        try:
            sock.shutdown(how)
        except OSError:
            pass


def forward(unix_path: str) -> int:
    """Accept on a loopback TCP port and connect each client to ``unix_path``."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(64)

    def accept() -> None:
        while True:
            client, _ = server.accept()
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                upstream.connect(unix_path)
            except OSError:
                client.close()
                upstream.close()
                continue
            threading.Thread(target=_pump, args=(client, upstream), daemon=True).start()
            threading.Thread(target=_pump, args=(upstream, client), daemon=True).start()

    threading.Thread(target=accept, daemon=True, name=f"forward:{unix_path}").start()
    return server.getsockname()[1]


def main(config_path: str) -> int:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    result_file = Path(config["result_file"])
    outcome: dict = {"ran": False}
    try:
        integration = str(config.get("integration") or INTEGRATION)
        register_integration(integration, str(config.get("extra_rules", FRAME_RULE)))
        env_port = forward(config["env_socket"])
        model_port = forward(config["model_socket"])
        from uni_robot_agent import AgentConfig, SessionConfig, run

        agent = AgentConfig(
            provider_url=f"http://127.0.0.1:{model_port}/v1",
            # The real key never enters the sandbox; the evaluator's proxy adds it.
            api_key="held-outside-the-sandbox",
            **config["agent"],
        )
        result = run(
            SessionConfig(
                integration=integration,
                env_url=f"http://127.0.0.1:{env_port}",
                agent=agent,
                tool_profile="clean",
                no_sam3=True,
                output_dir=Path(config["output_dir"]),
                episode_timeout_s=0,
            )
        )
        outcome = {
            "ran": True,
            "agent_finished": result.agent_finished,
            "accepted": result.accepted,
            "retryable": result.retryable,
            "failure_category": result.failure_category,
            "storage_errors": [str(error) for error in (result.storage_errors or [])],
            "session_dir": str(result.session_dir),
            "record": _plain(result.record),
        }
    except BaseException as exc:  # noqa: BLE001 - reported to the evaluator, then exit
        outcome = {"ran": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    result_file.write_text(json.dumps(outcome, indent=2, default=str), encoding="utf-8")
    return 0


def _plain(value):
    """The run record as JSON-ready data, whatever form the SDK keeps it in."""
    for attribute in ("model_dump", "to_dict", "as_dict"):
        method = getattr(value, attribute, None)
        if callable(method):
            try:
                return method(mode="json") if attribute == "model_dump" else method()
            except TypeError:
                return method()
    if isinstance(value, dict):
        return value
    return repr(value)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
