"""ORAH (Open Robot Agent Harness) on a RoboColosseum SO-101.

ORAH (third_party/orah) lets a model drive an SO-101 through tools: it looks
through the cameras, moves the arm (every move planned and checked against
joint limits, the table and a workspace, at capped speed), runs Python in a
persistent Jupyter kernel, and keeps skills and notes in a library. Its run
engine has two phases: the agent explores and saves skills, then requests an
inference attempt, which starts from a fresh context and a restarted kernel
and ends with ``finish``.

ORAH owns its robot through two small interfaces (``orah.backends.base``): an
arm that reads and writes joint positions, and cameras that grab frames. Its
daemon (``orahd``) puts the motion controller, the safety envelope and the
kinematics in front of them, and the agent's tools and code reach the daemon
over HTTP. This adapter runs all of ORAH unchanged and replaces only the two
interfaces, so that the arm is the Robot Client:

* **Arm.** A move's waypoints, planned at the Client's control rate, are
  collected instead of being streamed in real time; the next joint read sends
  them to the Client as one action chunk and returns the joints of the
  observation that comes back after it. ORAH then lets the arm settle as on
  hardware, by holding the last waypoint for a few steps at a time until two
  reads agree. Joints are LeRobot's calibrated degrees and the gripper 0
  closed .. 100 open, which is both ORAH's unit and RoboColosseum's SO-101
  contract.
* **Cameras.** ``overview`` (the Client's ``head_image``) and ``wrist``
  (``left_image``), the two mounts ORAH's prompt describes; a grab returns the
  latest observation's image.

The run engine's operator steps are answered by this adapter, since a
RoboColosseum trial has no operator in the loop and one attempt per policy:

* an inference request is accepted at once, without a scene reset (ORAH's
  prompt says the operator resets the scene; here the attempt continues from
  where exploring left it);
* the attempt's ``finish`` ends the trial (``done``); ``finish`` while
  exploring, a step limit, the call budget or a stopped arm end it as
  ``give_up``. RoboColosseum's operator scores the trial either way; ORAH's
  own judge is not asked;
* a failed model request is an infrastructure error (``PolicyError``).

Two more changes, both outside what the model sees: ORAH's server-side
fallback for Claude (another model answers a declined turn) is turned off, so
every turn is the assigned model's; and the heartbeat watchdog is off, since
the Client owns the hardware and its stop.

The model's code runs in ORAH's kernel under bubblewrap, with no network: the
kernel talks to Jupyter over unix sockets (``ipc`` transport) and to the
daemon over a unix socket, sees the system libraries and this environment
read-only, and writes only to the trial's folder. The library starts empty in
each trial, so nothing learned in one trial reaches another.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml
from inspect_robots.errors import PolicyError
from inspect_robots.policy import PolicyBase, PolicyInfo
from inspect_robots.spaces import Box
from inspect_robots.types import Action, ActionChunk, Observation, Termination

from colosseum_harnesses.core.model import take_llm
from colosseum_harnesses.harnesses.sandbox_mounts import python_mounts, system_mounts

ORAH_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "orah"
ORAH_SRC = ORAH_ROOT / "src"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
#: RoboColosseum SO-101 labels are ORAH's joint names, in the same order.
LABELS = JOINTS
#: Camera name the adapter receives -> ORAH's camera name (its prompt describes these two mounts).
CAMERAS = {"overview": "overview", "wrist": "wrist"}
#: ORAH's own defaults where RoboColosseum has nothing to say (see orah.config / orah.so101).
SETTINGS: dict[str, Any] = {
    # Workspace sector around the base's turning axis; None: ORAH's DEFAULT_WORKSPACE.
    "workspace": None,
    # Table height in the URDF base frame; 0 when the base stands on the table.
    "table_z": 0.0,
    "table_margin": 0.01,
    "max_joint_speed_dps": 60.0,
    "max_ee_speed_mps": 0.10,
    # Joint degrees for ORAH's home tool; None: the pose the trial starts in.
    "home": None,
    # Degrees where this arm's zero sits off the URDF's (ORAH's joint_offsets).
    "joint_offsets": {},
    # Token limit for the whole run (ORAH's --max-tokens); None: only the call budget.
    "max_tokens": None,
}
#: Steps held per settle read: ORAH polls a settling arm every 50 ms.
SETTLE_STEPS_S = 0.05
BUDGET_DETAIL = "LLM call budget exhausted"
CLOSE_WAIT_S = 10.0
#: The provider ORAH calls for each model prefix (its anthropic and openai backends).
PROVIDERS = {"messages": "anthropic", "responses": "openai"}
# ORAH drops old images in steps once more than 12 are in context, which edits earlier turns
# while it sends Claude's thinking blocks back. Claude Fable 5.2 rejects that edit with a 400
# (other Claude models may too); with drop_block the API drops only the blocks it no longer
# matches and the run goes on, as AMP does. Sent as ORAH's own extra_body and a beta header.
BLOCK_BINDING_BETA = "thinking-binding-controls-2026-08-01"
CLAUDE_THINKING = {"type": "adaptive", "display": "summarized",
                   "block_binding": {"prefix_mismatch_behavior": "drop_block"}}


class _BudgetExhausted(Exception):
    """The trial's model-call budget is spent."""


class _Closed(BaseException):
    """The trial was closed while ORAH waited for the robot; unwinds ORAH's own handlers."""


# ---------------------------------------------------------------------------
# The rendezvous between act() and ORAH's thread.
# ---------------------------------------------------------------------------
class _Bridge:
    """``act()`` delivers an observation and takes the next chunk; ORAH sends a chunk and waits.

    ORAH runs in its own thread. It reads the latest observation whenever it likes; when it
    has waypoints to execute it hands them over (:meth:`exchange`) and blocks until ``act()``
    brings the observation that follows them. ``act()`` blocks until ORAH hands something over:
    a chunk, or the end of the trial.
    """

    def __init__(self, observation: Observation) -> None:
        self._cv = threading.Condition()
        self._observation = observation
        self._seq = 0
        self._chunk: list[np.ndarray] | None = None
        self._end: tuple[str, str] | BaseException | None = None
        self._closed = False

    # act() side
    def deliver(self, observation: Observation) -> None:
        with self._cv:
            self._observation = observation
            self._seq += 1
            self._cv.notify_all()

    def next(self) -> list[np.ndarray] | tuple[str, str]:
        with self._cv:
            while self._chunk is None and self._end is None:
                self._cv.wait()
            if self._chunk is not None:
                chunk, self._chunk = self._chunk, None
                return chunk
            if isinstance(self._end, BaseException):
                raise self._end
            return self._end

    # ORAH side
    def latest(self) -> Observation:
        with self._cv:
            if self._closed:
                raise _Closed()
            return self._observation

    def exchange(self, rows: list[np.ndarray]) -> Observation:
        with self._cv:
            if self._closed:
                raise _Closed()
            seq = self._seq
            self._chunk = rows
            self._cv.notify_all()
            while self._seq == seq and not self._closed:
                self._cv.wait()
            if self._closed:
                raise _Closed()
            return self._observation

    def end(self, outcome: tuple[str, str] | BaseException) -> None:
        with self._cv:
            if self._end is None:
                self._end = outcome
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()


# ---------------------------------------------------------------------------
# ORAH's two hardware interfaces, served by the Robot Client.
# ---------------------------------------------------------------------------
class _ClientArm:
    """``orah.backends.base.ArmBackend`` over the bridge (degrees, gripper 0..100)."""

    def __init__(self, bridge: _Bridge, limits: dict[str, tuple[float, float]], offsets: dict[str, float]) -> None:
        self.bridge = bridge
        self.offsets = dict(offsets)
        self.limits = {j: (lo + self.offsets.get(j, 0.0), hi + self.offsets.get(j, 0.0))
                       for j, (lo, hi) in limits.items()}
        self.pending: list[np.ndarray] = []
        self.command = self._joints(bridge.latest())  # ORAH units (offsets applied)
        self.chunks = 0
        self.rows = 0

    def _joints(self, observation: Observation) -> dict[str, float]:
        state = np.asarray(observation.state["joint_pos"], dtype=np.float64)
        return {j: float(v) + self.offsets.get(j, 0.0) for j, v in zip(JOINTS, state, strict=True)}

    def _row(self) -> np.ndarray:
        return np.asarray([self.command[j] - self.offsets.get(j, 0.0) for j in JOINTS], dtype=np.float64)

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def read_joints(self) -> dict[str, float]:
        if self.pending:
            rows, self.pending = self.pending, []
            self.chunks += 1
            self.rows += len(rows)
            return self._joints(self.bridge.exchange(rows))
        return self._joints(self.bridge.latest())

    def write_joints(self, target: dict[str, float]) -> None:
        unknown = set(target) - set(JOINTS)
        if unknown:
            raise ValueError(f"unknown joints {sorted(unknown)}")
        self.command.update({j: float(v) for j, v in target.items()})
        self.pending.append(self._row())

    def hold(self, steps: int) -> None:
        """Command the last target again for ``steps`` control steps."""
        self.pending.extend(self._row() for _ in range(max(1, steps)))

    def set_torque(self, enabled: bool, gripper_goal: float | None = None) -> None:
        # The Client keeps its arm powered and holding; a gripper goal is a command.
        if enabled and gripper_goal is not None:
            self.command["gripper"] = float(gripper_goal)

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(self.limits)


class _ClientCamera:
    """``orah.backends.base.CameraBackend``: the latest observation's image."""

    def __init__(self, bridge: _Bridge, name: str) -> None:
        self.bridge, self.name = bridge, name

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def grab(self) -> np.ndarray:
        from orah.backends.base import CameraError

        try:
            image = self.bridge.latest().images[self.name]
        except KeyError:
            raise CameraError(f"no {self.name} image in the observation") from None
        return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def _controller_class(tick_s: float) -> type:
    """ORAH's MotionController, timed by the Client instead of the wall clock.

    Only the three methods that sleep between writes are replaced; planning, the safety
    checks, stop handling and the gravity-sag correction are ORAH's. A move's waypoints
    (one per control step) are written at once and leave with the next read; settling
    holds the last waypoint for SETTLE_STEPS_S at a time and reads again.
    """
    import orah.motion as motion

    settle_steps = max(1, round(SETTLE_STEPS_S / tick_s))
    settle_reads = max(1, round(motion.SETTLE_MAX_S / (settle_steps * tick_s)))

    class ClientMotionController(motion.MotionController):
        def _drive(self, waypoints):
            self._last_written = None
            with self._io:
                if not self._torque:
                    self.arm.set_torque(True, gripper_goal=self._cmd_gripper)
                    self._torque = True
            last = None
            for wp in waypoints:
                status = self._interrupted()
                if status is not None:
                    self._hold(last)
                    return status
                with self._io:
                    self.arm.write_joints(wp)
                last = self._last_written = wp
                self._cmd_gripper = wp.get("gripper", self._cmd_gripper)
            status = self._settle(last)
            if status == "done" and last is not None:
                status = self._correct(last)
            return status

        def _ramp(self, start, goal):
            step = self.cfg.max_joint_speed_dps * self.tick_s
            span = max(abs(goal[j] - start.get(j, goal[j])) for j in goal)
            n = max(1, int(np.ceil(span / step)))
            for i in range(1, n + 1):
                status = self._interrupted()
                if status is not None:
                    self._hold(self._last_written)
                    return status
                wp = {j: start.get(j, goal[j]) + (goal[j] - start.get(j, goal[j])) * i / n for j in goal}
                with self._io:
                    self.arm.write_joints(wp)
                self._last_written = wp
            return None

        def _settle(self, last):
            if last is None:
                return "done"
            with self._io:
                prev = self.arm.read_joints()  # sends the move and waits for its end
            for _ in range(settle_reads):
                status = self._interrupted()
                if status is not None:
                    self._hold(last)
                    return status
                with self._io:
                    self.arm.hold(settle_steps)
                    now = self.arm.read_joints()
                if all(abs(now[j] - prev[j]) <= motion.SETTLE_STILL_DEG for j in now
                       if j != "gripper" and j in prev):
                    break
                prev = now
            return "done"

    ClientMotionController.__name__ = "ClientMotionController"
    return ClientMotionController


# ---------------------------------------------------------------------------
# The model, counted.
# ---------------------------------------------------------------------------
class _CountedModel:
    """ORAH's chat model with the trial's call budget."""

    def __init__(self, model: Any, limit: int) -> None:
        self.model = model
        self.limit = limit
        self.calls = 0

    @property
    def on_delta(self) -> Any:
        return getattr(self.model, "on_delta", None)

    @on_delta.setter
    def on_delta(self, value: Any) -> None:
        self.model.on_delta = value

    def complete(self, messages: Any, tools: Any) -> Any:
        if self.calls >= self.limit:
            raise _BudgetExhausted(BUDGET_DETAIL)
        self.calls += 1
        return self.model.complete(messages, tools)


# ---------------------------------------------------------------------------
# One trial: ORAH's daemon, kernel and run engine.
# ---------------------------------------------------------------------------
def _uds_client(socket_path: Path, timeout: Any, headers: dict[str, str] | None = None) -> httpx.Client:
    return httpx.Client(base_url="http://127.0.0.1", timeout=timeout, headers=headers or {},
                        transport=httpx.HTTPTransport(uds=str(socket_path)))


_KERNEL_PRELUDE = '''
def _orah_daemon_socket():
    import httpx
    base = httpx.Client
    class Client(base):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("transport", httpx.HTTPTransport(uds={socket!r}))
            super().__init__(*args, **kwargs)
    httpx.Client = Client
_orah_daemon_socket()
del _orah_daemon_socket
'''


def _sandboxed_session_class() -> type:
    """ORAH's CodeSession with its kernel under bubblewrap and no network.

    ``_launch`` is ORAH's, except for how the kernel starts: the kernel spec runs ipykernel
    in bubblewrap, Jupyter's channels are unix sockets in the trial folder (``ipc``),
    interrupts go by message (bubblewrap does not forward signals), and before ORAH's
    startup code the kernel's HTTP client is pointed at the daemon's unix socket.
    """
    import orah.session as session
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec, KernelSpecManager

    class SandboxedSession(session.CodeSession):
        def __init__(self, *args: Any, trial_dir: Path, socket_path: Path, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.trial_dir = trial_dir
            self.socket_path = socket_path
            self._http = _uds_client(socket_path, 10.0, dict(self._http.headers))
            self._launches = 0

        def _argv(self) -> list[str]:
            workdir = str(self.workdir)
            env = {
                "PATH": "/usr/bin:/bin", "HOME": workdir, "PYTHONPATH": str(ORAH_SRC),
                "ORAH_URL": self.daemon_url, "ORAH_CLIENT": "code",
                "ORAH_DATA_DIR": os.environ["ORAH_DATA_DIR"], "ORAH_CONFIG": os.environ["ORAH_CONFIG"],
                "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg",
            }
            if self.run_id:
                env["ORAH_RUN_ID"] = self.run_id
            argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
            for key, value in env.items():
                argv += ["--setenv", key, value]
            # A private /tmp first: the trial folder is under the host's /tmp and is bound after.
            argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
            argv += system_mounts() + python_mounts()
            argv += ["--ro-bind", str(ORAH_SRC), str(ORAH_SRC),
                     "--bind", str(self.trial_dir), str(self.trial_dir),
                     "--chdir", workdir,
                     sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            return argv

        def _launch(self) -> None:
            argv = self._argv()

            class Spec(KernelSpecManager):
                def get_kernel_spec(self, kernel_name: str) -> KernelSpec:
                    return KernelSpec(argv=argv, display_name="orah", language="python", interrupt_mode="message")

            self._launches += 1
            sockets = self.trial_dir / "k"
            sockets.mkdir(exist_ok=True)
            km = KernelManager(kernel_name="orah", kernel_spec_manager=Spec(), transport="ipc",
                               ip=str(sockets / f"{self._launches}"))
            km.connection_file = str(sockets / f"kernel-{self._launches}.json")
            self.workdir.mkdir(parents=True, exist_ok=True)
            km.start_kernel(cwd=str(self.workdir), stdout=2, stderr=2)
            self._km = km
            try:
                kc = km.blocking_client()
                kc.start_channels()
                self._kc = kc
                kc.wait_for_ready(timeout=session.STARTUP_TIMEOUT_S)
                from orah import paths

                startup = _KERNEL_PRELUDE.format(socket=str(self.socket_path)) + session._STARTUP.format(
                    skills=str(paths.library_dir() / "skills"), url=self.daemon_url, run_id=self.run_id)
                res = self._execute(startup, session.STARTUP_TIMEOUT_S, silent=True)
                if res.status != "done" or res.error:
                    raise RuntimeError(f"code session startup failed: {res.error or res.status}")
            except BaseException:
                self._kill()
                raise
            self._lib_sig = self._library_signature()

    return SandboxedSession


def _engine_class() -> type:
    """ORAH's RunEngine; the attempt's outcome ends the trial instead of going to a judge."""
    from orah.agent.engine import RunEngine, _Ended

    class ColosseumEngine(RunEngine):
        ending: tuple[str, str] | None = None
        _last_out: Any = None

        def _step(self, loop, stop_tools, phase, steps):
            out = super()._step(loop, stop_tools, phase, steps)
            self._last_out = out
            return out

        def _judge(self, n: int) -> dict:
            out = self._last_out
            if out is not None and out.kind == "tool" and out.tool_name == "finish":
                summary = str((out.args or {}).get("summary", ""))
                self.ending = ("done", f"finish: {summary}")
            else:
                self.ending = ("give_up", f"the inference attempt used its {self.max_steps} turns before finish")
            raise _Ended(None, self.ending[1])

    return ColosseumEngine


class _Gate:
    """ORAH's operator, answered for a trial without one."""

    def __init__(self, budget_spent: Any = lambda: False) -> None:
        self.budget_spent = budget_spent
        self.ending: tuple[str, str] | None = None
        self.model_error: str | None = None
        self.accepted = 0

    def wait_acceptance(self, plan: str) -> tuple[str, str | None]:
        self.accepted += 1
        return ("accept", None)

    def judge(self, task: str, attempt: int) -> dict:  # pragma: no cover - _judge never asks
        return {"solved": None, "note": "scored by the RoboColosseum operator"}

    def wait_operator(self, reason: str) -> str:
        from orah.agent.engine import STEP_LIMIT_REASON
        from orah.agent.loop import MODEL_ERROR

        if reason.startswith(MODEL_ERROR):
            self.model_error = reason
        elif self.ending is None:
            # Exploring's turn limit is the call budget: name it as every harness does.
            spent = reason == STEP_LIMIT_REASON and self.budget_spent()
            self.ending = ("give_up", BUDGET_DETAIL if spent else reason)
        return "end"


class _Trial:
    """ORAH's daemon, kernel and run engine for one trial, in a thread of their own."""

    def __init__(self, policy: OrahPolicy, observation: Observation) -> None:
        import orah.daemon.app as daemon_app
        import orah.models.anthropic_model as anthropic_model
        from orah.config import OrahConfig
        from orah.library import Library
        from orah.models import make_model
        from orah.sdk import Cameras, Robot
        from orah.so101 import DEFAULT_WORKSPACE
        from orah.tools import ToolContext, build_tools

        self.policy = policy
        self.bridge = _Bridge(observation)
        self.started = time.time()
        self.root = Path(tempfile.mkdtemp(prefix="orah-"))  # short: unix socket paths
        self.data = self.root / "data"
        self.data.mkdir()
        self.log_dir = policy._log_root
        os.environ["ORAH_DATA_DIR"] = str(self.data)
        os.environ["ORAH_CONFIG"] = str(self.root / "config.yaml")
        settings = policy.settings
        llm = policy.llm
        os.environ[llm.api_key_env] = policy.api_key
        home = settings["home"] or {j: v for j, v in zip(JOINTS, np.asarray(observation.state["joint_pos"]), strict=True)}
        raw = {
            "agents": {"colosseum": {
                "kind": "api", "provider": PROVIDERS[llm.wire], "model": llm.model_id,
                "key_env": llm.api_key_env, "effort": llm.effort, "max_images_in_context": 12,
                **({"endpoint": policy.base_url} if policy.base_url else {}),
                **({"extra_body": {"thinking": dict(CLAUDE_THINKING)}} if llm.wire == "messages" else {}),
            }},
            "default_agent": "colosseum",
            "robot": {
                "backend": "fake", "port": "robocolosseum-client", "robot_id": "robocolosseum",
                "workspace": settings["workspace"] or dict(DEFAULT_WORKSPACE),
                "table_z": settings["table_z"], "table_margin": settings["table_margin"],
                "max_joint_speed_dps": settings["max_joint_speed_dps"],
                "max_ee_speed_mps": settings["max_ee_speed_mps"],
                "home": {j: float(v) for j, v in home.items()},
                "joint_offsets": dict(settings["joint_offsets"]),
            },
            "cameras": {name: {"backend": "fake", "device": f"robocolosseum:{name}",
                               "width": int(w), "height": int(h)}
                        for name, (h, w) in policy.camera_sizes.items()},
            # The Client owns the hardware and its stop: no heartbeat watchdog.
            "daemon": {"heartbeat_timeout_s": 1e9},
        }
        cfg = OrahConfig.model_validate(raw)
        (self.root / "config.yaml").write_text(yaml.safe_dump(raw))
        self.cfg = cfg

        # Every turn is the assigned model's: no server-side fallback to another model.
        anthropic_model.FALLBACK_MODELS = ()
        tick_s = 1.0 / policy._control_hz
        daemon_app.MotionController = _controller_class(tick_s)
        self.arm = _ClientArm(self.bridge, policy.limits, settings["joint_offsets"])
        cameras = {name: _ClientCamera(self.bridge, name) for name in policy.camera_sizes}
        self.app = daemon_app.create_app(cfg, arm=self.arm, cameras=cameras, runs_dir=self.data / "runs",
                                         tick_s=tick_s, bind_host="127.0.0.1")
        self.socket = self.root / "orahd.sock"
        self.server = _serve(self.app, self.socket)
        url = "http://127.0.0.1"

        native = make_model(cfg.agents["colosseum"], name="colosseum")
        if llm.wire == "messages":
            native.client = native.client.with_options(default_headers={"anthropic-beta": BLOCK_BINDING_BETA})
        self.model = _CountedModel(native, policy.max_llm_calls)
        robot = Robot(url, client="agent", heartbeat_timeout_s=1e9)
        cams = Cameras(url, client="agent")
        robot._http = _uds_client(self.socket, None)
        cams._http = _uds_client(self.socket, 15.0)
        self.robot, self.cams = robot, cams
        library = Library(self.data / "library")
        self.session = _sandboxed_session_class()(
            url, None, drop_env={llm.api_key_env}, trial_dir=self.root, socket_path=self.socket)
        self.gate = _Gate(lambda: self.model.calls >= self.model.limit)
        events = _uds_client(self.socket, 2.0)

        def post(kind: str, payload: dict) -> None:
            headers = {"X-Orah-Client": "agent"}
            run_id = getattr(self.engine, "run_id", None)
            if run_id:
                headers["X-Orah-Run"] = run_id
            try:
                events.post("/events", json={"kind": kind, "payload": payload}, headers=headers)
            except httpx.HTTPError:
                pass

        def tools_factory(run_id: str) -> list:
            return build_tools(ToolContext(robot, cams, self.session, library, cfg, run_id))

        self.final_note: str | None = None
        self.engine = _engine_class()(
            cfg, self.model, None, tools_factory, self.session, robot, cams, library, self.gate,
            "human", self._event, policy.max_llm_calls, explore_steps=policy.max_llm_calls,
            agent_name="colosseum", max_tokens=settings["max_tokens"], runs_dir=self.data / "runs",
            post_event=post)
        self.events = events
        self.result: Any = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._main, name="orah-trial", daemon=True)
        self.thread.start()

    def _main(self) -> None:
        bridge = self.bridge
        try:
            self.session.start()
            self.result = self.engine.run(self.policy._task)
            if self.gate.model_error:
                bridge.end(PolicyError(self.gate.model_error))
            else:
                bridge.end(self._outcome())
        except _BudgetExhausted:
            bridge.end(("give_up", BUDGET_DETAIL))
        except _Closed:
            bridge.end(("give_up", "closed"))
        except BaseException as exc:  # noqa: BLE001 - reported through act()
            traceback.print_exc()
            self.error = f"{type(exc).__name__}: {exc}"
            bridge.end(PolicyError(f"orah crashed: {self.error}"))

    def _outcome(self) -> tuple[str, str]:
        ending = self.engine.ending or self.gate.ending
        if ending is not None:
            return ending
        # The run ended while exploring: ORAH's finish there means done or cannot continue,
        # without the inference attempt ORAH counts as its result.
        return ("give_up", self.final_note or "ended without a finished inference attempt")

    def _event(self, event: Any) -> None:
        if event.kind == "phase" and event.data.get("phase") == "done":
            self.final_note = str(event.data.get("note") or "")

    def close(self) -> dict[str, Any]:
        self.bridge.close()
        engine = self.engine
        if self.thread.is_alive():
            try:  # stops the arm and interrupts the running cell; the run ends at its next step
                engine.cancel()
            except (Exception, _Closed):  # noqa: BLE001
                traceback.print_exc()
            self.thread.join(CLOSE_WAIT_S)
        for step in (self.session.shutdown, self.robot.close, self.cams.close, self.events.close,
                     self.app.state.shutdown):
            try:
                step()
            except (Exception, _Closed):  # noqa: BLE001 - teardown is best effort
                traceback.print_exc()
        self.server.should_exit = True
        record = self._record()
        if self.log_dir is not None:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                runs = self.data / "runs"
                if runs.is_dir():
                    shutil.copytree(runs, self.log_dir / "runs", dirs_exist_ok=True)
                library = self.data / "library"
                if library.is_dir():
                    shutil.copytree(library, self.log_dir / "library", dirs_exist_ok=True)
            except OSError:
                traceback.print_exc()
        shutil.rmtree(self.root, ignore_errors=True)
        return record

    def _record(self) -> dict[str, Any]:
        engine = self.engine
        timing = None
        try:
            timing = engine._timing() if getattr(engine, "timers", None) is not None else None
        except Exception:  # noqa: BLE001
            pass
        return {
            "harness": "orah", "model": self.policy.llm.model_id, "effort": self.policy.llm.effort,
            "orah_run_id": engine.run_id, "llm_calls": self.model.calls,
            "max_llm_calls": self.policy.max_llm_calls, "inference_requests": self.gate.accepted,
            "ending": list(engine.ending or self.gate.ending or ()), "model_error": self.gate.model_error,
            "error": self.error, "timing": timing, "action_chunks": self.arm.chunks,
            "action_rows": self.arm.rows, "wall_s": round(time.time() - self.started, 3),
            "log_dir": str(self.log_dir) if self.log_dir else None,
        }


class _ThreadServer:
    def __init__(self, server: Any) -> None:
        self.server = server

    @property
    def should_exit(self) -> bool:
        return self.server.should_exit

    @should_exit.setter
    def should_exit(self, value: bool) -> None:
        self.server.should_exit = value


def _serve(app: Any, socket_path: Path) -> _ThreadServer:
    """The daemon app on a unix socket, in a thread; returns once it accepts connections."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, uds=str(socket_path), log_level="warning",
                                           access_log=False, lifespan="off"))
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, name="orahd", daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("ORAH's daemon did not start")
        time.sleep(0.02)
    return _ThreadServer(server)


# ---------------------------------------------------------------------------
# The policy.
# ---------------------------------------------------------------------------
class OrahPolicy(PolicyBase):
    """ORAH on a RoboColosseum SO-101 (``so101`` contract: 6 values, degrees, gripper 0..100)."""

    accepts_operator_messages = False

    def __init__(
        self,
        *,
        max_llm_calls: int,
        base_url: str | None = None,
        api_key_env: str | None = None,
        env: dict[str, str] | None = None,
        **settings: Any,
    ) -> None:
        llm = take_llm(settings)
        unknown = set(settings) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings for ORAH: {sorted(unknown)}")
        if shutil.which("bwrap") is None:
            raise RuntimeError("ORAH's code kernel runs under bubblewrap, which is not installed")
        if llm.wire not in PROVIDERS:
            raise ValueError(f"ORAH has no model client for {llm.name}'s API ({llm.wire})")
        key = (env or {}).get(api_key_env or llm.api_key_env)
        if not key:
            raise ValueError("ORAH needs the Client's API key for the assigned provider")
        self.llm = llm
        self.api_key = key
        self.base_url = base_url
        self.max_llm_calls = int(max_llm_calls)
        self.settings = {**deepcopy(SETTINGS), **settings}
        self.info = PolicyInfo(name="orah", action_space=Box(shape=(len(JOINTS),)),
                               terminal_actions=frozenset({"done", "give_up"}))
        self.limits: dict[str, tuple[float, float]] = {}
        self.camera_sizes: dict[str, tuple[int, int]] = {}
        self._control_hz = 30.0
        self._log_root: Path | None = None
        self._task = ""
        self._trial: _Trial | None = None
        self._last: dict[str, Any] = {}

    def bind(self, embodiment_info: Any) -> None:
        space = embodiment_info.action_space
        semantics = space.semantics
        if semantics is None or semantics.control_mode != "joint_pos" or tuple(semantics.dim_labels or ()) != LABELS:
            raise ValueError(f"ORAH drives an SO-101 by absolute joint positions labelled {LABELS}")
        low, high = np.asarray(space.low, dtype=np.float64), np.asarray(space.high, dtype=np.float64)
        self.limits = {j: (float(lo), float(hi)) for j, lo, hi in zip(JOINTS, low, high, strict=True)}
        cameras = {spec.name: (int(spec.height), int(spec.width)) for spec in embodiment_info.observation_space.cameras}
        if set(cameras) != set(CAMERAS):
            raise ValueError(f"ORAH needs the cameras {sorted(CAMERAS)}, got {sorted(cameras)}")
        self.camera_sizes = cameras
        self._control_hz = float(embodiment_info.control_hz or 30.0)
        self.info = PolicyInfo(name="orah", action_space=space, observation_space=embodiment_info.observation_space,
                               control_hz=embodiment_info.control_hz, terminal_actions=frozenset({"done", "give_up"}))

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:
        self._log_root = Path(log_dir) / "orah" / run_id / f"{scene_id}-e{epoch}"

    def reset(self, scene: Any) -> None:
        self._shutdown()
        self._task = str(scene.instruction)
        self._last = {}

    def act(self, observation: Observation) -> ActionChunk:
        if not self.limits:
            raise PolicyError("orah was not bound to an embodiment")
        try:
            if self._trial is None:
                self._trial = _Trial(self, observation)
            else:
                self._trial.bridge.deliver(observation)
            item = self._trial.bridge.next()
        except PolicyError:
            self._shutdown()
            raise
        except BaseException as exc:  # noqa: BLE001 - the harness failed
            self._shutdown()
            raise PolicyError(f"orah crashed: {type(exc).__name__}: {exc}") from exc
        if isinstance(item, tuple):
            self._shutdown()
            return ActionChunk(actions=[], terminal=Termination(kind=item[0], reason=item[1]))
        return ActionChunk(actions=[Action(data=row) for row in item], control_hz=self._control_hz)

    def transcript(self) -> Any:
        return deepcopy(self._last)

    def close(self) -> None:
        self._shutdown()

    def _shutdown(self) -> None:
        trial, self._trial = self._trial, None
        if trial is not None:
            self._last = trial.close()
