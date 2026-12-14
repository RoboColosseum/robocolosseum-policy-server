"""Robot agent harnesses behind Colosseum's Local Protocol.

harness-bench's Show-Harness, uni-robot-agent (clean profile) and AMP1 basic run
on bimanual YAM and on SO-101; ORAH runs on SO-101 (:data:`HARNESS_ROBOTS`). Each harness runs
its own control loop and its own model calls, with dependencies that collide
with each other's and with this server's. So a harness runs in a worker
process with the Python of its own environment (``harnesses/.venv-*``, made by
``harnesses/scripts/setup_*_env.sh``), one worker per session:
``colosseum_harnesses.worker`` in the ``harnesses/`` folder of this
repository. This backend starts the worker, hands it each observation and
returns its joint targets as ordinary action plans.

A model is routed here when its public name ends in a harness suffix
(:data:`HARNESS_SUFFIXES`), for example ``claude-opus-5-5-show-harness``; the
provider is read from the name prefix (``claude-`` or ``gpt-``), and the API
model is the name without the suffix. The Client's API key for that provider
is handed to the worker for this session only; the host's keys are never used.

What the worker gives the harness is harness-bench's "contract" view of the
robot: the RGB cameras and the joint state with measured grippers (on YAM
three cameras and 14 values; on SO-101 an overview and a wrist camera and 6
values), no depth and no camera poses (see
``harnesses/colosseum_harnesses/embodiment.py``). What comes back is checked
here as on harness-bench's YAM embodiment: every
target is clamped to the rig's joint bounds, and each step is limited to the
rig's ``joint_max_step`` and ``gripper_max_step`` from the previous command
(the Client's ``clip_commanded`` rule). Limited rows are counted in the
session record. When the harness ends the trial (``done`` or ``give_up``)
the backend holds the measured joints with the last commanded grippers, as
``inspect_agent`` and ``inspect_capx`` do; success is scored by the operator.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import signal
import socket
import subprocess
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from .base import LocalModel
from ..local_runtime import _die_with_parent, _libc
from ..model_adapters.bounds import check_bounds
from ..model_adapters.observation import _rgb, _state
from ..model_adapters.robots import llm_robot_contract, session_robot

#: Public-name suffix -> harness name in ``colosseum_harnesses.factory``.
HARNESS_SUFFIXES = {
    "-show-harness": "show_harness",
    "-uni-agent": "uni_agent",
    "-amp1-basic": "amp1_basic",
    "-orah": "orah",
}
#: Each harness's environment, relative to the directory the server starts in.
DEFAULT_PYTHON = {
    "show_harness": "harnesses/.venv-show/bin/python",
    "uni_agent": "harnesses/.venv-uni/bin/python",
    "amp1_basic": "harnesses/.venv-amp/bin/python",
    "orah": "harnesses/.venv-orah/bin/python",
}
#: The robot contracts each harness runs on.
HARNESS_ROBOTS = {
    "show_harness": ("yam", "so101"), "uni_agent": ("yam", "so101"),
    "amp1_basic": ("yam", "so101"), "orah": ("so101",),
}
#: Model-name prefix -> (provider, the official API the harnesses default to).
PROVIDERS = {"claude-": "anthropic", "gpt-": "openai"}
#: Robot -> RoboColosseum sensor -> the camera name the adapters read: harness-bench's on
#: YAM; on SO-101 the external camera and the wrist camera, as ORAH names them.
ROBOT_CAMERAS = {
    "yam": {"head_image": "top_cam", "left_image": "left_cam", "right_image": "right_cam"},
    "so101": {"head_image": "overview", "left_image": "wrist"},
}
#: YAM's three cameras (the default before robots had their own).
CAMERA_NAMES = ROBOT_CAMERAS["yam"]
STOP_REASONS = {"done": "done", "give_up": "give_up"}
YAM_GRIPPER_MAX_STEP = 0.15
DEFAULT_EFFORT = "medium"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
WORKER_START_TIMEOUT_S = 120.0
WORKER_STOP_GRACE_S = 15.0
# Harness settings each adapter accepts; anything else is refused before a worker starts.
HARNESS_SETTINGS = {
    "show_harness": {"calibration"},
    "uni_agent": {"min_step_ticks", "settle_ticks", "joint_step_rad", "gripper_step", "joint_jump_limit_rad",
                  "min_tool_z_m", "hold_position_m", "hold_orientation_rad"},
    "amp1_basic": {"max_turns", "wall_s", "max_cost_usd", "idle_timeout_s", "episode_timeout_s"},
    "orah": {"workspace", "table_z", "table_margin", "max_joint_speed_dps", "max_ee_speed_mps", "home",
             "joint_offsets", "max_tokens"},
}
# Environment variables a worker never inherits from this server: the harness gets
# only the Client's key for the assigned provider, through the protocol.
_SECRET_MARKERS = ("API_KEY", "_TOKEN", "SECRET")


def harness_of(model: LocalModel) -> str | None:
    """The harness a model identity runs, or None."""
    if model.model_type != "llm":
        return None
    return next((name for suffix, name in HARNESS_SUFFIXES.items() if model.name.endswith(suffix)), None)


def is_harness(model: LocalModel) -> bool:
    return harness_of(model) is not None


def create_backend(options: Mapping[str, Any]) -> "HarnessBackend":
    return HarnessBackend(options)


def _worker_environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if not any(marker in key.upper() for marker in _SECRET_MARKERS)}
    env["PYTHONUNBUFFERED"] = "1"
    return env


class WorkerError(RuntimeError):
    """The harness worker replied with an error or went away."""


class HarnessWorker:
    """One worker process and its socket. Calls block; the backend runs them in a thread."""

    module = "colosseum_harnesses.worker"

    def __init__(self, python: str, log_path: Path):
        self.log_path = log_path
        parent, child = socket.socketpair()
        self.connection = Connection(parent.detach())
        child_fd = child.detach()
        preexec = _die_with_parent(os.getpid()) if _libc is not None else None
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("xb") as log:
                self.process = subprocess.Popen(
                    [python, "-m", self.module, "--fd", str(child_fd)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, pass_fds=(child_fd,),
                    start_new_session=True, preexec_fn=preexec, env=_worker_environment())
        except OSError as exc:
            self.connection.close()
            raise ValueError(f"harness worker could not run {python!r} ({exc}); create the environment "
                             "with harnesses/scripts/setup_*_env.sh, or set harness.python") from exc
        finally:
            os.close(child_fd)

    def call(self, request: Mapping[str, Any], timeout: float | None = None) -> dict[str, Any]:
        try:
            self.connection.send(dict(request))
            if timeout is not None and not self.connection.poll(timeout):
                raise WorkerError(f"harness worker did not answer within {timeout:g} s; see {self.log_path}")
            reply = self.connection.recv()
        except (EOFError, OSError) as exc:
            raise WorkerError(f"harness worker exited ({self.process.poll()}); see {self.log_path}") from exc
        if not isinstance(reply, dict):
            raise WorkerError("harness worker sent a malformed reply")
        return reply

    def interrupt(self):
        """Stop the worker's process group: a blocked call() returns with WorkerError."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.process.pid, signal.SIGTERM)

    def stop(self):
        try:
            self.process.wait(timeout=WORKER_STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        # Only right after reaping it: a long-dead group id may have been reused.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.process.pid, signal.SIGKILL)
        self.connection.close()


class HarnessBackend:
    """One harness worker per exclusive runtime session, with bounded joint actions."""

    control_mode = "joint_pos"
    observation_extras: tuple[str, ...] = ()

    def __init__(self, options: Mapping[str, Any], *, worker_factory=None):
        self.options = dict(options)
        self.worker_factory = worker_factory or HarnessWorker
        self.worker = None
        self.model = None
        self._inflight = None
        self.internal_action_dim = 14

    # ------------------------------------------------------------------ session
    async def start_session(self, model: LocalModel, request: Mapping[str, Any]) -> None:
        if self.worker is not None or self._inflight is not None:
            raise RuntimeError("previous harness session has not closed")
        harness = harness_of(model)
        if harness is None:
            raise ValueError("the harness backend serves LLM identities ending in "
                             + ", ".join(HARNESS_SUFFIXES))
        settings = {**self.options, **model.backend_options}
        robot = session_robot(model, request, self.options)
        if robot not in HARNESS_ROBOTS[harness]:
            raise ValueError(f"{harness} runs on the {' or '.join(HARNESS_ROBOTS[harness])} joint contract,"
                             f" not {robot}")
        self.robot = llm_robot_contract(robot)
        self.robot.validate(model)
        if settings.get("gripper_open_value", 1) != 1:
            raise ValueError(f"{robot} requires gripper_open_value: 1")
        self._start_bounds(settings)
        self.camera_names = ROBOT_CAMERAS[robot]
        sensors = tuple(settings.get("sensors", tuple(self.camera_names)))
        if set(sensors) != set(self.camera_names) or len(sensors) != len(self.camera_names):
            raise ValueError(f"{harness} needs the cameras {', '.join(self.camera_names)}")
        self.sensors = tuple(self.camera_names)

        provider = next((value for prefix, value in PROVIDERS.items() if model.name.startswith(prefix)), None)
        if provider is None:
            raise ValueError("the harnesses run Claude (claude-*) and GPT (gpt-*) models only")
        suffix = next(s for s, name in HARNESS_SUFFIXES.items() if name == harness)
        api_model = settings.get("api_model", model.name.removesuffix(suffix))
        if not isinstance(api_model, str) or not api_model.startswith(next(
                p for p, v in PROVIDERS.items() if v == provider)):
            raise ValueError("api_model must be a model ID for the assigned LLM provider")
        # harness-bench ran every harness at medium. The shared llm mapping's effort (the
        # tool-calling agent's) does not apply; set effort in the harness mapping to change it.
        effort = settings.get("effort", DEFAULT_EFFORT)
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        calls = settings.get("max_llm_calls", 30)
        if isinstance(calls, bool) or not isinstance(calls, int) or calls < 1:
            raise ValueError("max_llm_calls must be a positive integer")
        if request.get("auth_method", "api-key") != "api-key":
            raise ValueError("harness models use the Client's API key; account logins are not supported")
        api_key = request.get("api_key")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("Client must supply its API key for this LLM")
        base_url = self._base_url(settings)
        harness_settings = self._harness_settings(settings, harness)
        python = self._python(settings, harness)

        self.harness = harness
        self.log_dir = Path(settings.get("log_dir", "agent-logs"))
        self.log_id = uuid4().hex  # Never use a peer's run_id as a path.
        self.run_id = str(request["run_id"])
        self.model = model
        self.last_step = -1
        self.stop_reason = self.stop_step = self.stop_detail = None
        self.hold_target = self.last_actions = self.pending = None
        self.limited_rows = self.chunks = 0
        self.bound = False
        log_path = self.log_dir / f"harness-{harness}-{time.strftime('%Y%m%d-%H%M%S')}-{self.log_id[:8]}.log"
        self.worker = self.worker_factory(python, log_path)
        # Built now, so a missing environment, bubblewrap or a bad setting fails the preparation;
        # bound to the rig on the first observation, which brings the instruction and image sizes.
        self._check(await asyncio.to_thread(self.worker.call, {
            "op": "start", "harness": harness, "model_id": api_model, "effort": effort,
            "max_llm_calls": calls, "base_url": base_url, "api_key": api_key.strip(),
            "settings": harness_settings, "log_dir": str(self.log_dir.resolve() / "harness" / harness),
            "log_id": self.log_id, "labels": tuple(self.robot.labels),
            "low": self.action_low.tolist(), "high": self.action_high.tolist(),
            "max_step": self.action_max_step.tolist(), "control_hz": float(model.control_hz),
            "robot": robot,
            "docs": str(settings.get("robot_notes", "")),
        }, WORKER_START_TIMEOUT_S), "start")

    def _start_bounds(self, settings):
        def vector(name, size, default=None):
            value = np.asarray(settings.get(name, default), dtype=np.float64)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must contain {size} finite numbers")
            return value
        count = self.robot.joint_count
        low, high, max_step = (vector(name, count) for name in ("joint_low", "joint_high", "joint_max_step"))
        if np.any(low >= high) or np.any(max_step <= 0):
            raise ValueError("joint bounds must increase and joint_max_step must be positive")
        # Grippers 0 closed .. gripper_high open (YAM 1, SO-101 100); the default step is YAM's
        # rig value or the contract's (SO-101: 5 per step, as inspect_agent limits it).
        high_g = float(self.robot.gripper_high)
        default_step = YAM_GRIPPER_MAX_STEP if self.robot.name == "yam" else self.robot.gripper_max_step
        gripper_step = settings.get("gripper_max_step", default_step)
        if isinstance(gripper_step, bool) or not isinstance(gripper_step, (int, float)) \
                or not math.isfinite(gripper_step) or not 0 < gripper_step <= high_g:
            raise ValueError(f"gripper_max_step must be in (0, {high_g:g}]")
        grippers = len(self.robot.gripper_indices)
        self.action_low = self.robot.pack(low, np.zeros(grippers))
        self.action_high = self.robot.pack(high, np.full(grippers, high_g))
        self.action_max_step = self.robot.pack(max_step, np.full(grippers, float(gripper_step)))

    @staticmethod
    def _base_url(settings):
        """None: the provider's official API (the Client's official key). Else a loopback router.

        The adapters call the provider through Inspect Robots' provider ladder. With no base URL
        that is the provider's own endpoint with the bare model name. With one, it is any
        compatible endpoint, sent the routed name (``anthropic/claude-opus-5-5``) and the key as
        the provider's client sends it (``x-api-key`` for Anthropic), as harness-bench's local
        router expects; the Router-registered relay URLs take neither, so they are not offered.
        """
        if settings.get("llm_endpoint", "official") != "official":
            raise ValueError("harness models call the provider's official API (llm_endpoint: official); "
                             "set api_base_url for a local router")
        url = settings.get("api_base_url")
        if url is None:
            return None
        parsed = urlsplit(str(url))
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("api_base_url must be a loopback http(s) URL (a local LLM router)")
        return str(url).rstrip("/")

    @staticmethod
    def _harness_settings(settings, harness):
        everything = settings.get("harness_settings", {}) or {}
        if not isinstance(everything, Mapping) or set(everything) - set(HARNESS_SETTINGS):
            raise ValueError("harness_settings must map " + ", ".join(HARNESS_SETTINGS) + " to their settings")
        chosen = everything.get(harness, {}) or {}
        if not isinstance(chosen, Mapping) or set(chosen) - HARNESS_SETTINGS[harness]:
            raise ValueError(f"harness_settings.{harness} accepts {', '.join(sorted(HARNESS_SETTINGS[harness]))}")
        return json.loads(json.dumps(dict(chosen)))  # plain data only

    @staticmethod
    def _python(settings, harness):
        pythons = settings.get("python", {}) or {}
        if not isinstance(pythons, Mapping) or set(pythons) - set(DEFAULT_PYTHON):
            raise ValueError("python must map " + ", ".join(DEFAULT_PYTHON) + " to an interpreter path")
        python = str(pythons.get(harness, DEFAULT_PYTHON[harness]))
        path = Path(python).expanduser()
        if not path.is_file():
            raise ValueError(f"{harness} environment not found at {path}; create it with "
                             f"harnesses/scripts/setup_{harness.split('_')[0].replace('amp1', 'amp')}_env.sh "
                             "or set harness.python")
        # A relative path is resolved from the directory the server starts in, normally the
        # repository root; the venv's python is a symlink and must keep its venv path.
        return str(path.absolute())

    # ---------------------------------------------------------------- inference
    async def infer(self, model, observation):
        if self.worker is None or model != self.model:
            raise RuntimeError("harness session was not prepared for this model")
        if self._inflight is not None:
            raise RuntimeError("previous inference is still running")
        task = asyncio.create_task(asyncio.to_thread(self._infer, observation))
        self._inflight = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done():
                self._inflight = None

    def _infer(self, observation):
        if not observation.instruction.strip() or observation.control_step <= self.last_step:
            raise ValueError("instruction must be nonempty and control_step must advance")
        joints = _state(observation, self.robot.state_key, (self.robot.joint_count,)).astype(np.float64)
        gripper = _state(observation, "gripper_position", (len(self.robot.gripper_indices),)).astype(np.float64)
        measured = self.robot.pack(joints, gripper)
        check_bounds(measured, self.action_low, self.action_high, self.robot.labels,
                     "observed state is outside the configured rig bounds")
        if self.hold_target is not None:
            self.last_step = observation.control_step
            return self.hold_target[None, :].copy()
        commanded = self.robot.pack(joints, self._commanded_grippers(gripper, observation.control_step))
        if self.pending is not None:
            # The rest of a chunk longer than the Router horizon: the harness asked for all of it
            # and sees the next observation only once it has been played.
            return self._emit(self.pending, self.last_actions[-1].astype(np.float64), observation.control_step)
        images = self._images(observation)
        if not self.bound:
            self._check(self.worker.call({
                "op": "bind", "instruction": observation.instruction,
                "cameras": {name: tuple(image.shape[:2]) for name, image in images.items()},
            }, WORKER_START_TIMEOUT_S), "bind")
            self.bound = True
        reply = self._check(self.worker.call({
            "op": "act", "step": int(observation.control_step), "instruction": observation.instruction,
            "joint_pos": measured, "images": images}), "act")
        terminal = reply.get("terminal")
        if terminal is not None:
            kind = str(terminal.get("kind", "give_up"))
            self.stop_reason = STOP_REASONS.get(kind, "give_up")
            self.stop_step = observation.control_step
            self.stop_detail = str(terminal.get("reason", ""))
            # Hold the measured joints with the last commanded grippers: a gripper closed on an
            # object reads partly open, and holding that reading would loosen the grasp.
            self.hold_target = commanded.astype(np.float32)
            self.last_step = observation.control_step
            return self.hold_target[None, :].copy()
        hz = reply.get("control_hz")
        if hz is not None and abs(float(hz) - self.model.control_hz) > 1e-6:
            raise ValueError("the harness returned a different control frequency")
        actions = np.asarray(reply.get("actions"), dtype=np.float64)
        if (actions.ndim != 2 or actions.shape[1] != self.robot.action_dim or not len(actions)
                or not np.isfinite(actions).all()):
            raise ValueError("the harness returned malformed actions")
        self.chunks += 1
        return self._emit(actions, commanded, observation.control_step)

    def _images(self, observation):
        raw = {item.sensor_id: item for item in observation.sensors}
        return {self.camera_names[name]: _rgb(raw.get(name), name) for name in self.sensors}

    def _check(self, reply, op):
        error = reply.get("error")
        if error is None:
            return reply
        kind = reply.get("kind", "crash")
        self.stop_detail = f"{op}: {kind}: {error}"
        if kind == "infrastructure":
            raise RuntimeError(f"harness model API failed: {error}")
        raise RuntimeError(f"harness {self.harness} failed during {op}: {error}")

    def _commanded_grippers(self, gripper, control_step):
        """The last gripper command the Client executed, else the measured grippers."""
        if self.last_actions is None:
            return gripper
        executed = min(control_step - self.last_step, len(self.last_actions))
        return self.last_actions[max(executed, 1) - 1, list(self.robot.gripper_indices)].astype(np.float64)

    def _emit(self, actions, previous_command, control_step):
        """Clamp, rate-limit from the previous command, send up to max_horizon, keep the rest."""
        actions = np.clip(actions, self.action_low, self.action_high)
        limited = np.empty_like(actions)
        previous = np.asarray(previous_command, dtype=np.float64)
        changed = 0
        for index, row in enumerate(actions):
            step = np.clip(row, previous - self.action_max_step, previous + self.action_max_step)
            changed += bool(np.any(np.abs(step - row) > 1e-9))
            limited[index] = previous = step
        self.limited_rows += changed
        horizon = self.model.max_horizon
        sent, rest = limited[:horizon], limited[horizon:]
        self.pending = rest if len(rest) else None
        self.last_step = control_step
        self.last_actions = sent.astype(np.float32)
        return self.last_actions.copy()

    # ------------------------------------------------------------------- cleanup
    async def end_session(self):
        worker, task = self.worker, self._inflight
        if worker is None:
            return
        try:
            if task is not None and not task.done():
                # The Client has left mid-call (timeout or disconnect): stop the harness instead
                # of letting it spend its remaining model calls while the next session waits.
                worker.interrupt()
            if task is not None:
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not task.cancelled():
                    task.exception()
                self._inflight = None
            transcript = None
            if worker.process.poll() is None:
                with contextlib.suppress(Exception):
                    reply = await asyncio.to_thread(worker.call, {"op": "close"}, WORKER_STOP_GRACE_S)
                    transcript = reply.get("transcript")
            self._write_record(transcript, worker.log_path)
        finally:
            self.worker = None
            await asyncio.to_thread(worker.stop)
            self.model = None
            self.hold_target = self.last_actions = self.pending = None

    def _write_record(self, transcript, worker_log):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / f"{self.log_id}.json").write_text(json.dumps({
            "run_id": self.run_id, "model": self.model.public_spec(), "robot_type": self.robot.name,
            "policy": self.harness, "stop_reason": self.stop_reason, "stop_step": self.stop_step,
            "stop_detail": self.stop_detail, "action_chunks": self.chunks,
            "rate_limited_rows": self.limited_rows, "worker_log": str(worker_log),
            "harness_logs": str(self.log_dir.resolve() / "harness" / self.harness),
            "transcript": transcript,
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
