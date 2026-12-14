"""AMP1 on bimanual YAM and on SO-101, run under Inspect Robots: ``amp1_basic`` and ``amp1_full``.

AMP1 is a code-as-policy agent with a persistent Python session: the model
writes code against AMP's robot SDK (TCP waypoints, the gripper, perception),
runs it, reads the result and writes more. Everything model-facing (the agent
loop, its ``amp1`` prompt and four tools, the SDK, the robot server that
plans, checks and executes the motions, the gateway that enforces each
harness's route policy, the kernel sandbox) is AMP's own code from
``third_party/ml-amp``, unmodified.

Two configurations, as the plan sets them:

* ``amp1_basic``: AMP's ``amp1_basic`` harness with the ``noperc``,
  ``rgb_only`` and ``nocal`` overlays (``amp1_basic_noperc_rgb_only_nocal``),
  on the benchmark's contract sensors. The agent gets RGB images and the
  robot's own state; no depth, no camera calibration, no perception.
* ``amp1_full``: AMP's ``amp1_basic`` harness as published, with depth on
  every camera, intrinsics and camera poses (the calibrated sensor tier) and
  AMP's CPU perception.

How it is joined to the benchmark:

* **Robot.** AMP's robot server drives a robot through its link protocol: a
  backend declares the robot and then sends one observation per control step,
  long-polling until the server dispenses the next action (absolute joint
  targets and gripper closures). The backend here (:class:`_Backend`) runs in
  this process with AMP's own link client. It declares the bimanual YAM from
  the station model (:mod:`._amp_yam`), or one SO-101 arm from its URDF
  (:mod:`._amp_so101`, ``amp1_basic`` only, with a note on its five joints
  added to AMP's reference docs), turns each observation from
  ``act()`` into a link frame and returns each dispensed action from
  ``act()``. While the agent thinks the server dispenses nothing, so
  ``act()`` blocks (the simulator stands still under ``think_time=paused``).
* **Episode.** As AMP's benchmark mode does it: the backend sends a one-task
  catalog (the language instruction only), this process claims the episode
  from the gateway, waits until it is ready and starts AMP's agent on it with
  the ``amp1`` prompt in zero-shot mode.
* **Model.** The agent's model endpoint is a counting proxy in this process
  (:mod:`._amp_proxy`) that adds the API key and counts every request. Claude
  is driven through AMP's Anthropic Messages client; GPT through AMP's
  OpenAI chat-completions client (``amp.agents.llm.openai_chat``, AMP's only
  OpenAI-side client). For GPT the proxy fills in what AMP's chat client,
  written for self-hosted servers, does not send the OpenAI API: the
  benchmark's reasoning effort (``reasoning_effort``) and the completion cap
  under the name OpenAI's reasoning models take (``max_completion_tokens``).
* **Task messages.** A task may change the goal mid-trial; Inspect Robots
  hands the words to ``act()`` in ``observation.extra["operator_messages"]``
  (in simulation and on the real robot alike). ``act()`` collects them in an
  :class:`~colosseum_harnesses.harnesses._operator.OperatorInbox`. AMP's agent keeps
  its conversation to itself and has no hook for outside news (its tool
  results are its own code's output), so the proxy puts the waiting lines, in
  the baseline's wording, into the next model request: at the end of its
  newest message (the results of the cell during which the message came, or
  the user turn the model reads next), and onto that same message in every
  later request (:class:`._amp_proxy.StandingNotes`), so they stay in the
  conversation the model sees from then on.
* **Ending.** The agent ends the episode itself (``finish_episode``, or
  ``ep.finish()`` from its code): ``done``. AMP has no separate give-up; a
  ``finish_episode`` whose reason says the task is impossible is still
  ``done``, as AMP scores it as it stands. The agent stopped by one of its own
  limits, or by the gateway: ``give_up`` with the reason. Budget spent:
  "LLM call budget exhausted". Model endpoint failing: infrastructure error.
  The agent's post-episode report phase is not run.

Needs the AMP environment (``.venv-amp``) and bubblewrap; reach it through
``colosseum_harnesses.harnesses.amp``.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from amp.contracts.eval import EPISODE_FILE, AgentRunConfig, EvalProtocol
from amp.contracts.gateway import GatewayConfig
from amp.contracts.server import ServerConfig
from amp.eval.gateway_client import GatewayClient
from amp.harnesses import overlays
from amp.harnesses.registry import COPY_IGNORE, Registry
from amp.harnesses.registry import ROOT as AMP_HARNESSES
from amp.link.client import EpisodeAborted, LinkClient
from amp.trace import EpisodeTrace, env_for_child, load
from inspect_robots.errors import PolicyError
from inspect_robots.policy import PolicyBase, PolicyInfo
from inspect_robots.spaces import Box
from inspect_robots.types import Action, ActionChunk, Observation, Termination
from inspect_robots_agent import resolve_provider

from colosseum_harnesses.core.keys import environment_with_keys
from colosseum_harnesses.core.model import take_llm
from colosseum_harnesses.harnesses import _amp_so101 as S
from colosseum_harnesses.harnesses import _amp_yam as Y
from colosseum_harnesses.harnesses._amp_proxy import BUDGET_DETAIL, ModelProxy, StandingNotes, free_port
from colosseum_harnesses.harnesses._operator import OperatorInbox

SIDES = Y.SIDES
LAUNCH_MODULE = "colosseum_harnesses.harnesses._amp_launch"


@dataclass(frozen=True)
class Config:
    """One registered configuration."""

    name: str
    #: The AMP harness the agent runs (a base harness, or one with perception overlays).
    harness: str
    #: Whether cameras carry depth and calibration (the calibrated sensor tier).
    calibrated: bool


CONFIGS: dict[str, Config] = {
    "basic": Config("amp1_basic", "amp1_basic_noperc_rgb_only_nocal", calibrated=False),
    "full": Config("amp1_full", "amp1_basic", calibrated=True),
}

#: The run settings. AMP's defaults, except what the benchmark fixes.
SETTINGS: dict[str, Any] = {
    # AMP's published prompt; the language instruction is the only task input.
    "prompt": "amp1",
    # AMP's own episode limits; the benchmark's call budget is enforced by the proxy.
    "max_turns": 600,
    "wall_s": 21600.0,
    "max_cost_usd": 200.0,
    # The gateway's idle and episode timeouts (AMP's defaults).
    "idle_timeout_s": 1800.0,
    "episode_timeout_s": 21600.0,
    # Every n-th depth pixel per axis is sent (AMP's capgym backend sends 2).
    "depth_stride": 2,
}

#: The task's name on the link. A neutral one: AMP shows it to nobody, but it must not carry the
#: benchmark's scene or task id.
#: AMP's model provider (its client) for each of the benchmark's wires: Claude speaks Anthropic
#: Messages; GPT speaks OpenAI chat completions, the one OpenAI API AMP has a client for.
AMP_PROVIDERS = {"messages": "anthropic", "responses": "openai-chat"}
TASK = "yam_task"
#: The embodiments this port declares to AMP, by the name the worker binds.
YAM_EMBODIMENT, SO101_EMBODIMENT = "yam_colosseum", "so101_colosseum"
#: The extra reference doc an SO-101 trial adds to its copy of the harness.
SO101_REFERENCE = "colosseum_so101.md"
AGENT_LABEL = "harness_bench"
_START_TIMEOUT_S = 180.0
_READY_TIMEOUT_S = 600.0
#: What the agent process holds instead of an API key; the proxy replaces it.
PLACEHOLDER_KEY = "harness-bench-placeholder-not-a-key"


class _BudgetExhausted(Exception):
    """The model-call budget is spent."""


class _ModelUnavailable(Exception):
    """The model endpoint failed and the session ended on it."""


class _Stopped(Exception):
    """The trial ended while the episode was still going."""


# ---------------------------------------------------------------------------
# The bridge between the link backend and Inspect Robots' act().
# ---------------------------------------------------------------------------
class _Bridge:
    """Hands actions from the link backend to ``act()`` and observations back."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._observation: Observation | None = None
        self._generation = 0
        self._outbox: list[np.ndarray] = []
        self._in_flight = False
        self._done: tuple[str, str] | None = None
        self._error: BaseException | None = None
        self._stop = False

    # -- act() side --
    def deliver(self, observation: Observation) -> None:
        with self._cv:
            self._observation = observation
            if self._in_flight:
                self._in_flight = False
                self._generation += 1
            self._cv.notify_all()

    def next(self) -> np.ndarray | tuple[str, str]:
        with self._cv:
            while not self._outbox and self._done is None and self._error is None:
                self._cv.wait()
            if self._error is not None:
                raise self._error
            if self._outbox:
                self._in_flight = True
                return self._outbox.pop(0)
            assert self._done is not None
            return self._done

    def finish(self, kind: str, reason: str) -> None:
        with self._cv:
            if self._done is None and self._error is None:
                self._done = (kind, reason)
            self._cv.notify_all()

    def fail(self, error: BaseException) -> None:
        with self._cv:
            if self._done is None and self._error is None:
                self._error = error
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    @property
    def stopped(self) -> bool:
        with self._cv:
            return self._stop

    @property
    def ended(self) -> bool:
        with self._cv:
            return self._stop or self._done is not None or self._error is not None

    # -- backend side --
    def latest(self) -> Observation:
        with self._cv:
            assert self._observation is not None
            return self._observation

    def play(self, row: np.ndarray) -> Observation:
        """Send one action and wait until it has been played."""
        with self._cv:
            if self.ended:
                raise _Stopped
            generation = self._generation
            self._outbox.append(row)
            self._cv.notify_all()
            while self._generation == generation and not self._stop:
                self._cv.wait()
            if self._stop:
                raise _Stopped
            assert self._observation is not None
            return self._observation


@dataclass(frozen=True)
class _Layout:
    """Where each arm's joints and gripper sit in the action and state vectors."""

    joints_of: dict[str, list[int]]
    gripper_of: dict[str, int]
    size: int
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def from_labels(cls, labels: tuple[str, ...], low: Any, high: Any) -> _Layout:
        joints = {
            side: [i for i, label in enumerate(labels) if label.startswith(f"{side}_") and not label.endswith("_gripper")]
            for side in SIDES
        }
        grippers = {side: labels.index(f"{side}_gripper") for side in SIDES}
        if any(len(indices) != 6 for indices in joints.values()):
            raise ValueError(f"expected two six-joint arms, got action labels {labels}")
        return cls(joints, grippers, len(labels), np.asarray(low, float), np.asarray(high, float))


@dataclass(frozen=True)
class _So101Layout:
    """The SO-101's six values (five joints in degrees, the gripper 0..100) and their bounds."""

    size: int
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def from_labels(cls, labels: tuple[str, ...], low: Any, high: Any) -> _So101Layout:
        if tuple(labels) != S.LABELS:
            raise ValueError(f"expected the SO-101 labels {S.LABELS}, got {labels}")
        return cls(len(labels), np.asarray(low, float), np.asarray(high, float))


class _Frames:
    """Our observations as AMP link frames, and AMP's actions as ours.

    AMP's gripper convention is 0 open .. 1 closed, the benchmark's 0 closed .. 1 open.
    """

    def __init__(self, robot: Y.YamRobot, layout: _Layout, *, calibrated: bool, depth_stride: int) -> None:
        self.robot = robot
        self.layout = layout
        self.calibrated = calibrated
        self.depth_stride = depth_stride
        self.tcp = {side: np.asarray(e.T_ee_tcp).reshape(4, 4) for side, e in zip(SIDES, robot.spec.end_effectors)}

    def q(self, state: np.ndarray) -> np.ndarray:
        return np.concatenate([state[self.layout.joints_of[side]] for side in SIDES])

    def pack(self, observation: Observation, *, episode: int, step: int, instruction: str) -> tuple[dict, dict, dict]:
        state = np.asarray(observation.state["joint_pos"], dtype=np.float64)
        values: dict[str, float] = {}
        grippers: dict[str, float] = {}
        for side in SIDES:
            for j, name in zip(self.layout.joints_of[side], Y.ARM_JOINTS[side]):
                values[name] = float(state[j])
            opening = float(np.clip(state[self.layout.gripper_of[side]], 0.0, 1.0))
            for finger in Y.FINGER_JOINTS[side]:
                values[finger] = opening * Y.FINGER_TRAVEL_M
            grippers[Y.HANDS[side]] = 1.0 - opening
        poses = self.robot.fk.poses(values)
        ee = {}
        for side in SIDES:
            T = poses[Y.FLANGE_LINK[side]]
            ee[Y.HANDS[side]] = (T[:3, 3].copy(), Y.quat_wxyz(T[:3, :3]))
        cameras = {}
        extra = observation.extra or {}
        for name in Y.CAMERAS:
            rgb = np.asarray(observation.images[name])
            h, w = rgb.shape[:2]
            if self.calibrated:
                K = np.asarray(extra[f"{name}_intrinsics"], dtype=np.float64)
                T_cam = Y.T_ROOT_LEFT @ np.asarray(extra[f"{name}_extrinsics"], dtype=np.float64)
                depth = extra[f"{name}_depth"]
                depth = np.asarray(depth() if callable(depth) else depth, dtype=np.float32)
            else:
                # Placeholders the contract tier cannot fill: AMP's frame format requires a camera
                # model. The nocal overlay keeps them from the agent and, with no depth, the
                # server has nothing to project with them.
                K, T_cam, depth = Y.nominal_intrinsics(w, h), np.eye(4), None
            cameras[name] = (Y.CameraModel(name, w, h, K, T_cam), rgb, depth)
        return Y.pack_observation(
            episode=episode, step=step, control_dt=Y.CONTROL_DT, max_steps=None, instruction=instruction,
            task=TASK, q=self.q(state), cameras=cameras, depth_stride=self.depth_stride, gt=None,
            ee=ee, grippers=grippers,
        )

    def action(self, amp_action: np.ndarray) -> np.ndarray:
        a = np.asarray(amp_action, dtype=np.float64).reshape(-1)
        out = np.zeros(self.layout.size)
        k = 0
        for side in SIDES:
            out[self.layout.joints_of[side]] = a[k : k + 6]
            out[self.layout.gripper_of[side]] = 1.0 - float(np.clip(a[k + 6], 0.0, 1.0))
            k += 7
        return np.clip(out, self.layout.low, self.layout.high)


# ---------------------------------------------------------------------------
# The policy.
# ---------------------------------------------------------------------------
class Amp1YamPolicy(PolicyBase):
    """AMP1 (``amp1_basic`` or ``amp1_full``) on the bimanual YAM."""

    accepts_operator_messages = False

    def __init__(
        self,
        *,
        config: str = "basic",
        max_llm_calls: int,
        base_url: str | None = None,
        api_key_env: str | None = None,
        env: dict[str, str] | None = None,
        isolation: str = "bwrap",
        **settings: Any,
    ) -> None:
        llm = take_llm(settings)
        if config not in CONFIGS:
            raise ValueError(f"config must be one of {sorted(CONFIGS)}")
        unknown = set(settings) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings for AMP1: {sorted(unknown)}")
        if isolation != "bwrap":
            raise ValueError("AMP1 runs the model's code in AMP's bubblewrap sandbox; isolation must be 'bwrap'")
        if shutil.which("bwrap") is None:
            raise RuntimeError("AMP1 runs the model's code under bubblewrap, which is not installed")
        if llm.wire not in AMP_PROVIDERS:
            raise ValueError(f"AMP1 has no model client for {llm.name}'s API ({llm.wire})")
        self.amp = CONFIGS[config]
        self.llm = llm
        self.max_llm_calls = int(max_llm_calls)
        self.settings = {**deepcopy(SETTINGS), **settings}
        key_env = api_key_env or (llm.api_key_env if base_url else None)
        self._provider = resolve_provider(
            model=llm.routed_id, base_url=base_url, api_key_env=key_env,
            env=environment_with_keys(env), native_wires=frozenset({"messages", "chat"}),
        )
        self.info = PolicyInfo(name=self.amp.name, action_space=Box(shape=(1,)),
                               terminal_actions=frozenset({"done", "give_up"}))
        self._layout: _Layout | _So101Layout | None = None
        self._robot_kind = "yam"
        self._control_hz = 30.0
        self._log_root: Path | None = None
        self._task = ""
        self._trial: _Trial | None = None
        self._last: dict[str, Any] = {}
        self._inbox = OperatorInbox()

    @property
    def _calls_used(self) -> int:
        return self._trial.proxy.calls if self._trial is not None else int(self._last.get("llm_calls", 0))

    # -- lifecycle --
    def bind(self, embodiment_info: Any) -> None:
        space = embodiment_info.action_space
        semantics = space.semantics
        if semantics is None or semantics.control_mode != "joint_pos" or not semantics.dim_labels:
            raise ValueError("AMP1 drives absolute joint positions with labelled dimensions")
        name = str(getattr(embodiment_info, "name", "") or YAM_EMBODIMENT)
        if name == SO101_EMBODIMENT:
            if self.amp.calibrated:
                raise ValueError(f"{self.amp.name} needs depth and calibration on every camera; the SO-101 "
                                 "Client sends neither (use amp1_basic)")
            self._layout = _So101Layout.from_labels(tuple(semantics.dim_labels), space.low, space.high)
            self._robot_kind = "so101"
        elif name == YAM_EMBODIMENT:
            self._layout = _Layout.from_labels(tuple(semantics.dim_labels), space.low, space.high)
            self._robot_kind = "yam"
        else:
            raise ValueError(f"AMP1 has no robot declaration for the embodiment {name!r}")
        self._control_hz = float(embodiment_info.control_hz or 30.0)
        if abs(1.0 / self._control_hz - Y.CONTROL_DT) > 1e-6:
            raise ValueError(f"AMP1's robot declarations run at 30 Hz, the embodiment at {self._control_hz} Hz")
        self.info = PolicyInfo(
            name=self.amp.name, action_space=space, observation_space=embodiment_info.observation_space,
            control_hz=embodiment_info.control_hz, terminal_actions=frozenset({"done", "give_up"}),
        )

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:
        self._log_root = Path(log_dir) / self.amp.name / run_id / f"{scene_id}-e{epoch}"

    def reset(self, scene: Any) -> None:
        self._shutdown()
        self._task = str(scene.instruction)
        self._last = {}
        self._inbox.reset()

    def _materialized(self, observation: Observation) -> Observation:
        """The observation with its depth images rendered now, on the thread that called ``act()``.

        The calibrated tier hands depth over as callables (rendered on demand); a simulator's
        renderer belongs to the thread that runs the episode, not to the link backend's.
        """
        extra = observation.extra or {}
        if not self.amp.calibrated or not any(key.endswith("_depth") and callable(v) for key, v in extra.items()):
            return observation
        extra = {key: (value() if key.endswith("_depth") and callable(value) else value)
                 for key, value in extra.items()}
        return replace(observation, extra=extra)

    def act(self, observation: Observation) -> ActionChunk:
        if self._layout is None:
            raise PolicyError(f"{self.amp.name} was not bound to an embodiment")
        # Before the observation reaches the link backend: the cell running may end, and the model
        # be asked again, right after it.
        self._inbox.take(observation)
        try:
            observation = self._materialized(observation)
            if self._trial is None:
                self._trial = _Trial(self, observation)
            else:
                self._trial.bridge.deliver(observation)
            item = self._trial.bridge.next()
        except _BudgetExhausted:
            return self._terminal("give_up", BUDGET_DETAIL)
        except _ModelUnavailable as exc:
            self._shutdown()
            raise PolicyError(str(exc)) from None
        except PolicyError:
            self._shutdown()
            raise
        except BaseException as exc:  # noqa: BLE001 - the harness failed
            self._shutdown()
            raise PolicyError(f"{self.amp.name} crashed: {type(exc).__name__}: {exc}") from exc
        if isinstance(item, tuple):
            return self._terminal(*item)
        return ActionChunk(actions=[Action(data=item)], control_hz=self._control_hz)

    def _terminal(self, kind: str, reason: str) -> ActionChunk:
        self._shutdown()
        return ActionChunk(actions=[], terminal=Termination(kind=kind, reason=reason))

    def transcript(self) -> Any:
        return deepcopy(self._last)

    def close(self) -> None:
        self._shutdown()

    def _shutdown(self) -> None:
        trial, self._trial = self._trial, None
        if trial is not None:
            self._last = trial.close()


# ---------------------------------------------------------------------------
# One trial: AMP's processes, the link backend and the episode runner.
# ---------------------------------------------------------------------------
def _get_json(url: str, timeout_s: float = 5.0, headers: dict[str, str] | None = None) -> dict | None:
    request = urllib.request.Request(url, headers=headers or {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout_s) as response:  # noqa: S310 - loopback only
            return json.loads(response.read()) if response.status == 200 else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def _clean_env(home: Path, tmp: Path) -> dict[str, str]:
    """A minimal environment for AMP's processes: no inherited credentials or settings."""
    return {
        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Short: AMP puts unix sockets (the kernel's relay) under it.
        "TMPDIR": str(tmp),
    }


class _Trial:
    """One trial's AMP processes, link backend, episode and agent."""

    def __init__(self, policy: Amp1YamPolicy, observation: Observation) -> None:
        assert policy._layout is not None
        self.policy = policy
        self.config = policy.amp
        self.bridge = _Bridge()
        self.bridge.deliver(observation)
        root = policy._log_root or Path("results") / "amp1_logs" / time.strftime("%Y%m%d-%H%M%S")
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.home = self.root / "home"
        self.home.mkdir(exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="hb-amp-t-"))
        self.processes: dict[str, subprocess.Popen] = {}
        self.threads: list[threading.Thread] = []
        self.episode_id: str | None = None
        self.ep_dir: Path | None = None
        self.agent_end: dict[str, Any] = {}
        self.ending: dict[str, Any] = {}
        self.steps = 0
        self.tracer: Any = None
        self._closed = False
        self._catalog_sent = threading.Event()

        extra = observation.extra or {}
        layout = policy._layout
        self.kind = policy._robot_kind
        if self.kind == "so101":
            assert isinstance(layout, _So101Layout)
            sizes = {name: (int(np.asarray(observation.images[name]).shape[1]),
                            int(np.asarray(observation.images[name]).shape[0])) for name in S.CAMERAS}
            state = np.asarray(observation.state["joint_pos"], dtype=np.float64)
            low, high = np.radians(layout.low[:5]), np.radians(layout.high[:5])
            # Home: the pose the trial starts in (no rig-specific home is assumed).
            self.robot = S.So101Robot.build(q_min=low, q_max=high, q_home=np.clip(np.radians(state[:5]), low, high),
                                            camera_sizes=sizes)
            self.frames = S.So101Frames(self.robot, layout.low, layout.high, task=TASK)
        elif self.config.calibrated:
            missing = [k for k in ("right_base_pose", *(f"{c}_{kind}" for c in Y.CAMERAS
                                                       for kind in ("depth", "intrinsics", "extrinsics")))
                       if k not in extra]
            if missing:
                raise PolicyError(f"{self.amp.name} needs the calibrated sensor tier; the observation "
                                  f"lacks {missing}")
            right_base = np.asarray(extra["right_base_pose"], dtype=np.float64)
        else:
            right_base = Y.nominal_right_base()
        if self.kind == "yam":
            assert isinstance(layout, _Layout)
            joints = layout.joints_of["left"]
            self.robot = Y.YamRobot.build(right_base_pose=right_base, depth=self.config.calibrated,
                                          q_min=layout.low[joints], q_max=layout.high[joints])
            self.frames = _Frames(self.robot, layout, calibrated=self.config.calibrated,
                                  depth_stride=int(policy.settings["depth_stride"]))

        provider = policy._provider
        self.proxy = ModelProxy(base_url=provider.base_url, api_key=provider.api_key, wire=policy.llm.wire,
                                budget=policy.max_llm_calls, on_exhausted=self._on_budget,
                                episode_over=self._agent_marked_over, rewrite=self._request_body)
        self._trace_offsets: dict[str, int] = {}
        self._marked_over = False
        self.notes = StandingNotes()
        try:
            self._prepare_harnesses()
            self.proxy.start()
            self._start_server()
            self._start_gateway()
            for target, name in ((self._backend, "amp-link-backend"), (self._run_episode, "amp-episode")):
                thread = threading.Thread(target=self._guarded(target), daemon=True, name=name)
                thread.start()
                self.threads.append(thread)
        except BaseException:
            self.close()
            raise

    # -- setup --
    def _prepare_harnesses(self) -> None:
        """A private copy of AMP's harness definitions, with the overlay harness generated in it."""
        self.harness_root = self.root / "harnesses"
        if not self.harness_root.exists():
            shutil.copytree(
                AMP_HARNESSES, self.harness_root,
                ignore=lambda d, names: [n for n in COPY_IGNORE(d, names)] + [
                    n for n in names if n.startswith(".") or (Path(d) / n / ".generated").exists()],
            )
        overlays_root = self.harness_root / overlays.ROOT.name
        if not (self.harness_root / self.config.harness / "manifest.json").is_file():
            overlays.materialize(self.config.harness, self.harness_root, overlays_root)
        if self.kind == "so101":
            # Tell the model about the arm's five joints: a doc of ours in this trial's copy of the
            # harness, after AMP's own reference docs (AMP's files are left as they are).
            harness_dir = self.harness_root / self.config.harness
            (harness_dir / SO101_REFERENCE).write_text(S.REFERENCE, encoding="utf-8")
            manifest_path = harness_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            docs = list(manifest.get("reference_docs") or [])
            if SO101_REFERENCE not in docs:
                manifest["reference_docs"] = [*docs, SO101_REFERENCE]
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.registry = Registry(self.harness_root)
        self.spec = self.registry.load(self.config.harness)

    def _launch(self, name: str, *args: str, env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.Popen:
        log = open(self.root / f"{name}.log", "ab")  # noqa: SIM115 - closed below, the child keeps its copy
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", "-m", LAUNCH_MODULE, *args], stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=env or _clean_env(self.home, self.tmp), cwd=str(cwd or self.root),
                start_new_session=True,
            )
        finally:
            log.close()
        self.processes[name] = process
        return process

    def _wait_up(self, name: str, url: str, headers: dict[str, str] | None = None) -> None:
        deadline = time.monotonic() + _START_TIMEOUT_S
        process = self.processes[name]
        while _get_json(url, headers=headers) is None:
            if process.poll() is not None:
                raise RuntimeError(f"AMP's {name} exited with code {process.returncode}; see {self.root / name}.log")
            if time.monotonic() > deadline:
                raise RuntimeError(f"AMP's {name} did not come up; see {self.root / name}.log")
            time.sleep(0.1)

    def _start_server(self) -> None:
        spec = self.spec.server
        self.server_port = free_port()
        config = ServerConfig(
            port=self.server_port, state_dir=str(self.root / "server"), harness=self.config.harness,
            results_dir=str(self.root / "results"), cameras=spec.cameras, info_mode=spec.info_mode,
            obstacles=spec.obstacles, extra=dict(spec.env), embodiments=spec.embodiments,
            idle_timeout_s=float(self.policy.settings["idle_timeout_s"]),
            episode_timeout_s=float(self.policy.settings["episode_timeout_s"]),
        )
        (self.root / "server").mkdir(exist_ok=True)
        (self.root / "results").mkdir(exist_ok=True)
        path = self.root / "server.json"
        path.write_text(config.to_json() + "\n", encoding="utf-8")
        self._launch("server", "server", str(path))
        self.server_url = f"http://127.0.0.1:{self.server_port}"
        self._wait_up("server", f"{self.server_url}/api/state")

    def _start_gateway(self) -> None:
        state = self.root / "gateway"
        state.mkdir(exist_ok=True)
        self.operator_key = secrets.token_hex(24)
        key_file = state / "operator.key"
        key_file.write_text(self.operator_key + "\n", encoding="utf-8")
        key_file.chmod(0o600)
        self.gateway_port = free_port()
        config = GatewayConfig(port=self.gateway_port, state_dir=str(state), key_file=str(key_file),
                               slots={"slot0": self.server_url}, harness_dir=str(self.harness_root))
        path = self.root / "gateway.json"
        path.write_text(config.to_json() + "\n", encoding="utf-8")
        settings = self.policy.settings
        self._launch("gateway", "gateway", str(path), "--idle-timeout-s", str(settings["idle_timeout_s"]),
                     "--episode-timeout-s", str(settings["episode_timeout_s"]))
        self.gateway_url = f"http://127.0.0.1:{self.gateway_port}"
        self.gateway = GatewayClient(self.gateway_url, lambda: self.operator_key)
        self._wait_up("gateway", f"{self.gateway_url}/harness/status", {"X-Harness-Key": self.operator_key})

    def _guarded(self, target: Any) -> Any:
        def run() -> None:
            try:
                target()
            except _Stopped:
                pass
            except BaseException as exc:  # noqa: BLE001 - reported through act()
                if not self.bridge.ended:
                    self.bridge.fail(exc)

        return run

    # -- the link backend --
    def _check_stop(self) -> None:
        if self.bridge.ended:
            raise _Stopped

    def _backend(self) -> None:
        robot = self.robot
        link = LinkClient(self.server_url, client=f"harness_bench_{self.kind}", embodiment=robot.spec,
                          robot=(robot.description, robot.meshes), on_wait=self._check_stop, timeout_s=60.0)
        self.link = link
        link.hello()
        instruction = self.policy._task
        link.send_catalog(policy_label=AGENT_LABEL, output_dir=str(self.root / "results"), episodes_per_task=1,
                          tasks=[{"name": TASK, "instruction": instruction}])
        self._catalog_sent.set()
        job = None
        while job is None:
            self._check_stop()
            job = link.next_job(None)
        episode = int(job.get("episode", 0))
        instruction = str(job.get("instruction") or instruction)
        link.begin_episode(episode, task=TASK, instruction=instruction, max_steps=None,
                           control_dt=Y.CONTROL_DT, job_id=job.get("job_id"))
        observation = self.bridge.latest()
        step = 0
        try:
            while True:
                header, blobs, encodings = self.frames.pack(observation, episode=episode, step=step,
                                                            instruction=instruction)
                action = link.step(header, blobs, encodings)
                if link.finish is not None:
                    self.ending["link_finish"] = dict(link.finish)
                    self._finished()
                    break
                observation = self.bridge.play(self.frames.action(action))
                step += 1
                self.steps = step
        except EpisodeAborted as exc:
            self._ended_otherwise(f"the AMP robot server aborted the episode: {exc.reason or 'no reason'}")
            return
        with suppress(Exception):
            link.end_episode(episode, reason="published", result=None, timeout_s=5.0, max_retries=0)

    # -- the episode runner --
    def _run_episode(self) -> None:
        while not self._catalog_sent.wait(0.5):
            self._check_stop()
        code, body = self.gateway.claim(agent=AGENT_LABEL, harness=self.config.harness, task=TASK, episode=0,
                                        slot="slot0", run_id="trial", claim_id=secrets.token_hex(16))
        if code != 200 or not body.get("token"):
            raise RuntimeError(f"AMP's gateway refused the claim ({code}): {body.get('message') or body}")
        self.episode_id = str(body["episode_id"])
        # The kernel's relay socket lives in the episode directory, and a unix socket path must
        # stay under ~100 characters: the episode runs in a short temporary directory and is
        # copied into the trial's log directory at the end.
        ep_dir = Path(tempfile.mkdtemp(prefix="hb-amp-"))
        self.ep_dir = ep_dir
        info = {"gateway": self.gateway_url, "token": body["token"], "base": body["base"],
                "episode_id": self.episode_id, "instruction": body.get("instruction") or ""}
        path = ep_dir / EPISODE_FILE
        path.write_text(json.dumps(info), encoding="utf-8")
        path.chmod(0o600)
        self._wait_ready()
        self._start_agent()

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + _READY_TIMEOUT_S
        while True:
            self._check_stop()
            with suppress(OSError):
                code, status = self.gateway.episode(self.episode_id or "")
                if code == 200 and status.get("over"):
                    row = status.get("row") or {}
                    raise RuntimeError(f"the AMP episode ended while loading: {row.get('error') or row.get('end')}")
                if code == 200 and (status.get("live") or {}).get("state") == "ready":
                    return
            if time.monotonic() > deadline:
                raise RuntimeError(f"the AMP episode was not ready after {_READY_TIMEOUT_S:g} s")
            time.sleep(0.2)

    def _request_body(self, body: dict) -> dict:
        """A model request as it goes upstream: the benchmark's model, for GPT its effort, and
        the task's messages (see the module's "Task messages").

        AMP's chat-completions client is written for self-hosted OpenAI-compatible servers: it
        sends ``max_tokens`` (which OpenAI's reasoning models refuse; they take
        ``max_completion_tokens``) and controls reasoning through the server's chat template.
        For the OpenAI API the effort is ``reasoning_effort``, set here to the benchmark's.
        """
        inbox = self.policy._inbox
        body = self.notes.apply(body, inbox.drain() if inbox.pending() and self.notes.can_place(body) else [])
        llm = self.policy.llm
        body["model"] = llm.model_id
        if AMP_PROVIDERS[llm.wire] == "openai-chat":
            if "max_tokens" in body:
                body["max_completion_tokens"] = body.pop("max_tokens")
            body.pop("chat_template_kwargs", None)
            body["reasoning_effort"] = llm.effort
        return body

    def _agent_profile(self) -> Any:
        from amp.agents.models import get_model
        from amp.contracts.model import AgentProfile

        llm, settings = self.policy.llm, self.policy.settings
        provider = AMP_PROVIDERS[llm.wire]
        model = get_model(f"{provider}:{llm.model_id}")
        # Claude: AMP sends the effort itself (output_config.effort). GPT: the chat client's
        # "on" level adds nothing to the request; the proxy sets reasoning_effort.
        reasoning = llm.effort if provider == "anthropic" else "on"
        return AgentProfile(model=model, reasoning=reasoning, prompt=settings["prompt"],
                            max_turns=int(settings["max_turns"]), wall_s=float(settings["wall_s"]),
                            max_cost_usd=float(settings["max_cost_usd"]), endpoint=self.proxy.url)

    def _start_agent(self) -> None:
        assert self.ep_dir is not None and self.episode_id is not None
        AgentRunConfig(agent=self._agent_profile(), harness=self.config.harness, kernel_python=sys.executable,
                       protocol=EvalProtocol(zero_shot=True, sandbox="bwrap",
                                             idle_timeout_s=float(self.policy.settings["idle_timeout_s"]),
                                             episode_timeout_s=float(self.policy.settings["episode_timeout_s"])),
                       ).write(self.ep_dir)
        self.tracer = EpisodeTrace.open(self.ep_dir, self.episode_id)
        env = _clean_env(self.home, self.tmp)
        env.update(env_for_child(self.tracer))
        # AMP's Anthropic client wants a key; the proxy replaces this one. Its chat client needs
        # none (the proxy adds the real one).
        if AMP_PROVIDERS[self.policy.llm.wire] == "anthropic":
            env["ANTHROPIC_API_KEY"] = PLACEHOLDER_KEY
        self._check_stop()
        agent = self._launch("agent", "agent", str(self.harness_root), str(self.ep_dir), env=env, cwd=self.ep_dir)
        agent.wait()
        self._agent_exited(agent.returncode)

    # -- endings --
    def _on_budget(self) -> None:
        if self.proxy.only_failures:
            self.bridge.fail(_ModelUnavailable(self.proxy.failures[-1]))
        else:
            self.bridge.fail(_BudgetExhausted())

    def _agent_marked_over(self) -> bool:
        """Whether the agent has recorded that its episode is over (``agent.episode.over``).

        AMP's loop writes that event, unbuffered, before its first post-episode (report) request,
        so the proxy can refuse that request deterministically instead of racing the backend.
        """
        if self._marked_over or self.ep_dir is None:
            return self._marked_over
        trace = self.ep_dir / "trace"
        with suppress(OSError):
            for path in sorted(trace.glob("*.jsonl")):
                start = self._trace_offsets.get(path.name, 0)
                with open(path, "rb") as f:
                    f.seek(max(0, start - 64))
                    chunk = f.read()
                self._trace_offsets[path.name] = start + max(0, len(chunk) - min(64, start))
                if b'"agent.episode.over"' in chunk:
                    self._marked_over = True
        return self._marked_over

    def _trace_events(self) -> list[Any]:
        if self.ep_dir is None:
            return []
        try:
            return [e for e in load(self.ep_dir).events if e.trusted and e.src == "agent"]
        except Exception:  # noqa: BLE001 - the trace is evidence, not control
            return []

    def _finished(self) -> None:
        """The robot server published the episode: who ended it, and why."""
        status: dict[str, Any] = {}
        with suppress(OSError):
            code, status = self.gateway.episode(self.episode_id or "")
        end = (status.get("live") or status.get("row") or {}).get("end")
        self.ending["gateway_end"] = end
        events = self._trace_events()
        limits = [e.data for e in events if e.kind == "agent.limit"]
        if end != "finished":
            self.bridge.finish("give_up", f"the AMP gateway ended the episode: {end}")
        elif limits:
            self.bridge.finish("give_up", f"AMP1 reached its {limits[-1].get('limit')}")
        else:
            calls = [e.data for e in events if e.kind == "agent.tool.call" and e.data.get("name") == "finish_episode"]
            if calls:
                reason = str((calls[-1].get("input") or {}).get("reason") or "")[:300]
                self.ending["finish_reason"] = reason
                self.bridge.finish("done", f"AMP1 called finish_episode: {reason}" if reason
                                   else "AMP1 called finish_episode")
            else:
                self.bridge.finish("done", "AMP1 ended the episode from its code (ep.finish())")
        # The agent's report phase is not run: no more model calls are counted for this episode.
        self.proxy.closed = True

    def _ended_otherwise(self, reason: str) -> None:
        if self.proxy.exhausted:
            self._on_budget()
        elif self.proxy.only_failures:
            self.bridge.fail(_ModelUnavailable(self.proxy.failures[-1]))
        else:
            self.bridge.finish("give_up", reason)

    def _agent_exited(self, code: int | None) -> None:
        ends = [e.data for e in self._trace_events() if e.kind == "agent.run.end"]
        self.agent_end = {"exit_code": code, **(ends[-1] if ends else {})}
        if self.bridge.ended:
            return
        reason = self.agent_end.get("end_reason") or f"exit code {code}"
        self._ended_otherwise(f"AMP1 ended without finishing the episode: {reason}")

    # -- teardown --
    def close(self) -> dict[str, Any]:
        if self._closed:
            return self.summary()
        self._closed = True
        self.proxy.closed = True
        self.bridge.stop()
        for name in ("agent", "gateway", "server"):
            process = self.processes.get(name)
            if process is None or process.poll() is not None:
                continue
            for sig, wait in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, sig)
                try:
                    process.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        for thread in self.threads:
            thread.join(timeout=10)
        self.proxy.close()
        if self.tracer is not None:
            with suppress(Exception):
                self.tracer.close()
        if self.ep_dir is not None and self.ep_dir.exists():
            with suppress(OSError):
                shutil.copytree(self.ep_dir, self.root / "episode", symlinks=True, dirs_exist_ok=True,
                                ignore=lambda d, names: [n for n in names if n.endswith(".sock")])
            shutil.rmtree(self.ep_dir, ignore_errors=True)
        shutil.rmtree(self.tmp, ignore_errors=True)
        summary = self.summary()
        with suppress(OSError):
            (self.root / "trial_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    def summary(self) -> dict[str, Any]:
        return {
            "harness": self.config.harness,
            "llm_calls": self.proxy.calls,
            "budget_exhausted": self.proxy.exhausted,
            "refused_after_episode": self.proxy.refused_after_close,
            "model_requests": deepcopy(self.proxy.log),
            "operator_messages_shown": self.policy._inbox.shown,
            "link_steps": self.steps,
            "episode_id": self.episode_id,
            "ending": deepcopy(self.ending),
            "agent": deepcopy(self.agent_end),
            "log_dir": str(self.root),
            "episode_dir": str(self.root / "episode"),
        }
