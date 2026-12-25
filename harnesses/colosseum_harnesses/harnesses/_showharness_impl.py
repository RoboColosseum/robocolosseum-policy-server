"""Show-Harness on bimanual YAM and on SO-101, run under Inspect Robots.

On SO-101 (one arm, an overview and a wrist camera) Show-Harness's single-arm
mode runs, wired as its own launcher wires it (``core.launch.make_runner``)
with the same plugin set, budget, terminal mapping and API handling as on
YAM; the SO-101 interpreter, calibration and camera assumption are in
``_showharness_so101``. What follows describes YAM.

Show-Harness's zero-shot dual-arm mode ("mode B") is used as published: one
model sees the overhead view and both wrist views and returns one action unit
per arm per step; a planner splits the task into a stage track per arm; a
final visual check decides whether the task is done, with one replan. Its
runner, planner, controller prompts, plugins and token controller are imported
from ``third_party/show-harness`` and not modified.

Show-Harness owns its control loop, while Inspect Robots asks the policy for
an action chunk each time the last one has been played. The two are joined by
running Show-Harness's runner in a thread of its own (:class:`_Bridge`):
whenever its controllers need the arms to move, the joint waypoints are handed
to :meth:`ShowHarnessYamPolicy.act` as one chunk, and the runner continues
when the next observation arrives. Both arms' motions within one runner step
are merged into one chunk so the arms move together, as on Show-Harness's own
rig.

What this module supplies around it, and nothing else:

* the YAM interpreter and calibration (``_showharness_yam``);
* the run configuration: Show-Harness's shipped zero-shot plugin set for its
  dual-arm rig, minus the two that would bring in outside help (human
  takeover, a reference demonstration video);
* the benchmark's model, called through each provider's native API like every
  other harness; Show-Harness's request is passed through unchanged;
* the benchmark's model-call budget, counted over every request (planning,
  per-step control, final check);
* the mapping of how its run ended onto Inspect Robots' terminal actions;
* the task's mid-trial messages (``observation.extra["operator_messages"]``,
  scripted in simulation and fired by the operator on the real robot):
  Show-Harness puts its task string into every prompt it builds (``TASK:``
  in the planner, the per-step controller and the final check), so the
  messages are appended to that string, in the baseline's wording, from the
  first model call after they arrive; a changed task makes the planner plan
  the remaining work again from the live scene at the next step.

A model request that fails at the API (after the client's own retries) ends
the trial as an infrastructure error. Show-Harness itself would carry on:
it reuses the previous direction when a step's request fails, and accepts
completion when the final check cannot be reached. Both would turn an outage
into harness behaviour.

Needs the Show-Harness environment (``.venv-show``); reach it through
``colosseum_harnesses.harnesses.showharness``.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from inspect_robots.errors import PolicyError
from inspect_robots.policy import PolicyBase, PolicyInfo
from inspect_robots.spaces import Box
from inspect_robots.types import Action, ActionChunk, Observation, Termination

SHOW_HARNESS_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "show-harness"
if str(SHOW_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(SHOW_HARNESS_ROOT))

from core.prompting.prompt_loader import load_prompt_dir  # noqa: E402
from core.record.episode_logger import EpisodeLogger  # noqa: E402
from core.runners.dual import DualEpisodeRunner  # noqa: E402
from core.runners.real import RealEpisodeRunner  # noqa: E402
from core.v0_types import V0Config  # noqa: E402
from core.vlm.dual_roles import STILL_TOKEN, DualControllerAgent  # noqa: E402
from core.vlm.vlm_client import VLMClient  # noqa: E402
from inspect_robots_agent import resolve_provider  # noqa: E402
from inspect_robots_agent._anthropic import AnthropicClient  # noqa: E402
from inspect_robots_agent._responses import ResponsesClient  # noqa: E402
from plugins.config import PluginsConfig  # noqa: E402
from plugins.ego import EgoPlugin  # noqa: E402
from plugins.mem_text import MemTextPlugin  # noqa: E402
from plugins.proprioception import ProprioceptionPlugin  # noqa: E402
from plugins.recovery import RecoveryPlugin  # noqa: E402
from plugins.smooth import SmoothPlugin  # noqa: E402
from plugins.subgoal import DualSubgoalPlanner, DualSubgoalPlannerAgent  # noqa: E402
from plugins.variable_step import VariableStepPlugin  # noqa: E402
from plugins.view_select import ViewSelectPlugin  # noqa: E402
from plugins.wrist_frame import WristFramePlugin  # noqa: E402

from colosseum_harnesses.core.keys import environment_with_keys  # noqa: E402
from colosseum_harnesses.core.model import take_llm  # noqa: E402
from colosseum_harnesses.harnesses._operator import OperatorInbox  # noqa: E402
from colosseum_harnesses.harnesses._showharness_so101 import (  # noqa: E402
    SIDE as SO101_SIDE,
)
from colosseum_harnesses.harnesses._showharness_so101 import (  # noqa: E402
    So101ArmHandle,
    So101AtomicController,
    So101Calibration,
    So101Solver,
)
from colosseum_harnesses.harnesses._showharness_yam import (  # noqa: E402
    PRIMITIVES,
    SIDES,
    Frame,
    YamArmHandle,
    YamAtomicController,
    begin_frames,
)
from colosseum_harnesses.harnesses._showharness_yam import Calibration as YamCalibration  # noqa: E402
from colosseum_harnesses.harnesses.yam_kinematics import YamArmKinematics  # noqa: E402

#: Cameras: Show-Harness's front view is the overhead camera.
CAMERAS = {"agentview": "top_cam", "wrist_left": "left_cam", "wrist_right": "right_cam"}
#: On SO-101: its front view is the external camera, its wrist view the wrist camera.
SO101_CAMERAS = {"agentview": "overview", "wrist": "wrist"}
SO101_EMBODIMENT = "so101_colosseum"


class Calibration:
    """The rig calibration from the harness settings (``calibration``), for either robot.

    The factory builds it from ``harness_settings.show_harness.calibration``;
    which robot's calibration it becomes (:class:`YamCalibration` or
    :class:`So101Calibration`, whose defaults differ) is known at bind. Field
    names are checked here, values when the robot is known.
    """

    FIELDS = frozenset(YamCalibration.__dataclass_fields__) | frozenset(So101Calibration.__dataclass_fields__)

    def __init__(self, **values: Any) -> None:
        unknown = sorted(set(values) - self.FIELDS)
        if unknown:
            raise TypeError(f"unknown show_harness calibration fields: {unknown}")
        self.values = dict(values)

    def for_robot(self, so101: bool) -> YamCalibration | So101Calibration:
        cls = So101Calibration if so101 else YamCalibration
        fields = cls.__dataclass_fields__
        wrong = sorted(set(self.values) - set(fields))
        if wrong:
            raise ValueError(f"show_harness calibration fields {wrong} do not apply to {cls.__name__}")
        return cls(**self.values)

#: The run configuration. Plugins and their settings are those Show-Harness
#: ships for zero-shot runs on its dual-arm rig (configs/robot_piper.yaml), with
#: ``dagger`` (live human takeover) and ``video_ref`` (a demonstration video)
#: off: both are outside help. Plugins that mode B does not compose
#: (action_chunk, coords, mcq, deepplan, rotation) are off there too.
SETTINGS: dict[str, Any] = {
    "plugins": {
        "subgoal": True,
        "proprioception": True,
        "recovery": True,
        "variable_step": True,
        "view_select": False,
        "dagger": False,
        "mem_text": True,
        "smooth": True,
        "action_chunk": False,
        "coords": False,
        "mcq": False,
        "deepplan": False,
        "rotation": False,
        "video_ref": False,
        "affordance": False,
    },
    "fine_step_m": 0.02,
    "coarse_step_m": 0.04,
    "up_step_m": 0.04,
    "mem_text_len": 3,
    "high_above_table_m": 0.15,
    # Show-Harness's own cap on steps per run; the benchmark's call budget binds first.
    "max_steps": 100,
    "v0": {"max_subgoal_steps": 40, "max_replans": 1, "video_fps": 2.0},
    # Code-side defaults of Show-Harness's launcher (core/launch.py).
    "settle_steps": 4,
    "settle_dt_s": 0.05,
    "smooth_substeps": 20,
    "smooth_dt_s": 0.05,
    "reasoning_cot": True,
    "motion_frame": "base",
    "is_ego": False,
}

_BUDGET_DETAIL = "LLM call budget exhausted"


class _BudgetExhausted(BaseException):
    """The model-call budget is spent. Not an ``Exception``: Show-Harness must not catch it."""


class _ModelUnavailable(BaseException):
    """A model request failed at the API. Not an ``Exception``, for the same reason."""


class _Stopped(BaseException):
    """The trial ended while the runner was still going (reset, close, or a horizon)."""


# ---------------------------------------------------------------------------
# The bridge between Show-Harness's loop and Inspect Robots' act().
# ---------------------------------------------------------------------------
class _Bridge:
    """Hands motions from the runner thread to ``act()`` and observations back.

    Arms that are in the middle of a controller step are *active*. A motion is
    sent to the robot once every active arm has asked for one (or finished
    its step without motion), so arms that the runner moves together move in
    the same chunk; an arm with nothing to do holds its last command.
    """

    def __init__(self, layout: _Layout, control_hz: float, gripper_max_step: float) -> None:
        self.layout = layout
        self.control_hz = control_hz
        self.gripper_max_step = gripper_max_step
        self._cv = threading.Condition()
        self._observation: Observation | None = None
        self._commands: dict[str, Frame] = {}
        self._active: set[str] = set()
        self._pending: dict[str, list[Frame]] = {}
        self._outbox: deque[np.ndarray] = deque()
        self._in_flight = False
        self._generation = 0
        self._done: tuple[str, str] | None = None
        self._error: BaseException | None = None
        self._stop = False

    # -- act() side --------------------------------------------------------------
    def deliver(self, observation: Observation) -> None:
        """A new observation: the motion handed out last (if any) has been played."""
        with self._cv:
            self._observation = observation
            if not self._commands:
                joints = self.layout.joints(observation)
                for side in self.layout.sides:
                    self._commands[side] = self.layout.frame(joints, side)
            if self._in_flight:
                self._in_flight = False
                self._generation += 1
            self._cv.notify_all()

    def next(self) -> np.ndarray | tuple[str, str]:
        """Block until the runner wants a motion (returned as actions) or has ended."""
        with self._cv:
            while not self._outbox and self._done is None and self._error is None:
                self._cv.wait()
            if self._outbox:
                self._in_flight = True
                return self._outbox.popleft()
            if self._error is not None:
                raise self._error
            assert self._done is not None
            return self._done

    def finish(self, kind: str, reason: str) -> None:
        with self._cv:
            self._done = (kind, reason)
            self._cv.notify_all()

    def fail(self, error: BaseException) -> None:
        with self._cv:
            self._error = error
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    @property
    def stopped(self) -> bool:
        return self._stop

    # -- runner side ---------------------------------------------------------------
    def joints(self, side: str) -> np.ndarray:
        with self._cv:
            assert self._observation is not None
            return self.layout.frame(self.layout.joints(self._observation), side)[0]

    def gripper(self, side: str) -> float:
        with self._cv:
            assert self._observation is not None
            return self.layout.frame(self.layout.joints(self._observation), side)[1]

    def command(self, side: str) -> Frame:
        with self._cv:
            joints, gripper = self._commands[side]
            return joints.copy(), gripper

    def observation(self) -> Observation:
        with self._cv:
            if self._stop:
                raise _Stopped
            assert self._observation is not None
            return self._observation

    @contextmanager
    def active(self, sides: list[str]) -> Iterator[None]:
        """The arms in ``sides`` are about to ask for motion; wait for all of them.

        Leaving the block means these arms' step is over, whoever marked them
        active first: the runner marks both arms before it starts their
        steps, and each step then marks its own. An arm whose step asked for
        nothing (it said DONE, or its move came to nothing) must stop being
        waited for when that step ends, or the other arm's motion is never
        sent and both threads wait for ever.
        """
        with self._cv:
            self._active.update(sides)
        try:
            yield
        finally:
            with self._cv:
                self._active.difference_update(sides)
                self._flush_if_ready()

    def run(self, motions: dict[str, list[Frame]]) -> None:
        """Queue motions for some arms and wait until they have been played."""
        with self._cv:
            if self._stop:
                raise _Stopped
            for side, frames in motions.items():
                if frames:
                    self._pending[side] = list(frames)
            generation = self._generation
            self._flush_if_ready(motions.keys())
            while self._generation == generation and not self._stop:
                self._cv.wait()
            if self._stop:
                raise _Stopped

    def _flush_if_ready(self, requesting: Any = ()) -> None:
        if not self._pending:
            return
        waiting_for = (self._active | set(requesting)) - set(self._pending)
        if waiting_for:
            return
        length = max(len(frames) for frames in self._pending.values())
        rows = []
        for i in range(length):
            row = {}
            for side in self.layout.sides:
                frames = self._pending.get(side)
                row[side] = frames[min(i, len(frames) - 1)] if frames else self._commands[side]
            rows.append(self.layout.action(row))
        for side, frames in self._pending.items():
            joints, gripper = frames[-1]
            self._commands[side] = (np.asarray(joints, dtype=float).copy(), float(gripper))
        self._pending.clear()
        self._outbox.append(np.stack(rows))
        self._cv.notify_all()


@dataclass(frozen=True)
class _Layout:
    """Where each arm's joints and gripper sit in the action and state vectors."""

    joints_of: dict[str, list[int]]
    gripper_of: dict[str, int]
    size: int
    low: np.ndarray
    high: np.ndarray
    sides: tuple[str, ...] = SIDES

    @classmethod
    def from_labels(cls, labels: tuple[str, ...], low: np.ndarray, high: np.ndarray) -> _Layout:
        joints = {
            side: [i for i, label in enumerate(labels) if label.startswith(f"{side}_") and not label.endswith("_gripper")]
            for side in SIDES
        }
        grippers = {side: labels.index(f"{side}_gripper") for side in SIDES}
        if any(len(indices) != 6 for indices in joints.values()):
            raise ValueError(f"expected two six-joint arms, got action labels {labels}")
        return cls(joints, grippers, len(labels), np.asarray(low, float), np.asarray(high, float))

    def joints(self, observation: Observation) -> np.ndarray:
        return np.asarray(observation.state["joint_pos"], dtype=float)

    def frame(self, vector: np.ndarray, side: str) -> Frame:
        return vector[self.joints_of[side]].copy(), float(vector[self.gripper_of[side]])

    def action(self, frames: dict[str, Frame]) -> np.ndarray:
        vector = np.zeros(self.size)
        for side, (joints, gripper) in frames.items():
            vector[self.joints_of[side]] = joints
            vector[self.gripper_of[side]] = gripper
        return np.clip(vector, self.low, self.high)


class _So101Layout(_Layout):
    """The SO-101's six values: five joints in degrees and the gripper 0..100.

    The harness sees the arm in radians and the gripper in 0..1, as on YAM.
    """

    @classmethod
    def from_space(cls, labels: tuple[str, ...], low: np.ndarray, high: np.ndarray) -> _So101Layout:
        if len(labels) != 6 or labels[-1] != "gripper":
            raise ValueError(f"expected five SO-101 joints and the gripper, got action labels {labels}")
        return cls(
            {SO101_SIDE: [0, 1, 2, 3, 4]}, {SO101_SIDE: 5}, 6,
            np.asarray(low, float), np.asarray(high, float), (SO101_SIDE,),
        )

    def joints(self, observation: Observation) -> np.ndarray:
        raw = np.asarray(observation.state["joint_pos"], dtype=float)
        return np.concatenate([np.deg2rad(raw[:5]), raw[5:6] / 100.0])

    def action(self, frames: dict[str, Frame]) -> np.ndarray:
        joints, gripper = frames[SO101_SIDE]
        vector = np.concatenate([np.rad2deg(np.asarray(joints, dtype=float)), [float(gripper) * 100.0]])
        return np.clip(vector, self.low, self.high)

    def radians(self) -> tuple[np.ndarray, np.ndarray]:
        """The arm's joint limits in radians."""
        return np.deg2rad(self.low[:5]), np.deg2rad(self.high[:5])


class _Session:
    """What Show-Harness's dual runner reads from the robot: images and per-arm state."""

    def __init__(self, bridge: _Bridge, handles: dict[str, YamArmHandle]) -> None:
        self.bridge = bridge
        self.handles = handles

    def get_observation(self) -> dict[str, Any]:
        observation = self.bridge.observation()
        out: dict[str, Any] = {key: observation.images[camera] for key, camera in CAMERAS.items()}
        for side, handle in self.handles.items():
            out[side] = {
                "ee_pose": handle.get_ee_pose(),
                "gripper_width": handle.get_gripper_position()[0],
            }
        return out


class _TrackedPlanner:
    """Show-Harness's planner, remembering the task text its current plan was made from."""

    def __init__(self, planner: Any) -> None:
        self.planner = planner
        self.task: str | None = None

    def plan(self, task: str, *args: Any, **kwargs: Any) -> Any:
        self.task = task
        return self.planner.plan(task, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.planner, name)


class _BridgedDualRunner(DualEpisodeRunner):
    """Show-Harness's dual runner, telling the bridge which arms a step moves together.

    It also carries the task's mid-trial messages. Show-Harness reads
    ``self.task`` each time it builds a prompt (planning, every control step,
    the final check), so ``task`` here is the instruction followed by every
    operator line received so far: a message reaches the next model call and
    every later one. At the top of each step, a task that differs from the
    one the current plan was made from is planned again from the live scene,
    as Show-Harness's own replan after a failed final check does (that replan
    budget is left untouched).
    """

    def __init__(self, *, bridge: _Bridge, inbox: OperatorInbox | None = None, **kwargs: Any) -> None:
        self._inbox = inbox
        self._operator_lines: list[str] = []
        self._instruction = ""
        super().__init__(**kwargs)
        self._bridge = bridge
        self.planner = _TrackedPlanner(self.planner)
        self.operator_replans = 0

    @property
    def task(self) -> str:  # type: ignore[override]
        if self._inbox is not None:
            self._operator_lines.extend(self._inbox.drain())
        return "\n".join([self._instruction, *self._operator_lines])

    @task.setter
    def task(self, value: str) -> None:
        self._instruction = str(value)

    def _apply_stage_cap(self, arm: Any, step_idx: int) -> None:
        # Called first thing in every step, once per arm.
        if arm is self.arms[SIDES[0]]:
            self._replan_if_task_changed(step_idx)
        super()._apply_stage_cap(arm, step_idx)

    def _replan_if_task_changed(self, step_idx: int) -> None:
        task = self.task
        if self.planner.task is None or task == self.planner.task:
            return
        obs = self.session.get_observation()
        agentview, wrist_left, wrist_right = self._images(obs)
        try:
            tracks, raw_plan = self.planner.plan(
                task, agentview, wrist_left=wrist_left, wrist_right=wrist_right, debug=self.debug
            )
        except RuntimeError as exc:
            # Keep the current tracks; the controller still reads the new task every step.
            print(f"[show-harness] replan after an operator message failed: {exc}")
            return
        self.operator_replans += 1
        for side in SIDES:
            arm = self.arms[side]
            arm.subgoals = tracks.get(side, [])
            arm.index = 0
            arm.stage_start_step = step_idx
            arm.recent_moves.clear()
            arm.current_direction = None
            arm.recovery_note = ""
            arm.finished = not arm.subgoals
            arm.failed_reason = ""
            arm.homed = False
        self.logger.write_plan(
            {
                "task": task,
                "operator_replan": self.operator_replans,
                "raw_plan": raw_plan,
                "subgoals": {side: [sg.to_prompt_dict() for sg in self.arms[side].subgoals] for side in SIDES},
            }
        )
        self._print_plan()

    def _execute(self, tokens: dict[str, str], frames: dict[str, Any] | None = None) -> dict[str, Any]:
        acting = [side for side, token in tokens.items() if token and token != STILL_TOKEN]
        with self._bridge.active(acting):
            return super()._execute(tokens, frames)


class _ArmStep:
    """Wraps a controller's ``step`` so a lone call (a recovery release) is an active arm too."""

    def __init__(self, bridge: _Bridge, side: str, step: Any) -> None:
        self.bridge, self.side, self.step = bridge, side, step

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with self.bridge.active([self.side]):
            return self.step(*args, **kwargs)


class _So101Session:
    """What Show-Harness's single-arm runner reads from the robot: two images and the arm state."""

    def __init__(self, bridge: _Bridge, handle: So101ArmHandle, calibration: So101Calibration) -> None:
        self.bridge = bridge
        self.handle = handle
        self.calibration = calibration

    def get_observation(self) -> dict[str, Any]:
        observation = self.bridge.observation()
        out: dict[str, Any] = {
            key: self.calibration.rotate(np.asarray(observation.images[camera]), key)
            for key, camera in SO101_CAMERAS.items()
        }
        out["ee_pose"] = self.handle.get_ee_pose()
        out["gripper_width"] = self.handle.get_gripper_position()[0]
        return out


class _BridgedSingleRunner(RealEpisodeRunner):
    """Show-Harness's single-arm runner, carrying the task's mid-trial messages.

    As on YAM, ``task`` is the instruction followed by every operator line
    received so far, so a message reaches the next model call and every later
    one. The single runner keeps its plan inside ``run()``, so a changed task
    is not planned again mid-run here.
    """

    def __init__(self, *, inbox: OperatorInbox | None = None, **kwargs: Any) -> None:
        self._inbox = inbox
        self._operator_lines: list[str] = []
        self._instruction = ""
        super().__init__(**kwargs)

    @property
    def task(self) -> str:  # type: ignore[override]
        if self._inbox is not None:
            self._operator_lines.extend(self._inbox.drain())
        return "\n".join([self._instruction, *self._operator_lines])

    @task.setter
    def task(self, value: str) -> None:
        self._instruction = str(value)


# ---------------------------------------------------------------------------
# The model: Show-Harness's client, sending its request through a native API.
# ---------------------------------------------------------------------------
class _NativeVLMClient(VLMClient):
    """Show-Harness's VLM client with the transport replaced.

    Everything Show-Harness does to build a request (prompt, images, JSON
    expectations) and to read the answer is unchanged; only the HTTP call to
    an OpenAI-compatible endpoint is replaced by the provider's native API,
    and every request is counted against the budget.
    """

    def __init__(self, native: Any, *, model: str, effort: str, budget: int, owner: ShowHarnessYamPolicy) -> None:
        super().__init__(
            base_url="native://",
            model=model,
            api_key="",
            timeout_s=600.0,
            max_tokens=2048,
            temperature=0.0,
            provider="openai",
            api_dialect="openai",
            reasoning_effort=effort,
            max_retries=0,
        )
        self.native = native
        self.effort = effort
        self.budget = budget
        self.owner = owner

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        owner = self.owner
        if owner._bridge is not None and owner._bridge.stopped:
            raise _Stopped
        if owner._calls_used >= self.budget:
            raise _BudgetExhausted
        owner._calls_used += 1
        started = time.monotonic()
        try:
            message = self.native.complete(
                payload["messages"], [], temperature=None, reasoning_effort=self.effort
            )
        except RuntimeError as exc:
            raise _ModelUnavailable(str(exc)) from exc
        text = message.content or ""
        owner._record_call(payload["messages"], text, time.monotonic() - started, message.usage)
        return {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": dict(message.usage or {}),
        }


def _native_client(llm: Any, *, base_url: str | None, api_key_env: str | None, env: dict[str, str], transport: Any) -> Any:
    key_env = api_key_env or (llm.api_key_env if base_url else None)
    provider = resolve_provider(
        model=llm.routed_id,
        base_url=base_url,
        api_key_env=key_env,
        env=env,
        native_wires=frozenset({"chat", "messages"}),
    )
    if llm.wire == "messages":
        return AnthropicClient(provider, transport=transport)
    if llm.wire == "responses":
        return ResponsesClient(provider, transport=transport)
    raise ValueError(f"no native client for wire {llm.wire!r}")


# ---------------------------------------------------------------------------
# The policy.
# ---------------------------------------------------------------------------
class ShowHarnessYamPolicy(PolicyBase):
    """Show-Harness: zero-shot unified dual-arm mode on the bimanual YAM, single-arm mode on SO-101."""

    accepts_operator_messages = False

    def __init__(
        self,
        *,
        max_llm_calls: int,
        base_url: str | None = None,
        api_key_env: str | None = None,
        env: dict[str, str] | None = None,
        transport: Any = None,
        calibration: Calibration | YamCalibration | So101Calibration | None = None,
        **settings: Any,
    ) -> None:
        llm = take_llm(settings)
        if settings:
            raise ValueError(f"unknown settings for show_harness: {sorted(settings)}")
        self.llm = llm
        self.max_llm_calls = int(max_llm_calls)
        if calibration is not None and not isinstance(calibration, (Calibration, YamCalibration, So101Calibration)):
            raise ValueError("show_harness calibration must be a Calibration")
        self._calibration_setting = calibration
        # The robot's calibration is chosen at bind; until then the YAM one, as before.
        self.calibration: Any = self._resolve_calibration(so101=False, strict=False)
        self._so101 = False
        self._native = _native_client(
            llm, base_url=base_url, api_key_env=api_key_env, env=environment_with_keys(env), transport=transport
        )
        self.info = PolicyInfo(name="show_harness", action_space=Box(shape=(1,)), terminal_actions=frozenset({"done", "give_up"}))
        self._layout: _Layout | None = None
        self._control_hz = 30.0
        self._gripper_max_step = 1.0
        self._kinematics: dict[str, YamArmKinematics] = {}
        self._bridge: _Bridge | None = None
        self._thread: threading.Thread | None = None
        self._log_root: Path | None = None
        self._task = ""
        self._calls_used = 0
        self._calls: list[dict[str, Any]] = []
        self._run: dict[str, Any] = {}
        self._operator = OperatorInbox()
        self._runner_replans = 0

    # -- lifecycle ---------------------------------------------------------------
    def bind(self, embodiment_info: Any) -> None:
        space = embodiment_info.action_space
        semantics = space.semantics
        if semantics is None or semantics.control_mode != "joint_pos" or not semantics.dim_labels:
            raise ValueError("show_harness drives absolute joint positions with labelled dimensions")
        self._so101 = getattr(embodiment_info, "name", None) == SO101_EMBODIMENT
        self.calibration = self._resolve_calibration(so101=self._so101, strict=True)
        for arm in self._kinematics.values():
            arm.close()
        self._control_hz = float(embodiment_info.control_hz or 30.0)
        steps = semantics.max_step or ()
        if self._so101:
            layout = _So101Layout.from_space(tuple(semantics.dim_labels), space.low, space.high)
            self._layout = layout
            gripper_step = steps[layout.gripper_of[SO101_SIDE]] if steps else None
            # The contract's gripper step is in 0..100; the harness's gripper is 0..1.
            self._gripper_max_step = float(gripper_step) / 100.0 if gripper_step else 1.0
            self._kinematics = {SO101_SIDE: So101Solver(*layout.radians())}  # type: ignore[dict-item]
        else:
            self._layout = _Layout.from_labels(tuple(semantics.dim_labels), space.low, space.high)
            gripper_step = steps[self._layout.gripper_of["left"]] if steps else None
            self._gripper_max_step = float(gripper_step) if gripper_step else 1.0
            joints = self._layout.joints_of["left"]
            self._kinematics = {side: YamArmKinematics(space.low[joints], space.high[joints]) for side in SIDES}
        self.info = PolicyInfo(
            name="show_harness",
            action_space=space,
            observation_space=embodiment_info.observation_space,
            control_hz=embodiment_info.control_hz,
            terminal_actions=frozenset({"done", "give_up"}),
        )

    def _resolve_calibration(self, *, so101: bool, strict: bool) -> Any:
        setting = self._calibration_setting
        wanted = So101Calibration if so101 else YamCalibration
        if setting is None:
            return wanted()
        if isinstance(setting, Calibration):
            try:
                return setting.for_robot(so101)
            except (TypeError, ValueError):
                if strict:
                    raise
                return None
        if isinstance(setting, wanted):
            return setting
        if strict:
            raise ValueError(f"show_harness calibration is a {type(setting).__name__}, not a {wanted.__name__}")
        return None

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:
        self._log_root = Path(log_dir) / "show_harness" / run_id / f"{scene_id}-e{epoch}"

    def reset(self, scene: Any) -> None:
        self._shutdown()
        self._task = str(scene.instruction)
        self._calls_used = 0
        self._calls = []
        self._run = {}
        self._operator.reset()

    def act(self, observation: Observation) -> ActionChunk:
        if self._layout is None:
            raise PolicyError("show_harness was not bound to an embodiment")
        # Before the runner sees this observation, so its next prompt carries the message.
        self._operator.take(observation)
        if self._bridge is None:
            self._bridge = _Bridge(self._layout, self._control_hz, self._gripper_max_step)
            self._bridge.deliver(observation)
            self._thread = threading.Thread(target=self._rollout, name="show-harness", daemon=True)
            self._thread.start()
        else:
            self._bridge.deliver(observation)
        try:
            item = self._bridge.next()
        except _BudgetExhausted:
            return self._terminal("give_up", _BUDGET_DETAIL)
        except _ModelUnavailable as exc:
            raise PolicyError(str(exc)) from None
        except BaseException as exc:  # a crash inside Show-Harness: the harness failed
            raise PolicyError(f"show_harness crashed: {type(exc).__name__}: {exc}") from exc
        if isinstance(item, tuple):
            return self._terminal(*item)
        actions = [Action(data=row) for row in item]
        return ActionChunk(actions=actions, control_hz=self._control_hz)

    def _terminal(self, kind: str, reason: str) -> ActionChunk:
        self._shutdown()
        return ActionChunk(actions=[], terminal=Termination(kind=kind, reason=reason))

    def transcript(self) -> Any:
        return {
            "run": deepcopy(self._run),
            "calls": deepcopy(self._calls),
            "operator_messages_shown": self._operator.shown,
        }

    def close(self) -> None:
        self._shutdown()
        for arm in self._kinematics.values():
            arm.close()
        self._kinematics = {}
        close = getattr(self._native, "close", None)
        if callable(close):
            close()

    def _shutdown(self) -> None:
        if self._bridge is not None:
            self._bridge.stop()
        if self._thread is not None:
            # A thread inside a model request is left to finish on its own;
            # its next call raises _Stopped.
            self._thread.join(timeout=5.0)
        self._bridge = None
        self._thread = None

    def _record_call(self, messages: list[dict[str, Any]], text: str, seconds: float, usage: Any) -> None:
        prompt = ""
        images = 0
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                prompt += content
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        prompt += str(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        images += 1
        self._calls.append(
            {
                "call": self._calls_used,
                "seconds": round(seconds, 2),
                "images": images,
                "prompt": prompt[-4000:],
                "reply": text[:4000],
                "usage": dict(usage or {}),
            }
        )

    # -- the runner thread ---------------------------------------------------------
    def _rollout(self) -> None:
        bridge = self._bridge
        assert bridge is not None
        try:
            result = self._run_show_harness(bridge)
        except _BudgetExhausted as exc:
            bridge.fail(exc)
            return
        except _Stopped:
            return
        except BaseException as exc:  # noqa: BLE001 - reported through act()
            # When two arms move at once, Show-Harness re-raises an arm's
            # _Stopped as a RuntimeError; after a stop nobody is listening.
            if not bridge.stopped:
                bridge.fail(exc)
            return
        self._run = {
            "success": result.success,
            "steps": result.steps,
            "end_reason": result.end_reason,
            "run_dir": result.run_dir,
            "operator_replans": self._runner_replans,
        }
        if result.success and self._so101:
            # The single-arm runner has no final check: the model marked the last stage done.
            bridge.finish("done", "plan complete: the model marked the last stage done")
        elif result.success:
            bridge.finish("done", "plan complete: Show-Harness's final check found the task done")
        else:
            bridge.finish("give_up", f"Show-Harness ended the run: {result.end_reason}")

    def _run_show_harness(self, bridge: _Bridge) -> Any:
        if self._so101:
            return self._run_single_arm(bridge)
        self._runner_replans = 0
        cal = self.calibration
        handles = {side: YamArmHandle(side, bridge, self._kinematics[side]) for side in SIDES}
        cfg = deepcopy(SETTINGS)
        cfg["task"] = self._task
        plugins = PluginsConfig.from_config(cfg)

        # Both arms to the start pose, together, grippers opening on the way.
        bridge.run(begin_frames(bridge, SIDES, cal, open_gripper=True))

        controllers = {side: self._controller(handles[side], cfg, plugins) for side in SIDES}
        for side, controller in controllers.items():
            controller.sync_from_robot()
            controller.step = _ArmStep(bridge, side, controller.step)

        client = _NativeVLMClient(
            self._native, model=self.llm.model_id, effort=self.llm.effort, budget=self.max_llm_calls, owner=self
        )
        prompts = load_prompt_dir(SHOW_HARNESS_ROOT / "prompts")
        common_context = prompts["common_context"]
        dual_prompt = WristFramePlugin(cfg["motion_frame"] == "wrist").apply(prompts["controller_dual_prompt"])
        dual_prompt = EgoPlugin(bool(cfg["is_ego"])).apply(dual_prompt)
        planner = DualSubgoalPlanner(
            DualSubgoalPlannerAgent(client=client, common_context=common_context, video_ref_block="")
        )
        mem_text = MemTextPlugin(plugins.enabled("mem_text"), max_recent=int(cfg["mem_text_len"]))
        proprio = ProprioceptionPlugin(
            plugins.enabled("proprioception"),
            high_above_table_m=float(cfg["high_above_table_m"]),
            fine_step_m=controllers["left"].step_m,
            coarse_step_m=None,
        )
        recovery = {
            side: RecoveryPlugin(
                enabled=plugins.enabled("recovery"),
                empty_width_m=cal.empty_width_m,
                open_width_m=cal.open_width_m,
            )
            for side in SIDES
        }
        view_select = ViewSelectPlugin(plugins.enabled("view_select", default=False))
        agent = DualControllerAgent(
            client=client,
            prompt_template=dual_prompt,
            common_context=common_context,
            cot_mode=bool(cfg["reasoning_cot"]),
            proprio_plugin=proprio,
            mem_text_plugin=mem_text,
            view_select_plugin=view_select,
            affordance_plugin=None,
            table_heights={side: cal.z_floor_m for side in SIDES},
            empty_width_m=cal.empty_width_m,
        )
        log_root = self._log_root or Path("results") / "show_harness_logs"
        logger = EpisodeLogger(log_root, 0, variant=f"{self.llm.name}-dual", video_fps=cfg["v0"]["video_fps"])
        logger.write_metadata(
            {
                "task": self._task,
                "settings": cfg,
                "calibration": cal.__dict__,
                "primitives": PRIMITIVES,
                "control_mode": "real_dual_unified",
                "model": self.llm.name,
            }
        )

        def home(side: str) -> None:
            with bridge.active([side]):
                bridge.run(begin_frames(bridge, [side], cal, open_gripper=False))

        runner = _BridgedDualRunner(
            bridge=bridge,
            session=_Session(bridge, handles),
            controllers=controllers,
            planner=planner,
            controller_agent=agent,
            logger=logger,
            config=V0Config.from_dict(cfg["v0"]),
            task=self._task,
            max_steps=int(cfg["max_steps"]),
            loop_period_s=0.0,
            debug=False,
            recovery_tools=recovery,
            recent_moves_max=mem_text.max_recent,
            viewer=None,
            home_arm=home,
            view_select_plugin=view_select,
            affordance_plugin=None,
            dagger_plugin=None,
            inbox=self._operator,
        )
        try:
            return runner.run()
        finally:
            self._runner_replans = runner.operator_replans

    def _controller(self, handle: YamArmHandle, cfg: dict[str, Any], plugins: PluginsConfig) -> YamAtomicController:
        """Built as Show-Harness's launcher builds its controllers (core/launch.py)."""
        cal = self.calibration
        return YamAtomicController.from_primitives_config(
            handle,
            PRIMITIVES,
            step_m=float(cfg["fine_step_m"]),
            motion_frame=cfg["motion_frame"],
            settle_steps=int(cfg["settle_steps"]),
            settle_dt_s=float(cfg["settle_dt_s"]),
            grasp_min_width_m=cal.empty_width_m if plugins.enabled("recovery") else None,
            grasp_open_width_m=cal.open_width_m,
            gripper_close_threshold_m=cal.close_threshold_m,
            gripper_settle_s=cal.gripper_settle_s,
            z_floor_m=cal.z_floor_m,
            variable_step_plugin=VariableStepPlugin(
                enabled=plugins.enabled("variable_step", default=False),
                coarse_step_m=float(cfg["coarse_step_m"]),
                high_above_table_m=float(cfg["high_above_table_m"]),
            ),
            table_height_m=cal.z_floor_m,
            up_step_m=float(cfg["up_step_m"]),
            smooth_plugin=SmoothPlugin(
                enabled=plugins.enabled("smooth", default=False),
                substeps=int(cfg["smooth_substeps"]),
                dt_s=float(cfg["smooth_dt_s"]),
                min_waypoint_m=0.0,
                blend=False,
            ),
            verbose=False,
        )

    def _run_single_arm(self, bridge: _Bridge) -> Any:
        """Show-Harness's single-arm mode on the SO-101, wired by its own launcher."""
        from core import launch  # imported here: its rig imports only matter on this path

        self._runner_replans = 0
        cal: So101Calibration = self.calibration
        handle = So101ArmHandle(bridge, self._kinematics[SO101_SIDE], cal)  # type: ignore[arg-type]
        cfg = deepcopy(SETTINGS)
        cfg.update(
            task=self._task,
            vlm={"reasoning_cot": bool(cfg["reasoning_cot"])},
            empty_width_m=cal.empty_width_m,
            open_width_m=cal.open_width_m,
            gripper_color=cal.gripper_color,
            use_wrist_image=True,
            loop_period_s=0.0,
        )
        plugins = PluginsConfig.from_config(cfg)
        primitives = cal.primitives()

        # To the start pose, the gripper opening on the way.
        bridge.run(begin_frames(bridge, [SO101_SIDE], cal.motion(), open_gripper=True))

        controller = So101AtomicController.from_primitives_config(
            handle,
            primitives,
            step_m=float(cfg["fine_step_m"]),
            motion_frame=cfg["motion_frame"],
            settle_steps=int(cfg["settle_steps"]),
            settle_dt_s=float(cfg["settle_dt_s"]),
            grasp_min_width_m=cal.empty_width_m if plugins.enabled("recovery") else None,
            grasp_open_width_m=cal.open_width_m,
            gripper_close_threshold_m=cal.close_threshold_m,
            gripper_settle_s=cal.gripper_settle_s,
            z_floor_m=cal.z_floor_m,
            variable_step_plugin=VariableStepPlugin(
                enabled=plugins.enabled("variable_step", default=False),
                coarse_step_m=float(cfg["coarse_step_m"]),
                high_above_table_m=float(cfg["high_above_table_m"]),
            ),
            table_height_m=cal.z_floor_m,
            up_step_m=float(cfg["up_step_m"]),
            smooth_plugin=SmoothPlugin(
                enabled=plugins.enabled("smooth", default=False),
                substeps=int(cfg["smooth_substeps"]),
                dt_s=float(cfg["smooth_dt_s"]),
                min_waypoint_m=0.0,
                blend=False,
            ),
            verbose=False,
        )
        controller.sync_from_robot()

        client = _NativeVLMClient(
            self._native, model=self.llm.model_id, effort=self.llm.effort, budget=self.max_llm_calls, owner=self
        )
        prompts = load_prompt_dir(SHOW_HARNESS_ROOT / "prompts")
        log_root = self._log_root or Path("results") / "show_harness_logs"
        logger = EpisodeLogger(log_root, 0, variant=f"{self.llm.name}-single", video_fps=cfg["v0"]["video_fps"])
        logger.write_metadata(
            {
                "task": self._task,
                "settings": cfg,
                "calibration": cal.__dict__,
                "primitives": primitives,
                "control_mode": "real_single_so101",
                "model": self.llm.name,
            }
        )
        session = _So101Session(bridge, handle, cal)
        inbox = self._operator

        def runner_class(**kwargs: Any) -> _BridgedSingleRunner:
            return _BridgedSingleRunner(inbox=inbox, **kwargs)

        # make_runner builds RealEpisodeRunner by its module-level name; this worker runs one
        # session, so swapping that name for the bridged runner while it builds is safe.
        original = launch.RealEpisodeRunner
        launch.RealEpisodeRunner = runner_class  # type: ignore[assignment]
        try:
            runner = launch.make_runner(cfg, prompts, client, session, controller, logger, debug=False)
        finally:
            launch.RealEpisodeRunner = original  # type: ignore[assignment]
        return runner.run()
