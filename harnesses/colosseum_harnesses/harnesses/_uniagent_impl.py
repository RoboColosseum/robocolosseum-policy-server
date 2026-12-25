"""uni-robot-agent (clean tool profile) on bimanual YAM and on SO-101, run under Inspect Robots.

uni-robot-agent puts a general coding agent (Claude Code or Codex) in charge of
the robot: one long session in which the agent sees the task and the current
camera images, calls robot tools, and reads each tool's result before the next
call. Its clean profile exposes four tools: ``move`` (absolute gripper poses
and openings for one or both arms), ``hold``, ``capture_scene`` and
``finish``. Everything model-facing (the agent runtime, its prompt, the tool
schemas, the motion loop that turns a ``move`` into bounded pose steps and
checks tracking, the result feedback) is uni-robot-agent's own code from
``third_party/uni-robot-agent``, unmodified.

How it is joined to the benchmark:

* **Environment.** uni-robot-agent drives robots through its environment
  protocol: an HTTP service that executes one primitive step at a time.
  :class:`ArmEnvironment` implements that protocol's backend for one robot
  (:data:`ROBOTS`: the bimanual YAM, or one SO-101 arm named ``arm``) and is
  served from this process with uni-robot-agent's own service and routes. A
  pose step becomes joint targets through the arm kinematics shared with the
  other harnesses (``yam_kinematics``, ``so101_kinematics``), is interpolated
  into one action chunk, and is returned from :meth:`UniAgentYamPolicy.act`;
  the step completes when the next observation arrives. Each arm reports and
  takes poses in its own base frame, and cameras declare no calibration
  (benchmark rule: no extrinsics, no registration between the arms).
* **SO-101.** The Client's degrees and 0..100 gripper are converted to the
  radians and 0..1 opening the environment works in (and back), and the
  model gets one arm. Five joints cannot reach every orientation: the solver
  meets the position and gets the orientation as close as it can, and the
  arm's state tells the model how far the last pose's orientation missed
  (``metadata.orientation_note``) when that is more than a few degrees.
* **Isolation.** The agent runtime has native shell and file tools by design.
  The session therefore runs in a separate process under bubblewrap with no
  network, an empty home and /tmp, and read-only access to the system, the
  Python environment and uni-robot-agent only; it cannot see this repository,
  the task files, the simulator or credentials. Its two connections out (the
  environment service and the model endpoint) are unix sockets served here.
* **Model.** Requests go through a proxy in this process that adds the API key
  and counts every model request against the benchmark's call budget. When
  the budget is spent the trial ends as "LLM call budget exhausted".
* **Task messages.** A task can change the goal mid-trial; Inspect Robots
  hands the words to :meth:`UniAgentYamPolicy.act` in
  ``observation.extra["operator_messages"]``. The policy collects them in an
  :class:`~colosseum_harnesses.harnesses._operator.OperatorInbox`, the environment
  hands every line collected so far to the session in its state metadata
  (``operator_feedback``), and the session script shows each line once, at the
  top of the first tool result after it arrived (the result of the very
  ``move``/``hold`` during which it came, since the world only advances during
  those), where it stays in the agent's conversation.
* **Ending.** ``finish`` with ``success`` is ``done``; with ``give_up`` it is
  ``give_up``. A session that ends without ``finish`` is ``give_up`` with the
  agent's own stop reason, unless the model endpoint was failing, which is an
  infrastructure error.

Needs the uni-robot-agent environment (``.venv-uni``) and bubblewrap; reach it
through ``colosseum_harnesses.harnesses.uniagent``.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from inspect_robots.errors import PolicyError
from inspect_robots.policy import PolicyBase, PolicyInfo
from inspect_robots.spaces import Box
from inspect_robots.types import Action, ActionChunk, Observation, Termination
from inspect_robots_agent import resolve_provider
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from uni_robot_agent.services.environment.contracts import (
    ArmCommand,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    JointCommand,
    JointTarget,
    Pose,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from uni_robot_agent.services.environment.owner import OwnedAdapter
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation
from uni_robot_agent.services.hosting import create_app
from uni_robot_agent.artifacts.store import ArtifactStore

from colosseum_harnesses.core.keys import environment_with_keys
from colosseum_harnesses.core.model import take_llm
from colosseum_harnesses.harnesses import _uniagent_child
from colosseum_harnesses.harnesses._operator import OperatorInbox
from colosseum_harnesses.harnesses.sandbox_mounts import python_mounts, system_mounts
from colosseum_harnesses.harnesses.so101_kinematics import So101ArmKinematics
from colosseum_harnesses.harnesses.yam_kinematics import YamArmKinematics

SIDES = ("left", "right")
UNI_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "uni-robot-agent"
CHILD_FILE = Path(_uniagent_child.__file__).resolve()
#: Where the session script appears inside the sandbox.
SANDBOX_CHILD = "/opt/uni/session.py"
#: Cameras, by the name the agent sees, and what each one is.
CAMERAS = {"top_cam": "scene", "left_cam": "left_wrist", "right_cam": "right_wrist"}
#: Report an SO-101 orientation miss above this many degrees to the model.
ORIENTATION_NOTE_ABOVE_DEG = 3.0


@dataclass(frozen=True)
class _Robot:
    """What the environment tells the model about one robot, and how its vectors are laid out."""

    name: str
    embodiment: str
    sides: tuple[str, ...]
    arm_joints: int
    cameras: dict[str, str]
    integration: str
    #: Formatted with ``side`` and ``min_z``.
    grasp_site: str
    control_constraints: str
    rotation_radius_m: float
    joint_label: str  # formatted with side and i (1-based)
    #: Extra sentences for the session's system prompt (``_uniagent_child``).
    rules: str
    both: str


ROBOTS: dict[str, _Robot] = {
    "yam_colosseum": _Robot(
        name="yam",
        embodiment="yam_colosseum",
        sides=SIDES,
        arm_joints=6,
        cameras=CAMERAS,
        integration=_uniagent_child.INTEGRATION,
        grasp_site=(
            "Tool-centre point midway between the fingertip pads, in the {side} arm's own base frame: "
            "+x forward, +y left, +z up, metres, origin at the arm's base, table surface at about z=0. "
            "Tool +z points out of the gripper and the jaws open along tool y. Opening is normalized: "
            "0 closed, 1 fully open. Targets below z={min_z:g} m are refused."
        ),
        control_constraints=(
            "Both arms receive absolute tool poses (or joint targets) and normalized openings; "
            "each arm in its own base frame."
        ),
        rotation_radius_m=0.15,
        joint_label="{side}_joint{i}",
        rules=_uniagent_child.FRAME_RULE,
        both="Supply a pose or joint target for both arms",
    ),
    "so101_colosseum": _Robot(
        name="so101",
        embodiment="so101_colosseum",
        sides=("arm",),
        arm_joints=5,
        cameras={"overview": "scene", "wrist": "wrist"},
        integration="harness_bench_so101",
        grasp_site=(
            "Tool point between the jaw tips of the single SO-101 arm, in its base frame: +x forward "
            "(where the arm points with its base turned straight ahead), +y left, +z up, metres, origin "
            "on the base's centre line at about table height, so the table surface is at about z=0. The "
            "base turns about a vertical axis 0.039 m ahead of the origin; the arm reaches about 0.4 m from "
            "it. Tool +z points out of the gripper along the jaws, and the jaws open along tool x. Opening "
            "is normalized: 0 closed, 1 fully open. Targets below z={min_z:g} m are refused."
        ),
        control_constraints=(
            "One arm with five joints (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll; "
            "joints in radians) receives absolute tool poses and a normalized opening. Five joints reach a "
            "position but not every orientation: the gripper's pointing direction (tool +z) stays in the "
            "vertical plane through the base's turning axis and the tool point, while rotation about tool "
            "+z (wrist roll) is free. A pose is met in position and its orientation as closely as the arm "
            "allows; when the orientation misses by more than a few degrees the arm's state carries "
            "metadata.orientation_note, and a move can then end with pose_reached false although the "
            "position was reached."
        ),
        rotation_radius_m=0.10,
        joint_label="{name}",
        rules=(
            " There is one arm, named arm, a five-joint SO-101; its poses are in its own base frame."
            " It cannot point the gripper out of the vertical plane through its base's turning axis:"
            " for a target off to the side, expect the gripper to point along that plane, with its yaw"
            " following the base's turn."
        ),
        both="Supply a pose or joint target for the arm",
    ),
}
SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

#: The run configuration. The agent runtime follows the model's vendor
#: (Claude Code for Claude, Codex for GPT), each through its native API.
#: Everything else is uni-robot-agent's default for the clean profile.
SETTINGS: dict[str, Any] = {
    "tool_profile": "clean",
    "agent_backend": {"messages": "claude_code", "responses": "codex"},
    "provider_profile": {"messages": "passthrough.messages", "responses": "passthrough.responses"},
    # Shortest primitive step, and extra ticks holding the target so the arm settles.
    "min_step_ticks": 3,
    "settle_ticks": 3,
    # Per-tick limits when the embodiment declares none (rad, normalized opening).
    "joint_step_rad": 0.02,
    "gripper_step": 0.05,
    # A pose step whose joint solution jumps further than this is refused (an IK branch flip).
    "joint_jump_limit_rad": 0.8,
    # Lowest tool-centre height allowed, in the arm's base frame (the table is at about 0).
    "min_tool_z_m": 0.0,
    # A pose this close to the last command is held exactly instead of re-solved.
    "hold_position_m": 0.002,
    "hold_orientation_rad": 0.02,
}

_BUDGET_DETAIL = "LLM call budget exhausted"
_START_TIMEOUT_S = 30.0


class _BudgetExhausted(Exception):
    """The model-call budget is spent."""


class _ModelUnavailable(Exception):
    """The model endpoint failed and the session ended on it."""


class _Stopped(Exception):
    """The trial ended while the session was still going."""


# ---------------------------------------------------------------------------
# The bridge between the environment service and Inspect Robots' act().
# ---------------------------------------------------------------------------
class _Bridge:
    """Hands action chunks from the environment backend to ``act()`` and observations back."""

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

    def next(self, timeout_s: float | None = None) -> np.ndarray | tuple[str, str]:
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cv:
            while not self._outbox and self._done is None and self._error is None:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError
                self._cv.wait(remaining)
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
    def ended(self) -> bool:
        with self._cv:
            return self._stop or self._done is not None or self._error is not None

    # -- environment side --
    def latest(self) -> Observation:
        with self._cv:
            assert self._observation is not None
            return self._observation

    def play(self, rows: np.ndarray) -> Observation:
        """Send one chunk and wait until it has been played."""
        with self._cv:
            if self._stop or self._done is not None or self._error is not None:
                raise _Stopped
            generation = self._generation
            self._outbox.append(rows)
            self._cv.notify_all()
            while self._generation == generation and not self._stop:
                self._cv.wait()
            if self._stop:
                raise _Stopped
            assert self._observation is not None
            return self._observation


@dataclass(frozen=True)
class _Layout:
    """Where each arm's joints and gripper sit in the action and state vectors.

    The environment works in radians and a 0..1 opening; ``scale`` turns the
    robot's own units into those (1 on YAM; degrees and 0..100 on SO-101).
    ``low`` and ``high`` are the rig bounds in the robot's own units.
    """

    joints_of: dict[str, list[int]]
    gripper_of: dict[str, int]
    size: int
    low: np.ndarray
    high: np.ndarray
    scale: np.ndarray | None = None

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

    @classmethod
    def so101(cls, labels: tuple[str, ...], low: Any, high: Any) -> _Layout:
        """One SO-101: five joints in degrees, then the gripper 0 closed .. 100 open."""
        if tuple(labels) != (*SO101_JOINTS, "gripper"):
            raise ValueError(f"expected the SO-101 labels {(*SO101_JOINTS, 'gripper')}, got {labels}")
        scale = np.array([math.pi / 180.0] * 5 + [0.01])
        return cls({"arm": list(range(5))}, {"arm": 5}, 6, np.asarray(low, float), np.asarray(high, float), scale)

    @property
    def sides(self) -> tuple[str, ...]:
        return tuple(self.joints_of)

    def internal(self, vector: Any) -> np.ndarray:
        """A vector in the robot's units, in radians and 0..1 openings."""
        vector = np.asarray(vector, dtype=float)
        return vector * self.scale if self.scale is not None else vector

    def state(self, observation: Observation) -> np.ndarray:
        return self.internal(observation.state["joint_pos"])

    def arm(self, vector: np.ndarray, side: str) -> tuple[np.ndarray, float]:
        return vector[self.joints_of[side]].copy(), float(vector[self.gripper_of[side]])

    def action(self, arms: dict[str, tuple[np.ndarray, float]]) -> np.ndarray:
        vector = np.zeros(self.size)
        for side, (joints, gripper) in arms.items():
            vector[self.joints_of[side]] = joints
            vector[self.gripper_of[side]] = gripper
        if self.scale is not None:
            vector = vector / self.scale
        return np.clip(vector, self.low, self.high)


# ---------------------------------------------------------------------------
# The environment backend: uni-robot-agent's primitive steps on YAM.
# ---------------------------------------------------------------------------
def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    dot = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return 2.0 * math.acos(min(1.0, dot))


class ArmEnvironment:
    """uni-robot-agent's ``EnvironmentBackend`` for the bimanual YAM or one SO-101, over the bridge."""

    def __init__(
        self,
        bridge: _Bridge,
        layout: _Layout,
        kinematics: dict[str, Any],
        *,
        control_hz: float,
        joint_step: np.ndarray,
        gripper_step: float,
        settings: dict[str, Any],
        inbox: OperatorInbox | None = None,
        robot: _Robot | None = None,
    ) -> None:
        self.robot = robot = robot or ROBOTS["yam_colosseum"]
        self.sides = robot.sides
        self.bridge = bridge
        self.inbox = inbox if inbox is not None else OperatorInbox()
        #: Every task message line handed to the session so far, oldest first.
        self.operator_lines: list[str] = []
        self.layout = layout
        self.kinematics = kinematics
        self.control_hz = control_hz
        self.joint_step = joint_step
        self.gripper_step = gripper_step
        self.settings = settings
        self.steps = 0
        self.ticks = 0
        self.ended = False
        self.outcome: dict[str, Any] | None = None
        start = layout.state(bridge.latest())
        self.commands = {side: layout.arm(start, side) for side in self.sides}
        #: Degrees the last solved pose's orientation missed, per arm (SO-101's five joints).
        self.orientation_miss: dict[str, float] = {}
        names = SO101_JOINTS if robot.name == "so101" else None
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=side,
                    control_frame=f"{side}_base",
                    grasp_site_description=robot.grasp_site.format(side=side, min_z=settings["min_tool_z_m"]),
                    rotation_radius_m=robot.rotation_radius_m,
                    joint_names=list(names) if names else [
                        robot.joint_label.format(side=side, i=i) for i in range(1, robot.arm_joints + 1)
                    ],
                )
                for side in self.sides
            ],
            cameras=[
                CameraDescription(name=name, role=role, has_depth=False, has_calibration=False)
                for name, role in robot.cameras.items()
            ],
            control_frequency_hz=control_hz,
            max_episode_steps=1_000_000,
            observation_interval_steps=1,
            metadata={
                "finish_statuses": ["success", "give_up"],
                "control_constraints": robot.control_constraints,
                "step_unit": "interpolated joint segment",
            },
        )

    # -- state --
    def read_state(self) -> EnvironmentState:
        # Task messages ride along in every state; the session shows each line once (_uniagent_child).
        self.operator_lines += self.inbox.drain()
        metadata = {_uniagent_child.OPERATOR_KEY: list(self.operator_lines)} if self.operator_lines else {}
        vector = self.layout.state(self.bridge.latest())
        arms = {}
        for side in self.sides:
            joints, gripper = self.layout.arm(vector, side)
            position, quaternion = self.kinematics[side].tool_pose(joints)
            miss = self.orientation_miss.get(side, 0.0)
            note = (
                {"orientation_note": (
                    f"the last commanded pose's orientation was {miss:.0f} degrees beyond what this "
                    "five-joint arm can reach there; the position is held and the orientation is the closest reachable"
                )}
                if miss > ORIENTATION_NOTE_ABOVE_DEG else {}
            )
            arms[side] = ArmState(
                control_pose=Pose(position=tuple(map(float, position)), quaternion=tuple(map(float, quaternion))),
                joints=[float(q) for q in joints],
                gripper=float(np.clip(gripper, 0.0, 1.0)),
                gripper_command=float(np.clip(self.commands[side][1], 0.0, 1.0)),
                metadata=note,
            )
        return EnvironmentState(
            arms=arms, state_version=self.steps, native_steps=self.ticks, ended=self.ended, metadata=metadata
        )

    # -- steps --
    def validate_commands(self, commands: list[Any], mode: str) -> None:
        for command in commands:
            if not isinstance(command, (PoseCommand, JointCommand)) or set(command.arms) != set(self.sides):
                raise RequestRejected(self.robot.both)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self.validate_commands([command], "pose")
        return self._step(command.arms)

    def step_joints(self, command: JointCommand) -> StepReceipt:
        self.validate_commands([command], "joints")
        return self._step(command.arms)

    def step_native(self, command: Any) -> StepReceipt:
        raise RequestRejected("Raw action control is not exposed")

    def preview_joints(self, commands: Any) -> dict[str, Any]:
        raise RequestRejected("Joint previews are unavailable")

    def _step(self, arms: dict[str, ArmCommand | JointTarget]) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        vector = self.layout.state(self.bridge.latest())
        targets: dict[str, tuple[np.ndarray, float]] = {}
        for side in self.sides:
            command = arms[side]
            if isinstance(command, JointTarget):
                if len(command.joints) != self.robot.arm_joints:
                    return self._refuse("invalid_joints", side, f"each arm takes {self.robot.arm_joints} joint targets")
                joints = np.asarray(command.joints, dtype=float)
                self.orientation_miss.pop(side, None)
            else:
                solved = self._solve(side, command.pose, self.layout.arm(vector, side)[0])
                if isinstance(solved, StepReceipt):
                    return solved
                joints = solved
            last = self.commands[side][0]
            jump = float(np.max(np.abs(joints - last)))
            if jump > self.settings["joint_jump_limit_rad"]:
                return self._refuse(
                    "joint_jump_rejected", side, "the joint solution jumps too far for one step",
                    max_joint_delta_rad=jump, joint_delta_limit_rad=self.settings["joint_jump_limit_rad"],
                )
            targets[side] = (joints, float(command.gripper))
        rows = self._interpolate(targets)
        self.bridge.play(rows)
        self.commands = {side: (targets[side][0].copy(), targets[side][1]) for side in self.sides}
        self.steps += 1
        self.ticks += len(rows)
        return StepReceipt(
            accepted=True,
            state=self.read_state(),
            diagnostics={"executed_steps": 1, "control_ticks": len(rows)},
            stop_confirmed=True,
        )

    def _solve(self, side: str, pose: Pose, measured: np.ndarray) -> np.ndarray | StepReceipt:
        kinematics = self.kinematics[side]
        position = np.asarray(pose.position, dtype=float)
        quaternion = np.asarray(pose.quaternion, dtype=float)
        for joints in (self.commands[side][0], measured):
            here, turn = kinematics.tool_pose(joints)
            if (
                np.linalg.norm(here - position) <= self.settings["hold_position_m"]
                and _angle_between(turn, quaternion) <= self.settings["hold_orientation_rad"]
            ):
                return np.asarray(joints, dtype=float).copy()
        if position[2] < self.settings["min_tool_z_m"]:
            return self._refuse(
                "workspace_limit", side, f"target z={position[2]:.3f} m is below the {self.settings['min_tool_z_m']:g} m floor"
            )
        try:
            solved = kinematics.solve(position, quaternion, seed=self.commands[side][0])
        except ValueError as exc:
            return self._refuse("ik_failed", side, str(exc))
        self.orientation_miss[side] = float(getattr(kinematics, "orientation_error_deg", 0.0))
        return solved

    def _refuse(self, reason: str, side: str, message: str, **extra: Any) -> StepReceipt:
        return StepReceipt(
            accepted=False,
            state=self.read_state(),
            diagnostics={"reason": reason, "arm": side, "message": message, "arms": {side: extra} if extra else {}},
            execution_outcome="none",
            stop_confirmed=True,
        )

    def _interpolate(self, targets: dict[str, tuple[np.ndarray, float]]) -> np.ndarray:
        ticks = int(self.settings["min_step_ticks"])
        for side in self.sides:
            joints, gripper = targets[side]
            start, start_gripper = self.commands[side]
            ticks = max(ticks, math.ceil(float(np.max(np.abs(joints - start) / self.joint_step))))
            ticks = max(ticks, math.ceil(abs(gripper - start_gripper) / self.gripper_step))
        rows = []
        for k in range(1, ticks + 1):
            f = k / ticks
            rows.append(
                self.layout.action(
                    {
                        side: (
                            self.commands[side][0] + f * (targets[side][0] - self.commands[side][0]),
                            self.commands[side][1] + f * (targets[side][1] - self.commands[side][1]),
                        )
                        for side in self.sides
                    }
                )
            )
        rows += [rows[-1]] * int(self.settings["settle_ticks"])
        return np.stack(rows)

    # -- sensing and lifecycle --
    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        known = self.robot.cameras
        names = list(known) if cameras is None else list(cameras)
        if not names or len(names) != len(set(names)) or set(names) - set(known):
            raise RequestRejected(f"Select unique cameras from {sorted(known)}")
        observation = self.bridge.latest()
        state = self.read_state()
        frames = {name: CameraFrame(np.asarray(observation.images[name], dtype=np.uint8)) for name in names}
        return CapturedObservation(
            self.robot.name, state.state_version, time.time(), state.model_dump(mode="json"), frames, terminated=state.ended
        )

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if self.outcome is None and status in ("success", "give_up", "failure"):
            self.ended = True
            self.outcome = {"status": status, "reason": reason, "task_success": None}
            # ``reason`` is uni-robot-agent's own label (completion_claimed, task_abandoned);
            # the agent's summary is kept in the session's finish_request.json.
            if status == "success":
                self.bridge.finish("done", "uni-robot-agent called finish with status success")
            else:
                self.bridge.finish("give_up", f"uni-robot-agent called finish with status {status}")
        return dict(self.outcome or {"status": None, "reason": reason, "task_success": None})

    def close(self) -> None:
        self.ended = True


#: The YAM name this backend had before it served SO-101 too.
YamEnvironment = ArmEnvironment


# ---------------------------------------------------------------------------
# Servers on unix sockets: the environment service and the counting model proxy.
# ---------------------------------------------------------------------------
class _ThreadServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self):  # signal handlers belong to the main thread
        yield


def _serve(app: Any, path: Path) -> tuple[_ThreadServer, threading.Thread]:
    server = _ThreadServer(uvicorn.Config(app, uds=str(path), log_level="warning", access_log=False, lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True, name=f"serve:{path.name}")
    thread.start()
    deadline = time.monotonic() + _START_TIMEOUT_S
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError(f"could not start the server on {path}")
        time.sleep(0.01)
    return server, thread


class _ModelProxy:
    """Forwards the session's model requests upstream, adds the key, and counts them."""

    #: Paths whose POSTs are model requests (generation), as opposed to e.g. token counting.
    GENERATION = ("/messages", "/responses", "/chat/completions")
    _DROPPED = {"host", "content-length", "authorization", "x-api-key", "connection", "accept-encoding"}

    def __init__(self, *, base_url: str, api_key: str, wire: str, budget: int, on_exhausted: Any) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.wire = wire
        self.budget = budget
        self.on_exhausted = on_exhausted
        self.calls = 0
        self.exhausted = False
        self.failures: list[str] = []
        self.log: list[dict[str, Any]] = []
        self.app = Starlette(routes=[Route("/{path:path}", self._handle, methods=["GET", "POST"])])
        self._client: httpx.AsyncClient | None = None

    def _upstream(self, path: str) -> str:
        path = "/" + path.lstrip("/")
        if path.startswith("/v1/") and self.base_url.endswith("/v1"):
            path = path[3:]
        return self.base_url + path

    def _headers(self, request: Request) -> dict[str, str]:
        headers = {key: value for key, value in request.headers.items() if key.lower() not in self._DROPPED}
        # The body is relayed as raw bytes without its Content-Encoding, so ask for it
        # uncompressed (httpx would otherwise offer gzip, deflate and zstd on its own).
        headers["accept-encoding"] = "identity"
        if self.api_key:
            if self.wire == "messages":
                headers["x-api-key"] = self.api_key
            else:
                headers["authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _handle(self, request: Request) -> Response:
        path = request.path_params["path"]
        generation = request.method == "POST" and ("/" + path.rstrip("/")).endswith(self.GENERATION)
        if generation:
            if self.calls >= self.budget:
                if not self.exhausted:
                    self.exhausted = True
                    self.on_exhausted()
                return JSONResponse(
                    {"type": "error", "error": {"type": "invalid_request_error", "message": _BUDGET_DETAIL}},
                    status_code=400,
                )
            self.calls += 1
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0))
        body = await request.body()
        started = time.monotonic()
        entry: dict[str, Any] = {"call": self.calls if generation else None, "path": "/" + path, "request_bytes": len(body)}
        try:
            upstream = await self._client.send(
                self._client.build_request(request.method, self._upstream(path), content=body,
                                           headers=self._headers(request), params=request.query_params),
                stream=True,
            )
        except httpx.HTTPError as exc:
            message = f"LLM request failed: connection error: {type(exc).__name__}: {exc}"
            self.failures.append(message)
            entry.update(status=None, error=message, seconds=round(time.monotonic() - started, 2))
            self.log.append(entry)
            return JSONResponse({"type": "error", "error": {"type": "api_error", "message": message}}, status_code=502)
        if upstream.status_code >= 500 or upstream.status_code == 429:
            self.failures.append(f"LLM request rejected: upstream HTTP {upstream.status_code}")
        elif generation and upstream.status_code < 400:
            self.failures.clear()
        entry.update(status=upstream.status_code)
        log = self.log

        async def body_stream():
            size = 0
            try:
                async for chunk in upstream.aiter_raw():
                    size += len(chunk)
                    yield chunk
            finally:
                await upstream.aclose()
                entry.update(response_bytes=size, seconds=round(time.monotonic() - started, 2))
                log.append(entry)

        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding")}
        return StreamingResponse(body_stream(), status_code=upstream.status_code, headers=headers)

    def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            with suppress(Exception):
                asyncio.run(client.aclose())


# ---------------------------------------------------------------------------
# The policy.
# ---------------------------------------------------------------------------
class UniAgentYamPolicy(PolicyBase):
    """uni-robot-agent's clean profile on the bimanual YAM or one SO-101 (chosen at bind)."""

    accepts_operator_messages = False

    def __init__(
        self,
        *,
        max_llm_calls: int,
        base_url: str | None = None,
        api_key_env: str | None = None,
        env: dict[str, str] | None = None,
        isolation: str = "bwrap",
        **settings: Any,
    ) -> None:
        llm = take_llm(settings)
        unknown = set(settings) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings for uni_agent: {sorted(unknown)}")
        if isolation not in ("bwrap", "none"):
            raise ValueError("isolation must be 'bwrap' or 'none'")
        if isolation == "bwrap" and shutil.which("bwrap") is None:
            raise RuntimeError("uni-robot-agent runs under bubblewrap, which is not installed (apt install bubblewrap)")
        if llm.wire not in SETTINGS["agent_backend"]:
            raise ValueError(f"no uni-robot-agent runtime for wire {llm.wire!r}")
        self.llm = llm
        self.max_llm_calls = int(max_llm_calls)
        self.isolation = isolation
        self.settings = {**deepcopy(SETTINGS), **settings}
        key_env = api_key_env or (llm.api_key_env if base_url else None)
        self._provider = resolve_provider(
            model=llm.routed_id,
            base_url=base_url,
            api_key_env=key_env,
            env=environment_with_keys(env),
            # The direct providers are tagged with the "chat" wire; without it they never claim.
            native_wires=frozenset({"chat", "messages", "responses"}),
        )
        self.info = PolicyInfo(name="uni_agent", action_space=Box(shape=(1,)), terminal_actions=frozenset({"done", "give_up"}))
        self._layout: _Layout | None = None
        self._robot = ROBOTS["yam_colosseum"]
        self._control_hz = 30.0
        self._joint_step = np.full(6, self.settings["joint_step_rad"])
        self._gripper_step = float(self.settings["gripper_step"])
        self._kinematics: dict[str, Any] = {}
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
            raise ValueError("uni_agent drives absolute joint positions with labelled dimensions")
        name = str(getattr(embodiment_info, "name", "") or "")
        labels = tuple(semantics.dim_labels)
        if name == "so101_colosseum" or (not name.startswith("yam") and labels == (*SO101_JOINTS, "gripper")):
            self._robot = ROBOTS["so101_colosseum"]
            self._layout = _Layout.so101(labels, space.low, space.high)
        else:
            self._robot = ROBOTS["yam_colosseum"]
            self._layout = _Layout.from_labels(labels, space.low, space.high)
        layout = self._layout
        first = layout.sides[0]
        joints = layout.joints_of[first]
        self._control_hz = float(embodiment_info.control_hz or 30.0)
        self._joint_step = np.full(len(joints), float(self.settings["joint_step_rad"]))
        self._gripper_step = float(self.settings["gripper_step"])
        steps = semantics.max_step or ()
        if steps:
            # Declared limits in the environment's units (radians, 0..1 opening).
            scale = layout.scale if layout.scale is not None else np.ones(layout.size)
            declared = np.asarray([steps[i] * scale[i] if steps[i] else np.inf for i in joints], dtype=float)
            # Half the declared per-tick limit, never faster than the default.
            self._joint_step = np.minimum(0.5 * declared, self.settings["joint_step_rad"])
            index = layout.gripper_of[first]
            gripper = steps[index]
            if gripper:
                self._gripper_step = min(0.5 * float(gripper) * float(scale[index]), float(self.settings["gripper_step"]))
        for arm in self._kinematics.values():
            arm.close()
        low, high = layout.internal(space.low), layout.internal(space.high)
        solver = So101ArmKinematics if self._robot.name == "so101" else YamArmKinematics
        self._kinematics = {side: solver(low[layout.joints_of[side]], high[layout.joints_of[side]]) for side in layout.sides}
        self.info = PolicyInfo(
            name="uni_agent",
            action_space=space,
            observation_space=embodiment_info.observation_space,
            control_hz=embodiment_info.control_hz,
            terminal_actions=frozenset({"done", "give_up"}),
        )

    def on_trial_start(self, scene_id: str, epoch: int, log_dir: str, run_id: str) -> None:
        self._log_root = Path(log_dir) / "uni_agent" / run_id / f"{scene_id}-e{epoch}"

    def reset(self, scene: Any) -> None:
        self._shutdown()
        self._task = str(scene.instruction)
        self._last = {}
        self._inbox.reset()

    def act(self, observation: Observation) -> ActionChunk:
        if self._layout is None:
            raise PolicyError("uni_agent was not bound to an embodiment")
        self._inbox.take(observation)
        if self._trial is None:
            self._trial = _Trial(self, observation)
        else:
            self._trial.bridge.deliver(observation)
        try:
            item = self._trial.bridge.next()
        except _BudgetExhausted:
            return self._terminal("give_up", _BUDGET_DETAIL)
        except _ModelUnavailable as exc:
            self._shutdown()
            raise PolicyError(str(exc)) from None
        except BaseException as exc:  # noqa: BLE001 - the harness failed
            self._shutdown()
            raise PolicyError(f"uni_agent crashed: {type(exc).__name__}: {exc}") from exc
        if isinstance(item, tuple):
            return self._terminal(*item)
        return ActionChunk(actions=[Action(data=row) for row in item], control_hz=self._control_hz)

    def _terminal(self, kind: str, reason: str) -> ActionChunk:
        self._shutdown()
        return ActionChunk(actions=[], terminal=Termination(kind=kind, reason=reason))

    def transcript(self) -> Any:
        return deepcopy(self._last)

    def close(self) -> None:
        self._shutdown()
        for arm in self._kinematics.values():
            arm.close()
        self._kinematics = {}

    def _shutdown(self) -> None:
        trial, self._trial = self._trial, None
        if trial is not None:
            self._last = trial.close()


class _Trial:
    """One trial's servers, sandboxed session and bridge."""

    def __init__(self, policy: UniAgentYamPolicy, observation: Observation) -> None:
        assert policy._layout is not None
        self.policy = policy
        self.bridge = _Bridge()
        self.bridge.deliver(observation)
        root = policy._log_root or Path("results") / "uni_agent_logs" / time.strftime("%Y%m%d-%H%M%S")
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Unix socket paths are short-lived and must stay under ~100 characters.
        self.sockets = Path(tempfile.mkdtemp(prefix="hb-uni-"))
        self.process: subprocess.Popen | None = None
        self.result: dict[str, Any] = {}
        self._servers: list[tuple[_ThreadServer, threading.Thread]] = []
        self._closed = False

        provider = policy._provider
        self.proxy = _ModelProxy(
            base_url=provider.base_url,
            api_key=provider.api_key,
            wire=policy.llm.wire,
            budget=policy.max_llm_calls,
            on_exhausted=lambda: self.bridge.fail(_BudgetExhausted()),
        )
        self.backend = ArmEnvironment(
            self.bridge,
            policy._layout,
            policy._kinematics,
            control_hz=policy._control_hz,
            joint_step=policy._joint_step,
            gripper_step=policy._gripper_step,
            settings=policy.settings,
            inbox=policy._inbox,
            robot=policy._robot,
        )
        owned = OwnedAdapter(lambda: self.backend)
        info = EpisodeInfo(
            episode_id=f"{policy._robot.name}-{os.getpid()}-{int(time.time())}",
            task=policy._task,
            integration=policy._robot.integration,
            environment=owned.description,
            capabilities=["pose", "published_observations"],
        )
        self.service = EnvironmentService(owned, info, ArtifactStore(self.root / "environment_artifacts"))
        self.service.initialize()
        try:
            self._servers.append(_serve(create_app(build_router(self.service)), self.sockets / "env.sock"))
            self._servers.append(_serve(self.proxy.app, self.sockets / "model.sock"))
            self._start_session()
        except BaseException:
            self.close()
            raise

    def _start_session(self) -> None:
        policy = self.policy
        wire = policy.llm.wire
        backend = policy.settings["agent_backend"][wire]
        agent: dict[str, Any] = {
            "model": policy.llm.model_id,
            "agent_backend": backend,
            "provider_profile": policy.settings["provider_profile"][wire],
        }
        if backend == "claude_code":
            agent["claude_effort"] = policy.llm.effort if policy.llm.effort in ("low", "medium", "high", "max") else "medium"
        else:
            agent["reasoning_effort"] = policy.llm.effort
            agent["codex_web_search"] = "disabled"
        run_dir = self.root / "session"
        run_dir.mkdir(exist_ok=True)
        config = {
            "env_socket": str(self.sockets / "env.sock"),
            "model_socket": str(self.sockets / "model.sock"),
            "agent": agent,
            "integration": policy._robot.integration,
            "extra_rules": policy._robot.rules,
            "output_dir": str(run_dir),
            "result_file": str(self.root / "session_result.json"),
        }
        config_file = self.root / "session_config.json"
        config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
        command = self._command(config_file, run_dir)
        log = open(self.root / "session.log", "wb")  # noqa: SIM115 - closed with the process
        self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        threading.Thread(target=self._watch, daemon=True, name="uni-session-watch").start()

    def _command(self, config_file: Path, run_dir: Path) -> list[str]:
        python = [sys.executable, "-I", "-B"]
        if self.policy.isolation == "none":
            return [*python, str(CHILD_FILE), str(config_file)]
        return [
            shutil.which("bwrap") or "bwrap",
            "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--setenv", "PATH", f"{Path(sys.executable).parent}:/usr/bin:/bin",
            "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8",
            *system_mounts(),
            "--ro-bind-try", "/etc/ssl", "/etc/ssl", "--ro-bind-try", "/etc/pki", "/etc/pki",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            *python_mounts(),
            "--ro-bind", str(UNI_ROOT), str(UNI_ROOT),
            "--ro-bind", str(CHILD_FILE), SANDBOX_CHILD,
            "--bind", str(self.sockets), str(self.sockets),
            "--bind", str(self.root), str(self.root),
            "--chdir", str(run_dir),
            *python, SANDBOX_CHILD, str(config_file),
        ]

    def _watch(self) -> None:
        process = self.process
        assert process is not None
        process.wait()
        if self.bridge.ended:
            return
        result_file = self.root / "session_result.json"
        with suppress(OSError, ValueError):
            self.result = json.loads(result_file.read_text(encoding="utf-8"))
        if self.proxy.exhausted:
            self.bridge.fail(_BudgetExhausted())
        elif self.proxy.failures:
            self.bridge.fail(_ModelUnavailable(self.proxy.failures[-1]))
        elif not self.result.get("ran"):
            error = self.result.get("error") or f"session exited with code {process.returncode}"
            self.bridge.fail(RuntimeError(f"session did not run: {error}"))
        else:
            record = self.result.get("record") if isinstance(self.result.get("record"), dict) else {}
            reason = _stop_reason(record) or self.result.get("failure_category") or "no finish call"
            self.bridge.finish("give_up", f"uni-robot-agent ended without finish: {reason}")

    def close(self) -> dict[str, Any]:
        if self._closed:
            return self.summary()
        self._closed = True
        self.bridge.stop()
        if self.process is not None and self.process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, 15)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(self.process.pid, 9)
                self.process.wait()
        for server, thread in self._servers:
            server.should_exit = True
            thread.join(timeout=5)
        with suppress(Exception):
            self.service.close("trial_ended")
        self.proxy.close()
        shutil.rmtree(self.sockets, ignore_errors=True)
        summary = self.summary()
        (self.root / "trial_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return summary

    def summary(self) -> dict[str, Any]:
        return {
            "llm_calls": self.proxy.calls,
            "budget_exhausted": self.proxy.exhausted,
            "model_requests": deepcopy(self.proxy.log),
            "environment_steps": self.backend.steps,
            "control_ticks": self.backend.ticks,
            "finish": deepcopy(self.backend.outcome),
            # Task messages handed to the session; each reaches the model in the next tool result.
            "operator_messages_shown": self.policy._inbox.shown,
            "session": {k: v for k, v in self.result.items() if k != "record"},
            "log_dir": str(self.root),
        }


def _stop_reason(record: dict[str, Any]) -> str | None:
    """The agent's own account of why its session ended, from the run record."""
    for key in ("stop_reason", "error", "message"):
        for container in (record, record.get("agent") or {}, record.get("agent_result") or {}):
            if isinstance(container, dict) and container.get(key):
                return str(container[key])[:300]
    return None
