"""Show-Harness's interpreter for the bimanual YAM.

Show-Harness keeps the model-facing vocabulary (``MV_*``, ``GRASP``, ``RELEASE``,
``DONE``, ``STILL``) and its prompts fixed across robots; moving it to a new
robot means writing three things, which is what this module is:

* the token-to-direction table (Show-Harness's ``configs/primitives_<robot>.yaml``);
* the deployer's calibration: table-contact height, gripper widths, start pose;
* an interpreter, a subclass of its arm-agnostic ``RealAtomicController``
  that turns a Cartesian setpoint into motion on this arm. It mirrors the
  Piper's joint-streaming subclass: each move is solved to joint waypoints
  with the arm's inverse kinematics, stops cleanly at the edge of the
  reachable workspace with a note the model is shown, and re-syncs when the
  measured arm runs away from its command.

Motion does not happen here. A robot handle (:class:`YamArmHandle`) passes the
joint waypoints to a :class:`MotionSink`, which in this benchmark is the bridge
to Inspect Robots (``_showharness_impl``), and returns once they have been
executed and a new observation is in.

Show-Harness must be importable (``third_party/show-harness`` on ``sys.path``)
before this module is imported; ``_showharness_impl`` arranges that.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from interpreters.real_atomic_controller import AtomicStepResult, RealAtomicController
from scipy.spatial.transform import Rotation

from colosseum_harnesses.harnesses.yam_kinematics import YamArmKinematics

SIDES: tuple[str, str] = ("left", "right")

#: Distance between the jaws when the gripper reads fully open (1.0), in metres.
JAW_OPEN_M = 0.0939

#: Token -> direction in the arm's own base frame (+x away from the base, +y
#: left, +z up). Show-Harness defines the tokens only through images: in both
#: the overhead "front" view and the wrist view, a target nearer the image
#: bottom means MV_FWD and nearer the left means MV_LEFT. On this station both
#: cameras show the arm's +x toward the image top and +y toward the image left
#: (measured in simulation from the station model's camera poses with the
#: gripper pointing down), so MV_FWD drives the gripper toward the base. The
#: same convention holds in both views, so the egocentric FWD/BACK swap
#: (``is_ego``) stays off.
PRIMITIVES: dict[str, Any] = {
    "step_m": 0.02,
    "yaw_step_rad": 0.15,
    "atomic_primitives": {
        "MV_FWD": [-1.0, 0.0, 0.0],
        "MV_BACK": [1.0, 0.0, 0.0],
        "MV_LEFT": [0.0, 1.0, 0.0],
        "MV_RIGHT": [0.0, -1.0, 0.0],
        "MV_UP": [0.0, 0.0, 1.0],
        "MV_DOWN": [0.0, 0.0, -1.0],
        # Required by the controller; never offered (the rotation plugin is off).
        "ROTATE_CW": 1.0,
        "ROTATE_CCW": -1.0,
    },
}


@dataclass(frozen=True)
class Calibration:
    """What Show-Harness asks a deployer to measure on the rig.

    The defaults were measured on the simulated station: with the gripper
    resting on the table the tool-centre point sits 2 mm above the arm's base
    plane; an empty close reads 0 mm, a close on a 4 cm cube 38 mm, and the
    jaws settle within 0.3 s of reaching their command. A real rig must be
    measured again, above all ``z_floor_m``.
    """

    #: Lowest tool-centre height the controller may command (arm base frame).
    z_floor_m: float = 0.005
    #: A close that settles at or below this width caught nothing.
    empty_width_m: float = 0.005
    #: A width at or above this is still open (not a hold).
    open_width_m: float = 0.085
    #: Below this width the gripper counts as closed.
    close_threshold_m: float = 0.08
    #: Extra wait after the jaws reach their command, before the width is read.
    gripper_settle_s: float = 0.5
    #: Start pose of both arms: tool 0.30 m ahead of the base, 0.20 m above
    #: the table, pointing straight down (inverse kinematics of that pose).
    begin_joints: tuple[float, ...] = (0.0, 1.7262, 1.8084, -1.6531, 0.0, 0.0)
    begin_seconds: float = 3.0


#: One control tick for one arm: six joint targets and the gripper command in [0, 1].
Frame = tuple[np.ndarray, float]


class MotionSink(Protocol):
    """Where an arm's waypoints go to be executed."""

    control_hz: float
    gripper_max_step: float

    def run(self, motions: dict[str, list[Frame]]) -> None:
        """Execute the waypoints (one list per arm) and return once a new observation is in."""

    def joints(self, side: str) -> np.ndarray:
        """The arm's six measured joint angles."""

    def gripper(self, side: str) -> float:
        """The arm's measured gripper opening in [0, 1]."""

    def command(self, side: str) -> Frame:
        """The arm's last commanded frame."""


class YamArmHandle:
    """The robot object Show-Harness's controller drives, for one YAM arm.

    Implements the duck-typed interface of ``RealAtomicController``: the tool
    pose and gripper width are read from the latest observation, through the
    arm's forward kinematics. Poses are ``[x, y, z, qx, qy, qz, qw]`` in the
    arm's base frame.
    """

    def __init__(self, side: str, sink: MotionSink, kinematics: YamArmKinematics) -> None:
        self.side = side
        self.sink = sink
        self.kinematics = kinematics
        self._gripper_target: float | None = None

    # -- reads -----------------------------------------------------------------
    def get_joint_positions(self) -> np.ndarray:
        return self.sink.joints(self.side)

    def get_ee_pose(self) -> np.ndarray:
        return self.pose_of(self.get_joint_positions())

    def pose_of(self, joints: Sequence[float]) -> np.ndarray:
        position, quaternion_wxyz = self.kinematics.tool_pose(joints)
        w, x, y, z = (float(v) for v in quaternion_wxyz)
        return np.array([*position, x, y, z, w], dtype=float)

    def get_gripper_position(self) -> list[float]:
        return [self.sink.gripper(self.side) * JAW_OPEN_M]

    # -- commands ----------------------------------------------------------------
    def control_gripper(self, close: bool) -> None:
        """Set the gripper target; it is driven by the next motion (see ``gripper_frames``)."""
        self._gripper_target = 0.0 if close else 1.0

    def gripper_frames(self, hold_s: float) -> list[Frame]:
        """Waypoints that move the jaws to their target at the allowed rate, then hold."""
        joints, start = self.sink.command(self.side)
        target = start if self._gripper_target is None else self._gripper_target
        rate = max(self.sink.gripper_max_step, 1e-6)
        ramp = int(np.ceil(abs(target - start) / rate))
        frames = [
            (joints, float(start + (target - start) * (i + 1) / ramp)) for i in range(ramp)
        ]
        frames += [(joints, float(target))] * max(1, int(round(hold_s * self.sink.control_hz)))
        return frames

    def hold_frames(self, seconds: float) -> list[Frame]:
        joints, gripper = self.sink.command(self.side)
        return [(joints, gripper)] * max(1, int(round(seconds * self.sink.control_hz)))

    def update_desired_ee_pose(self, pose: Sequence[float]) -> None:
        """Go to a tool pose (unused by :class:`YamAtomicController`, kept for the interface)."""
        joints, gripper = self.sink.command(self.side)
        x, y, z, qx, qy, qz, qw = (float(v) for v in pose)
        solved = self.kinematics.solve([x, y, z], [qw, qx, qy, qz], joints)
        self.sink.run({self.side: [(solved, gripper)] * int(self.sink.control_hz // 5 or 1)})


#: Largest change of any joint between two consecutive waypoints of one move.
#: A bigger jump means the solver switched to another arm configuration; the
#: move is then treated as having reached the edge of the workspace.
MAX_WAYPOINT_JUMP_RAD = 0.15
#: Measured-vs-commanded tool position gap that triggers a re-sync (the Piper's value).
DIVERGENCE_RESYNC_M = 0.06
#: Speed of a move when the smooth plugin is off (the Piper's constant-rate fallback).
FALLBACK_SPEED_M_S = 0.05


class YamAtomicController(RealAtomicController):
    """Show-Harness's token controller on one YAM arm, by joint waypoints.

    The token-to-setpoint logic (step sizes, Z floor, empty-grasp check,
    motion frame) is inherited unchanged. What is YAM-specific:

    * a move's Cartesian ramp is solved to joint waypoints at the control rate
      and executed as one motion; the orientation is held at the one captured
      at the start pose;
    * at the edge of the reachable workspace the move stops at the last
      reachable waypoint and the step carries a ``reach clamp`` note (a move
      that cannot start at all carries ``reach fallback``), the same notes
      the Piper produces and the runner turns into a hint for the model;
    * settling and gripper waits are holds of known length, not polling;
    * a measured pose more than 6 cm from the command re-syncs the setpoint.
    """

    LOG_TAG = "yam-atomic"

    def __init__(self, robot: YamArmHandle, *args: Any, **kwargs: Any) -> None:
        super().__init__(robot, *args, **kwargs)
        self._q_cmd: np.ndarray | None = None
        self._last_drive_note = ""

    # -- state -------------------------------------------------------------------
    def sync_from_robot(self) -> np.ndarray:
        pose = super().sync_from_robot()
        self._q_cmd = np.asarray(self.robot.sink.command(self.robot.side)[0], dtype=float)
        return pose

    def _orientation_wxyz(self, euler: np.ndarray) -> np.ndarray:
        x, y, z, w = Rotation.from_euler("xyz", euler).as_quat()
        return np.array([w, x, y, z])

    # -- motion ------------------------------------------------------------------
    def _drive_to_target(
        self, start_pos: np.ndarray, start_euler: np.ndarray, continuous: bool = False
    ) -> None:
        dpos = self._target_pos - start_pos
        deuler = self._target_euler - start_euler
        dist = float(np.linalg.norm(dpos))
        if dist <= 1e-5 and float(np.linalg.norm(deuler)) <= 1e-5:
            self.end_stream()
            self._settle(re_command=True)
            return

        smooth = self.smooth_plugin is not None and getattr(self.smooth_plugin, "enabled", False)
        pure_translation = dist > 1e-9 and float(np.linalg.norm(deuler)) <= 1e-9
        unit = dpos / dist if dist > 1e-9 else None
        if smooth:
            blend = bool(getattr(self.smooth_plugin, "blend", False))
            cruise = float(getattr(self.smooth_plugin, "cruise", 1.0))
            v0 = 0.0
            if blend and self._stream_hot and pure_translation and self._stream_dir is not None:
                if float(np.dot(unit, self._stream_dir)) >= 0.9:
                    v0 = cruise
            if v0 == 0.0:
                self._stream_hot = False
                self._stream_dir = None
            v1 = cruise if (blend and continuous and pure_translation) else 0.0
            fractions, tool_dt = self.smooth_plugin.plan(dist, v0, v1)
            duration = len(fractions) * tool_dt
        else:
            v1 = 0.0
            fractions = None
            duration = max(dist / FALLBACK_SPEED_M_S, 0.15)
        hz = self.robot.sink.control_hz
        n = max(2, int(round(hz * duration)))

        def fraction(i: int) -> float:
            if fractions is None:
                return i / n
            x = i / n * len(fractions)
            lo = int(x)
            if lo >= len(fractions):
                return float(fractions[-1])
            prev = fractions[lo - 1] if lo > 0 else 0.0
            return float(prev + (fractions[lo] - prev) * (x - lo))

        assert self._q_cmd is not None
        gripper = self.robot.sink.command(self.robot.side)[1]
        q = self._q_cmd
        waypoints: list[np.ndarray] = []
        reached = 0.0
        for i in range(1, n + 1):
            frac = fraction(i)
            position = start_pos + dpos * frac
            orientation = self._orientation_wxyz(start_euler + deuler * frac)
            try:
                solved = self.robot.kinematics.solve(position, orientation, q)
            except ValueError:
                break
            if float(np.max(np.abs(solved - q))) > MAX_WAYPOINT_JUMP_RAD:
                break
            q = solved
            waypoints.append(q)
            reached = frac

        if len(waypoints) < n:
            if not waypoints:
                self._last_drive_note = (
                    "reach fallback: IK failed at the first waypoint (arm at its reach "
                    "limit) -> no motion"
                )
                self._target_pos = start_pos.copy()
                self._target_euler = start_euler.copy()
            else:
                self._last_drive_note = (
                    f"reach clamp: move stopped at {reached * 100:.0f}% -- workspace "
                    "boundary (joint limits)"
                )
                position, _ = self.robot.kinematics.tool_pose(q)
                self._target_pos = np.asarray(position, dtype=float).copy()
            if self.verbose:
                print(f"[{self.LOG_TAG}] {self._last_drive_note}")
            v1 = 0.0

        frames: list[Frame] = [(w, gripper) for w in waypoints]
        self._q_cmd = q
        if v1 > 0.0:
            # Flow into the next aligned move: no settling hold.
            self._stream_hot = True
            self._stream_dir = unit
        else:
            self._stream_hot = False
            self._stream_dir = None
            if waypoints:
                hold = int(round(self.settle_steps * self.settle_dt_s * hz))
                frames += [(q, gripper)] * max(1, hold)
        if frames:
            self.robot.sink.run({self.robot.side: frames})

    def end_stream(self) -> None:
        if not self._stream_hot:
            return
        self._stream_hot = False
        self._stream_dir = None
        self._settle(re_command=True)

    def _settle(self, re_command: bool) -> None:
        if self._q_cmd is None:
            return
        gripper = self.robot.sink.command(self.robot.side)[1]
        seconds = self.settle_steps * self.settle_dt_s
        frames = [(self._q_cmd, gripper)] * max(1, int(round(seconds * self.robot.sink.control_hz)))
        self.robot.sink.run({self.robot.side: frames})

    def _await_gripper_settled(self, decisive_max_m: float | None = None) -> float:
        self.robot.sink.run({self.robot.side: self.robot.gripper_frames(self.gripper_settle_s)})
        return float(self.robot.get_gripper_position()[0])

    def _apply_motion(
        self,
        delta_pos: np.ndarray,
        yaw: float,
        kind: str,
        pre_pose: np.ndarray,
        token: str,
        continuous: bool = False,
    ) -> AtomicStepResult:
        self._last_drive_note = ""
        result = super()._apply_motion(
            delta_pos, yaw, kind=kind, pre_pose=pre_pose, token=token, continuous=continuous
        )
        if self._last_drive_note:
            result.note = f"{result.note}; {self._last_drive_note}" if result.note else self._last_drive_note
            result.target_pose = self.target_pose
            self._last_drive_note = ""
        return self._guard_divergence(result)

    def _guard_divergence(self, result: AtomicStepResult) -> AtomicStepResult:
        if result.post_pose is None or self._q_cmd is None:
            return result
        expected, _ = self.robot.kinematics.tool_pose(self._q_cmd)
        measured = np.asarray(result.post_pose, dtype=float)
        gap = float(np.linalg.norm(np.asarray(expected) - measured[:3]))
        if gap <= DIVERGENCE_RESYNC_M:
            return result
        self._target_pos = measured[:3].copy()
        self._q_cmd = np.asarray(self.robot.get_joint_positions(), dtype=float)
        result.target_pose = self.target_pose
        note = (
            f"divergence: measured pose {gap:.3f}m from the commanded pose -> setpoint "
            "re-synced to measured (the arm is blocked or the target is unreachable)."
        )
        if self.verbose:
            print(f"[{self.LOG_TAG}] WARNING: {note}")
        result.note = f"{result.note}; {note}" if result.note else note
        return result


def begin_frames(
    sink: MotionSink, sides: Sequence[str], calibration: Calibration, *, open_gripper: bool
) -> dict[str, list[Frame]]:
    """Joint-space moves of the given arms to the start pose, on a smooth profile."""
    target = np.asarray(calibration.begin_joints, dtype=float)
    n = max(2, int(round(calibration.begin_seconds * sink.control_hz)))
    motions: dict[str, list[Frame]] = {}
    for side in sides:
        start, gripper = sink.command(side)
        start = np.asarray(start, dtype=float)
        frames: list[Frame] = []
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / n)
            g = gripper
            if open_gripper:
                g = min(1.0, gripper + sink.gripper_max_step * i)
            frames.append((start + (target - start) * s, float(g)))
        motions[side] = frames
    return motions
