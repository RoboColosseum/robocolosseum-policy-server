"""Forward and inverse kinematics of one SO-101 arm, outside any simulator.

The SO-101 counterpart of :mod:`colosseum_harnesses.harnesses.yam_kinematics`,
with the same interface and units, so an adapter can drive either arm:
joints in radians, positions in metres in the arm's base frame, orientations
as quaternions (w, x, y, z).

The model is TheRobotStudio's ``so101_new_calib.urdf`` (``assets/so101``). Its
joint zeros are LeRobot's calibrated zeros, so a RoboColosseum SO-101 Client's
calibrated degrees are the URDF's angles (converted to radians), as ORAH also
assumes; ``joint_offsets_rad`` corrects an arm whose zeros sit elsewhere.

Base frame (the URDF's ``base_link``): x forward (where the arm points at
shoulder_pan 0), y to the robot's left, z up, origin on the base's centre line
about on the table. The tool point is ``gripper_frame_link``, between the jaw
tips. The tool frame there has +z pointing out of the gripper, along the jaws.

The SO-101 has five arm joints. It reaches a position and, at most, two of
the three orientation angles: rotation about its own forward axis (wrist roll)
and the tool's pitch in the arm's vertical plane, but not a yaw out of that
plane. The solver meets the position (within 5 mm) and matches the
orientation as well as the arm allows. Pure numpy, so it runs in every
harness environment.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.float64]

SO101_URDF = Path(__file__).resolve().parents[1] / "assets" / "so101" / "so101.urdf"
ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
BASE_FRAME = "base_link"
TOOL_FRAME = "gripper_frame_link"
#: A position miss larger than this is a failed solve.
POSITION_TOLERANCE_M = 0.005
#: How much one radian of orientation error weighs against one metre of
#: position error. Small: position first, orientation as well as it goes.
ORIENTATION_WEIGHT_M = 0.05
#: Postures (radians) to retry from when the seed does not reach the position:
#: (shoulder_lift, elbow_flex, wrist_flex), pan aimed at the target.
_RETRY_POSTURES = tuple(
    tuple(math.radians(v) for v in p) for p in ((-60, 60, 0), (-20, 40, 40), (20, 60, 20), (-80, 90, 30), (40, 20, 0))
)
#: An orientation miss larger than this tries the other postures too.
_RETRY_ABOVE_DEG = 10.0


def _rotation(rpy: Vec) -> Vec:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_rotation(axis: Vec, angle: float) -> Vec:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def quaternion_wxyz(m: Vec) -> Vec:
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    out = np.asarray(q, dtype=np.float64)
    out /= np.linalg.norm(out)
    return out if out[0] >= 0 else -out


def rotation_matrix(quaternion: npt.ArrayLike) -> Vec:
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotation_error(target: Vec, current: Vec) -> Vec:
    """Axis-angle (radians) that turns ``current`` into ``target``, in the base frame."""
    r = target @ current.T
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:  # a half turn: take the axis from the symmetric part
        axis = np.sqrt(np.maximum(np.diag(r) + 1.0, 0.0) / 2.0)
        norm = float(np.linalg.norm(axis))
    return axis / norm * angle


@dataclass(frozen=True)
class _Joint:
    origin: Vec  # 4x4 parent -> joint frame at angle zero
    axis: Vec | None  # None for a fixed joint


def _chain(urdf: Path, tip: str) -> list[_Joint]:
    root = ET.parse(urdf).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}  # type: ignore[union-attr]
    joints: list[_Joint] = []
    names: list[str] = []
    link = tip
    while link != BASE_FRAME:
        element = by_child[link]
        origin = element.find("origin")
        xyz = np.array([float(v) for v in (origin.get("xyz") if origin is not None else "0 0 0").split()])
        rpy = np.array([float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()])
        transform = np.eye(4)
        transform[:3, :3] = _rotation(rpy)
        transform[:3, 3] = xyz
        axis = None
        if element.get("type") != "fixed":
            axis_el = element.find("axis")
            axis = np.array([float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
            axis /= np.linalg.norm(axis)
            names.append(str(element.get("name")))
        joints.append(_Joint(transform, axis))
        link = element.find("parent").get("link")  # type: ignore[union-attr]
    names.reverse()
    if tuple(names) != ARM_JOINTS:
        raise ValueError(f"{urdf}: the chain to {tip} moves {names}, expected {list(ARM_JOINTS)}")
    joints.reverse()
    return joints


class So101ArmKinematics:
    """Tool pose from joints, and joints from a tool pose, for one SO-101 arm. Angles in radians."""

    def __init__(
        self,
        joint_low: npt.ArrayLike,
        joint_high: npt.ArrayLike,
        joint_offsets_rad: npt.ArrayLike | None = None,
        urdf: Path = SO101_URDF,
    ) -> None:
        self.low = np.asarray(joint_low, dtype=np.float64)
        self.high = np.asarray(joint_high, dtype=np.float64)
        if self.low.shape != (5,) or self.high.shape != (5,) or np.any(self.low >= self.high):
            raise ValueError("joint_low and joint_high need five increasing limits (radians)")
        self.offsets = np.zeros(5) if joint_offsets_rad is None else np.asarray(joint_offsets_rad, dtype=np.float64)
        self._chain = _chain(urdf, TOOL_FRAME)
        #: Orientation miss of the last solve, in degrees.
        self.orientation_error_deg = 0.0

    def _forward(self, joints: Vec) -> Vec:
        transform = np.eye(4)
        angles = iter(np.asarray(joints, dtype=np.float64) + self.offsets)
        for joint in self._chain:
            transform = transform @ joint.origin
            if joint.axis is not None:
                rotation = np.eye(4)
                rotation[:3, :3] = _axis_rotation(joint.axis, next(angles))
                transform = transform @ rotation
        return transform

    def matrix(self, joints: npt.ArrayLike) -> Vec:
        """The tool pose as a 4x4 transform in the base frame."""
        return self._forward(np.asarray(joints, dtype=np.float64))

    def tool_pose(self, joints: npt.ArrayLike) -> tuple[Vec, Vec]:
        """Tool-point position (m) and orientation (quaternion w, x, y, z) in the base frame."""
        pose = self._forward(np.asarray(joints, dtype=np.float64))
        return pose[:3, 3].copy(), quaternion_wxyz(pose[:3, :3])

    def _solve_from(self, position: Vec, rotation: Vec | None, seed: Vec, weight: float) -> tuple[Vec, float, float]:
        q = np.clip(seed, self.low, self.high)
        damping = 1e-4
        for _ in range(200):
            pose = self._forward(q)
            error = position - pose[:3, 3]
            if rotation is not None:
                error = np.concatenate([error, weight * _rotation_error(rotation, pose[:3, :3])])
            if float(np.linalg.norm(error[:3])) < 1e-4 and (rotation is None or float(np.linalg.norm(error[3:])) < 1e-5):
                break
            jacobian = np.zeros((len(error), 5))
            for i in range(5):
                step = np.zeros(5)
                step[i] = 1e-6
                moved = self._forward(q + step)
                column = (moved[:3, 3] - pose[:3, 3]) / 1e-6
                if rotation is not None:
                    column = np.concatenate(
                        [column, weight * _rotation_error(moved[:3, :3], pose[:3, :3]) / 1e-6]
                    )
                jacobian[:, i] = column
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(len(error)), error)
            largest = float(np.max(np.abs(delta)))
            if largest > 0.3:
                delta *= 0.3 / largest
            q = np.clip(q + delta, self.low, self.high)
        pose = self._forward(q)
        miss = float(np.linalg.norm(position - pose[:3, 3]))
        turn = 0.0 if rotation is None else math.degrees(float(np.linalg.norm(_rotation_error(rotation, pose[:3, :3]))))
        return q, miss, turn

    def solve(
        self,
        position: npt.ArrayLike,
        quaternion_wxyz: npt.ArrayLike | None,
        seed: npt.ArrayLike,
        *,
        orientation_weight_m: float = ORIENTATION_WEIGHT_M,
    ) -> Vec:
        """Joints that bring the tool to the position, starting from ``seed``.

        Position is met within 5 mm or a ``ValueError`` says why not; the
        orientation (``None`` for any) is matched as closely as five joints
        and the position allow, and the miss is left in
        :attr:`orientation_error_deg`. When the seed leads to a poor result the
        solve is repeated from a few raised postures aimed at the target.
        """
        target = np.asarray(position, dtype=np.float64)
        rotation = None if quaternion_wxyz is None else rotation_matrix(quaternion_wxyz)
        seed_q = np.asarray(seed, dtype=np.float64)
        pan = math.atan2(-target[1], target[0] - 0.0388)  # the pan axis sits 3.9 cm ahead of the origin
        seeds = [seed_q] + [np.array([pan, *posture, seed_q[4]]) for posture in _RETRY_POSTURES]
        best: tuple[Vec, float, float] | None = None
        # An orientation the joint limits cannot give can stall the solve short of a reachable
        # position: then ease the orientation's weight, and last ask for the position alone.
        weights = [orientation_weight_m] if rotation is None else [orientation_weight_m, orientation_weight_m / 5, 0.0]
        for weight in weights:
            for start in seeds:
                q, miss, _ = self._solve_from(target, rotation if weight else None, start, weight)
                turn = 0.0 if rotation is None else math.degrees(
                    float(np.linalg.norm(_rotation_error(rotation, self._forward(q)[:3, :3]))))
                if miss <= POSITION_TOLERANCE_M and (best is None or turn < best[2]):
                    best = (q, miss, turn)
                if best is not None and best[2] <= _RETRY_ABOVE_DEG:
                    break
            if best is not None:
                break
        if best is None:
            raise ValueError(
                f"the SO-101 cannot reach ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}) m within its joint limits"
            )
        self.orientation_error_deg = best[2]
        return best[0]

    def close(self) -> None:
        """Nothing to release (the YAM solver's interface)."""
