"""Show-Harness's interpreter for one SO-101 arm (LeRobot, five joints and a gripper).

The SO-101 counterpart of :mod:`_showharness_yam`, for Show-Harness's
single-arm mode. Show-Harness keeps its model-facing vocabulary and prompts
fixed across robots; a new robot needs the token-to-direction table, the
deployer's calibration and an interpreter. The interpreter is the YAM one
(:class:`YamAtomicController`, joint waypoints from inverse kinematics with
reach clamps and divergence re-syncs), driven through the SO-101's
kinematics (:mod:`so101_kinematics`).

Units: the RoboColosseum SO-101 contract is LeRobot's calibrated degrees and a
gripper from 0 (closed) to 100 (open). Inside the harness the arm is in
radians and the gripper in 0..1, as on YAM; ``_showharness_impl`` converts at
the boundary. The calibration's ``begin_joints`` are degrees, as the rig
reports them.

Camera assumption (measure on the rig). Show-Harness defines its tokens only
through the images: in the overview (its "AgentView") a target nearer the
image bottom means ``MV_FWD`` and nearer the left means ``MV_LEFT``; in the
wrist view the fingertips are at the image top and left is the same left.
The default is the usual LeRobot table setup and upstream's own SO-101
convention (``configs/primitives_so101.yaml``): the overview camera stands
across the table, facing the robot, so the image bottom is away from the base
(+x) and the image left is the robot's right (-y); the wrist image is turned
180 degrees, as upstream does for the SO-101 wrist camera, to put the
fingertips at the top. A different rig sets ``mv_fwd`` / ``mv_left`` (base
frame directions of the overview's image bottom and image left) and
``overview_rotation_degrees`` / ``wrist_rotation_degrees`` (counter-clockwise
quarter turns applied to the images before the model sees them).

Five joints: translation tokens hold the start orientation (the gripper
pointing down, tilted 15 degrees) as well as the arm allows; a target the
orientation cannot be held at is reached position-first. Rotation tokens are
off, as on YAM (upstream's SO-101 rotations are only partly realisable on
five joints).

Show-Harness must be importable before this module is imported;
``_showharness_impl`` arranges that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

from colosseum_harnesses.harnesses._showharness_yam import YamArmHandle, YamAtomicController
from colosseum_harnesses.harnesses.so101_kinematics import So101ArmKinematics

#: The one arm's name in the bridge (YAM's are "left" and "right").
SIDE = "arm"
SIDES: tuple[str] = (SIDE,)


@dataclass(frozen=True)
class So101Calibration:
    """What Show-Harness asks a deployer to measure, for an SO-101 rig.

    The defaults are nominal (TheRobotStudio's model and a LeRobot table
    setup), not measured on a RoboColosseum rig; measure ``z_floor_m``, the
    gripper widths and the camera directions on the rig.
    """

    #: Lowest tool-point height the controller may command (arm base frame,
    #: about the table plane). The tool point is between the jaw tips.
    z_floor_m: float = 0.01
    #: Jaw opening (m) at a gripper reading of 100; widths scale linearly.
    jaw_open_m: float = 0.07
    #: A close that settles at or below this width caught nothing.
    empty_width_m: float = 0.004
    #: A width at or above this is still open (not a hold).
    open_width_m: float = 0.055
    #: Below this width the gripper counts as closed.
    close_threshold_m: float = 0.05
    #: Extra wait after the jaws reach their command, before the width is read.
    gripper_settle_s: float = 0.5
    #: Start pose (degrees): tool point about 0.21 m ahead of the base, 0.10 m
    #: above the table, pointing down tilted 15 degrees.
    begin_joints: tuple[float, ...] = (0.0, -25.0, 15.0, 85.0, 0.0)
    begin_seconds: float = 3.0
    #: Base-frame direction (+x forward, +y left) of the overview's image bottom.
    mv_fwd: tuple[float, ...] = (1.0, 0.0, 0.0)
    #: Base-frame direction of the overview's image left.
    mv_left: tuple[float, ...] = (0.0, -1.0, 0.0)
    #: Counter-clockwise turn (0, 90, 180, 270) applied to each image.
    overview_rotation_degrees: int = 0
    wrist_rotation_degrees: int = 180
    #: The jaws' colour, as the controller prompt names it.
    gripper_color: str = "black"

    def __post_init__(self) -> None:
        if len(self.begin_joints) != 5:
            raise ValueError("SO-101 begin_joints are five joint angles in degrees")
        for name in ("overview_rotation_degrees", "wrist_rotation_degrees"):
            if int(getattr(self, name)) % 90 != 0:
                raise ValueError(f"{name} must be a multiple of 90")
        fwd, left = self.direction("mv_fwd"), self.direction("mv_left")
        if abs(float(np.dot(fwd, left))) > 1e-6:
            raise ValueError("mv_fwd and mv_left must be perpendicular")
        if not 0.0 < self.empty_width_m < self.close_threshold_m <= self.open_width_m <= self.jaw_open_m:
            raise ValueError("need 0 < empty_width_m < close_threshold_m <= open_width_m <= jaw_open_m")

    def direction(self, name: str) -> np.ndarray:
        value = np.asarray(getattr(self, name), dtype=float)
        if value.shape != (3,) or abs(value[2]) > 1e-9 or np.linalg.norm(value) < 1e-9:
            raise ValueError(f"{name} must be a horizontal direction [x, y, 0] in the arm's base frame")
        return value / np.linalg.norm(value)

    def primitives(self) -> dict[str, Any]:
        """The token table (Show-Harness's ``primitives_<robot>.yaml`` schema)."""
        fwd, left = self.direction("mv_fwd"), self.direction("mv_left")
        return {
            "step_m": 0.02,
            "yaw_step_rad": 0.15,
            "atomic_primitives": {
                "MV_FWD": fwd.tolist(),
                "MV_BACK": (-fwd).tolist(),
                "MV_LEFT": left.tolist(),
                "MV_RIGHT": (-left).tolist(),
                "MV_UP": [0.0, 0.0, 1.0],
                "MV_DOWN": [0.0, 0.0, -1.0],
                # Required by the controller; never offered (the rotation plugin is off).
                "ROTATE_CW": 1.0,
                "ROTATE_CCW": -1.0,
            },
        }

    def motion(self) -> SimpleNamespace:
        """The start move for ``begin_frames``: joints in radians, as the harness uses them."""
        return SimpleNamespace(
            begin_joints=tuple(math.radians(v) for v in self.begin_joints), begin_seconds=float(self.begin_seconds)
        )

    def rotate(self, image: np.ndarray, camera: str) -> np.ndarray:
        degrees = self.overview_rotation_degrees if camera == "agentview" else self.wrist_rotation_degrees
        turns = (int(degrees) // 90) % 4
        return np.ascontiguousarray(np.rot90(image, turns)) if turns else image


class So101Solver:
    """The SO-101 kinematics, as the YAM controller calls them, position first.

    A target whose orientation the five joints cannot hold within their
    limits is solved again with less weight on the orientation, then for the
    position alone; only a position out of reach is a failure (the controller's
    reach clamp).
    """

    def __init__(self, joint_low: npt.ArrayLike, joint_high: npt.ArrayLike) -> None:
        self._arm = So101ArmKinematics(joint_low, joint_high)

    def tool_pose(self, joints: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        return self._arm.tool_pose(joints)

    def solve(self, position: npt.ArrayLike, quaternion_wxyz: npt.ArrayLike | None, seed: npt.ArrayLike) -> np.ndarray:
        for weight in (0.05, 0.01):
            try:
                return self._arm.solve(position, quaternion_wxyz, seed, orientation_weight_m=weight)
            except ValueError:
                continue
        return self._arm.solve(position, None, seed)

    def close(self) -> None:
        self._arm.close()


class So101ArmHandle(YamArmHandle):
    """The robot object Show-Harness's controller drives, for the SO-101 arm."""

    def __init__(self, sink: Any, kinematics: So101Solver, calibration: So101Calibration) -> None:
        super().__init__(SIDE, sink, kinematics)  # type: ignore[arg-type]
        self.jaw_open_m = float(calibration.jaw_open_m)

    def get_gripper_position(self) -> list[float]:
        return [self.sink.gripper(self.side) * self.jaw_open_m]


class So101AtomicController(YamAtomicController):
    """Show-Harness's token controller on the SO-101, by joint waypoints (see the YAM one)."""

    LOG_TAG = "so101-atomic"
