"""Forward and inverse kinematics of one YAM arm, outside the simulator.

Some harnesses reason in Cartesian space while the robot is commanded in joint
space. On the real rig the driver reports joints only, so the conversion has
to happen on the harness side, from the arm's URDF. This module does that with
the URDF solver the CaP-X plugin ships.

Poses are in the arm's own base frame (+x forward, +y left, +z up, metres) and
describe the tool-centre point: the midpoint between the two fingertip pads,
with tool +z pointing out of the gripper and the jaws opening along tool y.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt

from colosseum_harnesses.station import YAM_URDF

Vec = npt.NDArray[np.float64]

ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 7))
TOOL_FRAME = "tcp"
#: Tool-centre point in the flange frame, from I2RT's LINEAR_4310 model: the
#: flange turned a quarter turn about z and carried out to the fingertip pads.
_TCP_XYZ = (3.88982673e-05, 9.68103407e-05, 0.144650259)
_TCP_YAW = math.pi / 2
#: A raised, mid-range posture to retry from when the current one is a poor start.
READY_POSE_RAD: tuple[float, ...] = (0.0, 1.0, 1.0, -0.5, 0.0, 0.0)
#: An orientation miss larger than this triggers the retry.
_RETRY_ABOVE_DEG = 10.0

_TCP_LINK = f"""
    <link name="{TOOL_FRAME}"/>
    <joint name="{TOOL_FRAME}_fixed" type="fixed">
        <parent link="gripper"/>
        <child link="{TOOL_FRAME}"/>
        <origin xyz="{_TCP_XYZ[0]} {_TCP_XYZ[1]} {_TCP_XYZ[2]}" rpy="0 0 {_TCP_YAW}"/>
    </joint>
</robot>"""


class YamArmKinematics:
    """Tool pose from joints, and joints from a tool pose, for one arm. Angles in radians."""

    def __init__(self, joint_low: npt.ArrayLike, joint_high: npt.ArrayLike) -> None:
        from inspect_robots_capx.kinematics import ArmKinematics, quaternion_wxyz

        self._to_quaternion = quaternion_wxyz
        # The stock URDF has no tool frame. Write a copy that has one, next to
        # a link to the meshes it refers to by relative path.
        self._workdir = tempfile.TemporaryDirectory(prefix="yam-urdf-")
        urdf = YAM_URDF.read_text(encoding="utf-8")
        head, closing, _ = urdf.rpartition("</robot>")
        if not closing:
            raise ValueError(f"{YAM_URDF} is not a URDF")
        derived = Path(self._workdir.name) / "yam_tcp.urdf"
        derived.write_text(head + _TCP_LINK, encoding="utf-8")
        (Path(self._workdir.name) / "assets").symlink_to(YAM_URDF.parent / "assets")
        self._arm = ArmKinematics(
            derived,
            tip_frame=TOOL_FRAME,
            joint_names=ARM_JOINTS,
            joint_low_deg=np.rad2deg(np.asarray(joint_low, dtype=np.float64)),
            joint_high_deg=np.rad2deg(np.asarray(joint_high, dtype=np.float64)),
        )

    def tool_pose(self, joints: npt.ArrayLike) -> tuple[Vec, Vec]:
        """Tool-centre position (m) and orientation (quaternion w, x, y, z) in the base frame."""
        pose = self._arm.forward(np.rad2deg(np.asarray(joints, dtype=np.float64)))
        return pose[:3, 3].copy(), self._to_quaternion(pose[:3, :3])

    def solve(self, position: npt.ArrayLike, quaternion_wxyz: npt.ArrayLike, seed: npt.ArrayLike) -> Vec:
        """Joints that bring the tool to the pose, starting from ``seed``.

        Position is met within 5 mm or a ``ValueError`` says why not;
        orientation is matched as closely as the position allows. When the
        seed leads to a poor orientation the solve is repeated from a raised
        ready pose and the better of the two is returned.
        """
        seeds = [np.rad2deg(np.asarray(seed, dtype=np.float64)), np.rad2deg(READY_POSE_RAD)]
        best = None
        failure: ValueError | None = None
        for start in seeds:
            try:
                solution = self._arm.solve(position, quaternion_wxyz, start, orientation_weight=1.0)
            except ValueError as exc:
                failure = failure or exc
                continue
            if best is None or solution.orientation_error_deg < best.orientation_error_deg:
                best = solution
            if best.orientation_error_deg <= _RETRY_ABOVE_DEG:
                break
        if best is None:
            assert failure is not None
            raise failure
        return np.deg2rad(best.joints)

    def close(self) -> None:
        """Remove the temporary URDF."""
        self._workdir.cleanup()
