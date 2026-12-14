"""The bimanual YAM as AMP declares a robot: its embodiment, its description and its frames.

AMP's robot server is robot-agnostic. A backend declares the robot it drives
(an ``EmbodimentSpec`` in the link hello and a ``RobotDescription`` with link
meshes on ``/sim/robot``) and then sends one observation per control step.
This module builds all three for the bimanual YAM from I2RT's station model
(``yam_station_linear_4310_d405``), the model the simulator is built from.

Frames. AMP works in one robot-root frame (+x forward, +y left, +z up). Ours is
the station's world frame: midway between the two arm bases, on the base
plane, axes as ``left_base``'s. The benchmark publishes calibrated geometry in
``left_base`` (:mod:`harness_bench.calibration`), so every pose taken from an
observation is carried into the root by :data:`T_ROOT_LEFT`. The right arm
hangs from the root through ``right_base_pose`` (calibrated, or the station
model's nominal one), so the description, the forward kinematics and the
camera poses all agree.

Nothing here imports AMP's DROID assets; the meshes are the station model's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from amp.contracts.embodiment import (
    ActionSegment,
    ArmSpec,
    CameraSpec,
    DriveSpec,
    EmbodimentSpec,
    EndEffectorSpec,
    GripperSpec,
    JointSpec,
    Kinematics,
    LinkSpec,
    RobotDescription,
    WorkspaceSpec,
)
from amp.link.obs import pack_observation
from amp.link.pointcloud import CameraModel
from amp.link.robot import description_sha256

from colosseum_harnesses.station import BASE_HALF_SPACING_M, CAMERAS, STATION_XML, TOP_CAM, WRIST_CAMS

Mesh = tuple[np.ndarray, np.ndarray]

NAME = "yam_bimanual_linear_4310"
ROOT = "yam_root"
SIDES = ("left", "right")
HANDS = {side: f"{side}_hand" for side in SIDES}
ARM_JOINTS = {side: tuple(f"{side}_joint{i}" for i in range(1, 7)) for side in SIDES}
FINGER_JOINTS = {side: (f"{side}_joint7", f"{side}_joint8") for side in SIDES}
BASE_LINK = {side: f"{side}_base" for side in SIDES}
FLANGE_LINK = {side: f"{side}_gripper" for side in SIDES}
#: The link each camera is mounted on, as named in the station model.
CAMERA_MOUNTS = {TOP_CAM: "top_camera", WRIST_CAMS["left"]: "left_camera", WRIST_CAMS["right"]: "right_camera"}
CONTROL_DT = 1.0 / 30.0
IMAGE_W, IMAGE_H = 640, 480
#: The colour cameras' nominal vertical field of view (StationLayout.camera_fovy_deg).
NOMINAL_FOVY_DEG = 58.0

#: ``left_base`` in the root: the station places the bases 0.61 m apart, the root midway.
T_ROOT_LEFT = np.eye(4)
T_ROOT_LEFT[1, 3] = BASE_HALF_SPACING_M

#: Grid on which the station's meshes are simplified before they are declared to AMP.
MESH_CELL_M = 0.002
#: Each finger slides 0 (pads touching) .. 0.04695 m (fully open) in the station model.
FINGER_TRAVEL_M = 0.04695
STROKE_M = 2 * FINGER_TRAVEL_M
#: How far the fingertips reach past the TCP along the approach axis, from the tip meshes.
TIP_REACH_M = (0.0022, 0.0022)
#: Joint speed limits the planner times its motions against, rad/s. I2RT publishes none; these are
#: conservative (shoulder 1.0, wrist 1.5) so that a planned move stays well inside what the real
#: arm's DM motors track without lag. Not identified on hardware.
QD_MAX = (1.0, 1.0, 1.0, 1.5, 1.5, 1.5)
Q_HOME = (0.0,) * 6
#: Joint-target tracking of the position servo, as a first-order lag: a 0.1 rad step reaches 63 %
#: in 0.08 s (joint 1) to 0.18 s (joint 4) on the simulated station, which uses the real driver's
#: gains. The band is wide because the real arm's servo has not been identified.
DRIVE = DriveSpec(tau_s=0.11, tau_band_s=(0.05, 0.25))
#: The table: its top is the base plane (z = 0); the station table spans x -0.25..0.85 and
#: y -0.75..0.75 in the root.
WORKSPACE = WorkspaceSpec(
    support="table",
    box=(-0.25, 0.85, -0.8, 0.8, -0.065, 0.75),
    table_region=(-0.10, 0.80, 0.70, -0.05, 0.10, -0.02, 0.05),
)


def _pose(pos: Any, quat_wxyz: Any) -> np.ndarray:
    import mujoco

    T = np.eye(4)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat_wxyz, dtype=np.float64))
    T[:3, :3] = m.reshape(3, 3)
    T[:3, 3] = pos
    return T


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


def _flat(T: np.ndarray) -> tuple[float, ...]:
    return tuple(float(x) for x in np.asarray(T, dtype=np.float64).reshape(16))


@lru_cache(maxsize=1)
def _model() -> Any:
    import mujoco

    return mujoco.MjModel.from_xml_path(str(STATION_XML))


def _link_meshes(model: Any, body: int) -> list[tuple[str, Mesh]]:
    """The body's mesh geoms, vertices in the body frame."""
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_dataid[g] < 0:
            continue
        mesh = int(model.geom_dataid[g])
        a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        T = _pose(model.geom_pos[g], model.geom_quat[g])
        verts = np.asarray(model.mesh_vert[a : a + n], dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
        faces = np.asarray(model.mesh_face[fa : fa + fn], dtype=np.uint32)
        out.append((model.mesh(mesh).name, _decimate(verts, faces, MESH_CELL_M)))
    return out


def _decimate(verts: np.ndarray, faces: np.ndarray, cell: float) -> Mesh:
    """Vertex clustering on a ``cell`` grid: every vertex moves at most a cell diagonal.

    The station meshes are dense CAD exports (up to 15k vertices per fingertip), and AMP covers
    each link with spheres by sampling its surface; the clustered meshes keep the shape to about a
    millimetre and make that cover several times cheaper to build.
    """
    key = np.floor(verts / cell).astype(np.int64)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    n = int(inverse.max()) + 1
    centres = np.stack([np.bincount(inverse, verts[:, k], minlength=n) for k in range(3)], axis=1)
    centres /= count[:, None]
    F = inverse[faces.astype(np.int64)]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return np.ascontiguousarray(centres, dtype="<f4"), np.ascontiguousarray(F[keep], dtype=np.uint32)


def description(right_base_pose: np.ndarray) -> tuple[RobotDescription, dict[str, Mesh]]:
    """Both arms of the station model under the root, the right one at ``right_base_pose``.

    ``right_base_pose`` is the right arm's base in ``left_base`` (4x4). Joints and their axes are
    the station model's: each joint's frame is its child body's frame at q = 0.
    """
    model = _model()
    links = [LinkSpec(ROOT)]
    joints: list[JointSpec] = []
    meshes: dict[str, Mesh] = {}
    mounts = {
        "left_base": T_ROOT_LEFT,
        "right_base": T_ROOT_LEFT @ np.asarray(right_base_pose, dtype=np.float64),
    }
    for body in range(1, model.nbody):
        name = model.body(body).name
        named = []
        for mesh_name, mesh in _link_meshes(model, body):
            meshes.setdefault(mesh_name, mesh)
            named.append(mesh_name)
        links.append(LinkSpec(name, tuple(named)))
        if name in mounts:
            joints.append(JointSpec(f"{name}_mount", "fixed", ROOT, name, _flat(mounts[name])))
            continue
        parent = model.body(int(model.body_parentid[body])).name
        origin = _flat(_pose(model.body_pos[body], model.body_quat[body]))
        if model.body_jntnum[body] == 0:
            joints.append(JointSpec(f"{name}_fixed", "fixed", parent, name, origin))
            continue
        j = int(model.body_jntadr[body])
        if np.linalg.norm(model.jnt_pos[j]) > 1e-9:
            raise ValueError(f"joint {model.joint(j).name}: anchor away from its body origin")
        kind = {3: "revolute", 2: "prismatic"}[int(model.jnt_type[j])]
        axis = np.asarray(model.jnt_axis[j], dtype=np.float64)
        axis = np.where(np.abs(axis) < 1e-9, 0.0, axis)
        joints.append(
            JointSpec(
                model.joint(j).name, kind, parent, name, origin,
                axis=tuple(float(a) for a in axis / np.linalg.norm(axis)),
                limits=tuple(float(x) for x in model.jnt_range[j]),
            )
        )
    return RobotDescription(root=ROOT, links=tuple(links), joints=tuple(joints)), meshes


def _tcp_in_flange() -> np.ndarray:
    model = _model()
    site = model.site("tcp_left").id
    return _pose(model.site_pos[site], model.site_quat[site])


def embodiment(sha256: str, *, depth: bool, q_min: Any, q_max: Any) -> EmbodimentSpec:
    """The bimanual YAM: two six-joint arms, linear parallel-jaw grippers, three cameras.

    The action is the benchmark's 14-D layout: left joints, left gripper, right joints, right
    gripper. ``depth`` says whether the cameras carry metric depth.
    """
    arms, hands = [], []
    for side in SIDES:
        arms.append(
            ArmSpec(
                name=side, joints=ARM_JOINTS[side],
                q_min=tuple(float(x) for x in q_min), q_max=tuple(float(x) for x in q_max),
                qd_max=QD_MAX, q_home=Q_HOME, base_link=BASE_LINK[side], flange_link=FLANGE_LINK[side],
                kinematics=Kinematics("chain", sha256),
            )
        )
        gripper = GripperSpec(
            kind="parallel_jaw", model="linear", stroke_m=STROKE_M, max_width_m=STROKE_M,
            closed_empty=1.0, held_below=0.95, finger_joints=FINGER_JOINTS[side],
            finger_open=(FINGER_TRAVEL_M, FINGER_TRAVEL_M), finger_closed=(0.0, 0.0),
            tip_reach_m=TIP_REACH_M,
        )
        hands.append(
            EndEffectorSpec(
                name=HANDS[side], arm=side, ee_link=FLANGE_LINK[side], T_flange_ee=_flat(np.eye(4)),
                T_ee_tcp=_flat(_tcp_in_flange()), gripper=gripper,
                # The station's TCP frame: the jaws close along y, the gripper points along z.
                closing_axis="y", approach_axis="z",
            )
        )
    cameras = tuple(
        CameraSpec(
            name, IMAGE_W, IMAGE_H, mount="root" if name == TOP_CAM else CAMERA_MOUNTS[name],
            depth=depth, role="scene" if name == TOP_CAM else "wrist",
        )
        for name in CAMERAS
    )
    return EmbodimentSpec(
        name=NAME, arms=tuple(arms), end_effectors=tuple(hands), cameras=cameras,
        action=(
            ActionSegment("joint_pos_abs", "left", 6),
            ActionSegment("gripper01", HANDS["left"], 1),
            ActionSegment("joint_pos_abs", "right", 6),
            ActionSegment("gripper01", HANDS["right"], 1),
        ),
        control_dt=CONTROL_DT, drive=DRIVE, workspace=WORKSPACE,
    )


def nominal_intrinsics(width: int = IMAGE_W, height: int = IMAGE_H) -> np.ndarray:
    f = (height / 2.0) / math.tan(math.radians(NOMINAL_FOVY_DEG) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


class ChainFK:
    """Link poses in the root from joint positions, over a RobotDescription."""

    def __init__(self, desc: RobotDescription) -> None:
        self.desc = desc
        self.children: dict[str, list[JointSpec]] = {}
        for j in desc.joints:
            self.children.setdefault(j.parent, []).append(j)

    def poses(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        out = {self.desc.root: np.eye(4)}
        stack = [self.desc.root]
        while stack:
            parent = stack.pop()
            for j in self.children.get(parent, ()):
                T = out[parent] @ np.asarray(j.origin, dtype=np.float64).reshape(4, 4)
                value = float(q.get(j.name, 0.0))
                if j.type == "revolute" and value:
                    T = T @ _axis_angle(np.asarray(j.axis), value)
                elif j.type == "prismatic" and value:
                    M = np.eye(4)
                    M[:3, 3] = np.asarray(j.axis) * value
                    T = T @ M
                out[j.child] = T
                stack.append(j.child)
        return out


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    T = np.eye(4)
    T[:3, :3] = [
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ]
    return T


@dataclass
class YamRobot:
    """One trial's declared robot: spec, description, meshes and its forward kinematics."""

    spec: EmbodimentSpec
    description: RobotDescription
    meshes: dict[str, Mesh]
    fk: ChainFK
    depth: bool

    @classmethod
    def build(cls, *, right_base_pose: np.ndarray, depth: bool, q_min: Any, q_max: Any) -> YamRobot:
        desc, meshes = _cached_description(_flat(right_base_pose))
        sha = description_sha256(desc, meshes)
        spec = embodiment(sha, depth=depth, q_min=q_min, q_max=q_max)
        return cls(spec, desc, meshes, ChainFK(desc), depth)


@lru_cache(maxsize=4)
def _cached_description(right_base_pose: tuple[float, ...]) -> tuple[RobotDescription, dict[str, Mesh]]:
    return description(np.asarray(right_base_pose).reshape(4, 4))


def nominal_right_base() -> np.ndarray:
    """The right arm base in ``left_base``, as the station model places it."""
    model = _model()
    body = model.body("right_base").id
    if model.body(int(model.body_parentid[body])).name != "left_base":
        raise ValueError("station model: right_base must hang from left_base")
    return _pose(model.body_pos[body], model.body_quat[body])


__all__ = [
    "CAMERA_MOUNTS",
    "CONTROL_DT",
    "HANDS",
    "NAME",
    "ROOT",
    "SIDES",
    "T_ROOT_LEFT",
    "ChainFK",
    "YamRobot",
    "description",
    "embodiment",
    "nominal_intrinsics",
    "nominal_right_base",
    "pack_observation",
    "quat_wxyz",
    "CameraModel",
]
