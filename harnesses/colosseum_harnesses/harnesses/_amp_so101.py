"""The SO-101 as AMP declares a robot: its embodiment, its description and its frames.

The single-arm counterpart of :mod:`._amp_yam`. AMP's robot server is
robot-agnostic: it plans and checks motions on whatever chain the backend
declares (``Kinematics("chain")``, damped-least-squares IK over any number of
joints). This module declares one SO-101 arm from TheRobotStudio's
``so101_new_calib.urdf`` (``assets/so101``, Apache-2.0), whose joint zeros are
LeRobot's calibrated zeros, so a RoboColosseum SO-101 Client's calibrated
degrees are the URDF's angles.

Frames. AMP's robot-root frame is the URDF's ``base_link``: x forward (where
the arm points at shoulder_pan 0), y left, z up, origin on the base's centre
line about on the table. The TCP is ``gripper_frame_link`` (between the jaw
tips): its +z points out of the gripper, and the moving jaw swings along its x.

Meshes. AMP covers each link with collision spheres sampled from its meshes,
and the URDF in this package carries none (the published STL files are not
copied). Each link is declared with a coarse box along its bone, from the
joint frames, so the server has a model to check and render; it is not the
arm's exact shape.

The arm has five joints: it reaches a position and the orientations whose
approach axis lies in the vertical plane through the base's turning axis,
plus a rotation about that axis (wrist roll, all but about 40 degrees of a
turn). Straight down, the tip reaches 0.06-0.27 m from the turning axis and
up to about 0.12 m above the table. :data:`REFERENCE` tells the model this.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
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
from amp.link.robot import description_sha256

from colosseum_harnesses.harnesses import _amp_yam as Y
from colosseum_harnesses.harnesses.so101_kinematics import ARM_JOINTS, SO101_URDF

Mesh = tuple[np.ndarray, np.ndarray]

NAME = "so101_follower"
ROOT = "base_link"
ARM = "arm"
HAND = "hand"
FLANGE_LINK = "gripper_link"
TCP_LINK = "gripper_frame_link"
FINGER_JOINT = "gripper"
#: The cameras as the adapters name them: the external camera and the wrist camera.
OVERVIEW, WRIST = "overview", "wrist"
CAMERAS: tuple[str, ...] = (OVERVIEW, WRIST)
CAMERA_MOUNTS = {OVERVIEW: "root", WRIST: FLANGE_LINK}
CONTROL_DT = 1.0 / 30.0
#: The gripper joint (radians) at the Client's gripper 0 (closed) and 100 (open). LeRobot
#: calibrates the jaw 0..100 over its range; the URDF's limit is -10 .. 100 degrees.
FINGER_CLOSED_RAD = 0.0
FINGER_OPEN_RAD = 1.74533
#: The jaws' widest gap and the widest object they surely close on (nominal, not measured).
STROKE_M = 0.07
MAX_WIDTH_M = 0.05
#: Joint speeds the planner times its motions against, rad/s: conservative for the STS3215 servos
#: (well inside the rig's usual 3 degrees per 30 Hz step, 90 degrees/s).
QD_MAX = (1.0,) * 5
#: A position servo with a short lag (STS3215, not identified on the rig).
DRIVE = DriveSpec(tau_s=0.1, tau_band_s=(0.04, 0.3))
#: The table: its top is the base plane (z = 0); an SO-101 reaches about 0.42 m.
WORKSPACE = WorkspaceSpec(
    support="table",
    box=(-0.15, 0.5, -0.45, 0.45, -0.03, 0.5),
    table_region=(0.05, 0.45, 0.40, -0.05, 0.10, -0.02, 0.05),
)
#: Half the cross-section of each link's box, metres (jaws: thinner).
BONE_HALF_WIDTH_M = 0.016
JAW_HALF_WIDTH_M = 0.008
#: Each bone box stops this far short of the joints at its ends, so neighbouring boxes do not touch.
BONE_INSET_M = 0.012

#: What the model is told about this robot, appended to AMP's reference docs.
REFERENCE = """# This robot: one SO-101 arm

`ep.observe()["embodiment"]` describes it: one arm (`arm`, five joints: shoulder_pan,
shoulder_lift, elbow_flex, wrist_flex, wrist_roll) and one gripper (`hand`); cameras
`overview` (a scene camera looking at the workspace) and `wrist` (on the gripper). No depth, no
camera calibration. The robot-root frame sits on the arm's base, about on the table: +x
forward (where the arm points with shoulder_pan at 0), +y left, +z up. The arm reaches about
0.40 m from its base; the table top is about z = 0.

**Five joints.** The arm reaches a position, but not every orientation there: the gripper's
approach axis must lie in the vertical plane through the base's turning axis (0.039 m ahead of
the origin) and the target, tilted up or down in that plane; about that axis it can roll
(wrist_roll, which covers all but about 40 degrees of a turn). So:

* pointing straight down (`rh.top_down`) the tip reaches about 0.06 to 0.27 m from the turning
  axis and at most about 0.12 m above the table; there a top-down move keeps its orientation
  wherever it goes, at almost any finger yaw (if one fails, the yaw turned by 180 degrees grips
  the same way);
* higher or farther, the gripper must tilt toward the target (pointing away from the base);
* a tilted orientation is kept only along the line from the turning axis: moving sideways
  with it fails;
* a pose the arm cannot take fails `ik`/`preview` as unreachable, often reported as a miss of
  a few centimetres even where the position alone is within reach (the solver keeps the
  orientation and gives up position): then change the orientation, not the position.
"""


def _rotation(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _floats(text: str | None, default: str) -> tuple[float, ...]:
    return tuple(float(v) for v in (text or default).split())


@dataclass(frozen=True)
class _UrdfJoint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: tuple[float, float, float]
    limits: tuple[float, float]


def _urdf_joints() -> list[_UrdfJoint]:
    out = []
    for j in ET.parse(SO101_URDF).getroot().findall("joint"):
        origin = j.find("origin")
        T = np.eye(4)
        if origin is not None:
            T[:3, :3] = _rotation(_floats(origin.get("rpy"), "0 0 0"))  # type: ignore[arg-type]
            T[:3, 3] = _floats(origin.get("xyz"), "0 0 0")
        axis_el, limit = j.find("axis"), j.find("limit")
        axis = _floats(axis_el.get("xyz") if axis_el is not None else None, "0 0 1")
        limits = (float(limit.get("lower", 0)), float(limit.get("upper", 0))) if limit is not None else (0.0, 0.0)
        out.append(_UrdfJoint(str(j.get("name")), str(j.get("type")), j.find("parent").get("link"),  # type: ignore[union-attr]
                              j.find("child").get("link"), T, axis, limits))  # type: ignore[union-attr, arg-type]
    return out


def _box(a: np.ndarray, b: np.ndarray, half: float) -> Mesh:
    """A box of square cross-section ``2 * half`` from point ``a`` to point ``b``."""
    d = b - a
    length = float(np.linalg.norm(d))
    u = d / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
    helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = np.cross(u, helper)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    corners = []
    for end in (a, b if length > 1e-9 else a + u * 2 * half):
        for sv in (-half, half):
            for sw in (-half, half):
                corners.append(end + sv * v + sw * w)
    verts = np.asarray(corners, dtype="<f4")
    faces = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ], dtype=np.uint32)
    return verts, faces


def _inset(a: np.ndarray, b: np.ndarray, inset: float) -> tuple[np.ndarray, np.ndarray]:
    d = b - a
    length = float(np.linalg.norm(d))
    if length <= 2 * inset + 0.01:
        return a, b
    u = d / length
    return a + u * inset, b - u * inset


def description() -> tuple[RobotDescription, dict[str, Mesh]]:
    """The arm under ``base_link``, with a coarse box per link (see the module's "Meshes")."""
    joints = _urdf_joints()
    children: dict[str, list[_UrdfJoint]] = {}
    for j in joints:
        children.setdefault(j.parent, []).append(j)
    by_name = {j.name: j for j in joints}
    tcp_in_flange = by_name["gripper_frame_joint"].origin[:3, 3]
    jaw = by_name[FINGER_JOINT]
    meshes: dict[str, Mesh] = {}
    links: list[LinkSpec] = []
    for link in [ROOT, *(j.child for j in joints if j.parent != j.child)]:
        if any(lk.name == link for lk in links):
            continue
        bones: list[Mesh] = []
        if link == FLANGE_LINK:  # the fixed jaw: from the flange to the TCP
            bones.append(_box(np.zeros(3), tcp_in_flange, JAW_HALF_WIDTH_M))
        elif link == jaw.child:  # the moving jaw: from its pivot to the TCP, in its own frame
            tip = np.linalg.inv(jaw.origin) @ np.array([*tcp_in_flange, 1.0])
            bones.append(_box(np.zeros(3), tip[:3], JAW_HALF_WIDTH_M))
        elif link != TCP_LINK:
            for child in children.get(link, []):
                a, b = _inset(np.zeros(3), child.origin[:3, 3], BONE_INSET_M)
                bones.append(_box(a, b, BONE_HALF_WIDTH_M))
        names = []
        for i, mesh in enumerate(bones):
            name = f"{link}_box{i}"
            meshes[name] = mesh
            names.append(name)
        links.append(LinkSpec(link, tuple(names)))
    specs = []
    for j in joints:
        if j.type == "fixed":
            specs.append(JointSpec(j.name, "fixed", j.parent, j.child, Y._flat(j.origin)))
        else:
            axis = np.asarray(j.axis, dtype=np.float64)
            specs.append(JointSpec(j.name, "revolute", j.parent, j.child, Y._flat(j.origin),
                                   axis=tuple(float(a) for a in axis / np.linalg.norm(axis)),
                                   limits=j.limits))
    return RobotDescription(root=ROOT, links=tuple(links), joints=tuple(specs)), meshes


def tcp_in_flange() -> np.ndarray:
    (j,) = [j for j in _urdf_joints() if j.name == "gripper_frame_joint"]
    return j.origin.copy()


def embodiment(sha256: str, *, q_min: Any, q_max: Any, q_home: Any,
               camera_sizes: dict[str, tuple[int, int]]) -> EmbodimentSpec:
    """One SO-101: five joints and a jaw gripper, an overview and a wrist camera.

    The action is RoboColosseum's 6-D SO-101 layout: the five joints, then the gripper.
    """
    arm = ArmSpec(
        name=ARM, joints=ARM_JOINTS, q_min=tuple(float(x) for x in q_min), q_max=tuple(float(x) for x in q_max),
        qd_max=QD_MAX, q_home=tuple(float(x) for x in q_home), base_link=ROOT, flange_link=FLANGE_LINK,
        kinematics=Kinematics("chain", sha256),
    )
    gripper = GripperSpec(
        kind="parallel_jaw", model="linear", stroke_m=STROKE_M, max_width_m=MAX_WIDTH_M,
        closed_empty=1.0, held_below=0.95, finger_joints=(FINGER_JOINT,),
        finger_open=(FINGER_OPEN_RAD,), finger_closed=(FINGER_CLOSED_RAD,),
    )
    hand = EndEffectorSpec(
        name=HAND, arm=ARM, ee_link=FLANGE_LINK, T_flange_ee=Y._flat(np.eye(4)),
        T_ee_tcp=Y._flat(tcp_in_flange()), gripper=gripper,
        # gripper_frame_link: +z points out of the gripper, the moving jaw swings along x.
        closing_axis="x", approach_axis="z",
    )
    cameras = tuple(
        CameraSpec(name, *camera_sizes.get(name, (640, 480)), mount=CAMERA_MOUNTS[name], depth=False,
                   role="scene" if name == OVERVIEW else "wrist")
        for name in CAMERAS
    )
    return EmbodimentSpec(
        name=NAME, arms=(arm,), end_effectors=(hand,), cameras=cameras,
        action=(ActionSegment("joint_pos_abs", ARM, 5), ActionSegment("gripper01", HAND, 1)),
        control_dt=CONTROL_DT, drive=DRIVE, workspace=WORKSPACE,
    )


@dataclass
class So101Robot:
    """One trial's declared SO-101: spec, description, meshes and its forward kinematics."""

    spec: EmbodimentSpec
    description: RobotDescription
    meshes: dict[str, Mesh]
    fk: Y.ChainFK
    depth: bool = False

    @classmethod
    def build(cls, *, q_min: Any, q_max: Any, q_home: Any, camera_sizes: dict[str, tuple[int, int]]) -> So101Robot:
        desc, meshes = description()
        spec = embodiment(description_sha256(desc, meshes), q_min=q_min, q_max=q_max, q_home=q_home,
                          camera_sizes=camera_sizes)
        return cls(spec, desc, meshes, Y.ChainFK(desc))


#: RoboColosseum's SO-101 labels, in the action's order.
LABELS: tuple[str, ...] = (*ARM_JOINTS, "gripper")


class So101Frames:
    """Our SO-101 observations as AMP link frames, and AMP's actions as ours.

    Ours: five joints in degrees, then the gripper 0 closed .. 100 open. AMP's: radians and
    0 open .. 1 closed.
    """

    def __init__(self, robot: So101Robot, low: np.ndarray, high: np.ndarray, *, task: str) -> None:
        self.robot = robot
        self.low, self.high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
        self.task = task

    @staticmethod
    def q(state: np.ndarray) -> np.ndarray:
        return np.radians(np.asarray(state, dtype=np.float64)[:5])

    def pack(self, observation: Any, *, episode: int, step: int, instruction: str) -> tuple[dict, dict, dict]:
        state = np.asarray(observation.state["joint_pos"], dtype=np.float64)
        q = self.q(state)
        opening = float(np.clip(state[5] / 100.0, 0.0, 1.0))
        values = {name: float(v) for name, v in zip(ARM_JOINTS, q)}
        values[FINGER_JOINT] = FINGER_CLOSED_RAD + opening * (FINGER_OPEN_RAD - FINGER_CLOSED_RAD)
        T = self.robot.fk.poses(values)[FLANGE_LINK]
        cameras = {}
        for name in CAMERAS:
            rgb = np.asarray(observation.images[name])
            h, w = rgb.shape[:2]
            # No calibration on the contract tier: AMP's frame format still needs a camera model.
            cameras[name] = (Y.CameraModel(name, w, h, Y.nominal_intrinsics(w, h), np.eye(4)), rgb, None)
        return Y.pack_observation(
            episode=episode, step=step, control_dt=CONTROL_DT, max_steps=None, instruction=instruction,
            task=self.task, q=q, cameras=cameras, depth_stride=1, gt=None,
            ee={HAND: (T[:3, 3].copy(), Y.quat_wxyz(T[:3, :3]))}, grippers={HAND: 1.0 - opening},
        )

    def action(self, amp_action: np.ndarray) -> np.ndarray:
        a = np.asarray(amp_action, dtype=np.float64).reshape(-1)
        out = np.concatenate([np.degrees(a[:5]), [100.0 * (1.0 - float(np.clip(a[5], 0.0, 1.0)))]])
        return np.clip(out, self.low, self.high)
