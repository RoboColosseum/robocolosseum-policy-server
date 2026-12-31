"""Macrocosm on a bimanual YAM: a hosted world-model policy reached over HTTPS (model-serving-v1).

The model sees the three cameras with each camera's pose in a shared world frame and predicts, per arm,
the wrist camera's relative trajectory and the gripper's physical width for the next 32 steps at 15 Hz.
Each infer() call:

1. FK on the vendored station kinematics (macrocosm_yam_station.xml) gives each tool and wrist camera.
2. The rig frame (Magic_Arc bimanual_yam_setup: origin at the extrusion centre at table height, x right,
   y forward, z up) places both arm bases and the head camera; images go uncompressed at 480x640.
3. One POST /infer_batch; the camera trajectories become tool targets in each arm's base frame, as in
   the service's reference conversion, then damped least-squares IK turns them into joints.
4. The 15 Hz targets are interpolated to the 30 Hz Client rate. Grippers follow the model's gripper command
   curve, Client convention 1 = open.

The endpoint and model identity come from the station's runtime config.

The model token comes from the key server (provider macrocosm-yam), else MACROCOSM_TOKEN.
"""
from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import os
import pathlib
import ssl
from urllib.parse import urlsplit

import numpy as np

from .base import LocalModel, ModelServiceError
from .. import colosseum_pb2 as pb
from ..model_adapters.bounds import check_bounds
from ..model_adapters.observation import _rgb, _state

ARMS = ("left", "right")
CAMERAS = {"head_main_camera": "head_image", "left_main_camera": "left_image", "right_main_camera": "right_image"}
GEOMETRY = (480, 640)
HORIZON = 32
MODEL_HZ = 15
FULL_OPEN_M = 0.095  # physical full opening per arm, metres
DEADZONE, KNEE = 0.2, 0.9  # the model's YAM gripper command curve
MAX_BYTES = 64 << 20  # the service caps request and response bodies
XML = pathlib.Path(__file__).with_name("macrocosm_yam_station.xml")
_BASE_R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # each arm faces rig +y
DEFAULT_BASE_XYZ = {"left": (-0.25, -0.03, 0.0), "right": (0.25, -0.03, 0.0)}
# bimanual_yam_setup T_cam_to_coord3, its camera frame remapped to ROS optical (x right, y down, z forward).
DEFAULT_HEAD = [[1, 0, 0, 0.0001], [0, -0.933580426, 0.358367950, 0.020719083],
                [0, -0.358367950, -0.933580426, 0.884339448], [0, 0, 0, 1]]


def local_key() -> str | None:
    """The token this workstation keeps, for when the key server has none or cannot be reached."""
    return os.environ.get("MACROCOSM_TOKEN") or None


def create_backend(options):
    return MacrocosmBackend(options)


def _pose(rotation, xyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, xyz
    return T


def _quat_to_mat(wxyz) -> np.ndarray:
    import mujoco
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(wxyz, dtype=np.float64) / np.linalg.norm(wxyz))
    return out.reshape(3, 3)


def keyed_seed(base: int, stream: str, draw: int) -> int:
    """The model's native per-query seed for an episode stream and its zero-based query counter."""
    key = int.from_bytes(hashlib.sha256(stream.encode()).digest()[:8], "big")
    return int(np.random.SeedSequence([base, key, draw]).generate_state(1, dtype=np.uint32)[0]) & 0x7FFFFFFF


def gripper_command(widths_m: np.ndarray) -> np.ndarray:
    """Predicted physical widths -> Client gripper targets (0 closed, 1 open) on the model's command curve."""
    fraction = np.clip(np.asarray(widths_m, dtype=np.float64) / FULL_OPEN_M, 0, 1)
    return np.where(fraction >= KNEE, fraction, np.clip((fraction - DEADZONE) * KNEE / (KNEE - DEADZONE), 0, None))


class Station:
    """FK and IK for both arms on the kinematics-only station model; joints in Client order (left 6, right 6)."""

    def __init__(self, base_xyz=None):
        import mujoco
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.low, self.high = self.model.jnt_range[:, 0].copy(), self.model.jnt_range[:, 1].copy()
        base_xyz = {**DEFAULT_BASE_XYZ, **(base_xyz or {})}
        self.rig_T_base = {arm: _pose(_BASE_R, base_xyz[arm]) for arm in ARMS}

    def _frames(self, q):
        self.data.qpos[:] = q
        self.mujoco.mj_kinematics(self.model, self.data)
        frame = lambda x: _pose(np.asarray(x.xmat).reshape(3, 3), x.xpos)
        bases = {arm: frame(self.data.body(f"{arm}_base")) for arm in ARMS}
        tools = {arm: np.linalg.inv(bases[arm]) @ frame(self.data.site(f"tcp_{arm}")) for arm in ARMS}
        cameras = {arm: np.linalg.inv(bases[arm]) @ frame(self.data.body(f"{arm}_camera")) for arm in ARMS}
        return tools, cameras  # in each arm's base frame

    def poses(self, q):
        """Rig-frame tools and wrist cameras for measured joints."""
        tools, cameras = self._frames(q)
        return ({arm: self.rig_T_base[arm] @ tools[arm] for arm in ARMS},
                {arm: self.rig_T_base[arm] @ cameras[arm] for arm in ARMS})

    def ik(self, targets: dict, q0: np.ndarray, iterations=100, damping=1e-2, tol=(2e-3, 2e-2), accept=(1.5e-2, 0.1)):
        """Joints reaching each arm's base-frame tool target, from q0. A target just past a joint limit gets the
        nearest pose within the limits when that is inside `accept` (m, rad); None when an arm is farther off."""
        mj, q = self.mujoco, np.array(q0, dtype=np.float64)
        jac = np.zeros((6, self.model.nv))
        for arm_index, arm in enumerate(ARMS):
            cols = slice(6 * arm_index, 6 * arm_index + 6)
            site = self.model.site(f"tcp_{arm}").id
            base = None
            for iteration in range(iterations + 1):
                self.data.qpos[:] = q
                mj.mj_kinematics(self.model, self.data)
                mj.mj_comPos(self.model, self.data)
                if base is None:
                    b = self.data.body(f"{arm}_base")
                    base = _pose(np.asarray(b.xmat).reshape(3, 3), b.xpos)
                    goal = base @ targets[arm]
                R = np.asarray(self.data.site_xmat[site]).reshape(3, 3)
                err = np.r_[goal[:3, 3] - self.data.site_xpos[site],
                            0.5 * sum(np.cross(R[:, i], goal[:3, i]) for i in range(3))]
                if np.linalg.norm(err[:3]) < tol[0] and np.linalg.norm(err[3:]) < tol[1]:
                    break
                if iteration == iterations:
                    if np.linalg.norm(err[:3]) < accept[0] and np.linalg.norm(err[3:]) < accept[1]:
                        break
                    return None
                mj.mj_jacSite(self.model, self.data, jac[:3], jac[3:], site)
                J = jac[:, cols]
                q[cols] += J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
                q[cols] = np.clip(q[cols], self.low[cols], self.high[cols])
        return q


class MacrocosmBackend:
    """One trial's Macrocosm session: the service identity, the key and the query counter."""

    def __init__(self, options):
        self.options = dict(options)
        self.endpoint = str(self.options.get("endpoint", "")).rstrip("/")
        parts = urlsplit(self.endpoint)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("macrocosm backend requires an HTTPS endpoint without credentials")
        self.identity = self.options.get("identity")
        if not isinstance(self.identity, str) or not self.identity:
            raise ValueError("macrocosm backend requires the model identity the service reports")
        self.timeout_s = float(self.options.get("timeout_s", 120))
        self.max_joint_step = float(self.options.get("max_joint_step", 0.3))  # rad per 15 Hz step
        self.head = np.asarray(self.options.get("head_camera_pose", DEFAULT_HEAD), dtype=np.float64)
        if self.head.shape != (4, 4):
            raise ValueError("macrocosm head_camera_pose must be a 4x4 matrix")
        self.station = Station(self.options.get("arm_base_xyz"))
        self.key = self.meter = self.description = None
        self.run_id, self.draw = "", 0

    # ------------------------------------------------------------------ transport
    def _http(self, method: str, path: str, body: bytes | None = None, headers=None) -> tuple[int, bytes]:
        parts = urlsplit(self.endpoint)
        connection = http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=self.timeout_s,
                                                 context=ssl.create_default_context())
        try:
            connection.request(method, parts.path + path, body=body,
                               headers={"Authorization": f"Bearer {self.key}", **(headers or {})})
            response = connection.getresponse()
            data = response.read(MAX_BYTES + 1)  # redirects are never followed
            if len(data) > MAX_BYTES:
                raise ModelServiceError("MACROCOSM_BAD_REPLY", "Macrocosm reply is too large")
            return response.status, data
        finally:
            connection.close()

    def _check(self, status: int, data: bytes) -> None:
        if status in (401, 403, 429) and self.meter is not None:
            self.meter.refused(status, {"error": {"code": status}})
        if status == 401:
            raise ModelServiceError("MACROCOSM_UNAUTHORIZED", "Macrocosm rejected the model token")
        if status == 409:
            self.description = None  # the service restarted: describe it again before the next query
            raise ModelServiceError("MACROCOSM_RESTARTED", "Macrocosm service instance changed; take a fresh observation")
        if status != 200:
            raise ModelServiceError("MACROCOSM_HTTP_ERROR", f"Macrocosm answered HTTP {status}", data[:200].decode("utf-8", "replace"))

    def _describe(self) -> dict:
        status, data = self._http("GET", "/describe")
        self._check(status, data)
        description = json.loads(data)
        meta = description.get("metadata", {})
        if (description.get("protocol") != "model-serving-v1" or description.get("model") != self.identity
                or description.get("ready") is not True or meta.get("action_horizon") != HORIZON
                or set(meta.get("views", [])) != set(CAMERAS) or list(GEOMETRY) not in meta.get("geometry", [])
                or meta.get("action_fps") != MODEL_HZ):
            raise ModelServiceError("MACROCOSM_WRONG_SERVICE", "Macrocosm endpoint is not the expected YAM service")
        return description

    # ------------------------------------------------------------------ session
    async def start_session(self, model: LocalModel, request) -> None:
        if model.action_space != "joint_position" or model.action_dim != 14 or model.control_hz != 2 * MODEL_HZ:
            raise ValueError("macrocosm backend requires 14-D YAM joint_position at 30 Hz")
        if model.max_horizon < 2 * HORIZON:
            raise ValueError(f"macrocosm backend requires max_horizon of at least {2 * HORIZON}")
        self.key = request.get("api_key") or local_key()
        if not self.key:
            raise ValueError("No Macrocosm model token: add macrocosm-yam on the key server or set MACROCOSM_TOKEN")
        self.run_id, self.draw, self.meter = str(request.get("run_id", "")), 0, None
        self.description = await asyncio.to_thread(self._describe)

    def attach_usage(self, meter) -> bool:
        """Report a refused token to the key server; the replies carry no token usage."""
        self.meter = meter
        return True

    async def end_session(self) -> None:
        self.key = self.description = None

    # ------------------------------------------------------------------ inference
    def _observation(self, observation: pb.Observation):
        if not observation.instruction.strip():
            raise ValueError("observation instruction is empty")
        images = {image.sensor_id: image for image in observation.sensors}
        joints = _state(observation, "joint_position", (12,)).astype(np.float64)
        grippers = _state(observation, "gripper_position", (2,)).astype(np.float64)
        check_bounds(grippers, 0, 1, ("left_gripper", "right_gripper"), "YAM grippers must be in [0, 1]")
        tools, cameras = self.station.poses(joints)
        request = {"head_main_camera_start_pose_se3": self.head.astype(np.float32)}
        for view, sensor in CAMERAS.items():
            rgb = _rgb(images.get(sensor), sensor)
            if rgb.shape != (*GEOMETRY, 3):
                raise ValueError(f"Macrocosm needs {GEOMETRY[1]}x{GEOMETRY[0]} RGB from {sensor}")
            request[view + "_rgb"] = np.ascontiguousarray(rgb, dtype=np.uint8)[None]
        for index, arm in enumerate(ARMS):
            request[f"{arm}_main_camera_start_pose_se3"] = cameras[arm].astype(np.float32)
            request[f"{arm}_main_camera_trajectory_xyz_wxyz"] = np.array([[0, 0, 0, 1, 0, 0, 0]], np.float32)
            request[f"{arm}_gripper_width_m"] = np.array([[FULL_OPEN_M * grippers[index]]], np.float32)
        meta = self.description["metadata"]
        request.update(caption=observation.instruction, action_fps=meta["action_fps"], video_fps=meta["video_fps"],
                       seed=keyed_seed(int(self.options.get("seed", 0)), self.run_id, self.draw))
        return request, joints, grippers, tools, cameras

    def _query(self, request: dict) -> dict:
        import msgpack
        import msgpack_numpy
        if self.description is None:
            self.description = self._describe()
        body = msgpack.packb([request], default=msgpack_numpy.encode, use_bin_type=True)
        status, data = self._http("POST", "/infer_batch", body, {
            "Content-Type": "application/x-msgpack", "X-Policy-Incarnation": self.description["server_instance_id"]})
        self._check(status, data)
        replies = msgpack.unpackb(data, object_hook=msgpack_numpy.decode, raw=False)
        if not isinstance(replies, list) or len(replies) != 1 or not isinstance(replies[0], dict):
            raise ModelServiceError("MACROCOSM_BAD_REPLY", "Macrocosm reply is not one prediction")
        return replies[0]

    def _targets(self, prediction, tools, cameras) -> dict:
        """Per-arm (HORIZON, 4, 4) tool targets in that arm's base frame, and (HORIZON,) widths."""
        out = {}
        for arm in ARMS:
            trajectory = np.asarray(prediction.get(f"{arm}_main_camera_trajectory_xyz_wxyz"), dtype=np.float64)
            widths = np.asarray(prediction.get(f"{arm}_gripper_width_m"), dtype=np.float64)
            if (trajectory.shape != (HORIZON, 7) or widths.shape != (HORIZON, 1) or not np.isfinite(trajectory).all()
                    or not np.isfinite(widths).all()
                    or not np.allclose(np.linalg.norm(trajectory[:, 3:], axis=1), 1, atol=1e-3)):
                raise ModelServiceError("MACROCOSM_BAD_REPLY", "Macrocosm prediction has the wrong shape or values")
            camera, tool = cameras[arm], tools[arm]
            base_inv = np.linalg.inv(self.station.rig_T_base[arm])
            poses = np.stack([base_inv @ camera @ _pose(_quat_to_mat(row[3:]), row[:3]) @ np.linalg.inv(camera) @ tool
                              for row in trajectory])
            out[arm] = (poses, widths[:, 0])
        return out

    def _joint_chunk(self, targets, joints, grippers) -> np.ndarray:
        """(rows, 14) Client targets at 30 Hz; stops early where IK fails or a joint would jump."""
        rows, q = [], joints
        previous = np.r_[joints[:6], grippers[0], joints[6:], grippers[1]]
        for step in range(HORIZON):
            solved = self.station.ik({arm: targets[arm][0][step] for arm in ARMS}, q)
            if solved is None or np.abs(solved - q).max() > self.max_joint_step:
                break
            q = solved
            grip = [float(gripper_command(targets[arm][1][step])) for arm in ARMS]
            target = np.r_[q[:6], grip[0], q[6:], grip[1]]
            rows += [(previous + target) / 2, target]
            previous = target
        if not rows:
            raise ModelServiceError("MACROCOSM_UNREACHABLE", "Macrocosm's first target is out of reach for the arms")
        return np.asarray(rows, dtype=np.float64)

    async def infer(self, model: LocalModel, observation: pb.Observation) -> np.ndarray:
        request, joints, grippers, tools, cameras = self._observation(observation)
        prediction = await asyncio.to_thread(self._query, request)
        self.draw += 1
        targets = self._targets(prediction, tools, cameras)
        return await asyncio.to_thread(self._joint_chunk, targets, joints, grippers)
