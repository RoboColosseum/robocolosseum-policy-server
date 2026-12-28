"""Dream Labs backend: a Dream model on a bimanual YAM, a bimanual SO-ARM101, a single SO-ARM101 or a Franka (DROID)
through the public `dreamlabs-client` library.

How a trial runs:
- start_session() opens one model session; end_session() closes it.
- The first infer() holds the arms still for under 8 s while it asks the model again, so the first rows the arms run
  already follow the plan of the model's server-side task planner, whose first plan takes 3.5 to 6.5 s.
- Every infer() sends the Client's observation and returns the targets for its next `rows_per_call` loop steps.
  The model's rows are played at `plan_hz`, the rate Dream Labs' own YAM stations play them at, whatever the
  Client's rate: each target is interpolated between the rows due at that step.
- The dream client keeps the model's frame window (9 frames at 5 fps) and fetches the next chunk in the background
  while the arms play the current one, so a call waits on the network only when the next chunk has not landed yet.

On a bimanual SO-ARM101 (`robot_type: bi_so101`) the model, which was trained on YAM arms, answers each hand's pose,
and the dream client turns the poses into the arms' joints with Dream's own IK for its SO-101 station arm
(`so101_faas`): `_So101Wire` converts the Client's LeRobot degrees and 0-100 grippers to that arm's radians and
0-1 grips and back. That IK ships in the `dreamlabs` library (Python 3.11 or newer), not in `dreamlabs-client`.

On a Franka (`robot_type: franka`, DROID setup) the same client IK runs on Dream's bundled `franka_right.urdf`
(`fr3_link0` to `fr3_hand`, -45 deg coupler included) with the TCP 0.165 m down the flange's Z, at the closed
Robotiq 2F-85 fingertips: `_FrankaWire` sends the arm as Dream's right arm (left arm parked at DROID's rest pose,
left wrist camera black) and turns Dream's 0-1 open grip into DROID's 1-closed command through a 0.36 / 0.52
hysteresis, because DROID's `execute()` snaps the grip at 0.5 and Dream's ~0.43 pre-grasp would close it in mid-air.
From Dream Labs' fix of 19 Dec 2026 (`franka_droid_dreamlabs_fix.py`, Option A); needs `dreamlabs` 1.0.67 or newer.

On a single SO-ARM101 (`robot_type: so101`) the wire is `_SingleArmSo101Wire` (`dreamlabs_so101`): the arm drives the
right side of a one-arm arm file built from Dream's `so101_faas_right.urdf`, the left side is parked, and the plan
plays at 30 Hz (`plan_hz`) with no planner hold.

On SO-ARM101 arms, single or a pair, each arm's targets are limited on their way to the Client (docs/so101.md):
- no joint target moves more than `max_step_deg` in one Client step (`limit_steps`), the arm's joints slowed
  together so its hand keeps its direction; its gripper is not limited;
- a plan that starts more than `max_step_deg` from the arm's last command is eased in over at least 16 rows
  (`blend_chunk`): when the arm trails its command, Dream starts the next plan from where the arm was;
- no joint target leads its measured joint by more than `max_lead_deg` (`cap_lead`), so a blocked arm does not
  spring after a target that kept moving.
`raw_log_dir` writes the model's answers as they came, one JSON line per reply. The YAM has none of these.

The API key comes from the key server when one is configured. Otherwise the dream client reads it itself, from
`DREAM_API_KEY` or `~/.dreamlabs/credentials`.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import datetime
import http.client
import importlib.util
import json
import math
import pathlib
import ssl
import threading
import time

import numpy as np

from .base import LocalModel
from .. import colosseum_pb2 as pb
from ..model_adapters.bounds import check_bounds
from ..model_adapters.observation import _rgb, _state
from ..model_adapters.robots import canonical_robot
from .dreamlabs_so101 import _SingleArmSo101Wire

# Fixed by the model's inputs: frames are center-cropped to 16:9, never squished, then sized to FRAME_SIZE.
FRAME_SIZE = (640, 360)
JPEG_QUALITY = 85
CAMERAS = {"head_image": "top", "left_image": "left", "right_image": "right"}
# Fixed by the model's YAM wire: a YAM, joint targets, grippers 0 closed to 1 open.
YAM = {"robot.arm": "yam", "robot.exec_head": "joint", "robot.max_joint_vel_rad_s": 0.0, "robot.gripper_open": 1.0}

# Fixed by Dream's SO-101 station wire (dream.client_ik, arm `so101_faas`): each arm's five joints in its URDF's
# radians, then its grip from 0 closed to 1 open; the model reads the hand poses the client computes from them, and
# the wrist cameras by role. The body's state and action are the Client's 12 values, left arm first.
SO101_IK = {"arm": "so101_faas", "head": "eef"}
SO101_CAMERAS = {"head_image": "overhead", "left_image": "wrist_l", "right_image": "wrist_r"}
SO101_BODY = {
    "state": {"left_arm": [0, 5], "left_gripper": [5, 6], "right_arm": [6, 11], "right_gripper": [11, 12]},
    "action": {"left_arm": [0, 5], "left_gripper": [5, 6], "right_arm": [6, 11], "right_gripper": [11, 12]},
    "video": {role: f"observation.images.{role}" for role in SO101_CAMERAS.values()},
    "head_camera": "overhead",
}
SO101_JOINTS = 5
SO101_GRIPPER_OPEN = 100.0
# Fixed by Dream Labs' Franka DROID wire (franka_droid_dreamlabs_fix.py, 19 Dec 2026): the Franka is Dream's right arm.
FRANKA_JOINTS = 7
FRANKA_REST_RAD = (0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854)  # DROID home; also the parked left arm
FRANKA_TCP_OFFSET_M = 0.165  # closed Robotiq 2F-85 fingertips along the flange's +Z; check with `dreamcli tcp`
# Dream grip (0 closed, 1 open) to DROID's binary command (1 closed): close below, open above, else keep.
FRANKA_GRIP_CLOSE_BELOW = 0.36
FRANKA_GRIP_OPEN_ABOVE = 0.52
FRANKA_BODY = {
    "state": {"left_arm": [0, 7], "left_gripper": [7, 8], "right_arm": [8, 15], "right_gripper": [15, 16]},
    "action": {"left_arm": [0, 7], "left_gripper": [7, 8], "right_arm": [8, 15], "right_gripper": [15, 16]},
    "video": {role: f"observation.images.{role}" for role in ("overhead", "wrist_l", "wrist_r")},
    "head_camera": "overhead",
}
# Per-robot playback defaults that differ from the YAM ones: Dream Labs found hold_asks=3 stalls Franka chunks
# 4.5-9 s, so the Franka plays at 20 Hz with no hold and lets the dream client prefetch.
# A single SO-ARM101 plays the plan at 30 Hz and skips the planner hold (dreamlabs_so101).
ROBOT_DEFAULTS = {"franka": {"hold_asks": 0, "plan_hz": 20}, "so101": {"hold_asks": 0, "plan_hz": 30}}
IK_WAIT_S = 60.0
ROBOTS = ("yam", "bi_so101", "franka", "so101")
# The robots whose targets are limited (MAX_STEP_DEG, MAX_LEAD_DEG) and whose replies raw_log_dir logs.
SO101_ROBOTS = ("so101", "bi_so101")

# Defaults of the backend options of the same name in lower case (configs/local-runtime-yam-dreamlabs.yaml.example).
# Model rows per second, as Dream Labs' YAM stations play them, ramping linearly from one row to the next.
PLAN_HZ = 20
# Targets per call: at 30 Hz, one observation every 0.1 s, twice the model's 5 fps frame window.
ROWS_PER_CALL = 3
# The dream client paces from its last 5 round trips and a session's first is slow, so until 5 replies are in, the
# next chunk is asked for as each lands, at most once per WARMUP_GAP_S: the API allows one request per 0.7 s.
WARMUP_REPLIES = 5
WARMUP_GAP_S = 1.0
# The task planner's first plan lands 3.5 to 6.5 s into a session and no reply says when, so a trial's first call
# asks HOLD_ASKS more times, HOLD_PERIOD_S apart, the arms still, and plays the reply asked for 7.2 s after the first.
HOLD_ASKS = 3
HOLD_PERIOD_S = 2.4
# Additional attempts per error family; the caller's inference deadline bounds the whole recovery.
RETRY_DELAYS_S = (0.5, 1.0, 2.0)
# SO-ARM101 arms only. The most a joint target moves in one Client step, degrees: 4 at 30 Hz is 120 degrees a second.
# 0 turns off this limit and the easing between plans.
MAX_STEP_DEG = 4.0
# A plan that starts more than max_step_deg from the last command is eased in over at least this many of its rows.
BLEND_ROWS = 16
# SO-ARM101 arms only. The most a joint target leads the measured joint, degrees; 0 turns it off.
MAX_LEAD_DEG = 20.0


def _transient_transport_error(error: BaseException) -> bool:
    """Retry dropped TLS/socket connections, not malformed replies or certificate errors."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (ssl.SSLEOFError, ssl.SSLZeroReturnError,
                              ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected)):
            return True
        error = error.__cause__ or error.__context__
    return False


def _dream_ik_installed() -> bool:
    """Whether Dream's IK, which the dream client needs to run a YAM-trained model on another arm, is installed."""
    return importlib.util.find_spec("dream_ik") is not None


def create_backend(options):
    """Return the backend for the `dreamlabs` entry point."""
    return DreamLabsBackend(options)


def _jpeg(rgb: np.ndarray) -> str:
    """Return an RGB frame center-cropped to 16:9 and sized to FRAME_SIZE, as base64 JPEG."""
    import cv2

    height, width = rgb.shape[:2]
    crop_h, crop_w = min(height, round(width * 9 / 16)), min(width, round(height * 16 / 9))
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    frame = rgb[top:top + crop_h, left:left + crop_w]
    if (crop_w, crop_h) != FRAME_SIZE:
        frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    # The model decodes with OpenCV, which reads BGR.
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def _model_inputs(observation: pb.Observation):
    """Return the model's frames and state for a Client observation; raise ValueError on a malformed one."""
    if not observation.instruction.strip():
        raise ValueError("observation instruction is empty")
    images = {image.sensor_id: image for image in observation.sensors}
    if len(images) != len(observation.sensors):
        raise ValueError("Duplicate camera sensor IDs")
    joints = _state(observation, "joint_position", (12,))  # left 6, right 6
    grippers = _state(observation, "gripper_position", (2,))  # left, right
    check_bounds(grippers, 0, 1, ("left_gripper", "right_gripper"), "YAM grippers must be in [0, 1]")
    frames = {f"image_window.{camera}": _jpeg(_rgb(images.get(source), source)) for source, camera in CAMERAS.items()}
    state = {"prompt": observation.instruction, **YAM,
             "state.arm_l.joint_pos": joints[:6].tolist(), "state.arm_l.gripper_pos": grippers[:1].tolist(),
             "state.arm_r.joint_pos": joints[6:].tolist(), "state.arm_r.gripper_pos": grippers[1:].tolist()}
    return frames, state


def _arm_joints(action_dim: int) -> list[np.ndarray]:
    """Each SO-ARM101 arm's joint columns in a Client action: per arm, its five joints, then its gripper."""
    width = SO101_JOINTS + 1
    return [np.arange(arm * width, arm * width + SO101_JOINTS) for arm in range(action_dim // width)]


def limit_steps(targets: np.ndarray, previous: np.ndarray, arms, max_step: float) -> tuple[np.ndarray, int]:
    """Return the targets with no joint moving more than max_step from the target before, and how many were cut.

    `previous` is the target before the first. An arm whose largest joint step is over the limit has all its joint
    steps scaled down together, so its hand keeps its direction; grippers, and the other arm, keep their targets.
    """
    out = np.array(targets, dtype=np.float64)
    before = np.asarray(previous, dtype=np.float64)
    shortened = 0
    for row in out:
        cut = False
        for joints in arms:
            step = row[joints] - before[joints]
            largest = np.abs(step).max()
            if largest > max_step:
                row[joints] = before[joints] + step * (max_step / largest)
                cut = True
        shortened += cut
        before = row
    return out.astype(np.float32), shortened


def blend_chunk(chunk: np.ndarray, start_row: float, last: np.ndarray, arms, max_step: float,
                min_rows: int = BLEND_ROWS) -> tuple[np.ndarray, bool]:
    """Return a new chunk eased in from the last command, and whether any arm was eased.

    `start_row` is the (fractional) row the arms take the chunk over at. An arm whose joints there are more than
    max_step from `last` gets that gap added back and faded out linearly over at least min_rows rows, more when the
    gap is over min_rows steps of max_step, so the arm meets no jump. Grippers are not eased.
    """
    out = np.array(chunk, dtype=np.float64)
    below = int(math.floor(start_row))
    above = min(below + 1, len(out) - 1)
    start = out[below] + (start_row - below) * (out[above] - out[below])
    after = np.arange(len(out)) - start_row  # rows since the takeover
    eased = False
    for joints in arms:
        gap = np.asarray(last, dtype=np.float64)[joints] - start[joints]
        largest = np.abs(gap).max()
        if largest <= max_step:
            continue
        rows = max(min_rows, math.ceil(largest / max_step))
        fade = np.clip(1 - after / rows, 0, None)  # 1 at the takeover row, 0 from `rows` rows after it
        out[:, joints] += fade[:, None] * gap
        eased = True
    return out.astype(np.float32), eased


def cap_lead(targets: np.ndarray, measured: np.ndarray, arms, max_lead: float) -> np.ndarray:
    """Return the targets with no joint more than max_lead from its measured angle; grippers are not capped."""
    out = np.array(targets, dtype=np.float32)
    joints = np.concatenate(arms)
    out[:, joints] = np.clip(out[:, joints], measured[joints] - max_lead, measured[joints] + max_lead)
    return out


def _degrees_option(options, name: str, default: float) -> float:
    """A limit option in degrees: a finite number, 0 or more."""
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a number of degrees, 0 or more, got {value!r}")
    return float(value)


def _chunk_from_reply(reply) -> np.ndarray:
    """Return a get_action() reply as one (H, 14) chunk in Client order; raise ValueError on a malformed one."""
    left, right = np.asarray(reply["q_l_chunk"], np.float32), np.asarray(reply["q_r_chunk"], np.float32)
    if left.ndim != 2 or left.shape != right.shape or left.shape[1] != 7 or not len(left):
        raise ValueError(f"dream returned chunks of shapes {left.shape} and {right.shape}, not matching (H, 7)")
    chunk = np.concatenate([left, right], axis=1)  # left 6, left gripper, right 6, right gripper
    if not np.isfinite(chunk).all():
        raise ValueError("dream returned non-finite actions")
    chunk[:, [6, 13]] = np.clip(chunk[:, [6, 13]], 0, 1)  # gripper rows can pass [0, 1] by a hair
    return chunk


class _So101Wire:
    """The map between the Client's bimanual SO-ARM101 contract and Dream's SO-101 station wire.

    Client: `joint_position` is 10 LeRobot calibrated degrees (left shoulder_pan, shoulder_lift, elbow_flex,
    wrist_flex, wrist_roll, then the right arm's), `gripper_position` is (left, right) from 0 closed to 100 open, and
    an action is (left 5 joints, left gripper, right 5 joints, right gripper) in the same units.
    Dream (`so101_faas`): per side 5 joints in the arm URDF's radians, then the grip from 0 closed to 1 open.

    radians = sign * (degrees - zero), per joint; `joint_sign` (each 1 or -1) and `joint_zero_deg` (degrees) are
    backend options of 10 values each, left arm first, defaulting to 1 and 0: LeRobot's calibrated zero taken as the
    URDF's zero. That default is unverified on a real rig; set both from a check of the arms against Dream's model.
    """

    def __init__(self, options):
        self.sign = self._vector(options, "joint_sign", 1.0)
        if not np.isin(self.sign, (-1.0, 1.0)).all():
            raise ValueError("joint_sign values must each be 1 or -1")
        self.zero = self._vector(options, "joint_zero_deg", 0.0)

    @staticmethod
    def _vector(options, name, default):
        value = np.asarray(options.get(name, [default] * 2 * SO101_JOINTS), dtype=np.float64)
        if value.shape != (2 * SO101_JOINTS,) or not np.isfinite(value).all():
            raise ValueError(f"{name} must contain {2 * SO101_JOINTS} finite numbers, left arm first")
        return value

    def inputs(self, observation: pb.Observation):
        """Return the model's frames and state for a Client observation; raise ValueError on a malformed one."""
        if not observation.instruction.strip():
            raise ValueError("observation instruction is empty")
        images = {image.sensor_id: image for image in observation.sensors}
        if len(images) != len(observation.sensors):
            raise ValueError("Duplicate camera sensor IDs")
        joints = _state(observation, "joint_position", (2 * SO101_JOINTS,)).astype(np.float64)  # left 5, right 5
        grippers = _state(observation, "gripper_position", (2,)).astype(np.float64)  # left, right
        check_bounds(grippers, 0, SO101_GRIPPER_OPEN, ("left_gripper", "right_gripper"),
                     "SO101 grippers must be in [0, 100]")
        radians = np.radians(self.sign * (joints - self.zero))
        grips = grippers / SO101_GRIPPER_OPEN
        frames = {f"video.{role}": _jpeg(_rgb(images.get(source), source)) for source, role in SO101_CAMERAS.items()}
        state = {"prompt": observation.instruction,
                 "state.left_arm": radians[:SO101_JOINTS].tolist(), "state.left_grip": grips[:1].tolist(),
                 "state.right_arm": radians[SO101_JOINTS:].tolist(), "state.right_grip": grips[1:].tolist()}
        return frames, state

    def chunk(self, reply) -> np.ndarray:
        """Return a get_action() reply as one (H, 12) chunk in Client order and units; raise ValueError if malformed."""
        width = SO101_JOINTS + 1
        left, right = np.asarray(reply["q_l_chunk"], np.float64), np.asarray(reply["q_r_chunk"], np.float64)
        if left.ndim != 2 or left.shape != right.shape or left.shape[1] != width or not len(left):
            raise ValueError(f"dream returned chunks of shapes {left.shape} and {right.shape}, "
                             f"not matching (H, {width})")
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            raise ValueError("dream returned non-finite actions")
        radians = np.concatenate([left[:, :SO101_JOINTS], right[:, :SO101_JOINTS]], axis=1)
        degrees = self.sign * np.degrees(radians) + self.zero
        # Grip rows can pass [0, 1] by a hair.
        grips = np.clip(np.stack([left[:, SO101_JOINTS], right[:, SO101_JOINTS]], axis=1), 0, 1) * SO101_GRIPPER_OPEN
        return np.concatenate([degrees[:, :SO101_JOINTS], grips[:, :1],
                               degrees[:, SO101_JOINTS:], grips[:, 1:]], axis=1).astype(np.float32)

    def commanded(self, target: np.ndarray):
        """Return the Client's last commanded 12-D target as the dream client's `commanded` rows."""
        target = np.asarray(target, np.float64)
        degrees = np.concatenate([target[:SO101_JOINTS], target[SO101_JOINTS + 1:2 * SO101_JOINTS + 1]])
        radians = np.radians(self.sign * (degrees - self.zero))
        grips = target[[SO101_JOINTS, 2 * SO101_JOINTS + 1]] / SO101_GRIPPER_OPEN
        return {"q_l_chunk": [*radians[:SO101_JOINTS].tolist(), float(grips[0])],
                "q_r_chunk": [*radians[SO101_JOINTS:].tolist(), float(grips[1])]}


def _franka_arm_file(tcp_offset_m: float) -> str:
    """Write the dream client's arm file for the Franka (Dream's bundled URDF) and return its path."""
    import json
    import tempfile
    from pathlib import Path

    from dream_ik.specs import ASSETS

    urdf = Path(ASSETS) / "franka_right.urdf"
    if not urdf.is_file():
        raise FileNotFoundError(f"{urdf} not found; the Franka needs dreamlabs 1.0.67 or newer")
    spec = {"urdf": str(urdf), "base": "fr3_link0", "flange": "fr3_hand", "tcp": [0.0, 0.0, float(tcp_offset_m)],
            "approach": [0.0, 0.0, 1.0], "jaw": [0.0, -1.0, 0.0], "rest": list(FRANKA_REST_RAD)}
    path = Path(tempfile.gettempdir()) / f"franka_droid_dreamlabs_{tcp_offset_m:g}.json"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return str(path)


def _franka_grip(dream_grip: float, closed: bool) -> float:
    """Return DROID's grip command (1 closed, 0 open) for Dream's grip (0 closed, 1 open), with hysteresis."""
    grip = float(np.clip(dream_grip, 0.0, 1.0))
    if grip < FRANKA_GRIP_CLOSE_BELOW:
        return 1.0
    if grip > FRANKA_GRIP_OPEN_ABOVE:
        return 0.0
    return 1.0 if closed else 0.0


_BLACK_JPEG = None


def _black_jpeg() -> str:
    """A black frame for Dream's unused left wrist camera, encoded once."""
    global _BLACK_JPEG
    if _BLACK_JPEG is None:
        _BLACK_JPEG = _jpeg(np.zeros((FRAME_SIZE[1], FRAME_SIZE[0], 3), np.uint8))
    return _BLACK_JPEG


class _FrankaWire:
    """The map between the Client's Franka DROID contract and Dream's Franka wire (Dream Labs' Option A).

    Client: `joint_position` is 7 radians, `gripper_position` is 1 value from 0 open to 1 closed, an action is the
    7 joints then the grip, and DROID closes the gripper when the grip is above 0.5.
    Dream: the Franka is the right arm (7 radians, grip 0 closed to 1 open) with the left arm parked; the client
    solves the model's pose answer to the joints with Dream's IK on `franka_right.urdf`.
    Cameras: `external_sensor` (default head_image) is Dream's overhead, `wrist_sensor` (default left_image) its
    right wrist, the same defaults as the Franka VLA adapter.
    """

    def __init__(self, options):
        self.external_sensor = str(options.get("external_sensor", "head_image"))
        self.wrist_sensor = str(options.get("wrist_sensor", "left_image"))
        if self.external_sensor == self.wrist_sensor:
            raise ValueError("external_sensor and wrist_sensor must differ")
        self.tcp_offset_m = float(options.get("tcp_offset_m", FRANKA_TCP_OFFSET_M))
        self.arm_file = options.get("arm_file")
        self.closed = False  # DROID's grip at the last observation: where the hysteresis starts

    def ik(self) -> dict:
        if self.arm_file is None:
            self.arm_file = _franka_arm_file(self.tcp_offset_m)
        return {"arm": str(self.arm_file), "head": "eef"}

    def inputs(self, observation: pb.Observation):
        """Return the model's frames and state for a Client observation; raise ValueError on a malformed one."""
        if not observation.instruction.strip():
            raise ValueError("observation instruction is empty")
        images = {image.sensor_id: image for image in observation.sensors}
        if len(images) != len(observation.sensors):
            raise ValueError("Duplicate camera sensor IDs")
        joints = _state(observation, "joint_position", (FRANKA_JOINTS,)).astype(np.float64)
        grip = _state(observation, "gripper_position", (1,)).astype(np.float64)
        check_bounds(grip, 0, 1, ("gripper",), "Franka gripper must be in [0, 1]")
        self.closed = bool(grip[0] > 0.5)
        frames = {"video.overhead": _jpeg(_rgb(images.get(self.external_sensor), self.external_sensor)),
                  "video.wrist_r": _jpeg(_rgb(images.get(self.wrist_sensor), self.wrist_sensor)),
                  "video.wrist_l": _black_jpeg()}
        state = {"prompt": observation.instruction,
                 "state.right_arm": joints.tolist(), "state.right_grip": [1.0 - float(grip[0])],
                 "state.left_arm": list(FRANKA_REST_RAD), "state.left_grip": [1.0]}
        return frames, state

    def chunk(self, reply) -> np.ndarray:
        """Return a get_action() reply's right arm as one (H, 8) chunk of DROID joints and 0/1 grips."""
        right = np.asarray(reply["q_r_chunk"], np.float64)
        if right.ndim != 2 or right.shape[1] != FRANKA_JOINTS + 1 or not len(right):
            raise ValueError(f"dream returned a right chunk of shape {right.shape}, not (H, {FRANKA_JOINTS + 1})")
        if not np.isfinite(right).all():
            raise ValueError("dream returned non-finite actions")
        out = np.empty(right.shape, np.float32)
        out[:, :FRANKA_JOINTS] = right[:, :FRANKA_JOINTS]
        closed = self.closed
        for row in range(len(right)):
            out[row, FRANKA_JOINTS] = command = _franka_grip(right[row, FRANKA_JOINTS], closed)
            closed = command > 0.5
        return out

    def commanded(self, target: np.ndarray):
        """Return the Client's last commanded 8-D target as the dream client's `commanded` rows."""
        target = np.asarray(target, np.float64).reshape(FRANKA_JOINTS + 1)
        return {"q_l_chunk": [*FRANKA_REST_RAD, 1.0],
                "q_r_chunk": [*target[:FRANKA_JOINTS].tolist(),
                              float(np.clip(1.0 - target[FRANKA_JOINTS], 0.0, 1.0))]}


def local_key() -> str | None:
    """The key the dream client finds on this workstation, or None."""
    try:
        from dream import credentials
        return credentials.load().api_key
    except Exception:  # not installed, or an unreadable file; the message could quote the file
        return None


class DreamLabsBackend:
    """One trial's dream client session and the chunk the arms are playing.

    Plan time (`plan_s`) is the model's clock: row k of a chunk is due k / plan_hz s of plan time after the
    observation it answers. It follows the wall clock while the arms play and stands still while they wait.
    """

    def __init__(self, options):
        """Read the checkpoint and the playback options; the session opens in start_session()."""
        self.checkpoint = options["checkpoint"]
        if not isinstance(self.checkpoint, str) or not self.checkpoint:
            raise ValueError("dreamlabs backend requires a checkpoint, e.g. dreamlabs/dream-1-beta")
        robot = canonical_robot(options.get("robot_type", "yam"))
        defaults = ROBOT_DEFAULTS.get(robot, {})
        self.plan_hz = options.get("plan_hz", defaults.get("plan_hz", PLAN_HZ))
        self.rows_per_call = options.get("rows_per_call", ROWS_PER_CALL)
        self.warmup_replies = options.get("warmup_replies", WARMUP_REPLIES)
        self.warmup_gap_s = options.get("warmup_gap_s", WARMUP_GAP_S)
        self.hold_asks = options.get("hold_asks", defaults.get("hold_asks", HOLD_ASKS))
        self.hold_period_s = options.get("hold_period_s", HOLD_PERIOD_S)
        if robot not in ROBOTS:
            raise ValueError(f"dreamlabs backend supports robot_type {', '.join(ROBOTS)}, not {robot!r}")
        # SO-ARM101 arms only; the YAM ignores them.
        self.max_step_deg = _degrees_option(options, "max_step_deg", MAX_STEP_DEG)
        self.max_lead_deg = _degrees_option(options, "max_lead_deg", MAX_LEAD_DEG)
        raw_log_dir = options.get("raw_log_dir")
        self.raw_log_dir = pathlib.Path(str(raw_log_dir)).expanduser() if raw_log_dir else None
        self.options = options
        self._use_robot(robot)
        self.client = None
        self.meter = None  # told when Dream refuses a key that came from the key server
        self.startup_task = None
        self.request = None
        self.played_s = 0.0
        self._retry_stop = threading.Event()
        self._reset_limits()

    def _reset_limits(self) -> None:
        """Clear a session's limit counts, measured state and raw log."""
        self.shortened = 0  # Client steps a joint target was cut short in
        self.eased = 0  # chunks eased in from the last command
        self.measured = None  # the last observation's joints and grippers, in Client action order
        self.asked_measured = None  # the same, for the observation of the request in flight
        self._raw_log = None  # the open raw log; False once it failed this session

    def _use_robot(self, robot: str) -> None:
        """Select the wire for the session's robot; the YAM wire is the module's own functions, unchanged."""
        self.robot = robot
        if robot == "so101":
            wire = _SingleArmSo101Wire(self.options)
            self._wire = wire
            self._inputs, self._chunk, self._commanded = wire.inputs, wire.chunk, wire.commanded
            self.action_dim = 6
        elif robot == "bi_so101":
            wire = _So101Wire(self.options)
            self._inputs, self._chunk, self._commanded = wire.inputs, wire.chunk, wire.commanded
            self.action_dim = 2 * (SO101_JOINTS + 1)
        elif robot == "franka":
            self._wire = _FrankaWire(self.options)
            self._inputs, self._chunk, self._commanded = self._wire.inputs, self._wire.chunk, self._wire.commanded
            self.action_dim = FRANKA_JOINTS + 1
        else:
            self._inputs = lambda observation: _model_inputs(observation)
            self._chunk = lambda reply: _chunk_from_reply(reply)
            self._commanded = lambda last: {"q_l_chunk": last[:7].tolist(), "q_r_chunk": last[7:].tolist()}
            self.action_dim = 14
        # The joint columns the limits apply to, one array per arm; none on the YAM.
        self._arms = _arm_joints(self.action_dim) if robot in SO101_ROBOTS else []
        # The raw log keeps the model's answers for the arms that run: a single arm is Dream's right side.
        self._logged_sides = ("action.right_",) if robot == "so101" else ("action.left_", "action.right_")

    def _policy_config(self) -> dict:
        """The dream client's session config for the robot."""
        if self.robot == "so101":
            return self._wire.policy_config(self.checkpoint, self.plan_hz)
        config = {"checkpoint": self.checkpoint, "strict": False, "action_hz": self.plan_hz}
        if self.robot == "bi_so101":
            # A model trained on YAM arms, on another arm: the client sends it each hand's pose and solves its
            # pose answer to this arm's joints. `embodiment` is read by the client only (camera roles, gripper
            # parts) and never sent.
            config.update({"robot": "other_embodiment", "ik": dict(SO101_IK), "embodiment": copy.deepcopy(SO101_BODY)})
        elif self.robot == "franka":
            # Dream Labs' Franka settings: 30 rows per chunk at 20 Hz, sync when a reply takes over 0.9 s.
            config.update({"robot": "other_embodiment", "ik": self._wire.ik(),
                           "embodiment": copy.deepcopy(FRANKA_BODY),
                           "execution_horizon": 24 if int(self.plan_hz) >= 30 else 30, "sync_above_ms": 900})
        else:
            config["robot"] = "yam"
        config.update({"timeout_ms": 30000, "_record": False})
        return config

    async def start_session(self, model: LocalModel, request) -> None:
        """Check the model is a joint model of the robot's width and open the trial's dream client session."""
        configured = model.backend_options.get("robot_type", self.options.get("robot_type"))
        robot = canonical_robot(request.get("robot_type") or configured or "yam")
        if configured is not None and canonical_robot(configured) != robot:
            raise ValueError("Client robot_type does not match the configured model")
        if robot not in ROBOTS:
            raise ValueError(f"dreamlabs backend supports robot_type {', '.join(ROBOTS)}, not {robot!r}")
        self._use_robot(robot)
        if model.action_space != "joint_position" or model.action_dim != self.action_dim:
            body = {"yam": "YAM", "bi_so101": "bimanual SO101", "so101": "SO101", "franka": "Franka"}.get(robot, robot)
            raise ValueError(f"dreamlabs backend requires {self.action_dim}-D {body} joint_position")
        if model.max_horizon < self.rows_per_call:
            raise ValueError(f"dreamlabs backend requires max_horizon of at least {self.rows_per_call}")
        if robot in ("bi_so101", "so101") and not _dream_ik_installed():
            raise RuntimeError(
                "Dream-1 on SO-ARM101 arms needs Dream's IK (`dream_ik`), which the `dreamlabs` library ships "
                "for Python 3.11 or newer; in this environment run: uv pip install 'dreamlabs==1.0.37' "
                "(see docs/bi-so101.md)")
        if robot == "franka" and not _dream_ik_installed():
            raise RuntimeError(
                "Dream-1 on a Franka needs Dream's IK (`dream_ik`) with its bundled franka_right.urdf, which the "
                "`dreamlabs` library ships for Python 3.11 or newer; in this environment run: "
                "uv pip install -U 'dreamlabs>=1.0.67' dreamlabs-client (see docs/dreamlabs-franka.md)")
        import dream

        self._retry_stop.clear()
        self.control_hz = model.control_hz
        # The most plan time one call may add, so a stalled Client resumes the plan where its arms stopped.
        self.max_advance_s = 2 * self.rows_per_call / model.control_hz
        self.meter = None
        key = request.get("api_key")  # set when the Policy Server has a key server
        self.client = dream.DreamClient(api_key=key) if key else dream.DreamClient()
        # action_hz times the client's prefetch in rows of the plan.
        self.startup_task = asyncio.create_task(asyncio.to_thread(self.client.policy, self._policy_config()))
        # Cancelling preparation cannot stop its SDK thread. Keep the task alive
        # so end_session can wait for it before closing anything it creates.
        await asyncio.shield(self.startup_task)
        if robot in ("franka", "so101") and hasattr(self.client, "wait_for_ik"):
            # Dream Labs: let the client's IK warm up before the first observation, or the first chunk stalls. On an
            # SO-ARM101 its trajectory solve compiles for up to ~20 s.
            await asyncio.to_thread(self.client.wait_for_ik, IK_WAIT_S)
        self.plan_s = 0.0
        self.playing_since = None  # wall time the arms started the last call's targets; None while they wait
        self.played_s = 0.0
        self.chunk = None  # (H, action_dim) rows in Client order
        self.chunk_plan_s = 0.0  # plan time of the chunk's row 0
        self.takeover_row = 0.0  # the chunk's row the arms took it over at
        self.request = None  # the get_action() in flight
        self.asked_at = 0.0  # wall time of the request's observation
        self.asked_plan_s = 0.0  # plan time of the request's observation
        self.replies = 0
        self.last_target = None  # what the arms were last commanded
        self._close_raw_log()  # a session that never ended
        self._reset_limits()

    def attach_usage(self, meter) -> bool:
        """Report a refused key to the meter. Dream's replies have no token usage to count."""
        self.meter = meter
        return True

    async def infer(self, model: LocalModel, observation: pb.Observation) -> np.ndarray:
        """Return the targets of the Client's next rows_per_call steps, requesting the next chunk when it is due."""
        self.recording_evidence = dict(version=1, source='dreamlabs', blocks=[],
            execution={}, clock='policy_host_monotonic')
        try:
            now = time.monotonic()
            self._advance_plan(now)
            self._install_reply()
            self.client.set_observation(*self._inputs(observation), timestamp=now)
            if self._arms:
                self.measured = self._measured(observation)
            if self.replies == 0 and self.request is None:
                await self._hold_for_planner()
            due = self._next_chunk_due(now)
            if self.request is None and due:
                self._ask(now)
            targets = await self._wait_for_targets()
            if self._arms:
                targets = self._limit(targets)
            self.last_target = targets[-1]
            return targets
        except BaseException:
            # wait_for() cancels this coroutine at the outer deadline. Its SDK thread
            # cannot be cancelled, but must not start another attempt or return a late plan.
            self._retry_stop.set()
            raise

    async def drain_recording(self):
        """Retain the last prefetched reply without asking the model for more work."""
        self.recording_evidence = dict(version=1, source='dreamlabs', blocks=[],
            execution=dict(kind='unused_terminal', source_block=None), clock='policy_host_monotonic')
        if self.request is not None:
            await asyncio.shield(self.request)
            reply, self.request = self.request.result(), None
            self.replies += 1
            self._record_reply(reply, 'unused_terminal')
        return self.recording_evidence

    async def end_session(self) -> None:
        """Wait for the request in flight, print the playback rate and close the session."""
        if self.client is None:
            return
        self._retry_stop.set()
        pending = [task for task in (self.startup_task, self.request) if task is not None]
        if pending:
            # The client takes one call at a time, close() included. Retrieve
            # late failures without replacing the caller's original exception.
            await asyncio.gather(*pending, return_exceptions=True)
        if self.played_s:
            print(f"dreamlabs: played {self.plan_s * self.plan_hz:.0f} plan rows in {self.played_s:.1f} s of play, "
                  f"{self.plan_s * self.plan_hz / self.played_s:.1f} rows/s", flush=True)
        if self._arms and self.max_step_deg:
            print(f"dreamlabs: shortened {self.shortened} steps to {self.max_step_deg:g} degrees and eased in "
                  f"{self.eased} chunks", flush=True)
        self._close_raw_log()
        print(f"dreamlabs: closing session {self.client.session_id}", flush=True)
        await asyncio.to_thread(self.client.close)
        self.client = None

    def _advance_plan(self, now: float) -> None:
        """Move plan time by the wall time the arms played the last call's targets."""
        if self.playing_since is None:
            return
        self.plan_s += min(now - self.playing_since, self.max_advance_s)
        self.played_s += now - self.playing_since

    async def _hold_for_planner(self) -> None:
        """Ask the model hold_asks more times with the first observation, hold_period_s apart; the arms stay still."""
        started = time.monotonic()
        for _ in range(self.hold_asks):
            self._ask(time.monotonic())
            await asyncio.wait({self.request})
            reply = self.request.result()  # Failed inference still raises.
            self._record_reply(reply, 'warmup_discarded')
            self.request = None
            self.replies += 1
            await asyncio.sleep(max(0.0, self.asked_at + self.hold_period_s - time.monotonic()))
        self._ask(time.monotonic())
        await asyncio.wait({self.request})
        print(f"dreamlabs: held the first chunk {time.monotonic() - started:.1f} s for the planner", flush=True)

    def _next_chunk_due(self, now: float) -> bool:
        """Whether to request the next chunk: none yet, a session's first replies, or the dream client's pacing."""
        warming_up = (self.replies < self.warmup_replies and self.client.mode == "sync"
                      and now - self.asked_at >= self.warmup_gap_s)
        if self.chunk is None or warming_up:
            return True
        row = (self.plan_s - self.chunk_plan_s) * self.plan_hz
        return self.client.refill_due(int(row - self.takeover_row), len(self.chunk) - int(row))

    def _ask(self, now: float) -> None:
        """Request the next chunk in the background for the latest observation."""
        # The new chunk takes over from the row after each arm's last commanded joints.
        last = self.last_target
        commanded = None if last is None else self._commanded(last)
        self.request = asyncio.create_task(asyncio.to_thread(self._get_action, commanded))
        self.asked_at, self.asked_plan_s = now, self.plan_s
        self.asked_measured = self.measured

    def _get_action(self, commanded):
        from dream.errors import DreamAuthError, DreamProtocolError, DreamSessionExpired

        retries = {'transport': 0, 'session': 0}
        while True:
            if self._retry_stop.is_set():
                raise asyncio.CancelledError()
            try:
                reply = self.client.get_action(commanded=commanded)
            except DreamAuthError as error:
                if self.meter is not None:
                    self.meter.refused(401, {'error': {'code': error.code, 'reason': error.reason}})
                raise
            except (DreamProtocolError, DreamSessionExpired) as error:
                if isinstance(error, DreamSessionExpired):
                    # The SDK already adopted the replacement session; retain the
                    # last commanded joints for blending instead of replaying a chunk.
                    kind = 'session'
                elif _transient_transport_error(error):
                    # The SDK dropped the failed connection; the next call reconnects.
                    kind = 'transport'
                else:
                    raise
                attempt = retries[kind]
                if self._retry_stop.is_set() or attempt >= len(RETRY_DELAYS_S):
                    raise
                delay = RETRY_DELAYS_S[attempt]
                retries[kind] += 1
                print(f'dreamlabs: {kind} retry {attempt + 1}/{len(RETRY_DELAYS_S)} '
                      f'in {delay:g} s', flush=True)
                if self._retry_stop.wait(delay):
                    raise
            else:
                if self._retry_stop.is_set():
                    raise asyncio.CancelledError()
                return reply

    async def _wait_for_targets(self) -> np.ndarray:
        """Return the call's targets, holding the arms until a chunk with rows still due has landed."""
        while (targets := self._targets()) is None:
            self.playing_since = None
            if self.request is None:  # the last reply landed too late to use
                self._ask(time.monotonic())
            await asyncio.wait({self.request})
            self._install_reply()
        self.playing_since = time.monotonic()
        return targets

    def _targets(self) -> np.ndarray | None:
        """Return the call's targets, interpolated between the rows due then; None once the chunk has run out."""
        if self.chunk is None:
            return None
        steps_s = np.arange(self.rows_per_call) / self.control_hz
        rows = (self.plan_s - self.chunk_plan_s + steps_s) * self.plan_hz  # fractional plan rows, one per loop step
        rows = rows[rows <= len(self.chunk) - 1]
        if not len(rows):
            return None
        below = np.floor(rows).astype(int)
        above = np.minimum(below + 1, len(self.chunk) - 1)
        share = (rows - below)[:, None]
        evidence = getattr(self, 'recording_evidence', None)
        if evidence is not None:
            evidence['execution'] = dict(kind='linear_interpolation_after_gripper_clip',
                source_block=getattr(self, 'recording_chunk_id', None),
                lower_rows=below.tolist(), upper_rows=above.tolist(), weights=(rows-below).tolist())
        return self.chunk[below] + share * (self.chunk[above] - self.chunk[below])

    def _install_reply(self) -> None:
        """Install the landed reply's chunk, skipping the rows the arms played since its observation."""
        if self.request is None or not self.request.done():
            return
        reply, self.request = self.request.result(), None
        self.replies += 1
        chunk = self._chunk(reply)
        self._record_reply(reply, 'received')
        takeover_row = (self.plan_s - self.asked_plan_s) * self.plan_hz
        if takeover_row > len(chunk) - 1:
            self._log_reply(reply, chunk, blended=False)
            print(f"dreamlabs: discarding a chunk that landed after all {len(chunk)} of its rows were due", flush=True)
            return
        solved, blended = chunk, False
        if self._arms and self.max_step_deg and self.last_target is not None:
            chunk, blended = blend_chunk(chunk, takeover_row, self.last_target, self._arms, self.max_step_deg)
            self.eased += blended
        self._log_reply(reply, solved, blended)
        self.chunk, self.chunk_plan_s, self.takeover_row = chunk, self.asked_plan_s, takeover_row
        self.recording_chunk_id = str(self.replies)

    def _record_reply(self, reply, disposition):
        # Metadata errors cannot change planner pacing or control targets.
        try:
            evidence = getattr(self, 'recording_evidence', None)
            if evidence is not None:
                evidence['blocks'].append(dict(id=str(self.replies), disposition=disposition,
                    source='dream_reply_before_float32_conversion_clipping_and_interpolation',
                    values=np.concatenate([np.asarray(reply['q_l_chunk']),
                        np.asarray(reply['q_r_chunk'])], axis=1).tolist(),
                    requested_policy_monotonic_s=self.asked_at,
                    received_policy_monotonic_s=time.monotonic(),
                    observation_plan_s=self.asked_plan_s))
        except Exception:
            self.recording_evidence = None

    def _measured(self, observation: pb.Observation) -> np.ndarray:
        """The observation's joints and grippers in Client action order: per arm, its five joints, then its gripper."""
        arms = len(self._arms)
        joints = _state(observation, "joint_position", (arms * SO101_JOINTS,)).astype(np.float64)
        grippers = _state(observation, "gripper_position", (arms,)).astype(np.float64)
        return np.concatenate([np.r_[joints[arm * SO101_JOINTS:(arm + 1) * SO101_JOINTS], grippers[arm]]
                               for arm in range(arms)])

    def _limit(self, targets: np.ndarray) -> np.ndarray:
        """The call's targets with each arm's lead over its measured joints capped, then its steps limited."""
        if self.max_lead_deg:
            targets = cap_lead(targets, self.measured, self._arms, self.max_lead_deg)
        if self.max_step_deg:
            previous = self.measured if self.last_target is None else self.last_target
            targets, shortened = limit_steps(targets, previous, self._arms, self.max_step_deg)
            self.shortened += shortened
        return targets

    def _log_reply(self, reply, solved: np.ndarray, blended: bool) -> None:
        """Write one raw log line for a reply: the model's answer for the arms that run, as it came; the joints solved
        from it and the measured state when it was asked for, in Client units; and whether it was eased in.
        A failure turns the log off for the session and never stops the trial."""
        if self.raw_log_dir is None or not self._arms or self._raw_log is False:
            return
        try:
            if self._raw_log is None:
                self.raw_log_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                path = self.raw_log_dir / f"dream-{self.robot}-{stamp}.jsonl"
                self._raw_log = path.open("x", encoding="utf-8")
                print(f"dreamlabs: logging the model's raw replies to {path}", flush=True)
            per_key = reply.get("per_key") or {}
            model = {key: None if value is None else np.asarray(value, dtype=np.float64).tolist()
                     for key, value in per_key.items() if key.startswith(self._logged_sides)}
            measured = self.asked_measured
            record = {"reply": self.replies, "model": model, "solved": np.round(solved, 4).tolist(),
                      "measured_when_asked": None if measured is None else np.round(measured, 4).tolist(),
                      "blended": bool(blended)}
            self._raw_log.write(json.dumps(record) + "\n")
            self._raw_log.flush()
        except Exception as error:  # noqa: BLE001 - the log must never stop a trial
            print(f"dreamlabs: raw reply log off for this session: {error!r}", flush=True)
            self._close_raw_log()
            self._raw_log = False

    def _close_raw_log(self) -> None:
        log, self._raw_log = self._raw_log, None
        if log:
            try:
                log.close()
            except OSError:
                pass
