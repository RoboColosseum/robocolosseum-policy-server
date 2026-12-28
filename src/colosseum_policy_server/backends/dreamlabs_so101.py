"""Drop-in single-arm SO-101 support for RoboColosseum `backends/dreamlabs.py`.

Requires Python 3.11+ with:
    uv pip install -U dreamlabs dreamlabs-client

Fixes three issues in single-arm SO-101 (`robot_type: so101`, 6-D `joint_position`) trials:
1. Units, frame & cameras: `SO101Robot` (`colosseum-client/robots/so101.py`) reports
   current-frame LeRobot degrees (`use_degrees=True`), `0..100` gripper opening, and
   `640x480` (4:3) RGB frames, whereas `so101_vla.py` applies legacy SO-100 `+90 deg`
   offsets. Dream-1 expects current-frame radians (no `+90 deg` offset), `0..1` grip,
   and `16:9` center-cropped `640x360` BGR JPEGs with the physical wrist camera
   (`left_image`) mapped to `video.wrist_r` and a black `640x360` frame on `video.wrist_l`.
2. Closed-jaw TCP default (`[-0.0097, -0.0002, -0.09653]` m in `finger_lf`) & hinged-jaw
   grip hysteresis at `30 Hz`: defaults to built-in `so101_faas`'s closed-jaw plane,
   which matches Dream-1's cross-embodiment SO-101 training labels (`-0.0079` m) within
   `1.8 mm`, while clamping `<0.45` grasps to `4.0` (on `0..100`) and keeping `>0.56`
   pre-grasps open (`>=52.0` in the deadband) at `30 Hz` (`hold_asks=0`, `wait_for_ik(60.0)`).
   An optional `HALF_OPEN_TCP_M = (0.0161, 0.0, -0.09653)` override (`options["so101_tcp_mode"] = "half_open"`
   or `tcp_m=...`) is provided purely for A/B experiments (untested on real SO-101 hardware).
3. Zero-shot workspace vs fine-tuning: SO-101 reaches ~0.30 m with 5 DOFs (vs YAM's
   ~0.55 m with 6 DOFs), so keep zero-shot objects in the `0.15-0.28 m` reachable zone
   ahead of the base. If you run a fine-tuned SO-101 checkpoint (`dream-1-ft:...`),
   it trains a native 6-D joint head (omit `ik` and `embodiment` in `client.policy()`).

Real-arm runs (docs/so101.md, "Dream-1 on a single SO-ARM101") changed two things here:
- `grip_mode`: `snap` (default) is the hysteresis above. Dream-1 opens gradually from wherever
  the gripper is, often only to 0.2-0.45, so a snapped gripper never reopened. `follow` sends
  the model's grip straight to the gripper, as on the YAM and the bimanual SO-101; set it.
- Pacing: the next plan is asked for to land after `EXECUTION_HORIZON` (24) rows at any
  `plan_hz`, and the client stops for every reply only above `sync_above_ms(plan_hz)`
  (1200 ms at 20 Hz, 900 ms at 30 Hz).
The step limit, easing between plans, lead cap and raw log are `backends/dreamlabs.py`'s.

To wire into `colosseum_policy_server/backends/dreamlabs.py`:
- Add `"so101"` to `ROBOTS = ("yam", "bi_so101", "franka", "so101")`.
- In `DreamLabsBackend.__init__`, default `self.hold_asks = options.get("hold_asks", 0)`
  and `self.plan_hz = options.get("plan_hz", 30)` when `robot == "so101"`.
- In `_use_robot("so101")`, bind `wire = _SingleArmSo101Wire(self.options)`,
  `self._inputs, self._chunk, self._commanded = wire.inputs, wire.chunk, wire.commanded`,
  and `self.action_dim = 6`.
- In `_policy_config()`, return `wire.policy_config(self.checkpoint, self.plan_hz)` and
  call `self.client.wait_for_ik(60.0)` during `start_session()` warmup.
"""
from __future__ import annotations

import base64
import json
import pathlib
import tempfile
from typing import Any, Mapping

import numpy as np

FRAME_SIZE = (640, 360)  # 16:9 width x height
JPEG_QUALITY = 85

SO101_JOINTS = 5
SO101_GRIPPER_OPEN = 100.0
GRIP_MODES = ("snap", "follow")

# The next plan is asked for to land after this many rows have played, at any plan rate.
EXECUTION_HORIZON = 24

# Built-in `so101_faas` closed-jaw TCP in `finger_lf` (meters), matching Dream-1's SO-101 training labels
# (`[-0.0079, -0.0002, -0.0953]` m) within 1.8 mm.
DEFAULT_TCP_M = (-0.0097, -0.0002, -0.09653)

# Optional half-open jaw midpoint (`49.1 mm` gap) for pure YAM-zero-shot A/B tests only (untested on hardware).
HALF_OPEN_TCP_M = (0.0161, 0.0, -0.09653)

SO101_RIGHT_REST_RAD = (-0.106, -0.838, 0.74, 1.145, -1.41)
SO101_LEFT_PARK_RAD = (0.3409, -1.7104, 1.5285, 1.1724, -1.4119)

# Client-only embodiment layout for DreamClient (`strict=False`, physical single arm mapped to right slot).
SO101_ONE_ARM_BODY: dict[str, Any] = {
    "state": {
        "left_arm": [0, 5],
        "left_gripper": [5, 6],
        "right_arm": [6, 11],
        "right_gripper": [11, 12],
    },
    "action": {
        "left_arm": [0, 5],
        "left_gripper": [5, 6],
        "right_arm": [6, 11],
        "right_gripper": [11, 12],
    },
    "video": {
        "overhead": "observation.images.overhead",
        "wrist_l": "observation.images.wrist_l",
        "wrist_r": "observation.images.wrist_r",
    },
    "head_camera": "overhead",
}


def encode_jpeg_16x9(rgb: np.ndarray) -> str:
    """Center-crop an HxWx3 uint8 RGB frame (such as 640x480 4:3) to 16:9, resize to 640x360, and encode base64 JPEG."""
    import cv2

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected uint8 HxWx3 RGB image, got dtype={rgb.dtype} shape={rgb.shape}")
    height, width = rgb.shape[:2]
    crop_h = min(height, round(width * 9 / 16))
    crop_w = min(width, round(height * 16 / 9))
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    cropped = rgb[top : top + crop_h, left : left + crop_w]
    if (crop_w, crop_h) != FRAME_SIZE:
        cropped = cv2.resize(cropped, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def black_jpeg_640x360() -> str:
    """Lazily encode a 640x360 black 16:9 JPEG frame once per process."""
    global _BLACK_JPEG_CACHE
    if _BLACK_JPEG_CACHE is None:
        _BLACK_JPEG_CACHE = encode_jpeg_16x9(np.zeros((360, 640, 3), dtype=np.uint8))
    return _BLACK_JPEG_CACHE


_BLACK_JPEG_CACHE: str | None = None


def write_so101_one_arm_file(
    out_path: str | pathlib.Path | None = None,
    tcp_m: tuple[float, float, float] = DEFAULT_TCP_M,
) -> pathlib.Path:
    """Write `so101_one_arm.json` using `dream_ik`'s bundled tabletop `so101_faas_right.urdf` + closed-jaw TCP default."""
    from dream_ik.specs import ASSETS

    urdf_path = ASSETS / "so101_faas_right.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(f"Bundled URDF not found at {urdf_path}; upgrade dreamlabs>=1.0.67")
    target = (
        pathlib.Path(out_path)
        if out_path is not None
        else pathlib.Path(tempfile.gettempdir()) / "so101_one_arm_dreamlabs.json"
    )
    spec = {
        "urdf": str(urdf_path),
        "base": "served_base",
        "flange": "finger_lf",
        "tcp": [float(v) for v in tcp_m],
        "approach": [0.0, 0.0, -1.0],
        "jaw": [-1.0, 0.0, 0.0],
        "rest": list(SO101_RIGHT_REST_RAD),
    }
    target.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return target


def sync_above_ms(plan_hz: float) -> int:
    """Reply time above which the client stops the arm for every reply: the time EXECUTION_HORIZON rows take,
    at least 900 ms (1200 ms at 20 Hz, 900 ms at 30 Hz)."""
    return max(900, round(1000 * EXECUTION_HORIZON / float(plan_hz)))


def so101_grip_hysteresis_0_100(dream_grip_0_1: float, prev_closed: bool) -> float:
    """Keep >0.56 pre-grasps open while clamping <0.45 grasps firmly to 4.0 (on 0..100 scale)."""
    g = float(np.clip(dream_grip_0_1, 0.0, 1.0))
    if g < 0.45:
        return 4.0
    if g > 0.56:
        return g * SO101_GRIPPER_OPEN
    return 4.0 if prev_closed else max(52.0, g * SO101_GRIPPER_OPEN)


class _SingleArmSo101Wire:
    """RoboColosseum `DreamLabsBackend` wire for 6-D `joint_position` single-arm SO-101 (`robot_type: so101`)."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.external_sensor = str(options.get("external_sensor", "head_image"))
        self.wrist_sensor = str(options.get("wrist_sensor", "left_image"))
        if self.external_sensor == self.wrist_sensor:
            raise ValueError("external_sensor and wrist_sensor must differ")
        self.sign = self._vector(options, "joint_sign", 1.0)
        if not np.isin(self.sign, (-1.0, 1.0)).all():
            raise ValueError("joint_sign values must each be 1 or -1")
        self.zero = self._vector(options, "joint_zero_deg", 0.0)
        tcp_mode = str(options.get("so101_tcp_mode", "closed")).strip().lower()
        if tcp_mode not in ("closed", "half_open"):
            raise ValueError(f"so101_tcp_mode must be 'closed' or 'half_open', got {tcp_mode!r}")
        self.so101_tcp_mode = tcp_mode
        if "tcp_m" in options:
            raw_tcp = np.asarray(options["tcp_m"], dtype=np.float64)
            if raw_tcp.shape != (3,) or not np.isfinite(raw_tcp).all():
                raise ValueError("tcp_m must contain 3 finite numbers in meters")
            self.tcp_m = (float(raw_tcp[0]), float(raw_tcp[1]), float(raw_tcp[2]))
        else:
            self.tcp_m = HALF_OPEN_TCP_M if tcp_mode == "half_open" else DEFAULT_TCP_M
        self.arm_file_path: pathlib.Path | None = (
            pathlib.Path(options["arm_file"]) if "arm_file" in options else None
        )
        self.grip_mode = str(options.get("grip_mode", "snap")).strip().lower()
        if self.grip_mode not in GRIP_MODES:
            raise ValueError(f"grip_mode must be 'snap' or 'follow', got {self.grip_mode!r}")
        self._prev_closed = False

    @staticmethod
    def _vector(options: Mapping[str, Any], name: str, default: float) -> np.ndarray:
        raw = options.get(name, [default] * SO101_JOINTS)
        vec = np.asarray(raw, dtype=np.float64)
        if vec.shape != (SO101_JOINTS,) or not np.isfinite(vec).all():
            raise ValueError(f"{name} must contain {SO101_JOINTS} finite numbers for single-arm SO-101")
        return vec

    def ensure_arm_file(self) -> pathlib.Path:
        if self.arm_file_path is None:
            self.arm_file_path = write_so101_one_arm_file(tcp_m=self.tcp_m)
        return self.arm_file_path

    def policy_config(self, checkpoint: str, plan_hz: int = 30) -> dict[str, Any]:
        # Note: if `checkpoint` is a native SO-101 fine-tune (`dream-1-ft:...`), omit `robot`, `ik`, and `embodiment`.
        if checkpoint.startswith("dream-1-ft:"):
            return {
                "checkpoint": checkpoint,
                "action_hz": int(plan_hz),
                "execution_horizon": EXECUTION_HORIZON,
                "sync_above_ms": sync_above_ms(plan_hz),
                "timeout_ms": 30000,
                "_record": False,
            }
        arm_file = self.ensure_arm_file()
        return {
            "checkpoint": checkpoint,
            "strict": False,
            "robot": "other_embodiment",
            "embodiment": json.loads(json.dumps(SO101_ONE_ARM_BODY)),
            "ik": {"arm": str(arm_file), "head": "eef"},
            "action_hz": int(plan_hz),
            "execution_horizon": EXECUTION_HORIZON,
            "sync_above_ms": sync_above_ms(plan_hz),
            "timeout_ms": 30000,
            "_record": False,
        }

    def inputs(self, observation: Any, rgb_fn: Any = None, state_fn: Any = None) -> tuple[dict[str, str], dict[str, Any]]:
        """Map Colosseum `pb.Observation` (5 joints deg + 1 grip 0..100) to DreamClient right-arm observation."""
        if rgb_fn is None or state_fn is None:
            from colosseum_policy_server.model_adapters.observation import _rgb as rgb_fn, _state as state_fn

        if not observation.instruction.strip():
            raise ValueError("observation instruction is empty")
        images = {img.sensor_id: img for img in observation.sensors}
        if len(images) != len(observation.sensors):
            raise ValueError("Duplicate camera sensor IDs")

        joints_deg = state_fn(observation, "joint_position", (SO101_JOINTS,)).astype(np.float64)
        grip_0_100 = float(state_fn(observation, "gripper_position", (1,))[0])
        if not (0.0 <= grip_0_100 <= SO101_GRIPPER_OPEN):
            raise ValueError(f"SO101 gripper_position must be in [0, 100], got {grip_0_100}")

        self._prev_closed = grip_0_100 < 31.0
        joints_rad = np.deg2rad(self.sign * (joints_deg - self.zero)).astype(np.float32)
        grip_0_1 = float(np.clip(grip_0_100 / SO101_GRIPPER_OPEN, 0.0, 1.0))

        frames = {
            "video.overhead": encode_jpeg_16x9(rgb_fn(images.get(self.external_sensor), self.external_sensor)),
            "video.wrist_r": encode_jpeg_16x9(rgb_fn(images.get(self.wrist_sensor), self.wrist_sensor)),
            "video.wrist_l": black_jpeg_640x360(),
        }
        state = {
            "prompt": observation.instruction,
            "state.right_arm": joints_rad.tolist(),
            "state.right_grip": [grip_0_1],
            "state.left_arm": list(SO101_LEFT_PARK_RAD),
            "state.left_grip": [1.0],
        }
        return frames, state

    def chunk(self, reply: Mapping[str, Any]) -> np.ndarray:
        """Unpack `reply['q_r_chunk']` `(H, 6)` into SO-101 `(H, 6)` `[5 joints deg, grip 0..100]`."""
        right = np.asarray(reply["q_r_chunk"], dtype=np.float64)
        if right.ndim != 2 or right.shape[1] != SO101_JOINTS + 1 or len(right) == 0:
            raise ValueError(f"Expected q_r_chunk of shape (H, 6), got {right.shape}")
        if not np.isfinite(right).all():
            raise ValueError("DreamClient returned non-finite SO-101 actions")

        out = np.empty_like(right, dtype=np.float32)
        degrees = self.sign * np.rad2deg(right[:, :SO101_JOINTS]) + self.zero
        out[:, :SO101_JOINTS] = degrees.astype(np.float32)

        if self.grip_mode == "follow":
            # The model's grip as answered; rows can pass [0, 1] by a hair.
            out[:, SO101_JOINTS] = np.clip(right[:, SO101_JOINTS], 0.0, 1.0) * SO101_GRIPPER_OPEN
            return out

        closed = self._prev_closed
        for idx in range(len(right)):
            cmd = so101_grip_hysteresis_0_100(float(right[idx, SO101_JOINTS]), prev_closed=closed)
            out[idx, SO101_JOINTS] = cmd
            closed = cmd < 31.0
        return out

    def commanded(self, target: np.ndarray) -> dict[str, list[float]]:
        """Convert last commanded SO-101 6-D target (deg, 0..100) back into DreamClient's `commanded` seam anchor."""
        vec = np.asarray(target, dtype=np.float64).reshape(SO101_JOINTS + 1)
        radians = np.deg2rad(self.sign * (vec[:SO101_JOINTS] - self.zero))
        grip_0_1 = float(np.clip(vec[SO101_JOINTS] / SO101_GRIPPER_OPEN, 0.0, 1.0))
        return {
            "q_l_chunk": [*SO101_LEFT_PARK_RAD, 1.0],
            "q_r_chunk": [*radians.tolist(), grip_0_1],
        }


if __name__ == "__main__":
    # Offline self-test: closed-jaw TCP default, current-frame deg<->rad (no +90 deg), grip hysteresis, 16:9 crop.
    wire = _SingleArmSo101Wire({})
    assert wire.so101_tcp_mode == "closed" and wire.tcp_m == DEFAULT_TCP_M
    assert _SingleArmSo101Wire({"so101_tcp_mode": "half_open"}).tcp_m == HALF_OPEN_TCP_M

    fake_chunk_rad = np.tile(np.array([0.0, -30.0, 45.0, 60.0, -90.0, np.nan]), (4, 1))
    fake_reply = {
        "q_r_chunk": np.column_stack(
            [
                np.deg2rad(fake_chunk_rad[:, :5]),
                np.array([0.80, 0.50, 0.40, 0.50]),
            ]
        )
    }
    decoded_actions = wire.chunk(fake_reply)
    assert decoded_actions.shape == (4, 6)
    assert np.allclose(decoded_actions[0, :5], [0.0, -30.0, 45.0, 60.0, -90.0], atol=1e-4)
    assert np.isclose(decoded_actions[0, 5], 80.0)
    assert np.isclose(decoded_actions[1, 5], 52.0)  # pre-grasp stays open (>=52)
    assert np.isclose(decoded_actions[2, 5], 4.0)   # <0.45 clamps firmly to 4.0
    assert np.isclose(decoded_actions[3, 5], 4.0)   # hysteresis holds firm grasp

    cmd_anchor = wire.commanded(decoded_actions[-1])
    assert np.allclose(np.rad2deg(cmd_anchor["q_r_chunk"][:5]), [0.0, -30.0, 45.0, 60.0, -90.0], atol=1e-4)
    assert np.isclose(cmd_anchor["q_r_chunk"][5], 0.04)

    import importlib.util

    if importlib.util.find_spec("cv2") is not None:
        import cv2

        test_jpg = encode_jpeg_16x9(np.zeros((480, 640, 3), dtype=np.uint8))
        decoded_img = cv2.imdecode(np.frombuffer(base64.b64decode(test_jpg), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded_img is not None and decoded_img.shape == (360, 640, 3)
    print("PASS: Single-arm SO-101 closed-jaw TCP default, radians, grip hysteresis, and wire contract checks ok.")
