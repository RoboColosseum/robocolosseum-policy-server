"""SageVLA-A2 worker behind the common local HTTP /act protocol."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .action_plan import RAW_SOURCE
from .model_adapters.bounds import check_bounds

log = logging.getLogger(__name__)

CHUNK_SIZE = 50
REASONING_MODES = ("auto", "none", "text")
_YAM_REORDER = (
    (0, 6, 0, 6),
    (6, 7, 7, 8),
    (7, 13, 8, 14),
    (13, 14, 15, 16),
)
_DROID_TOOL_ROTATION = (
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
)


@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    robot_type: str
    action_space: str
    action_dim: int
    default_return_steps: int
    prompt_control_mode: str
    image_keys: tuple[str, ...]
    optional_image_keys: tuple[str, ...]
    state_keys: tuple[str, ...]
    action_keys: tuple[str, ...]
    delta_mask: tuple[bool, ...]
    reorder: tuple[tuple[int, int, int, int], ...] | None = None
    input_bounds: tuple[tuple[int, float, float, str], ...] = ()
    output_clips: tuple[tuple[int, float, float, str], ...] = ()
    is_droid_eef: bool = False

    @property
    def stats_dim(self) -> int:
        return 10 if self.is_droid_eef else self.action_dim


EMBODIMENTS: dict[str, EmbodimentSpec] = {
    "bi_yam_follower": EmbodimentSpec(
        name="bi_yam_follower",
        robot_type="yam",
        action_space="joint_position",
        action_dim=14,
        default_return_steps=30,
        prompt_control_mode="joint",
        image_keys=("top_cam", "left_cam", "right_cam"),
        optional_image_keys=(),
        state_keys=("observation.state_joint_angles",),
        action_keys=("action_joint_angles",),
        delta_mask=(True,) * 6 + (False,) + (True,) * 6 + (False,),
        reorder=_YAM_REORDER,
        input_bounds=((6, 0.0, 1.0, "left_gripper"), (13, 0.0, 1.0, "right_gripper")),
        output_clips=((6, 0.0, 1.0, "left_gripper"), (13, 0.0, 1.0, "right_gripper")),
    ),
    "dual_arm_6dof": EmbodimentSpec(
        name="dual_arm_6dof",
        robot_type="yam",
        action_space="joint_position",
        action_dim=14,
        default_return_steps=30,
        prompt_control_mode="joint",
        image_keys=("top_cam", "left_cam", "right_cam"),
        optional_image_keys=(),
        state_keys=(
            "left-arm-state.position",
            "left-ee-state.position",
            "right-arm-state.position",
            "right-ee-state.position",
        ),
        action_keys=(
            "left-arm-action.position",
            "left-ee-action.position",
            "right-arm-action.position",
            "right-ee-action.position",
        ),
        delta_mask=(True,) * 6 + (False,) + (True,) * 6 + (False,),
        reorder=_YAM_REORDER,
        input_bounds=((6, 0.0, 1.0, "left_gripper"), (13, 0.0, 1.0, "right_gripper")),
        output_clips=((6, 0.0, 1.0, "left_gripper"), (13, 0.0, 1.0, "right_gripper")),
    ),
    "robocolosseum_droid": EmbodimentSpec(
        name="robocolosseum_droid",
        robot_type="franka",
        action_space="joint_position",
        action_dim=8,
        default_return_steps=15,
        prompt_control_mode="joint",
        image_keys=("external_cam", "wrist_cam"),
        optional_image_keys=("right_cam",),
        state_keys=("observation.state",),
        action_keys=("action",),
        delta_mask=(True,) * 7 + (False,),
        input_bounds=((7, 0.0, 1.0, "gripper"),),
        output_clips=((7, 0.0, 1.0, "gripper"),),
    ),
    "franka_droid_eef": EmbodimentSpec(
        name="franka_droid_eef",
        robot_type="franka",
        action_space="cartesian_position",
        action_dim=7,
        default_return_steps=15,
        prompt_control_mode="end_effector",
        image_keys=("external_cam", "wrist_cam"),
        optional_image_keys=("right_cam",),
        state_keys=("observation.state.cartesian_position", "observation.state.gripper_position"),
        action_keys=("action.cartesian_position", "action.gripper_position"),
        delta_mask=(),
        input_bounds=((6, 0.0, 1.0, "gripper"),),
        output_clips=((6, 0.0, 1.0, "gripper"),),
        is_droid_eef=True,
    ),
    "Franka": EmbodimentSpec(
        name="Franka",
        robot_type="franka",
        action_space="joint_position",
        action_dim=8,
        default_return_steps=15,
        prompt_control_mode="joint",
        image_keys=("external_cam", "wrist_cam"),
        optional_image_keys=(),
        state_keys=("states.joint.position", "states.gripper.position"),
        action_keys=("actions.joint.position", "actions.gripper.position"),
        delta_mask=(True,) * 7 + (False,),
        input_bounds=((7, 0.0, 1.0, "gripper"),),
        output_clips=((7, 0.0, 1.0, "gripper"),),
    ),
    "so_follower": EmbodimentSpec(
        name="so_follower",
        robot_type="so101",
        action_space="joint_position",
        action_dim=6,
        default_return_steps=50,
        prompt_control_mode="joint",
        image_keys=("external_cam", "wrist_cam"),
        optional_image_keys=(),
        state_keys=("observation.state",),
        action_keys=("action",),
        delta_mask=(True,) * 5 + (False,),
        output_clips=((5, 0.0, 100.0, "gripper"),),
    ),
    "unitree_g1": EmbodimentSpec(
        name="unitree_g1",
        robot_type="g1",
        action_space="wbc",
        action_dim=23,
        default_return_steps=30,
        prompt_control_mode="joint",
        image_keys=("head_cam", "left_wrist_cam", "right_wrist_cam"),
        optional_image_keys=(),
        state_keys=("observation.state.wbc",),
        action_keys=("action",),
        delta_mask=(False,) * 3 + (True,) * 16 + (False,) * 4,
        output_clips=(
            (19, 0.0, 10.0, "left_trigger"),
            (20, 0.0, 1.0, "left_squeeze"),
            (21, 0.0, 10.0, "right_trigger"),
            (22, 0.0, 1.0, "right_squeeze"),
        ),
    ),
}

_DEFAULT_EMBODIMENT_ORDER: dict[str, tuple[str, ...]] = {
    "yam": ("bi_yam_follower", "dual_arm_6dof"),
    "franka": ("robocolosseum_droid", "franka_droid_eef"),
    "so101": ("so_follower",),
    "g1": ("unitree_g1",),
}


def resolve_embodiment(robot_type: str, stats: dict[str, Any], embodiment: str = "auto") -> EmbodimentSpec:
    if robot_type not in _DEFAULT_EMBODIMENT_ORDER:
        raise ValueError(f"Unsupported SageVLA-A2 robot_type: {robot_type!r}")
    if embodiment != "auto":
        spec = EMBODIMENTS.get(embodiment)
        if spec is None or spec.robot_type != robot_type:
            raise ValueError(f"Embodiment {embodiment!r} is not valid for robot_type={robot_type!r}")
        if embodiment not in stats:
            raise ValueError(f"Checkpoint stats.json has no entry for embodiment {embodiment!r}")
        return spec
    for candidate in _DEFAULT_EMBODIMENT_ORDER[robot_type]:
        if candidate in stats:
            return EMBODIMENTS[candidate]
    raise ValueError(
        f"Checkpoint stats.json has none of the {robot_type!r} embodiments "
        f"{_DEFAULT_EMBODIMENT_ORDER[robot_type]}"
    )


def _compose_mean_std(entry: dict[str, Any], sub_keys: tuple[str, ...], expected_dim: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for field in ("mean", "std"):
        parts = []
        for sub_key in sub_keys:
            if sub_key not in entry or not isinstance(entry[sub_key], dict) or field not in entry[sub_key]:
                raise ValueError(f"SageVLA-A2 stats entry missing {sub_key}.{field}")
            arr = np.atleast_1d(np.asarray(entry[sub_key][field], dtype=np.float32))
            if arr.ndim != 1 or not np.isfinite(arr).all():
                raise ValueError(f"SageVLA-A2 stats {sub_key}.{field} must be finite 1-D values")
            parts.append(arr)
        merged = np.concatenate(parts)
        if merged.shape != (expected_dim,):
            raise ValueError(f"SageVLA-A2 stats {sub_keys} {field} has len {len(merged)}, expected {expected_dim}")
        out[field] = merged
    return out


def validate_assets(
    checkpoint: str | Path,
    source_root: str | Path,
    base_model: str | Path,
    *,
    robot_type: str = "yam",
    embodiment: str = "auto",
) -> tuple[EmbodimentSpec, dict[str, np.ndarray], dict[str, np.ndarray]]:
    checkpoint, source_root, base_model = map(Path, (checkpoint, source_root, base_model))
    for path in (
        checkpoint / "config.json",
        checkpoint / "stats.json",
        source_root / "src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py",
        base_model / "config.json",
        base_model / "tokenizer_config.json",
        base_model / "preprocessor_config.json",
    ):
        if not path.is_file():
            raise ValueError(f"SageVLA-A2 missing local asset: {path}")
    if not list(checkpoint.glob("*.safetensors")):
        raise ValueError("SageVLA-A2 checkpoint contains no safetensors weights")
    if not list(base_model.glob("*.safetensors")):
        raise ValueError("SageVLA-A2 Qwen3.5 base_model contains no safetensors weights")
    cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if cfg.get("type") != "sagevla_a2" or cfg.get("chunk_size") != CHUNK_SIZE:
        raise ValueError(f"SageVLA-A2 requires policy type 'sagevla_a2' and chunk_size={CHUNK_SIZE}")
    stats = json.loads((checkpoint / "stats.json").read_text(encoding="utf-8"))
    if not isinstance(stats, dict):
        raise ValueError("SageVLA-A2 stats.json must be a JSON object")
    spec = resolve_embodiment(robot_type, stats, embodiment)
    state_stat = _compose_mean_std(stats[spec.name], spec.state_keys, spec.stats_dim)
    action_stat = _compose_mean_std(stats[spec.name], spec.action_keys, spec.stats_dim)
    return spec, state_stat, action_stat


def euler_xyz_to_matrix_np(euler: np.ndarray) -> np.ndarray:
    """[..., 3] extrinsic xyz Euler angles (roll, pitch, yaw) -> [..., 3, 3] = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    euler = np.asarray(euler, dtype=np.float64)
    cr, cp, cy = np.cos(euler[..., 0]), np.cos(euler[..., 1]), np.cos(euler[..., 2])
    sr, sp, sy = np.sin(euler[..., 0]), np.sin(euler[..., 1]), np.sin(euler[..., 2])
    matrix = np.stack(
        (
            cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
            -sp, cp * sr, cp * cr,
        ),
        axis=-1,
    )
    return matrix.reshape(*euler.shape[:-1], 3, 3)


def matrix_to_euler_xyz_np(matrix: np.ndarray) -> np.ndarray:
    """Inverse of euler_xyz_to_matrix_np: [..., 3, 3] -> [..., 3] extrinsic xyz (roll, pitch, yaw)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    sin_p = np.clip(-matrix[..., 2, 0], -1.0, 1.0)
    pitch = np.arcsin(sin_p)
    cos_p = np.sqrt(np.maximum(1.0 - sin_p * sin_p, 0.0))
    regular = cos_p > 1e-6
    roll = np.where(
        regular,
        np.arctan2(matrix[..., 2, 1], matrix[..., 2, 2]),
        np.arctan2(-matrix[..., 1, 2], matrix[..., 1, 1]),
    )
    yaw = np.where(
        regular,
        np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0]),
        np.zeros_like(pitch),
    )
    return np.stack((roll, pitch, yaw), axis=-1)


def matrix_to_rot6d_np(matrix: np.ndarray) -> np.ndarray:
    """[..., 3, 3] -> [..., 6] first two rows flattened (pytorch3d convention)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def rot6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    """[..., 6] -> [..., 3, 3] via row-wise Gram-Schmidt."""
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1, a2 = rot6d[..., :3], rot6d[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2_raw = a2 - proj
    b2 = b2_raw / np.maximum(np.linalg.norm(b2_raw, axis=-1, keepdims=True), 1e-12)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def droid_eef_state_to_model(
    state_7d: np.ndarray, state_stat: dict[str, np.ndarray], max_state_dim: int = 32
) -> np.ndarray:
    """DROID [x, y, z, roll, pitch, yaw, gripper(0=open..1=closed)] -> 32-D normalized/padded model state."""
    out = np.zeros(max_state_dim, dtype=np.float32)
    neg_gripper = -float(state_7d[6])
    out[9] = (neg_gripper - float(state_stat["mean"][9])) / (float(state_stat["std"][9]) + 1e-6)
    return out


def droid_eef_model_to_actions(
    normalized_chunk: np.ndarray, state_7d: np.ndarray, action_stat: dict[str, np.ndarray]
) -> np.ndarray:
    """[T, >=10] normalized model chunk -> [T, 7] absolute DROID [x, y, z, roll, pitch, yaw, gripper]."""
    unnorm = normalized_chunk[:, :10].astype(np.float64) * (action_stat["std"].astype(np.float64) + 1e-6) + (
        action_stat["mean"].astype(np.float64)
    )
    tool_rot = np.asarray(_DROID_TOOL_ROTATION, dtype=np.float64)
    ref_pos = np.asarray(state_7d[:3], dtype=np.float64)
    ref_rot_canon = euler_xyz_to_matrix_np(state_7d[3:6]) @ tool_rot

    rel_pos = unnorm[:, :3]
    rel_rot = rot6d_to_matrix_np(unnorm[:, 3:9])
    abs_pos = ref_pos[None, :] + (ref_rot_canon @ rel_pos[..., None]).squeeze(-1)
    abs_rot_canon = ref_rot_canon[None, :, :] @ rel_rot
    abs_rot_raw = abs_rot_canon @ tool_rot.T
    abs_euler = matrix_to_euler_xyz_np(abs_rot_raw)
    abs_gripper = -unnorm[:, 9:10]
    return np.concatenate((abs_pos, abs_euler, abs_gripper), axis=-1).astype(np.float32)


def apply_reorder(
    vector: np.ndarray, reorder: tuple[tuple[int, int, int, int], ...] | None, max_dim: int = 32
) -> np.ndarray:
    padded = np.zeros((*vector.shape[:-1], max_dim), dtype=np.float32)
    padded[..., : vector.shape[-1]] = vector
    if not reorder:
        return padded
    out = np.zeros_like(padded)
    for src_start, src_end, dst_start, dst_end in reorder:
        out[..., dst_start:dst_end] = padded[..., src_start:src_end]
    return out


def inverse_reorder(
    chunk: np.ndarray, reorder: tuple[tuple[int, int, int, int], ...] | None, width: int
) -> np.ndarray:
    if not reorder:
        return np.asarray(chunk[..., :width], dtype=np.float32).copy()
    restored = np.zeros((*chunk.shape[:-1], width), dtype=np.float32)
    for src_start, src_end, dst_start, dst_end in reorder:
        restored[..., src_start:src_end] = chunk[..., dst_start:dst_end]
    return restored


def select_episode_history_indices(
    observed_steps: list[int],
    control_step: int,
    *,
    slot_count: int,
    slot_stride: int,
    pin_first_frame: bool = False,
) -> list[int]:
    """Map the training stride grid before control_step onto actually observed episode steps."""
    if control_step <= 0 or not observed_steps:
        return []
    targets = [
        control_step - step * slot_stride
        for step in range(slot_count, 0, -1)
        if control_step - step * slot_stride >= 0
    ]
    if pin_first_frame and control_step > 0 and targets[:1] != [0]:
        targets = [0, 0, *targets]
    selected: list[int] = []
    pinned_remaining = 2 if (pin_first_frame and targets[:2] == [0, 0]) else 0
    for target in targets:
        candidates = [obs_step for obs_step in observed_steps if obs_step <= target]
        if not candidates:
            continue
        chosen = candidates[-1]
        if pinned_remaining > 0 and chosen == 0:
            selected.append(0)
            pinned_remaining -= 1
            continue
        if chosen not in selected:
            selected.append(chosen)
    return selected


class SageVLAA2Runtime:
    def __init__(
        self,
        checkpoint: str | Path,
        *,
        source_root: str | Path,
        base_model: str | Path,
        robot_type: str = "yam",
        embodiment: str = "auto",
        reasoning_mode: str = "auto",
        return_steps: int | None = None,
        num_steps: int = 10,
        use_history: bool = True,
        use_cuda_graph: bool = True,
        device: str = "cuda",
        dtype: str = "bfloat16",
    ) -> None:
        if reasoning_mode not in REASONING_MODES:
            raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}")
        if not 1 <= num_steps <= 50:
            raise ValueError("num_steps must be in [1, 50]")
        if dtype not in ("bfloat16", "float32"):
            raise ValueError("dtype must be bfloat16 or float32")
        checkpoint, source_root, base_model = (Path(p).resolve() for p in (checkpoint, source_root, base_model))
        spec, state_stat, action_stat = validate_assets(
            checkpoint, source_root, base_model, robot_type=robot_type, embodiment=embodiment
        )
        effective_return = spec.default_return_steps if return_steps is None else int(return_steps)
        if not 1 <= effective_return <= CHUNK_SIZE:
            raise ValueError(f"return_steps must be in [1, {CHUNK_SIZE}]")

        self.spec = spec
        self.state_stat = state_stat
        self.action_stat = action_stat
        self.action_dim = spec.action_dim
        self.image_keys = spec.image_keys
        self.optional_image_keys = spec.optional_image_keys
        self.return_steps = effective_return
        self.num_steps = num_steps
        self.use_history = bool(use_history)
        self.use_cuda_graph = bool(use_cuda_graph)
        self._flow_sampler: Any = None

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        for extra_path in (str(source_root), str(source_root / "src")):
            if extra_path not in sys.path:
                sys.path.insert(0, extra_path)

        import torch
        if hasattr(torch, "backends") and hasattr(torch.backends, "cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.sagevla_a2 import SageVLAA2Policy
        from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform
        from lerobot.policies.sagevla_a2.modeling_sagevla_a2 import _inference_autocast
        from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import ContextSlot, order_from_name
        from lerobot.policies.sagevla_a2.transform_sagevla_a2 import parse_language_segment
        from lerobot.transforms.utils import resize_to_long_side

        self._torch = torch
        self._inference_autocast = _inference_autocast
        self._ContextSlot = ContextSlot
        self._requested_order = order_from_name("action_first")
        self._parse_language_segment = parse_language_segment
        self._resize_to_long_side = resize_to_long_side
        self.device = torch.device(device)

        config = PreTrainedConfig.from_pretrained(str(checkpoint))
        config.vlm_model_name_or_path = str(base_model)
        config.device = None
        config.dtype = dtype
        try:
            import flash_attn as _flash_attn  # noqa: F401
            config.attn_implementation = "flash_attention_2"
        except ImportError:
            config.attn_implementation = "sdpa"
        config.inference_order = "action_first"
        config.future_first_probability = 0.0

        resolved_reasoning = (
            ("text" if getattr(config, "generate_subtask", False) else "none")
            if reasoning_mode == "auto"
            else reasoning_mode
        )
        self.reasoning_mode = resolved_reasoning
        # In pretraining, Memory (previous_sub_task) is omitted until the first subtask finishes;
        # once _language_state["memory"] is populated, infer() passes it as a forced Memory prefix
        # ahead of generated ("Scene", "Subtask").
        self.generate_fields: tuple[str, ...] = (
            ("Scene", "Subtask") if resolved_reasoning == "text" else ()
        )

        self.config = config
        self.policy = SageVLAA2Policy.from_pretrained(str(checkpoint), config=config).to(self.device).eval()
        self.processor = make_processor_transform(config)
        self.processor.action_mode = spec.prompt_control_mode
        self.clip_long_side = config.context_resize_long_side or config.image_resize_long_side

        self._history: deque[tuple[int, Any]] = deque(
            maxlen=config.context_slot_count * config.context_slot_stride + 2
        )
        self._last_control_step: int | None = None
        self._language_state: dict[str, str | None] = {"subtask": None, "memory": None}

        self._warmup()

    def reset_episode(self) -> None:
        self._history.clear()
        self._last_control_step = None
        self._language_state = {"subtask": None, "memory": None}
        self.policy.reset()

    def _warmup(self) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        state = np.zeros(self.action_dim, dtype=np.float32)
        for index, low, high, _ in self.spec.input_bounds:
            state[index] = 0.5 * (low + high)
        warmup_payload: dict[str, Any] = {
            "state": state,
            "instruction": "Warm up policy inference.",
            "num_steps": self.num_steps,
            **{key: blank for key in self.image_keys},
        }
        self.infer(warmup_payload)
        self._maybe_capture_cuda_graph(warmup_payload)
        self.reset_episode()

    def _maybe_capture_cuda_graph(self, warmup_payload: dict[str, Any]) -> None:
        if not self.use_cuda_graph or getattr(self.device, "type", None) != "cuda":
            return
        try:
            from deploy.infer_sagevla_a2 import GRAPH_TOLERANCE, FlowSampler, euler_reference
        except Exception:
            log.debug("FlowSampler unavailable; keeping eager denoise loop", exc_info=True)
            return
        try:
            torch = self._torch
            model = self.policy.model
            raw_cameras = [self._to_chw_float(warmup_payload[k], k) for k in self.image_keys]
            resized = [self._resize_to_long_side(c, self.config.image_resize_long_side, "bilinear") for c in raw_cameras]
            sample: dict[str, Any] = {
                "observation.state": torch.from_numpy(self._encode_state(np.asarray(warmup_payload["state"], np.float32))),
                "task": warmup_payload["instruction"],
            }
            for idx in range(self.config.max_num_views):
                if idx < len(resized):
                    sample[f"observation.images.image{idx}"] = resized[idx]
                    sample[f"observation.images.image{idx}_mask"] = torch.tensor(True)
                else:
                    sample[f"observation.images.image{idx}"] = torch.ones_like(resized[0])
                    sample[f"observation.images.image{idx}_mask"] = torch.tensor(False)
            model_input = self.processor.build_inference(
                sample, history=(), inference_order="action_first", view_indices=(0,), language={}, generate=()
            )
            batch = {}
            cast_bf16 = self.config.dtype == "bfloat16"
            for key, value in model_input.items():
                tensor = torch.as_tensor(value).unsqueeze(0).to(device=self.device)
                if tensor.is_floating_point() and cast_bf16:
                    tensor = tensor.to(torch.bfloat16)
                batch[key] = tensor
            with torch.no_grad(), self._inference_autocast(model):
                pkv, mask, anchor, _, _ = model._prefix_stage(batch, requested_order=self._requested_order)
            state_f32 = batch["observation.state"].to(torch.float32)
            max_prefix_len = max(int(mask.shape[1]), int(self.config.max_prompt_tokens)) + int(self.config.max_subtask_tokens) + 64
            candidate = FlowSampler(model, num_steps=self.num_steps, max_prefix_len=max_prefix_len)
            candidate.load(pkv, mask, anchor, state_f32)
            candidate.capture()
            candidate.noise.normal_()
            noise = candidate.noise.clone()
            eager_out = euler_reference(model, self.num_steps, pkv, mask, anchor, state_f32, noise)
            diff = float((candidate.replay() - eager_out).abs().max())
            if diff <= GRAPH_TOLERANCE:
                self._flow_sampler = candidate
                log.info("Captured SageVLA-A2 FlowSampler CUDA graph (max|diff|=%.2e)", diff)
            else:
                log.warning("Dropped SageVLA-A2 FlowSampler CUDA graph: max|diff|=%.2e > %.0e", diff, GRAPH_TOLERANCE)
        except Exception:
            log.warning("SageVLA-A2 FlowSampler CUDA graph capture failed; using eager denoise", exc_info=True)

    def _to_chw_float(self, frame: Any, key: str):
        array = np.asarray(frame)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3 or array.size == 0:
            raise ValueError(f"SageVLA-A2 image {key!r} must be nonempty uint8 HWC RGB")
        return self._torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).float() / 255.0

    def _encode_state(self, state: np.ndarray) -> np.ndarray:
        if self.spec.is_droid_eef:
            return droid_eef_state_to_model(state, self.state_stat, self.config.max_state_dim)
        normalized = (state - self.state_stat["mean"]) / (self.state_stat["std"] + 1e-6)
        return apply_reorder(normalized.astype(np.float32), self.spec.reorder, self.config.max_state_dim)

    def _decode_actions(self, normalized_chunk: np.ndarray, state: np.ndarray) -> np.ndarray:
        if self.spec.is_droid_eef:
            return droid_eef_model_to_actions(normalized_chunk, state, self.action_stat)
        restored = inverse_reorder(normalized_chunk, self.spec.reorder, self.action_dim)
        unnorm = restored * (self.action_stat["std"] + 1e-6) + self.action_stat["mean"]
        mask = np.asarray(self.spec.delta_mask, dtype=bool)
        offset = np.where(mask, state, 0.0).astype(np.float32)
        return (unnorm + offset[None, :]).astype(np.float32)

    def _clip_outputs(self, raw_actions: np.ndarray) -> np.ndarray:
        actions = raw_actions.copy()
        for col, low, high, label in self.spec.output_clips:
            values = actions[:, col]
            outside = (values < low) | (values > high)
            if np.any(outside):
                for row in np.flatnonzero(outside):
                    original = float(values[row])
                    clipped = float(np.clip(original, low, high))
                    log.warning(
                        "SageVLA-A2 %s %s clipped: action_index=%d target=%.9g clipped=%.9g",
                        self.spec.robot_type,
                        label,
                        int(row),
                        original,
                        clipped,
                    )
                actions[:, col] = np.clip(values, low, high)
        return actions

    def _history_slots(self, control_step: int | None) -> list[Any]:
        if not self.use_history or control_step is None or not self._history:
            return []
        by_step = {step: frame for step, frame in self._history}
        chosen_steps = select_episode_history_indices(
            [step for step, _ in self._history],
            control_step,
            slot_count=self.config.context_slot_count,
            slot_stride=self.config.context_slot_stride,
            pin_first_frame=bool(getattr(self.config, "pin_first_frame", False)),
        )
        return [
            self._ContextSlot(image=by_step[step].float() / 255.0, frame_index=step)
            for step in chosen_steps
        ]

    def _record_history(self, control_step: int, head_chw) -> None:
        if not self.use_history:
            return
        resized = self._resize_to_long_side(head_chw, self.clip_long_side, "bilinear")
        quantized = (resized * 255.0).round().clamp(0, 255).to(self._torch.uint8).cpu()
        self._history.append((control_step, quantized))

    def _sample_normalized_chunk(self, model_input: dict[str, Any], num_steps: int) -> tuple[np.ndarray, Any]:
        torch = self._torch
        model = self.policy.model
        batch = {}
        cast_bf16 = self.config.dtype == "bfloat16"
        for key, value in model_input.items():
            tensor = torch.as_tensor(value).unsqueeze(0).to(device=self.device)
            if tensor.is_floating_point() and cast_bf16:
                tensor = tensor.to(torch.bfloat16)
            batch[key] = tensor
        with torch.no_grad(), self._inference_autocast(model):
            past_key_values, attention_mask, anchor, _, subtask_ids = model._prefix_stage(
                batch, requested_order=self._requested_order
            )
            state_f32 = batch["observation.state"].to(torch.float32)
            if self._flow_sampler is not None and num_steps == self.num_steps:
                chunk = self._flow_sampler.sample(past_key_values, attention_mask, anchor, state_f32)
                return chunk[0].detach().float().cpu().numpy(), subtask_ids
            noise = model.sample_noise((1, self.config.chunk_size, self.config.max_action_dim), self.device)
            dt = -1.0 / num_steps
            x_t = noise.to(torch.float32)
            time_value = torch.tensor(1.0, dtype=torch.float32, device=self.device)
            while time_value >= -dt / 2:
                velocity = model.denoise_step(
                    state_f32, attention_mask, past_key_values, anchor, x_t, time_value.expand(1)
                )
                x_t = x_t + dt * velocity
                time_value = time_value + dt
        return x_t[0].detach().float().cpu().numpy(), subtask_ids

    def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(payload["state"], dtype=np.float32).reshape(-1)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f"SageVLA-A2 {self.spec.robot_type} requires {self.action_dim} finite state values")
        for idx, low, high, label in self.spec.input_bounds:
            check_bounds(
                state[[idx]], low, high, (label,),
                f"SageVLA-A2 {self.spec.robot_type} {label} state outside [{low:g}, {high:g}]",
            )

        instruction = payload.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Instruction must be nonempty text")

        steps = payload.get("num_steps", self.num_steps)
        if type(steps) is not int or not 1 <= steps <= 50:
            raise ValueError("num_steps must be an integer in [1, 50]")

        control_step = payload.get("control_step")
        if control_step is not None and (type(control_step) is not int or control_step < 0):
            raise ValueError("control_step must be a nonnegative integer")

        raw_cameras: list[Any] = [self._to_chw_float(payload[key], key) for key in self.image_keys]
        for opt_key in self.optional_image_keys:
            if opt_key in payload and payload[opt_key] is not None:
                raw_cameras.append(self._to_chw_float(payload[opt_key], opt_key))

        if control_step is not None and (
            control_step == 0 or self._last_control_step is None or control_step <= self._last_control_step
        ):
            self.reset_episode()

        torch = self._torch
        resized_cameras = [
            self._resize_to_long_side(cam, self.config.image_resize_long_side, "bilinear") for cam in raw_cameras
        ]
        sample: dict[str, Any] = {
            "observation.state": torch.from_numpy(self._encode_state(state)),
            "task": instruction.strip(),
        }
        for idx in range(self.config.max_num_views):
            if idx < len(resized_cameras):
                sample[f"observation.images.image{idx}"] = resized_cameras[idx]
                sample[f"observation.images.image{idx}_mask"] = torch.tensor(True)
            else:
                sample[f"observation.images.image{idx}"] = torch.ones_like(resized_cameras[0])
                sample[f"observation.images.image{idx}_mask"] = torch.tensor(False)

        given_language: dict[str, str] = {}
        if control_step is not None and self.generate_fields and self._language_state["memory"]:
            given_language["Memory"] = self._language_state["memory"]
        generate = tuple(field for field in self.generate_fields if field not in given_language)

        slots = self._history_slots(control_step)
        model_input = self.processor.build_inference(
            sample,
            history=slots,
            inference_order="action_first",
            view_indices=(0,),
            language=given_language,
            generate=generate,
        )
        normalized_chunk, subtask_ids = self._sample_normalized_chunk(model_input, steps)
        raw_actions = self._decode_actions(normalized_chunk, state)
        if raw_actions.shape != (CHUNK_SIZE, self.action_dim) or not np.isfinite(raw_actions).all():
            raise ValueError(
                f"SageVLA-A2 must return finite {CHUNK_SIZE} x {self.action_dim} actions"
            )

        if control_step is not None:
            if subtask_ids is not None:
                segment = self._parse_language_segment(self.policy.model.decode_subtasks(subtask_ids)[0])
                subtask = segment.get("Subtask")
                if subtask and subtask != self._language_state["subtask"]:
                    if self._language_state["subtask"]:
                        self._language_state["memory"] = self._language_state["subtask"]
                    self._language_state["subtask"] = subtask
            self._record_history(control_step, raw_cameras[0])
            self._last_control_step = control_step

        actions = self._clip_outputs(raw_actions)[: self.return_steps]
        return {
            "actions": actions,
            "raw_actions": raw_actions,
            "raw_action_source": RAW_SOURCE,
        }
