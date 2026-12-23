from __future__ import annotations

import contextlib
from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.action_plan import RAW_SOURCE, make_action_plan
from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.vla import VLABackend
from colosseum_policy_server.droid_backend import DroidBackend
from colosseum_policy_server.local_runtime import RuntimeConfig
from colosseum_policy_server.model_service import HTTPServer, http_handler, parse_args
from colosseum_policy_server.sagevla_a2 import (
    CHUNK_SIZE,
    SageVLAA2Runtime,
    droid_eef_model_to_actions,
    droid_eef_state_to_model,
    euler_xyz_to_matrix_np,
    matrix_to_euler_xyz_np,
    matrix_to_rot6d_np,
    rot6d_to_matrix_np,
    select_episode_history_indices,
    validate_assets,
)
from colosseum_policy_server.tensors import tensor_from_numpy


def _stat(dim: int, mean: float = 0.0, std: float = 1.0) -> dict[str, list[float]]:
    return {"mean": [mean] * dim, "std": [std] * dim}


@pytest.fixture
def sagevla_assets(tmp_path: Path):
    ckpt_ft = tmp_path / "ckpt_ft"
    ckpt_ft.mkdir()
    (ckpt_ft / "model.safetensors").write_bytes(b"weights")
    (ckpt_ft / "config.json").write_text(
        json.dumps(
            {
                "type": "sagevla_a2",
                "chunk_size": 50,
                "max_state_dim": 32,
                "max_action_dim": 32,
                "max_num_views": 3,
                "image_resize_long_side": 256,
                "context_resize_long_side": 192,
                "context_slot_count": 32,
                "context_slot_stride": 15,
                "pin_first_frame": False,
                "generate_subtask": False,
                "num_inference_steps": 10,
            }
        )
    )
    (ckpt_ft / "stats.json").write_text(
        json.dumps(
            {
                "bi_yam_follower": {
                    "observation.state_joint_angles": _stat(14),
                    "action_joint_angles": _stat(14),
                },
                "robocolosseum_droid": {
                    "observation.state": _stat(8),
                    "action": _stat(8),
                },
                "so_follower": {
                    "observation.state": _stat(6),
                    "action": _stat(6),
                },
            }
        )
    )

    ckpt_base = tmp_path / "ckpt_base"
    ckpt_base.mkdir()
    (ckpt_base / "model.safetensors").write_bytes(b"weights")
    (ckpt_base / "config.json").write_text(
        json.dumps(
            {
                "type": "sagevla_a2",
                "chunk_size": 50,
                "max_state_dim": 32,
                "max_action_dim": 32,
                "max_num_views": 3,
                "image_resize_long_side": 256,
                "context_resize_long_side": 192,
                "context_slot_count": 32,
                "context_slot_stride": 15,
                "pin_first_frame": False,
                "generate_subtask": True,
                "num_inference_steps": 10,
            }
        )
    )
    (ckpt_base / "stats.json").write_text(
        json.dumps(
            {
                "dual_arm_6dof": {
                    "left-arm-state.position": _stat(6),
                    "left-ee-state.position": _stat(1),
                    "right-arm-state.position": _stat(6),
                    "right-ee-state.position": _stat(1),
                    "left-arm-action.position": _stat(6),
                    "left-ee-action.position": _stat(1),
                    "right-arm-action.position": _stat(6),
                    "right-ee-action.position": _stat(1),
                },
                "franka_droid_eef": {
                    "observation.state.cartesian_position": _stat(9),
                    "observation.state.gripper_position": {"mean": [-0.4], "std": [0.4]},
                    "action.cartesian_position": {
                        "mean": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                        "std": [0.1] * 9,
                    },
                    "action.gripper_position": {"mean": [-0.4], "std": [0.4]},
                },
            }
        )
    )

    source = tmp_path / "SageVLA-A-series"
    (source / "src/lerobot/policies/sagevla_a2").mkdir(parents=True)
    (source / "src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py").write_text("# stub\n")

    base_model = tmp_path / "Qwen3.5-4B"
    base_model.mkdir()
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json"):
        (base_model / name).write_text("{}")
    (base_model / "model.safetensors").write_bytes(b"qwen")

    return ckpt_ft, ckpt_base, source, base_model


def _install_fake_sagevla_sdk(monkeypatch, *, out_value: float = 0.0, subtask_text: str = "Memory: a\nScene: b\nSubtask: step1"):
    calls: dict[str, list] = {"build_inference": [], "denoise_steps": []}

    class FakeTensor:
        def __init__(self, arr, dtype=None):
            self.arr = np.asarray(arr)
            self.dtype = dtype or str(self.arr.dtype)

        @property
        def shape(self):
            return self.arr.shape

        def permute(self, *axes):
            return FakeTensor(np.transpose(self.arr, axes))

        def float(self):
            return FakeTensor(self.arr.astype(np.float32), "float32")

        def to(self, *args, **kwargs):
            dtype = args[0] if args and isinstance(args[0], str) else kwargs.get("dtype")
            if dtype == "uint8":
                return FakeTensor(self.arr.astype(np.uint8), "uint8")
            if dtype == "float32":
                return FakeTensor(self.arr.astype(np.float32), "float32")
            return FakeTensor(self.arr, dtype or self.dtype)

        def unsqueeze(self, axis):
            return FakeTensor(np.expand_dims(self.arr, axis), self.dtype)

        def expand(self, n):
            return FakeTensor(np.broadcast_to(self.arr, (n,)), self.dtype)

        def is_floating_point(self):
            return self.arr.dtype.kind == "f"

        def round(self):
            return FakeTensor(np.rint(self.arr), self.dtype)

        def clamp(self, lo, hi):
            return FakeTensor(np.clip(self.arr, lo, hi), self.dtype)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

        def __truediv__(self, other):
            return FakeTensor(self.arr / other, self.dtype)

        def __mul__(self, other):
            val = other.arr if isinstance(other, FakeTensor) else other
            return FakeTensor(self.arr * val, self.dtype)

        def __rmul__(self, other):
            return self.__mul__(other)

        def __add__(self, other):
            val = other.arr if isinstance(other, FakeTensor) else other
            return FakeTensor(self.arr + val, self.dtype)

        def __ge__(self, other):
            return bool(np.all(self.arr >= other))

        def __getitem__(self, idx):
            return FakeTensor(self.arr[idx], self.dtype)

    def as_tensor(val, dtype=None, device=None):
        if isinstance(val, FakeTensor):
            return val
        return FakeTensor(np.asarray(val))

    torch_mod = ModuleType("torch")
    torch_mod.__dict__.update(
        float32="float32",
        bfloat16="bfloat16",
        uint8="uint8",
        device=lambda d: d,
        from_numpy=lambda a: FakeTensor(a),
        as_tensor=as_tensor,
        tensor=lambda v, dtype=None, device=None: FakeTensor(np.asarray(v), dtype),
        ones_like=lambda t: FakeTensor(np.ones_like(t.arr), t.dtype),
        no_grad=contextlib.nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    class FakeModel:
        def _prefix_stage(self, batch, *, requested_order):
            sub_ids = [[1, 2]] if calls.get("emit_subtasks") else None
            return "pkv", FakeTensor(np.ones((1, 16), bool)), "anchor", {}, sub_ids

        def sample_noise(self, shape, device):
            return FakeTensor(np.full(shape, out_value, dtype=np.float32))

        def denoise_step(self, state, mask, pkv, anchor, x_t, t):
            calls["denoise_steps"].append(float(t.arr[0]))
            return FakeTensor(np.zeros_like(x_t.arr))

        def decode_subtasks(self, ids):
            text = calls.get("subtask_text", subtask_text)
            return [text]

    class FakePolicy:
        def __init__(self):
            self.model = FakeModel()
            self.resets = 0

        @classmethod
        def from_pretrained(cls, path, config=None):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def reset(self):
            self.resets += 1

    class FakeProcessor:
        action_mode = "joint"

        def build_inference(self, sample, **kwargs):
            calls["build_inference"].append((sample, kwargs))
            return {"observation.state": sample["observation.state"]}

    def register_mod(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    def load_cfg(path):
        data = json.loads((Path(path) / "config.json").read_text())
        return SimpleNamespace(**data)

    register_mod("lerobot")
    register_mod("lerobot.configs")
    register_mod("lerobot.configs.policies", PreTrainedConfig=SimpleNamespace(from_pretrained=load_cfg))
    register_mod("lerobot.policies")
    register_mod("lerobot.policies.sagevla_a2", SageVLAA2Policy=FakePolicy)
    register_mod(
        "lerobot.policies.sagevla_a2.configuration_sagevla_a2",
        make_processor_transform=lambda cfg: FakeProcessor(),
    )
    register_mod(
        "lerobot.policies.sagevla_a2.modeling_sagevla_a2",
        _inference_autocast=lambda model: contextlib.nullcontext(),
    )
    register_mod(
        "lerobot.policies.sagevla_a2.tokenization_sagevla_a2",
        ContextSlot=lambda image, frame_index: SimpleNamespace(image=image, frame_index=frame_index),
        order_from_name=lambda name: 0,
    )
    register_mod(
        "lerobot.policies.sagevla_a2.transform_sagevla_a2",
        parse_language_segment=lambda text: dict(
            line.split(": ", 1) for line in text.splitlines() if ": " in line
        ),
    )
    register_mod("lerobot.transforms")
    register_mod("lerobot.transforms.utils", resize_to_long_side=lambda img, side, mode: img)
    return calls


@pytest.mark.parametrize(
    "angles",
    [
        [0.2, -0.4, 1.1],
        [-2.5, 0.7, -1.9],
        [0.6, np.pi / 2, -0.8],
        [-0.9, -np.pi / 2, 0.5],
    ],
)
def test_euler_xyz_and_rot6d_roundtrip_including_gimbal_lock(angles):
    euler = np.asarray(angles, dtype=np.float64)
    mat = euler_xyz_to_matrix_np(euler)
    recovered_mat = euler_xyz_to_matrix_np(matrix_to_euler_xyz_np(mat))
    np.testing.assert_allclose(recovered_mat, mat, atol=1e-10)
    np.testing.assert_allclose(rot6d_to_matrix_np(matrix_to_rot6d_np(mat)), mat, atol=1e-10)


def test_droid_eef_identity_relative_pose_preserves_current_pose():
    state_7d = np.array([0.48, -0.05, 0.31, 0.25, -0.18, 0.42, 0.35], dtype=np.float32)
    state_stat = {"mean": np.array([0.0] * 9 + [-0.4], np.float32), "std": np.array([1.0] * 9 + [0.4], np.float32)}
    action_stat = {
        "mean": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.35], np.float32),
        "std": np.array([0.1] * 9 + [0.4], np.float32),
    }
    encoded = droid_eef_state_to_model(state_7d, state_stat, 32)
    assert np.all(encoded[:9] == 0.0) and np.all(encoded[10:] == 0.0)
    assert encoded[9] == pytest.approx((-0.35 - (-0.4)) / (0.4 + 1e-6), abs=1e-5)

    # Zero normalized chunk -> action_stat["mean"] = identity relative pose + gripper 0.35
    decoded = droid_eef_model_to_actions(np.zeros((4, 32), np.float32), state_7d, action_stat)
    np.testing.assert_allclose(decoded, np.tile(state_7d, (4, 1)), atol=1e-5)


def test_history_slot_selection_across_step_cadences():
    # Exact 15-step cadence (horizon 15 matches slot_stride 15)
    assert select_episode_history_indices([0], 15, slot_count=32, slot_stride=15) == [(0, 0)]
    assert select_episode_history_indices([0, 15], 30, slot_count=32, slot_stride=15) == [(0, 0), (15, 15)]
    assert select_episode_history_indices([0, 15, 30], 45, slot_count=32, slot_stride=15) == [
        (0, 0),
        (15, 15),
        (30, 30),
    ]
    # Coarser 30/50-step cadences zero-order hold observed frames onto the 15-step target grid
    assert select_episode_history_indices([0], 30, slot_count=32, slot_stride=15) == [(0, 0), (0, 15)]
    assert select_episode_history_indices([0, 30], 60, slot_count=32, slot_stride=15) == [
        (0, 0),
        (0, 15),
        (30, 30),
        (30, 45),
    ]
    assert len(select_episode_history_indices([i * 50 for i in range(10)], 500, slot_count=32, slot_stride=15)) == 32
    # Pin first frame repeats (0, 0) twice when strided window moved past 0
    pinned = select_episode_history_indices(
        [i * 15 for i in range(40)], 40 * 15, slot_count=4, slot_stride=15, pin_first_frame=True
    )
    assert pinned == [(0, 0), (0, 0), (36 * 15, 36 * 15), (37 * 15, 37 * 15), (38 * 15, 38 * 15), (39 * 15, 39 * 15)]


def test_yam_runtime_delta_reorder_history_reset_and_gripper_clipping(sagevla_assets, monkeypatch, caplog):
    ckpt_ft, _, source, base_model = sagevla_assets
    calls = _install_fake_sagevla_sdk(monkeypatch, out_value=0.0)
    worker = SageVLAA2Runtime(ckpt_ft, source_root=source, base_model=base_model, robot_type="yam")
    assert worker.spec.name == "bi_yam_follower"
    assert worker.reasoning_mode == "none"
    assert "without control_step" not in caplog.text

    calls["build_inference"].clear()
    blank = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.arange(14, dtype=np.float32) * 0.05
    state[6], state[13] = 0.25, 0.75

    # Step 0 -> empty history, delta=0 means arms hold state and grippers equal unnorm(0)=0
    out0 = worker.infer(
        {"top_cam": blank, "left_cam": blank, "right_cam": blank, "state": state, "instruction": "pick", "control_step": 0}
    )
    assert out0["actions"].shape == (15, 14)
    assert out0["raw_actions"].shape == (CHUNK_SIZE, 14)
    assert out0["raw_action_source"] == RAW_SOURCE
    expected_arms = state.copy()
    expected_arms[6] = expected_arms[13] = 0.0
    np.testing.assert_allclose(out0["actions"][0], expected_arms, atol=1e-5)
    assert len(calls["build_inference"][-1][1]["history"]) == 0
    # Verify 14D -> 16D reorder puts gaps at 6 and 14
    sent_state = calls["build_inference"][-1][0]["observation.state"].arr
    assert sent_state[6] == 0.0 and sent_state[14] == 0.0
    assert sent_state[7] == pytest.approx(0.25, abs=1e-5) and sent_state[15] == pytest.approx(0.75, abs=1e-5)

    # Step 30 -> history zero-order holds frame from step 0 onto target ticks [0, 15]
    worker.infer(
        {"top_cam": blank, "left_cam": blank, "right_cam": blank, "state": state, "instruction": "pick", "control_step": 30}
    )
    hist_slots = calls["build_inference"][-1][1]["history"]
    assert [s.frame_index for s in hist_slots] == [0, 15]

    # Step 0 of a new episode -> history resets cleanly!
    worker.infer(
        {"top_cam": blank, "left_cam": blank, "right_cam": blank, "state": state, "instruction": "pick", "control_step": 0}
    )
    assert calls["build_inference"][-1][1]["history"] == []

    # Out-of-bounds gripper output is clipped in actions while raw_actions stays unclipped
    worker._sample_normalized_chunk = lambda mi, steps: (np.full((50, 32), 1.5, dtype=np.float32), None)
    with caplog.at_level("DEBUG", logger="colosseum_policy_server.sagevla_a2"):
        clipped_out = worker.infer(
            {"top_cam": blank, "left_cam": blank, "right_cam": blank, "state": state, "instruction": "pick"}
        )
    assert np.all(clipped_out["actions"][:, [6, 13]] == 1.0)
    assert np.all(clipped_out["raw_actions"][:, [6, 13]] > 1.4)
    assert "left_gripper clipped" in caplog.text
    worker.infer(
        {"top_cam": blank, "left_cam": blank, "right_cam": blank, "state": state, "instruction": "pick"}
    )
    assert caplog.text.count("without control_step") == 1


def test_pretrained_base_defaults_to_text_reasoning_and_tracks_memory(sagevla_assets, monkeypatch):
    _, ckpt_base, source, base_model = sagevla_assets
    calls = _install_fake_sagevla_sdk(monkeypatch)
    calls["emit_subtasks"] = True
    worker = SageVLAA2Runtime(ckpt_base, source_root=source, base_model=base_model, robot_type="franka")
    assert worker.spec.name == "franka_droid_eef"
    assert worker.reasoning_mode == "text"

    calls["build_inference"].clear()
    blank = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.array([0.4, 0.0, 0.3, 0.1, 0.0, -0.1, 0.2], dtype=np.float32)

    calls["subtask_text"] = "Scene: cup on table\nSubtask: grasp cup"
    res = worker.infer({"external_cam": blank, "wrist_cam": blank, "state": state, "instruction": "move cup", "control_step": 0})
    assert res["actions"].shape == (15, 7)
    # Before any subtask has completed, Memory is empty and omitted (only Scene + Subtask generated)
    assert calls["build_inference"][-1][1]["language"] == {}
    assert calls["build_inference"][-1][1]["generate"] == ("Scene", "Subtask")

    calls["subtask_text"] = "Scene: holding cup\nSubtask: place cup"
    worker.infer({"external_cam": blank, "wrist_cam": blank, "state": state, "instruction": "move cup", "control_step": 15})
    assert calls["build_inference"][-1][1]["language"] == {}
    assert calls["build_inference"][-1][1]["generate"] == ("Scene", "Subtask")
    # After call 2 transitions to "place cup", memory becomes "grasp cup" and is passed as forced prefix
    worker.infer({"external_cam": blank, "wrist_cam": blank, "state": state, "instruction": "move cup", "control_step": 30})
    assert calls["build_inference"][-1][1]["language"] == {"Memory": "grasp cup"}
    assert calls["build_inference"][-1][1]["generate"] == ("Scene", "Subtask")


@pytest.mark.asyncio
async def test_franka_joint_and_eef_adapters_with_optional_right_camera_and_evidence():
    seen_payloads = []

    class FakeFrankaRuntime:
        def __init__(self, dim):
            self.action_dim = dim
            self.image_keys = ("external_cam", "wrist_cam")
            self.optional_image_keys = ("right_cam",)

        def infer(self, payload):
            seen_payloads.append(payload)
            raw = np.tile(payload["state"], (50, 1)).astype(np.float32)
            actions = raw[:15].copy()
            return {"actions": actions, "raw_actions": raw, "raw_action_source": RAW_SOURCE}

    for adapter, space, dim in [
        ("sagevla_a2_franka", "joint_position", 8),
        ("sagevla_a2_franka_eef", "cartesian_position", 7),
    ]:
        server = HTTPServer(("127.0.0.1", 0), http_handler(FakeFrankaRuntime(dim)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            item = LocalModel.from_mapping(
                {
                    "name": adapter,
                    "url": "https://huggingface.co/InternRobotics/SageVLA-A2-base",
                    "revision": "a" * 40,
                    "action_space": space,
                    "action_dim": dim,
                    "control_hz": 15,
                    "max_horizon": 15,
                    "endpoint": f"http://127.0.0.1:{server.server_port}",
                    "backend_options": {"adapter": adapter, "num_steps": 10},
                }
            )
            img = np.full((4, 6, 3), 7, dtype=np.uint8)
            obs = pb.Observation(
                control_step=15,
                instruction="open drawer",
                state={
                    "joint_position": tensor_from_numpy(np.arange(7, dtype=np.float32) * 0.1),
                    "gripper_position": tensor_from_numpy(np.array([0.4], dtype=np.float32)),
                    "cartesian_position": tensor_from_numpy(np.array([0.5, 0.0, 0.3, 0.1, 0.2, -0.1], dtype=np.float32)),
                },
                sensors=[
                    pb.Image(sensor_id="head_image", encoding=pb.RAW_RGB, width=6, height=4, data=img.tobytes()),
                    pb.Image(sensor_id="left_image", encoding=pb.RAW_RGB, width=6, height=4, data=img.tobytes()),
                    pb.Image(sensor_id="right_image", encoding=pb.RAW_RGB, width=6, height=4, data=(img + 1).tobytes()),
                ],
            )
            backend = VLABackend({})
            await backend.start_session(item, {"robot_type": "franka"})
            output = await backend.infer(item, obs)
            await backend.end_session()
            assert isinstance(output, dict)
            assert output["actions"].shape == (15, dim)
            assert output["raw_actions"].shape == (50, dim)
            plan = make_action_plan(output, item, sequence=1, start_step=15)
            assert list(plan.actions.shape) == [15, dim]
            assert list(plan.raw_actions.shape) == [50, dim]
            assert seen_payloads[-1]["control_step"] == 15
            assert seen_payloads[-1]["right_cam"][0, 0, 0] == 8
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


@pytest.mark.asyncio
async def test_so101_adapter_defaults_to_current_joint_frame_and_preserves_evidence():
    state = np.array([10.0, -20.0, 30.0, 40.0, -50.0, 25.0], dtype=np.float32)
    seen = {}

    class FakeSO101Runtime:
        action_dim = 6
        image_keys = ("external_cam", "wrist_cam")

        def infer(self, payload):
            seen.update(payload)
            raw = np.tile(payload["state"], (50, 1)).astype(np.float32)
            return {"actions": raw[:30], "raw_actions": raw, "raw_action_source": RAW_SOURCE}

    server = HTTPServer(("127.0.0.1", 0), http_handler(FakeSO101Runtime()))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        item = LocalModel.from_mapping(
            {
                "name": "sagevla-so101",
                "url": "https://huggingface.co/InternRobotics/SageVLA-A2-base",
                "revision": "b" * 40,
                "action_space": "joint_position",
                "action_dim": 6,
                "control_hz": 30,
                "max_horizon": 30,
                "endpoint": f"http://127.0.0.1:{server.server_port}",
                "backend_options": {"robot_type": "so101", "adapter": "sagevla_a2_so101"},
            }
        )
        img = np.zeros((4, 4, 3), dtype=np.uint8)
        obs = pb.Observation(
            control_step=30,
            instruction="stack cubes",
            state={
                "joint_position": tensor_from_numpy(state[:5]),
                "gripper_position": tensor_from_numpy(state[5:]),
            },
            sensors=[
                pb.Image(sensor_id="head_image", encoding=pb.RAW_RGB, width=4, height=4, data=img.tobytes()),
                pb.Image(sensor_id="left_image", encoding=pb.RAW_RGB, width=4, height=4, data=img.tobytes()),
            ],
        )
        backend = VLABackend({})
        await backend.start_session(item, {"robot_type": "so101"})
        output = await backend.infer(item, obs)
        await backend.end_session()
        # Current frame: shoulder_lift (-20) and elbow_flex (30) are NOT legacy-shifted by +90/-1!
        np.testing.assert_array_equal(seen["state"], state)
        assert seen["control_step"] == 30
        np.testing.assert_array_equal(output["actions"][0], state)
        assert output["raw_actions"].shape == (50, 6)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_cli_validation_and_example_configs(sagevla_assets):
    ckpt_ft, ckpt_base, source, base_model = sagevla_assets
    args = parse_args(
        [
            "sagevla_a2",
            "--robot-type",
            "yam",
            "--checkpoint",
            str(ckpt_ft),
            "--source-root",
            str(source),
            "--base-model",
            str(base_model),
            "--sagevla-return-steps",
            "30",
            "--port",
            "8210",
        ]
    )
    assert args.model == "sagevla_a2" and args.sagevla_return_steps == 30

    # Robots outside the RoboColosseum contract are rejected
    with pytest.raises(SystemExit):
        parse_args(["sagevla_a2", "--robot-type", "g1", "--checkpoint", str(ckpt_ft), "--port", "8212"])
    # Embodiment mismatch with checkpoint stats fails closed at startup
    with pytest.raises(SystemExit):
        parse_args(
            [
                "sagevla_a2",
                "--robot-type",
                "so101",
                "--checkpoint",
                str(ckpt_base),
                "--source-root",
                str(source),
                "--base-model",
                str(base_model),
                "--port",
                "8213",
            ]
        )

    root = Path(__file__).resolve().parents[1]
    for cfg_name in (
        "configs/local-runtime-yam-sagevla-a2.yaml.example",
        "configs/local-runtime-franka-sagevla-a2.yaml.example",
        "configs/local-runtime-so101-sagevla-a2.yaml.example",
    ):
        cfg = RuntimeConfig.from_yaml(root / cfg_name)
        assert cfg.models
        assert all(item.max_horizon == 15 for item in cfg.models.values())

    # DroidBackend also validates both Franka SageVLA-A2 entries directly
    franka_cfg = RuntimeConfig.from_yaml(root / "configs/local-runtime-franka-sagevla-a2.yaml.example")
    droid = DroidBackend(franka_cfg.backend_options)
    for item in franka_cfg.models.values():
        droid.validate(item)
        with pytest.raises(ValueError):
            droid.validate(replace(item, action_dim=99))
