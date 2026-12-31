import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
msgpack = pytest.importorskip("msgpack")
msgpack_numpy = pytest.importorskip("msgpack_numpy")

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends.base import LocalModel, ModelServiceError
from colosseum_policy_server.backends.macrocosm import (
    CAMERAS, DEFAULT_HEAD, HORIZON, MacrocosmBackend, Station, gripper_command)
from colosseum_policy_server.key_client import is_macrocosm, key_provider
from colosseum_policy_server.tensors import tensor_from_numpy

OPTIONS = {"endpoint": "https://model.example", "identity": "macrocosm-model"}
MODEL = LocalModel.from_mapping({
    "name": "macrocosm-yam", "url": "https://huggingface.co/NUSMAGIC/macrocosm-yam", "revision": "0" * 40,
    "action_space": "joint_position", "action_dim": 14, "control_hz": 30, "max_horizon": 64,
    "endpoint": "ws://127.0.0.1:8000", "backend_options": {"backend": "macrocosm", "robot_type": "yam"}})
DESCRIBE = {"protocol": "model-serving-v1", "model": "macrocosm-model", "ready": True, "server_instance_id": "abc",
            "metadata": {"action_horizon": 32, "action_fps": 15.0, "video_fps": 15.0,
                         "views": list(CAMERAS), "geometry": [[480, 640], [256, 336]]}}


def test_head_camera_is_the_setup_extrinsic_in_ros_optical_axes():
    head = np.asarray(DEFAULT_HEAD)
    assert np.allclose(head[:3, :3].T @ head[:3, :3], np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(head[:3, :3]), 1, atol=1e-6)
    assert np.allclose(head[:3, 2], [0, 0.358368, -0.933580], atol=1e-6)  # looks forward and 69 degrees down
    assert np.allclose(head[:3, 0], [1, 0, 0])  # image right is rig right
    assert np.allclose(head[:3, 3], [0.0001, 0.020719, 0.884339], atol=1e-6)


def test_fk_places_tools_in_the_rig_frame():
    tools, cameras = Station().poses(np.zeros(12))
    assert np.allclose(tools["left"][:3, 3], [-0.25, 0.225, 0.173], atol=2e-3)
    assert np.allclose(tools["right"][:3, 3], [0.25, 0.225, 0.173], atol=2e-3)
    assert cameras["left"][2, 2] < 0  # wrist camera looks down at the table


def test_ik_reaches_fk_poses():
    station, rng = Station(), np.random.default_rng(0)
    for _ in range(10):
        q = rng.uniform([-0.5, 0.3, 0.3, -0.8, -0.8, -0.8] * 2, [0.5, 1.5, 1.5, 0.8, 0.8, 0.8] * 2)
        station.data.qpos[:] = q
        tools, _ = station._frames(q)
        solved = station.ik(tools, q + rng.normal(0, 0.05, 12))
        assert solved is not None
        reached, _ = station._frames(solved)
        for arm in ("left", "right"):
            assert np.linalg.norm(reached[arm][:3, 3] - tools[arm][:3, 3]) < 3e-3


def test_gripper_command_curve():
    assert np.allclose(gripper_command(np.array([0.0, 0.019, 0.0855, 0.095])), [0, 0, 0.9, 1], atol=1e-3)


def test_key_provider_names_the_macrocosm_token():
    assert is_macrocosm(MODEL)
    assert key_provider(MODEL, {}) == "macrocosm-yam"


def _observation(joints, grippers=(1.0, 0.5)):
    obs = pb.Observation(instruction="pick up the cup")
    obs.state["joint_position"].CopyFrom(tensor_from_numpy(np.asarray(joints, np.float32)))
    obs.state["gripper_position"].CopyFrom(tensor_from_numpy(np.asarray(grippers, np.float32)))
    for sensor in CAMERAS.values():
        obs.sensors.add(sensor_id=sensor, encoding=pb.RAW_RGB, width=640, height=480,
                        data=np.full((480, 640, 3), 100, np.uint8).tobytes())
    return obs


async def test_infer_returns_30hz_joint_chunk(monkeypatch):
    backend, sent = MacrocosmBackend(OPTIONS), []
    still = np.tile([0, 0, 0, 1, 0, 0, 0], (HORIZON, 1)).astype(np.float32)
    reply = {f"{arm}_main_camera_trajectory_xyz_wxyz": still for arm in ("left", "right")}
    reply.update(left_gripper_width_m=np.full((HORIZON, 1), 0.095, np.float32),
                 right_gripper_width_m=np.zeros((HORIZON, 1), np.float32))

    def http(method, path, body=None, headers=None):
        sent.append((method, path, headers))
        if path == "/describe":
            return 200, json.dumps(DESCRIBE).encode()
        request = msgpack.unpackb(body, object_hook=msgpack_numpy.decode, raw=False)[0]
        assert request["caption"] == "pick up the cup" and request["head_main_camera_rgb"].shape == (1, 480, 640, 3)
        assert np.isclose(request["right_gripper_width_m"][0, 0], 0.0475)
        return 200, msgpack.packb([reply], default=msgpack_numpy.encode, use_bin_type=True)

    monkeypatch.setattr(backend, "_http", http)
    await backend.start_session(MODEL, {"api_key": "token", "run_id": "run1", "robot_type": "yam"})
    joints = np.array([0, 1.0, 1.0, -0.3, 0, 0] * 2)
    chunk = await backend.infer(MODEL, _observation(joints))
    assert chunk.shape == (2 * HORIZON, 14)
    assert np.allclose(chunk[-1, [*range(6), *range(7, 13)]], joints, atol=0.02)  # no motion predicted
    assert chunk[-1, 6] == pytest.approx(1) and chunk[-1, 13] == pytest.approx(0)
    assert sent[-1][2]["X-Policy-Incarnation"] == "abc"


async def test_refused_token_is_reported(monkeypatch):
    backend = MacrocosmBackend(OPTIONS)
    monkeypatch.setattr(backend, "_http", lambda *a, **k: (401, b"{}"))
    backend.meter = SimpleNamespace(refused=lambda status, reply: calls.append(status))
    calls = []
    backend.key = "token"
    with pytest.raises(ModelServiceError):
        backend._describe()
    assert calls == [401]
