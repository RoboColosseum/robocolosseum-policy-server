"""Offline unit tests for Franka VLA adapters and recording evidence."""
import asyncio
import json

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.vla import VLABackend, load_model_adapter
from colosseum_policy_server.model_adapters.flux_3_action import FluxActionAdapter
from colosseum_policy_server.model_adapters.franka_g05 import FrankaG05Adapter
from colosseum_policy_server.model_adapters.franka_lingbot import EXPECTED_METADATA, FrankaLingBotAdapter
from colosseum_policy_server.model_adapters.franka_vla import FrankaVLAAdapter
from colosseum_policy_server.tensors import tensor_from_numpy


def _model(adapter, *, action_space='joint_position', action_dim=8, control_hz=15, max_horizon=15, extra_options=None):
    options = {'adapter': adapter, **(extra_options or {})}
    return LocalModel.from_mapping({
        'name': adapter,
        'url': 'https://huggingface.co/example/model',
        'revision': 'a' * 40,
        'action_space': action_space,
        'action_dim': action_dim,
        'control_hz': control_hz,
        'max_horizon': max_horizon,
        'endpoint': 'ws://127.0.0.1:9100',
        'backend_options': options,
    })


def _observation(step=0, *, three_views=False):
    image = np.full((10, 12, 3), 7, dtype=np.uint8)
    sensors = [
        pb.Image(sensor_id='head_image', encoding=pb.RAW_RGB, width=12, height=10, data=image.tobytes()),
        pb.Image(sensor_id='left_image', encoding=pb.RAW_RGB, width=12, height=10, data=image.tobytes()),
    ]
    if three_views:
        sensors.append(pb.Image(sensor_id='right_image', encoding=pb.RAW_RGB, width=12, height=10, data=image.tobytes()))
    return pb.Observation(
        control_step=step,
        instruction='pick up cup',
        state={
            'joint_position': tensor_from_numpy(np.arange(7, dtype=np.float32) * 0.1),
            'gripper_position': tensor_from_numpy(np.array([0.25], dtype=np.float32)),
        },
        sensors=sensors,
    )


def test_vla_backend_loads_franka_adapters_and_forwards_evidence(monkeypatch):
    assert isinstance(load_model_adapter('flux_3_action', {}), FluxActionAdapter)
    assert isinstance(load_model_adapter('g05_site', {}), FrankaG05Adapter)
    assert isinstance(load_model_adapter('lingbot_vla_v2', {}), FrankaLingBotAdapter)

    async def run():
        backend = VLABackend({})
        model = _model('pi05_lerobot', action_space='joint_velocity')
        await backend.start_session(model, {'robot_type': 'franka'})

        async def fake_ws(endpoint, payload, *, validate_metadata=None):
            return (
                {'checkpoint': 'pi05-test', 'native_horizon': 15},
                {'actions': np.zeros((2, 8), dtype=np.float32), 'raw_actions_15x32': np.zeros((15, 32), dtype=np.float32)},
            )

        monkeypatch.setattr(backend.active, '_websocket', fake_ws)
        actions = await backend.infer(model, _observation(step=3))
        assert actions.shape == (2, 8)
        ev = backend.recording_evidence
        assert ev is not None
        assert ev['version'] == 1
        assert ev['source'] == 'franka_vla'
        assert ev['checkpoint_metadata']['checkpoint'] == 'pi05-test'
        assert 'native.raw_actions_15x32' in ev['policy_outputs']
        json.dumps(ev, allow_nan=False)
        await backend.end_session()

    asyncio.run(run())


def test_flux_3_action_resizes_three_views_and_records_evidence(monkeypatch):
    adapter = FluxActionAdapter({})
    model = _model('flux_3_action', max_horizon=32)

    async def fake_ws(endpoint, payload, *, validate_metadata=None):
        assert payload['observation/wrist_image_left'].shape == (360, 640, 3)
        assert payload['observation/exterior_image_1_left'].shape == (360, 640, 3)
        assert payload['observation/exterior_image_2_left'].shape == (360, 640, 3)
        return (
            {'checkpoint': 'flux-3'},
            {'action': np.zeros((32, 8), dtype=np.float32), 'native_recording': {'steps': 10}},
        )

    monkeypatch.setattr(adapter, '_websocket', fake_ws)
    actions = asyncio.run(adapter.infer(model, _observation(step=1, three_views=True)))
    assert actions.shape == (32, 8)
    assert adapter.recording_evidence['adapter'] == 'flux_3_action'
    assert adapter.recording_evidence['checkpoint_metadata']['native_recording'] == {'steps': 10}


def test_franka_g05_lifecycle_and_validation(monkeypatch):
    adapter = FrankaG05Adapter({})
    model = _model('g05_site', max_horizon=1)

    async def fake_ws(endpoint, payload, *, validate_metadata=None):
        assert payload['embodiment_type'] == 'Droid_Franka'
        return {'checkpoint': 'g05'}, {'action': {'right_arm': np.zeros(7), 'right_gripper': np.array([0.2])}}

    async def run():
        await adapter.start_session(model, {'robot_type': 'franka'})
        monkeypatch.setattr(adapter, '_websocket', fake_ws)
        actions = await adapter.infer(model, _observation(step=2))
        assert actions.shape == (1, 8)
        assert actions[0, 7] == pytest.approx(0.8)
        assert adapter.recording_evidence['checkpoint_metadata']['checkpoint'] == 'g05'
        await adapter.end_session()

    asyncio.run(run())


def test_franka_lingbot_validates_greeting_and_gripper(monkeypatch):
    adapter = FrankaLingBotAdapter({})
    model = _model('lingbot_vla_v2', max_horizon=25, extra_options={'runtime_profile': 'lingbot-v2-test'})
    good_greeting = {**EXPECTED_METADATA, 'revision': model.revision, 'runtime_profile': 'lingbot-v2-test'}

    async def fake_ws(endpoint, payload):
        return good_greeting, {'actions': np.full((4, 8), 0.5, dtype=np.float32)}

    monkeypatch.setattr(adapter, '_websocket', fake_ws)
    actions = asyncio.run(adapter.infer(model, _observation(step=4)))
    assert actions.shape == (4, 8)
    assert adapter.recording_evidence['adapter'] == 'lingbot_vla_v2'

    async def bad_greeting_ws(endpoint, payload):
        return {'action_space': 'wrong'}, {'actions': np.zeros((4, 8), dtype=np.float32)}

    monkeypatch.setattr(adapter, '_websocket', bad_greeting_ws)
    with pytest.raises(ValueError, match='metadata mismatch'):
        asyncio.run(adapter.infer(model, _observation(step=5)))
