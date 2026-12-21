"""Dream-1 on a Franka (DROID): the wire to Dream's Franka IK, checked offline with a fake SDK."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends import dreamlabs
from colosseum_policy_server.backends.auto import AutoBackend
from colosseum_policy_server.local_runtime import RuntimeConfig
from colosseum_policy_server.tensors import tensor_from_numpy

CONFIG = Path(__file__).parents[1] / 'configs/local-runtime-franka-dreamlabs.yaml.example'
REST = list(dreamlabs.FRANKA_REST_RAD)


def dream_model():
    config = RuntimeConfig.from_yaml(CONFIG)
    return config, next(item for item in config.models.values() if item.name == 'dream-1')


def observation(joints=(0.1,) * 7, grip=0.0, sensors=('head_image', 'left_image', 'right_image')):
    obs = pb.Observation(instruction='put the marker in the cup')
    obs.state['joint_position'].CopyFrom(tensor_from_numpy(np.asarray(joints, np.float32)))
    obs.state['gripper_position'].CopyFrom(tensor_from_numpy(np.asarray([grip], np.float32)))
    for name in sensors:
        obs.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=4, height=4,
                        data=np.zeros((4, 4, 3), np.uint8).tobytes())
    return obs


@pytest.fixture
def fake_dream(monkeypatch):
    calls = []

    class Client:
        session_id = 'test'

        def policy(self, options):
            calls.append(options)

        def wait_for_ik(self, timeout):
            calls.append(('wait_for_ik', timeout))

        def close(self):
            calls.append('closed')

    monkeypatch.setitem(sys.modules, 'dream', SimpleNamespace(DreamClient=Client))
    monkeypatch.setattr(dreamlabs, '_dream_ik_installed', lambda: True)
    monkeypatch.setattr(dreamlabs, '_franka_arm_file', lambda tcp: f'/tmp/franka-{tcp:g}.json')
    return calls


def test_auto_dispatches_dream_on_franka(monkeypatch):
    config, model = dream_model()
    start = AsyncMock()
    monkeypatch.setattr(dreamlabs.DreamLabsBackend, 'start_session', start)
    backend = AutoBackend(config.backend_options)
    asyncio.run(backend.start_session(model, {'robot_type': 'franka'}))
    assert isinstance(backend.active, dreamlabs.DreamLabsBackend)
    assert backend.active.robot == 'franka' and backend.active.action_dim == 8
    assert backend.active.plan_hz == 20 and backend.active.hold_asks == 0
    start.assert_awaited_once()


def test_droid_is_the_franka(monkeypatch):
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'droid'})
    assert backend.robot == 'franka' and backend.action_dim == 8


def test_franka_defaults_do_not_change_yam():
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'yam'})
    assert backend.plan_hz == dreamlabs.PLAN_HZ and backend.hold_asks == dreamlabs.HOLD_ASKS


def test_explicit_options_win_over_franka_defaults():
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'franka',
                                          'hold_asks': 2, 'plan_hz': 30})
    assert backend.hold_asks == 2 and backend.plan_hz == 30


async def test_session_asks_dream_for_client_ik_and_waits_for_it(fake_dream):
    _, model = dream_model()
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'franka'})
    await backend.start_session(model, {'robot_type': 'franka'})
    policy, wait = fake_dream
    assert policy['robot'] == 'other_embodiment' and policy['strict'] is False
    assert policy['ik'] == {'arm': '/tmp/franka-0.165.json', 'head': 'eef'}
    assert policy['action_hz'] == 20 and policy['execution_horizon'] == 30 and policy['sync_above_ms'] == 900
    assert policy['embodiment']['action']['right_arm'] == [8, 15]
    assert wait == ('wait_for_ik', dreamlabs.IK_WAIT_S)
    await backend.end_session()
    assert fake_dream[-1] == 'closed'


async def test_session_without_dream_ik_fails_before_the_sdk(fake_dream, monkeypatch):
    _, model = dream_model()
    monkeypatch.setattr(dreamlabs, '_dream_ik_installed', lambda: False)
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'franka'})
    with pytest.raises(RuntimeError, match=r'dream_ik.*1\.0\.67'):
        await backend.start_session(model, {'robot_type': 'franka'})
    assert fake_dream == [] and backend.client is None


async def test_session_requires_the_8_value_contract(fake_dream):
    _, model = dream_model()
    model = model.__class__(**{**model.__dict__, 'action_dim': 14})
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'franka'})
    with pytest.raises(ValueError, match='8-D Franka'):
        await backend.start_session(model, {'robot_type': 'franka'})


def test_inputs_put_the_franka_on_the_right_arm(monkeypatch):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    monkeypatch.setattr(dreamlabs, '_black_jpeg', lambda: 'black')
    wire = dreamlabs._FrankaWire({})
    joints = [0.1, -0.2, 0.3, -2.0, 0.0, 1.5, 0.7]
    frames, state = wire.inputs(observation(joints, grip=0.8))
    assert frames == {'video.overhead': 'jpeg', 'video.wrist_r': 'jpeg', 'video.wrist_l': 'black'}
    np.testing.assert_allclose(state['state.right_arm'], joints, atol=1e-6)
    np.testing.assert_allclose(state['state.right_grip'], [0.2], atol=1e-6)  # DROID 0.8 closed = Dream 0.2 open
    assert state['state.left_arm'] == REST and state['state.left_grip'] == [1.0]
    assert wire.closed is True


def test_inputs_reject_a_grip_out_of_range(monkeypatch):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    with pytest.raises(ValueError, match=r'gripper must be in \[0, 1\]'):
        dreamlabs._FrankaWire({}).inputs(observation(grip=1.5))


def test_same_camera_for_both_views_is_refused():
    with pytest.raises(ValueError, match='must differ'):
        dreamlabs._FrankaWire({'external_sensor': 'left_image', 'wrist_sensor': 'left_image'})


@pytest.mark.parametrize('dream_grip, closed, command', [
    (0.43, False, 0.0),  # the pre-grasp that DROID's 0.5 cutoff used to snap shut stays open
    (0.43, True, 1.0),   # and a closed grip stays closed through the band
    (0.30, False, 1.0),
    (0.60, True, 0.0),
    (-0.1, False, 1.0),
    (1.2, True, 0.0),
])
def test_grip_hysteresis(dream_grip, closed, command):
    assert dreamlabs._franka_grip(dream_grip, closed) == command


def test_chunk_converts_grips_with_hysteresis_from_the_observed_grip():
    wire = dreamlabs._FrankaWire({})
    wire.closed = False
    rows = [[0.1] * 7 + [g] for g in (0.9, 0.43, 0.30, 0.43, 0.60)]
    chunk = wire.chunk({'q_l_chunk': [REST + [1.0]] * 5, 'q_r_chunk': rows})
    assert chunk.shape == (5, 8) and chunk.dtype == np.float32
    assert chunk[:, 7].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0]
    np.testing.assert_allclose(chunk[:, :7], 0.1, atol=1e-6)


@pytest.mark.parametrize('rows', [[[0.0] * 7], [[np.nan] * 8], []])
def test_chunk_rejects_malformed_replies(rows):
    with pytest.raises(ValueError):
        dreamlabs._FrankaWire({}).chunk({'q_l_chunk': rows, 'q_r_chunk': rows})


def test_commanded_parks_the_left_arm_and_flips_the_grip():
    wire = dreamlabs._FrankaWire({})
    commanded = wire.commanded(np.asarray([0.1] * 7 + [1.0], np.float32))
    assert commanded['q_l_chunk'] == REST + [1.0]
    np.testing.assert_allclose(commanded['q_r_chunk'], [0.1] * 7 + [0.0], atol=1e-6)
