"""Dream-1 on a bimanual SO-ARM101: the wire to Dream's SO-101 IK, checked offline with a fake SDK."""
import asyncio
import json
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

CONFIG = Path(__file__).parents[1] / 'configs/local-runtime-bi-so101.yaml.example'
POLICY = {'checkpoint': 'dreamlabs/dream-1-beta', 'strict': False, 'action_hz': 20, 'robot': 'other_embodiment',
          'ik': {'arm': 'so101_faas', 'head': 'eef'},
          'embodiment': {
              'state': {'left_arm': [0, 5], 'left_gripper': [5, 6], 'right_arm': [6, 11], 'right_gripper': [11, 12]},
              'action': {'left_arm': [0, 5], 'left_gripper': [5, 6], 'right_arm': [6, 11],
                         'right_gripper': [11, 12]},
              'video': {'overhead': 'observation.images.overhead', 'wrist_l': 'observation.images.wrist_l',
                        'wrist_r': 'observation.images.wrist_r'},
              'head_camera': 'overhead'},
          'timeout_ms': 30000, '_record': False}


def dream_model():
    config = RuntimeConfig.from_yaml(CONFIG)
    return config, next(item for item in config.models.values() if item.name == 'dream-1')


def observation(joints=(0,) * 10, grippers=(25, 75)):
    obs = pb.Observation(instruction='hand the cup to the other arm')
    obs.state['joint_position'].CopyFrom(tensor_from_numpy(np.asarray(joints, np.float32)))
    obs.state['gripper_position'].CopyFrom(tensor_from_numpy(np.asarray(grippers, np.float32)))
    for name in ('head_image', 'left_image', 'right_image'):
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

        def close(self):
            calls.append('closed')

    monkeypatch.setitem(sys.modules, 'dream', SimpleNamespace(DreamClient=Client))
    monkeypatch.setattr(dreamlabs, '_dream_ik_installed', lambda: True)
    return calls


def test_auto_dispatches_dream_on_bi_so101(monkeypatch):
    config, model = dream_model()
    start = AsyncMock()
    monkeypatch.setattr(dreamlabs.DreamLabsBackend, 'start_session', start)
    backend = AutoBackend(config.backend_options)
    asyncio.run(backend.start_session(model, {'robot_type': 'bi_so101'}))
    assert isinstance(backend.active, dreamlabs.DreamLabsBackend)
    assert backend.active.robot == 'bi_so101' and backend.active.action_dim == 12
    assert backend.active.checkpoint == 'dreamlabs/dream-1-beta'
    start.assert_awaited_once()


@pytest.mark.parametrize('robot', ['so101', 'yam'])
def test_auto_rejects_a_client_of_another_robot(robot):
    config, model = dream_model()
    with pytest.raises(ValueError, match='does not match'):
        asyncio.run(AutoBackend(config.backend_options).start_session(model, {'robot_type': robot}))


def test_auto_rejects_dream_on_another_robot():
    config, model = dream_model()
    model = model.__class__(**{**model.__dict__, 'backend_options': {'backend': 'dreamlabs', 'robot_type': 'droid'}})
    with pytest.raises(ValueError):
        asyncio.run(AutoBackend(config.backend_options).start_session(model, {'robot_type': 'droid'}))


async def test_session_asks_dream_for_client_ik_on_so101_arms(fake_dream):
    _, model = dream_model()
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta'})
    await backend.start_session(model, {'robot_type': 'bi_so101'})
    assert fake_dream == [POLICY]
    await backend.end_session()
    assert fake_dream[-1] == 'closed'


async def test_session_without_dream_ik_fails_before_the_sdk(fake_dream, monkeypatch):
    _, model = dream_model()
    monkeypatch.setattr(dreamlabs, '_dream_ik_installed', lambda: False)
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta'})
    with pytest.raises(RuntimeError, match=r"dream_ik.*dreamlabs==1\.0\.37"):
        await backend.start_session(model, {'robot_type': 'bi_so101'})
    assert fake_dream == [] and backend.client is None


async def test_session_requires_the_12_value_contract(fake_dream):
    _, model = dream_model()
    model = model.__class__(**{**model.__dict__, 'action_dim': 14})
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta'})
    with pytest.raises(ValueError, match='12-D bimanual SO101'):
        await backend.start_session(model, {'robot_type': 'bi_so101'})
    assert fake_dream == []


def test_unsupported_robot_is_refused():
    with pytest.raises(ValueError, match='yam, bi_so101, franka, so101'):
        dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'ur5e'})


def test_inputs_are_radians_grips_and_camera_roles(monkeypatch):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    wire = dreamlabs._So101Wire({})
    joints = [10, -20, 30, -40, 90, -10, 20, -30, 40, 180]
    frames, state = wire.inputs(observation(joints, (25, 75)))
    assert frames == {'video.overhead': 'jpeg', 'video.wrist_l': 'jpeg', 'video.wrist_r': 'jpeg'}
    assert set(state) == {'prompt', 'state.left_arm', 'state.left_grip', 'state.right_arm', 'state.right_grip'}
    assert state['prompt'] == 'hand the cup to the other arm'
    np.testing.assert_allclose(state['state.left_arm'], np.radians(joints[:5]))
    np.testing.assert_allclose(state['state.right_arm'], np.radians(joints[5:]))
    assert state['state.left_grip'] == [0.25] and state['state.right_grip'] == [0.75]
    # The client computes the hand poses and the gripper drives; the wire never sends them.
    assert not any('eef' in key or key.endswith('_gripper') for key in state)


def test_inputs_reject_malformed_observations(monkeypatch):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    wire = dreamlabs._So101Wire({})
    with pytest.raises(ValueError, match=r'grippers must be in \[0, 100\]'):
        wire.inputs(observation(grippers=(25, 101)))
    with pytest.raises(ValueError):
        wire.inputs(observation(joints=[0] * 12))
    obs = observation()
    del obs.sensors[2]
    with pytest.raises(ValueError):
        wire.inputs(obs)


def test_joint_sign_and_zero_options(monkeypatch):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    sign = [1, -1, 1, 1, -1] * 2
    zero = [0, 90, 0, 0, 0, 0, 90, 0, 0, 10]
    wire = dreamlabs._So101Wire({'joint_sign': sign, 'joint_zero_deg': zero})
    joints = np.array([10, 100, 30, 40, 50, 60, 70, 80, 90, 100], float)
    _, state = wire.inputs(observation(joints))
    expected = np.radians(np.asarray(sign) * (joints - zero))
    np.testing.assert_allclose(np.r_[state['state.left_arm'], state['state.right_arm']], expected, atol=1e-6)
    # A chunk holding those radians comes back as the same degrees.
    reply = {'q_l_chunk': [[*expected[:5], 0.25]], 'q_r_chunk': [[*expected[5:], 0.75]]}
    np.testing.assert_allclose(wire.chunk(reply)[0], np.r_[joints[:5], 25, joints[5:], 75], atol=1e-4)


@pytest.mark.parametrize('options,error', [
    ({'joint_sign': [1, -1, 1, 1, 2] * 2}, 'joint_sign values must each be 1 or -1'),
    ({'joint_sign': [1] * 5}, 'joint_sign must contain 10'),
    ({'joint_zero_deg': [0] * 9 + [float('nan')]}, 'joint_zero_deg must contain 10 finite'),
])
def test_invalid_joint_options(options, error):
    with pytest.raises(ValueError, match=error):
        dreamlabs._So101Wire(options)


def test_chunk_is_client_order_degrees_and_0_100_grippers():
    wire = dreamlabs._So101Wire({})
    left = [[0.1, 0.2, 0.3, 0.4, 0.5, -0.01], [0, 0, 0, 0, 0, 0.5]]
    right = [[-0.1, -0.2, -0.3, -0.4, -0.5, 1.01], [0, 0, 0, 0, 0, 0.25]]
    chunk = wire.chunk({'q_l_chunk': left, 'q_r_chunk': right})
    assert chunk.shape == (2, 12) and chunk.dtype == np.float32
    np.testing.assert_allclose(chunk[0, :5], np.degrees([0.1, 0.2, 0.3, 0.4, 0.5]), rtol=1e-6)
    np.testing.assert_allclose(chunk[0, 6:11], np.degrees([-0.1, -0.2, -0.3, -0.4, -0.5]), rtol=1e-6)
    np.testing.assert_allclose(chunk[:, [5, 11]], [[0, 100], [50, 25]])  # grips clipped to [0, 1], then 0-100


@pytest.mark.parametrize('left,right', [([], []), ([[0] * 7], [[0] * 7]), ([[0] * 6], [[0] * 6] * 2),
                                        ([[float('nan')] * 6], [[0] * 6]), ([[0] * 6], [[float('inf')] * 6])])
def test_invalid_chunks_are_rejected(left, right):
    with pytest.raises(ValueError):
        dreamlabs._So101Wire({}).chunk({'q_l_chunk': left, 'q_r_chunk': right})


def test_commanded_rows_are_dream_units():
    wire = dreamlabs._So101Wire({})
    target = np.array([10, 20, 30, 40, 50, 25, -10, -20, -30, -40, -50, 75], np.float32)
    commanded = wire.commanded(target)
    np.testing.assert_allclose(commanded['q_l_chunk'], [*np.radians([10, 20, 30, 40, 50]), 0.25], rtol=1e-6)
    np.testing.assert_allclose(commanded['q_r_chunk'], [*np.radians([-10, -20, -30, -40, -50]), 0.75], rtol=1e-6)
    reply = {key: [value] for key, value in commanded.items()}
    np.testing.assert_allclose(wire.chunk(reply)[0], target, rtol=1e-5)


async def test_infer_plays_dream_rows_in_client_units(fake_dream, monkeypatch):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    # The retry loop imports the SDK's error types; the fake SDK has none.
    monkeypatch.setitem(sys.modules, 'dream.errors', SimpleNamespace(
        DreamProtocolError=type('DreamProtocolError', (Exception,), {}),
        DreamAuthError=type('DreamAuthError', (Exception,), {}),
        DreamSessionExpired=type('DreamSessionExpired', (Exception,), {})))
    _, model = dream_model()
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'hold_asks': 0,
                                          'warmup_replies': 0, 'max_step_deg': 0, 'max_lead_deg': 0})
    await backend.start_session(model, {'robot_type': 'bi_so101'})
    sent, asked = [], []
    rows = np.zeros((48, 6))
    rows[:, :5] = np.radians(30)
    rows[:, 5] = 0.5

    class Client:
        session_id = 'test'
        mode = 'sync'

        def set_observation(self, frames, state, timestamp):
            sent.append((frames, state))

        def get_action(self, *, commanded):
            asked.append(commanded)
            return {'q_l_chunk': rows.tolist(), 'q_r_chunk': (-rows).tolist()}

        def refill_due(self, executed, remaining):
            return False

        def close(self):
            pass

    backend.client = Client()
    targets = await backend.infer(model, observation())
    assert targets.shape == (3, 12)
    np.testing.assert_allclose(targets[:, :5], 30, rtol=1e-5)
    np.testing.assert_allclose(targets[:, 6:11], -30, rtol=1e-5)
    np.testing.assert_allclose(targets[:, 5], 50)
    np.testing.assert_allclose(targets[:, 11], 0)  # -0.5 grip clipped to closed
    assert set(sent[0][0]) == {'video.overhead', 'video.wrist_l', 'video.wrist_r'}
    assert asked == [None]
    backend._ask(0.0)
    await backend.request
    np.testing.assert_allclose(asked[-1]['q_l_chunk'], [*np.radians([30] * 5), 0.5], rtol=1e-5)
    await backend.end_session()


def test_each_arm_of_a_pair_is_limited_and_eased_on_its_own():
    arms = dreamlabs._arm_joints(12)
    # The left arm moves 1 degree, the right 10: only the right is slowed, and the grippers not at all.
    target = np.array([[1] * 5 + [100] + [10] * 5 + [0]], np.float32)
    limited, shortened = dreamlabs.limit_steps(target, np.zeros(12), arms, 2.5)
    np.testing.assert_allclose(limited, [[1] * 5 + [100] + [2.5] * 5 + [0]], atol=1e-5)
    assert shortened == 1
    # Only the arm whose new plan starts far from its last command is eased in.
    chunk = np.zeros((48, 12), np.float32)
    last = np.array([1] * 5 + [50] + [30] * 5 + [50], np.float32)
    eased, blended = dreamlabs.blend_chunk(chunk, 0, last, arms, 2.5)
    assert blended
    np.testing.assert_array_equal(eased[:, :6], 0)
    np.testing.assert_allclose(eased[[0, 8, 16], 6], [30, 15, 0], atol=1e-4)
    np.testing.assert_array_equal(eased[:, 11], 0)


async def test_a_blocked_arm_does_not_hold_back_the_other(fake_dream, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    monkeypatch.setitem(sys.modules, 'dream.errors', SimpleNamespace(
        DreamProtocolError=type('DreamProtocolError', (Exception,), {}),
        DreamAuthError=type('DreamAuthError', (Exception,), {}),
        DreamSessionExpired=type('DreamSessionExpired', (Exception,), {})))
    _, model = dream_model()
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'hold_asks': 0,
                                          'warmup_replies': 0, 'max_step_deg': 2.5, 'max_lead_deg': 20,
                                          'raw_log_dir': str(tmp_path)})
    await backend.start_session(model, {'robot_type': 'bi_so101'})
    rows = np.zeros((48, 6))
    rows[:, :5] = np.radians(30)
    rows[:, 5] = 0.5
    per_key = {'action.left_grip': [[0.5]] * 48, 'action.right_grip': [[0.1]] * 48}

    class Client:
        session_id = 'test'
        mode = 'sync'

        def set_observation(self, frames, state, timestamp):
            pass

        def get_action(self, *, commanded):
            return {'q_l_chunk': rows.tolist(), 'q_r_chunk': (-rows).tolist(), 'per_key': per_key}

        def refill_due(self, executed, remaining):
            return False

        def close(self):
            pass

    backend.client = Client()
    # The left arm is at its plan; the right is 30 degrees from it, and stays there.
    joints = [30] * 5 + [0] * 5
    for _ in range(3):
        targets = await backend.infer(model, observation(joints))
        np.testing.assert_allclose(targets[:, :5], 30, atol=1e-4)
    # The right arm's targets moved 2.5 a step until they led it by 20, then waited.
    np.testing.assert_allclose(targets[:, 6:11], np.repeat([[-17.5], [-20], [-20]], 5, axis=1), atol=1e-4)
    await backend.end_session()
    # Steps 1-7 were cut from the plan's -30; the 8th met the lead cap at exactly 2.5.
    assert 'dreamlabs: shortened 7 steps to 2.5 degrees and eased in 0 chunks' in capsys.readouterr().out
    # A pair's raw log has both hands; each gripper's measured opening is in its own column.
    [log] = tmp_path.iterdir()
    [record] = [json.loads(line) for line in log.read_text().splitlines()]
    assert record['model'] == per_key
    assert record['measured_when_asked'] == [30] * 5 + [25] + [0] * 5 + [75]


def test_wire_round_trips_through_dream_client_ik(monkeypatch):
    """With Dream's IK installed (dreamlabs==1.0.37, Python 3.11+): the real client IK takes the wire's observation
    and solves a reply that holds both hands still back to the measured degrees. No network or key."""
    pytest.importorskip('dream_ik', reason="Install Dream's IK (docs/bi-so101.md) for the client IK check")
    from dream import client_ik, smoothing
    from dream.models import Model

    monkeypatch.setattr(dreamlabs, '_jpeg', lambda rgb: 'jpeg')
    model = Model(id='dreamlabs/dream-1-beta', owner='public', base_model='dreamlabs/dream-1-beta',
                  embodiment='yam', servable=True, created_at=None, cameras=['overhead', 'wrist_l', 'wrist_r'])
    ik = client_ik.ClientIK(dict(dreamlabs.SO101_IK), dreamlabs.PLAN_HZ, dreamlabs.SO101_BODY, model)
    assert {side: wire.joints for side, wire in ik.wires.items()} == {'left': 5, 'right': 5}
    wire = dreamlabs._So101Wire({})
    # so101_faas's rest pose, in degrees.
    joints = np.degrees([0.3409, -1.7104, 1.5285, 1.1724, -1.4119, -0.3722, -1.6763, 1.459, 1.0564, -1.4099])
    frames, state = wire.inputs(observation(joints, (30, 70)))
    sent_observation = {**state, **{key: [frame] for key, frame in frames.items()}}
    sent = ik.observe(sent_observation)
    np.testing.assert_array_equal(sent['state.left_arm'], np.zeros(6))  # a YAM-trained model's joint slots
    np.testing.assert_allclose(np.r_[sent['state.left_gripper'], sent['state.right_gripper']], [0.3, 0.7])
    per_key = {}
    for side, grip in (('left', 0.3), ('right', 0.7)):
        for part in ('eef_xyz', 'eef_rot6'):
            per_key[f'action.{side}_{part}'] = np.repeat(np.asarray(sent[f'state.{side}_{part}'])[None], 48, 0)
        per_key[f'action.{side}_grip'] = np.full((48, 1), grip)
    smoother = smoothing.SeamSmoother(dreamlabs.PLAN_HZ, None, client_ik.POSE_KEYS, None)
    reply = ik.solve({'per_key': per_key}, sent_observation, smoother, 0.1, None)
    chunk = wire.chunk(reply)
    assert chunk.shape == (48, 12)
    np.testing.assert_allclose(chunk[:, [5, 11]], np.tile([30, 70], (48, 1)), atol=1e-4)
    assert np.abs(chunk[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]] - joints).max() < 2  # degrees
