"""Dream-1 on a single SO-ARM101 (backends/dreamlabs_so101.py) and the SO-101 playback limits
(backends/dreamlabs.py), checked offline with a fake SDK."""
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends import dreamlabs, dreamlabs_so101 as so101
from colosseum_policy_server.backends.auto import AutoBackend
from colosseum_policy_server.local_runtime import RuntimeConfig
from colosseum_policy_server.tensors import tensor_from_numpy

CONFIG = Path(__file__).parents[1] / 'configs/local-runtime-so101-dreamlabs.yaml.example'
# Dream-1 for a single SO-101 as the Router registered it.
ROUTER_RECORD = {'url': 'https://huggingface.co/dreamlabs/dream-1',
                 'revision': '0000000000000000000000000000000000000000',
                 'action_space': 'joint_position', 'action_dim': 6, 'control_hz': 30, 'max_horizon': 48}


def dream_model():
    config = RuntimeConfig.from_yaml(CONFIG)
    return config, next(item for item in config.models.values() if item.name == 'dream-1')


def observation(joints=(0,) * 5, gripper=40, sensors=('head_image', 'left_image')):
    obs = pb.Observation(instruction='put the cube in the bowl')
    obs.state['joint_position'].CopyFrom(tensor_from_numpy(np.asarray(joints, np.float32)))
    obs.state['gripper_position'].CopyFrom(tensor_from_numpy(np.asarray([gripper], np.float32)))
    for name in sensors:
        obs.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=4, height=4,
                        data=np.full((4, 4, 3), 128, np.uint8).tobytes())
    return obs


@pytest.fixture
def frames(monkeypatch):
    """Name each frame by its content instead of encoding it: 'jpeg' for a camera, 'black' for the parked wrist."""
    monkeypatch.setattr(so101, 'encode_jpeg_16x9', lambda rgb: 'jpeg' if rgb.any() else 'black')
    monkeypatch.setattr(so101, '_BLACK_JPEG_CACHE', None)


@pytest.fixture
def fake_dream(monkeypatch):
    calls = []

    class Client:
        session_id = 'test'

        def policy(self, options):
            calls.append(options)

        def wait_for_ik(self, timeout_s):
            calls.append(('wait_for_ik', timeout_s))
            return True

        def close(self):
            calls.append('closed')

    monkeypatch.setitem(sys.modules, 'dream', SimpleNamespace(DreamClient=Client))
    monkeypatch.setattr(dreamlabs, '_dream_ik_installed', lambda: True)
    return calls


def test_config_matches_the_router_record():
    _, model = dream_model()
    assert model.public_spec() == ROUTER_RECORD
    assert model.model_type == 'vla'
    assert model.backend_options == {'backend': 'dreamlabs', 'robot_type': 'so101'}


def test_auto_dispatches_dream_on_so101_with_the_tested_settings(monkeypatch):
    config, model = dream_model()
    start = AsyncMock()
    monkeypatch.setattr(dreamlabs.DreamLabsBackend, 'start_session', start)
    backend = AutoBackend(config.backend_options)
    asyncio.run(backend.start_session(model, {'robot_type': 'so101'}))
    active = backend.active
    assert isinstance(active, dreamlabs.DreamLabsBackend)
    assert active.robot == 'so101' and active.action_dim == 6
    assert isinstance(active._wire, so101._SingleArmSo101Wire)
    assert (active.checkpoint, active.plan_hz, active.hold_asks) == ('dreamlabs/dream-1-beta', 20, 0)
    # The real-arm settings: with the defaults (snap, 4 degrees) the gripper hardly ever opens and the arm is faster.
    assert active._wire.grip_mode == 'follow'
    assert 0 < active.max_step_deg <= 2.5 and active.max_lead_deg == 20
    assert active.raw_log_dir is not None
    start.assert_awaited_once()


def test_defaults_by_robot():
    single = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'so101'})
    assert (single.plan_hz, single.hold_asks, single._wire.grip_mode) == (30, 0, 'snap')
    for robot in ('yam', 'bi_so101'):
        backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': robot})
        assert (backend.plan_hz, backend.hold_asks) == (dreamlabs.PLAN_HZ, dreamlabs.HOLD_ASKS)
    for robot, arms in (('so101', [range(5)]), ('bi_so101', [range(5), range(6, 11)])):
        backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': robot})
        assert (backend.max_step_deg, backend.max_lead_deg, backend.raw_log_dir) == (4, 20, None)
        assert [list(joints) for joints in backend._arms] == [list(joints) for joints in arms]
    # The YAM's radians are never limited, whatever the options say.
    yam = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'max_step_deg': 1})
    assert yam._arms == []


@pytest.mark.parametrize('name,value', [('max_step_deg', -1), ('max_lead_deg', float('nan')),
                                        ('max_step_deg', '2.5'), ('max_lead_deg', True)])
def test_invalid_limit_options(name, value):
    with pytest.raises(ValueError, match=f'{name} must be a number of degrees'):
        dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'so101', name: value})


@pytest.mark.parametrize('robot', ['bi_so101', 'yam'])
def test_auto_rejects_a_client_of_another_robot(robot):
    config, model = dream_model()
    with pytest.raises(ValueError, match='does not match'):
        asyncio.run(AutoBackend(config.backend_options).start_session(model, {'robot_type': robot}))


# The next plan lands after 24 rows at either rate; the arm stops for every reply only when replies take longer
# than 1.2 s at 20 rows a second, 0.9 s at 30.
@pytest.mark.parametrize('plan_hz,sync_ms', [(20, 1200), (30, 900)])
async def test_session_uses_the_one_arm_file_and_waits_for_ik(fake_dream, tmp_path, plan_hz, sync_ms):
    _, model = dream_model()
    arm_file = tmp_path / 'so101_one_arm.json'
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'so101',
                                          'arm_file': str(arm_file), 'plan_hz': plan_hz})
    await backend.start_session(model, {'robot_type': 'so101'})
    assert fake_dream == [
        {'checkpoint': 'dreamlabs/dream-1-beta', 'strict': False, 'robot': 'other_embodiment',
         'embodiment': so101.SO101_ONE_ARM_BODY, 'ik': {'arm': str(arm_file), 'head': 'eef'},
         'action_hz': plan_hz, 'execution_horizon': 24, 'sync_above_ms': sync_ms, 'timeout_ms': 30000,
         '_record': False},
        ('wait_for_ik', 60.0)]
    await backend.end_session()
    assert fake_dream[-1] == 'closed'


@pytest.mark.parametrize('plan_hz,sync_ms', [(20, 1200), (30, 900)])
def test_fine_tuned_checkpoint_runs_its_own_joint_head(plan_hz, sync_ms):
    config = so101._SingleArmSo101Wire({}).policy_config('dream-1-ft:so101', plan_hz)
    assert config == {'checkpoint': 'dream-1-ft:so101', 'action_hz': plan_hz, 'execution_horizon': 24,
                      'sync_above_ms': sync_ms, 'timeout_ms': 30000, '_record': False}


async def test_session_without_dream_ik_fails_before_the_sdk(fake_dream, monkeypatch):
    _, model = dream_model()
    monkeypatch.setattr(dreamlabs, '_dream_ik_installed', lambda: False)
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'so101'})
    with pytest.raises(RuntimeError, match=r'dream_ik'):
        await backend.start_session(model, {'robot_type': 'so101'})
    assert fake_dream == [] and backend.client is None


async def test_session_requires_the_6_value_contract(fake_dream):
    _, model = dream_model()
    model = model.__class__(**{**model.__dict__, 'action_dim': 12})
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'so101'})
    with pytest.raises(ValueError, match='6-D SO101'):
        await backend.start_session(model, {'robot_type': 'so101'})
    assert fake_dream == []


def test_inputs_drive_the_right_arm_and_park_the_left(frames):
    wire = so101._SingleArmSo101Wire({})
    joints = [10, -20, 30, -40, 90]
    sent, state = wire.inputs(observation(joints, 40))
    # The wrist camera fills wrist_r; the parked arm's wrist is black.
    assert sent == {'video.overhead': 'jpeg', 'video.wrist_r': 'jpeg', 'video.wrist_l': 'black'}
    assert set(state) == {'prompt', 'state.left_arm', 'state.left_grip', 'state.right_arm', 'state.right_grip'}
    assert state['prompt'] == 'put the cube in the bowl'
    np.testing.assert_allclose(state['state.right_arm'], np.radians(joints), rtol=1e-6)
    assert state['state.right_grip'] == [0.4]
    assert state['state.left_arm'] == list(so101.SO101_LEFT_PARK_RAD) and state['state.left_grip'] == [1.0]
    assert wire._prev_closed is False
    wire.inputs(observation(joints, 30))
    assert wire._prev_closed is True  # below 31 on 0..100


def test_camera_options_pick_the_sensors(frames):
    wire = so101._SingleArmSo101Wire({'external_sensor': 'top', 'wrist_sensor': 'wrist'})
    sent, _ = wire.inputs(observation(sensors=('top', 'wrist')))
    assert sent == {'video.overhead': 'jpeg', 'video.wrist_r': 'jpeg', 'video.wrist_l': 'black'}
    with pytest.raises(ValueError):
        so101._SingleArmSo101Wire({}).inputs(observation(sensors=('top', 'wrist')))
    with pytest.raises(ValueError, match='must differ'):
        so101._SingleArmSo101Wire({'external_sensor': 'top', 'wrist_sensor': 'top'})


def test_inputs_reject_malformed_observations(frames):
    wire = so101._SingleArmSo101Wire({})
    with pytest.raises(ValueError, match=r'gripper_position must be in \[0, 100\]'):
        wire.inputs(observation(gripper=101))
    with pytest.raises(ValueError):
        wire.inputs(observation(joints=[0] * 10))  # a bimanual state
    with pytest.raises(ValueError):
        wire.inputs(observation(sensors=('head_image',)))  # no wrist camera
    obs = observation()
    obs.instruction = ' '
    with pytest.raises(ValueError, match='instruction is empty'):
        wire.inputs(obs)


def test_joint_sign_and_zero_options(frames):
    sign, zero = [1, -1, 1, 1, -1], [0, 90, 0, 0, 10]
    wire = so101._SingleArmSo101Wire({'joint_sign': sign, 'joint_zero_deg': zero})
    joints = np.array([10, 100, 30, 40, 50], float)
    _, state = wire.inputs(observation(joints))
    expected = np.radians(np.asarray(sign) * (joints - zero))
    np.testing.assert_allclose(state['state.right_arm'], expected, atol=1e-6)
    # A chunk holding those radians comes back as the same degrees.
    np.testing.assert_allclose(wire.chunk({'q_r_chunk': [[*expected, 0.8]]})[0], [*joints, 80], atol=1e-4)


@pytest.mark.parametrize('options,error', [
    ({'joint_sign': [1, -1, 1, 1, 2]}, 'joint_sign values must each be 1 or -1'),
    ({'joint_sign': [1] * 10}, 'joint_sign must contain 5 finite'),
    ({'joint_zero_deg': [0] * 4 + [float('nan')]}, 'joint_zero_deg must contain 5 finite'),
    ({'so101_tcp_mode': 'open'}, "so101_tcp_mode must be 'closed' or 'half_open'"),
    ({'tcp_m': [0, 0]}, 'tcp_m must contain 3 finite'),
    ({'grip_mode': 'open'}, "grip_mode must be 'snap' or 'follow'"),
])
def test_invalid_options(options, error):
    with pytest.raises(ValueError, match=error):
        so101._SingleArmSo101Wire(options)


def test_tool_point_options():
    assert so101._SingleArmSo101Wire({}).tcp_m == so101.DEFAULT_TCP_M
    assert so101._SingleArmSo101Wire({'so101_tcp_mode': 'half_open'}).tcp_m == so101.HALF_OPEN_TCP_M
    assert so101._SingleArmSo101Wire({'tcp_m': [0.01, 0, -0.09]}).tcp_m == (0.01, 0.0, -0.09)


@pytest.mark.parametrize('grip,prev_closed,expected', [
    (0.80, False, 80.0), (0.80, True, 80.0),   # open: as answered
    (0.40, False, 4.0), (-0.5, False, 4.0),    # closing: a firm 4
    (0.50, False, 52.0), (0.555, False, 55.5),  # deadband from open: stays open, at least 52
    (0.50, True, 4.0),                          # deadband from closed: stays closed
])
def test_grip_hysteresis(grip, prev_closed, expected):
    assert so101.so101_grip_hysteresis_0_100(grip, prev_closed) == pytest.approx(expected)


def test_chunk_is_the_right_arms_degrees_with_grip_hysteresis():
    wire = so101._SingleArmSo101Wire({})
    joints = np.radians([0, -30, 45, 60, -90])
    right = np.column_stack([np.tile(joints, (4, 1)), [0.80, 0.50, 0.40, 0.50]])
    # The parked arm's rows are dropped, whatever they hold.
    chunk = wire.chunk({'q_r_chunk': right, 'q_l_chunk': [[float('nan')] * 7]})
    assert chunk.shape == (4, 6) and chunk.dtype == np.float32
    np.testing.assert_allclose(chunk[:, :5], np.tile([0, -30, 45, 60, -90], (4, 1)), atol=1e-4)
    np.testing.assert_allclose(chunk[:, 5], [80, 52, 4, 4])


def test_follow_sends_the_models_grip_as_answered():
    wire = so101._SingleArmSo101Wire({'grip_mode': ' Follow '})
    wire._prev_closed = True  # a closed gripper reopens as soon as the model says so
    right = np.column_stack([np.zeros((5, 5)), [0.2, 0.45, 0.5, 1.01, -0.01]])
    np.testing.assert_allclose(wire.chunk({'q_r_chunk': right})[:, 5], [20, 45, 50, 100, 0], atol=1e-4)


@pytest.mark.parametrize('rows', [[], [[0] * 7], [[0] * 5], [0] * 6, [[float('nan')] * 6], [[float('inf')] * 6]])
def test_invalid_chunks_are_rejected(rows):
    with pytest.raises(ValueError):
        so101._SingleArmSo101Wire({}).chunk({'q_r_chunk': rows, 'q_l_chunk': [[0] * 6]})


def test_commanded_rows_park_the_left_arm():
    wire = so101._SingleArmSo101Wire({})
    commanded = wire.commanded(np.array([10, 20, 30, 40, 50, 25], np.float32))
    np.testing.assert_allclose(commanded['q_r_chunk'], [*np.radians([10, 20, 30, 40, 50]), 0.25], rtol=1e-6)
    assert commanded['q_l_chunk'] == [*so101.SO101_LEFT_PARK_RAD, 1.0]


class PlayClient:
    """A dream client whose replies are the given q_r_chunk rows (radians, then the grip), and per_key if given."""
    session_id = 'test'
    mode = 'sync'

    def __init__(self, *replies, per_key=None):
        self.replies, self.per_key, self.sent, self.asked = list(replies), per_key, [], []

    def set_observation(self, frames, state, timestamp):
        self.sent.append((frames, state))

    def get_action(self, *, commanded):
        self.asked.append(commanded)
        rows = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        reply = {'q_r_chunk': np.asarray(rows).tolist(), 'q_l_chunk': np.zeros((len(rows), 6)).tolist()}
        if self.per_key is not None:
            reply['per_key'] = self.per_key
        return reply

    def refill_due(self, executed, remaining):
        return False

    def close(self):
        pass


def plan(degrees, grip=0.8, rows=48):
    """A chunk holding every joint at `degrees` and the grip, in Dream's units."""
    return np.column_stack([np.full((rows, 5), np.radians(degrees)), np.full(rows, grip)])


@pytest.fixture
def sdk_errors(monkeypatch):
    # The retry loop imports the SDK's error types; the fake SDK has none.
    monkeypatch.setitem(sys.modules, 'dream.errors', SimpleNamespace(
        DreamProtocolError=type('DreamProtocolError', (Exception,), {}),
        DreamAuthError=type('DreamAuthError', (Exception,), {}),
        DreamSessionExpired=type('DreamSessionExpired', (Exception,), {})))


async def started(options, tmp_path):
    _, model = dream_model()
    backend = dreamlabs.DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta', 'robot_type': 'so101',
                                          'warmup_replies': 0, 'arm_file': str(tmp_path / 'arm.json'), **options})
    await backend.start_session(model, {'robot_type': 'so101'})
    return model, backend


async def test_infer_plays_the_right_arms_rows_in_client_units(fake_dream, frames, sdk_errors, tmp_path):
    model, backend = await started({'max_step_deg': 0, 'max_lead_deg': 0}, tmp_path)
    backend.client = client = PlayClient(plan(30))
    sent, asked = client.sent, client.asked
    targets = await backend.infer(model, observation())
    assert targets.shape == (3, 6)
    np.testing.assert_allclose(targets[:, :5], 30, rtol=1e-5)
    np.testing.assert_allclose(targets[:, 5], 80)
    assert sent[0][0] == {'video.overhead': 'jpeg', 'video.wrist_r': 'jpeg', 'video.wrist_l': 'black'}
    assert asked == [None]  # hold_asks 0: the first reply is played
    backend._ask(0.0)
    await backend.request
    np.testing.assert_allclose(asked[-1]['q_r_chunk'], [*np.radians([30] * 5), 0.8], rtol=1e-5)
    assert asked[-1]['q_l_chunk'] == [*so101.SO101_LEFT_PARK_RAD, 1.0]
    await backend.end_session()


def test_limit_steps_slows_an_arms_joints_together():
    arms = dreamlabs._arm_joints(6)
    targets = np.array([[10, 5, 0, 0, -2, 90], [10, 5, 0, 0, -2, 10]], np.float32)
    limited, shortened = dreamlabs.limit_steps(targets, np.zeros(6), arms, 2.5)
    # The largest step is cut to 2.5 and the others in proportion, so the hand keeps its direction.
    np.testing.assert_allclose(limited[:, :5], [[2.5, 1.25, 0, 0, -0.5], [5, 2.5, 0, 0, -1]], atol=1e-5)
    np.testing.assert_allclose(limited[:, 5], [90, 10])  # the gripper is not limited
    assert shortened == 2
    within, shortened = dreamlabs.limit_steps(limited, np.zeros(6), arms, 5)
    np.testing.assert_allclose(within, limited)
    assert shortened == 0


def test_cap_lead_holds_targets_near_the_measured_joints():
    targets = np.array([[30, -30, 10, 0, 0, 100]], np.float32)
    capped = dreamlabs.cap_lead(targets, np.zeros(6), dreamlabs._arm_joints(6), 20)
    np.testing.assert_allclose(capped, [[20, -20, 10, 0, 0, 100]])


def test_blend_chunk_fades_a_jump_out_over_16_rows():
    arms = dreamlabs._arm_joints(6)
    chunk = np.zeros((48, 6), np.float32)
    last = np.array([20, 20, 20, 20, 20, 50], np.float32)
    eased, blended = dreamlabs.blend_chunk(chunk, 2.5, last, arms, 2.5)
    assert blended
    # The arms take the chunk over exactly at the last command ...
    np.testing.assert_allclose((eased[2, :5] + eased[3, :5]) / 2, 20, atol=1e-4)
    # ... and reach the plan 16 rows later, in even steps; the gripper is not eased.
    np.testing.assert_allclose(eased[3:19, 0], 20 * (1 - (np.arange(3, 19) - 2.5) / 16), atol=1e-4)
    np.testing.assert_allclose(eased[19:], 0)
    np.testing.assert_allclose(eased[:, 5], 0)
    # A bigger gap fades over more rows, no row moving more than max_step.
    eased, _ = dreamlabs.blend_chunk(chunk, 0, last * 3, arms, 2.5)
    assert np.abs(np.diff(eased[:, 0])).max() <= 2.5 + 1e-5 and eased[23, 0] > 0 and eased[24, 0] == 0
    # A plan that starts within max_step of the last command is played as it is.
    same, blended = dreamlabs.blend_chunk(chunk, 0, np.full(6, 2.5, np.float32), arms, 2.5)
    assert not blended
    np.testing.assert_array_equal(same, chunk)


async def test_infer_limits_steps_and_lead_from_the_measured_arm(fake_dream, frames, sdk_errors, tmp_path, capsys):
    model, backend = await started({'max_step_deg': 2.5, 'max_lead_deg': 5}, tmp_path)
    backend.client = PlayClient(plan(30))
    # The plan is at 30 degrees, the arm at 0: the targets lead it by at most 5, reached 2.5 a step.
    targets = await backend.infer(model, observation(joints=(0,) * 5))
    np.testing.assert_allclose(targets[:, :5], np.repeat([[2.5], [5], [5]], 5, axis=1), atol=1e-5)
    np.testing.assert_allclose(targets[:, 5], 80)
    # The arm is blocked: the targets wait for it instead of running on with the plan.
    targets = await backend.infer(model, observation(joints=(0,) * 5))
    np.testing.assert_allclose(targets[:, :5], 5, atol=1e-5)
    await backend.end_session()
    # Only the first step was cut: the second is exactly 2.5.
    assert 'dreamlabs: shortened 1 steps to 2.5 degrees and eased in 0 chunks' in capsys.readouterr().out


async def test_a_plan_that_jumps_back_is_eased_in(fake_dream, frames, sdk_errors, tmp_path):
    model, backend = await started({'max_step_deg': 2.5, 'max_lead_deg': 0}, tmp_path)
    backend.client = PlayClient(plan(30), plan(0, grip=0.2))
    targets = await backend.infer(model, observation(joints=(30,) * 5))
    np.testing.assert_allclose(targets[:, :5], 30, atol=1e-4)
    backend._ask(time.monotonic())
    await backend.request
    backend._install_reply()
    assert backend.eased == 1
    np.testing.assert_allclose(backend.chunk[[0, 8, 16, 47], 0], [30, 15, 0, 0], atol=1e-4)
    np.testing.assert_allclose(backend.chunk[:, 5], 4)  # snap closes at 0.2; grippers are not eased
    await backend.end_session()


async def test_raw_log_keeps_the_models_answer_for_the_arm(fake_dream, frames, sdk_errors, tmp_path):
    per_key = {'action.right_eef_xyz': [[0.1, 0.2, 0.3]] * 48, 'action.right_grip': [[0.3]] * 48,
               'action.right_arm': None, 'action.left_grip': [[1.0]] * 48, 'action.left_eef_xyz': [[0, 0, 0]] * 48}
    model, backend = await started({'raw_log_dir': str(tmp_path / 'raw')}, tmp_path)
    backend.client = PlayClient(plan(30), per_key=per_key)
    await backend.infer(model, observation(joints=(0,) * 5, gripper=40))
    await backend.end_session()
    [log] = (tmp_path / 'raw').iterdir()
    [record] = [json.loads(line) for line in log.read_text().splitlines()]
    # The parked left arm's answer is left out: a single arm is Dream's right side.
    assert record['model'] == {'action.right_eef_xyz': [[0.1, 0.2, 0.3]] * 48, 'action.right_grip': [[0.3]] * 48,
                               'action.right_arm': None}
    assert record['reply'] == 1 and record['blended'] is False
    assert record['measured_when_asked'] == [0, 0, 0, 0, 0, 40]  # the gripper's opening is column 5
    np.testing.assert_allclose(record['solved'], np.tile([30, 30, 30, 30, 30, 80], (48, 1)), atol=1e-3)


async def test_a_raw_log_that_fails_never_stops_the_trial(fake_dream, frames, sdk_errors, tmp_path, capsys):
    taken = tmp_path / 'taken'
    taken.write_text('not a folder')
    model, backend = await started({'raw_log_dir': str(taken), 'max_step_deg': 0}, tmp_path)
    backend.client = PlayClient(plan(30), per_key={})
    targets = await backend.infer(model, observation())
    np.testing.assert_allclose(targets[:, :5], 20, atol=1e-4)  # led 20 past the measured 0
    await backend.end_session()
    assert 'raw reply log off for this session' in capsys.readouterr().out


def test_arm_file_is_written_from_dreams_so101_urdf(tmp_path):
    pytest.importorskip('dream_ik', reason="Install Dream's IK (docs/bi-so101.md) for the arm file check")
    from dream_ik.specs import ASSETS

    path = so101.write_so101_one_arm_file(tmp_path / 'arm.json', tcp_m=so101.HALF_OPEN_TCP_M)
    assert json.loads(path.read_text()) == {
        'urdf': str(ASSETS / 'so101_faas_right.urdf'), 'base': 'served_base', 'flange': 'finger_lf',
        'tcp': list(so101.HALF_OPEN_TCP_M), 'approach': [0.0, 0.0, -1.0], 'jaw': [-1.0, 0.0, 0.0],
        'rest': list(so101.SO101_RIGHT_REST_RAD)}


@pytest.mark.filterwarnings('ignore:arm file')  # Dream warns that no person set this arm file's tool point
def test_wire_round_trips_through_dream_client_ik(frames, tmp_path):
    """With Dream's IK installed (Python 3.11+): the real client IK builds the one-arm file, takes the wire's
    observation and solves a reply that holds the hand still back to the measured degrees. No network or key."""
    pytest.importorskip('dream_ik', reason="Install Dream's IK (docs/bi-so101.md) for the client IK check")
    import dream
    from dream import client_ik, smoothing
    from dream.models import Model

    wire = so101._SingleArmSo101Wire({'arm_file': str(tmp_path / 'arm.json')})
    so101.write_so101_one_arm_file(wire.arm_file_path)
    for plan_hz in (30, 20):  # the single arm's default, then the tested rate the rest of the check runs at
        config = wire.policy_config('dreamlabs/dream-1-beta', plan_hz)
        dream._validate_pacing({key: config[key] for key in ('execution_horizon', 'action_hz', 'sync_above_ms')})
    model = Model(id='dreamlabs/dream-1-beta', owner='public', base_model='dreamlabs/dream-1-beta',
                  embodiment='yam', servable=True, created_at=None, cameras=['overhead', 'wrist_l', 'wrist_r'])
    ik = client_ik.ClientIK(config['ik'], config['action_hz'], config['embodiment'], model)
    assert {side: arm.joints for side, arm in ik.wires.items()} == {'right': 5, 'left': 5}
    joints = np.degrees(so101.SO101_RIGHT_REST_RAD) + [5, 5, -5, 5, 10]
    sent_frames, state = wire.inputs(observation(joints, 70))
    sent_observation = {**state, **{key: [frame] for key, frame in sent_frames.items()}}
    sent = ik.observe(sent_observation)
    np.testing.assert_array_equal(sent['state.right_arm'], np.zeros(6))  # a YAM-trained model's joint slots
    np.testing.assert_allclose(np.r_[sent['state.left_gripper'], sent['state.right_gripper']], [1.0, 0.7])
    per_key = {}
    for side, grip in (('left', 1.0), ('right', 0.7)):
        for part in ('eef_xyz', 'eef_rot6'):
            per_key[f'action.{side}_{part}'] = np.repeat(np.asarray(sent[f'state.{side}_{part}'])[None], 48, 0)
        per_key[f'action.{side}_grip'] = np.full((48, 1), grip)
    smoother = smoothing.SeamSmoother(config['action_hz'], None, client_ik.POSE_KEYS, None)
    chunk = wire.chunk(ik.solve({'per_key': per_key}, sent_observation, smoother, 0.1, None))
    assert chunk.shape == (48, 6)
    np.testing.assert_allclose(chunk[:, 5], 70, atol=1e-4)
    assert np.abs(chunk[:, :5] - joints).max() < 2  # degrees
    assert ik.traj_ready.wait(60.0)  # what wait_for_ik(60.0) waits on
