"""harness-bench harnesses as Policy Server sessions, against a scripted stand-in worker.

The stand-in speaks the worker protocol of ``harnesses/colosseum_harnesses/worker.py``
over the real socket pair and subprocess, so these tests cover the process,
the key handling and the action checks without any harness environment.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends.auto import AutoBackend
from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.harness import HarnessBackend, HarnessWorker, harness_of

SENSORS = ('head_image', 'left_image', 'right_image')
JOINT_LOW = [-2.5, -0.05, -0.05, -1.68, -1.5, -2.0]
JOINT_HIGH = [3.0, 3.5, 3.0, 1.5, 1.5, 2.0]

# The stand-in worker: records each request (without images) and replies from a script.
FAKE_WORKER = r'''
import json, os, sys, time
from multiprocessing.connection import Connection
import numpy as np
fd = int(sys.argv[sys.argv.index('--fd') + 1])
connection = Connection(fd)
log = os.environ['FAKE_HARNESS_LOG']
script = json.loads(os.environ['FAKE_HARNESS_SCRIPT'])
def record(entry):
    calls = json.load(open(log)) if os.path.exists(log) else []
    calls.append(entry)
    json.dump(calls, open(log, 'w'))
acts = 0
while True:
    try:
        request = connection.recv()
    except EOFError:
        break
    op = request['op']
    entry = {k: v for k, v in request.items() if k != 'images'}
    if op == 'act':
        entry['joint_pos'] = [float(v) for v in request['joint_pos']]
        entry['images'] = {k: list(v.shape) for k, v in request['images'].items()}
    if op == 'start':
        entry['host_keys'] = sorted(k for k in os.environ if 'API_KEY' in k)
    record(entry)
    if op == 'close':
        connection.send({'transcript': {'calls': acts}})
        break
    if op != 'act':
        connection.send({'ok': True} if op not in script else script[op])
        continue
    reply = script['act'][min(acts, len(script['act']) - 1)]
    acts += 1
    if 'sleep' in reply:
        time.sleep(reply['sleep'])
    if 'actions' in reply:
        reply = {'actions': np.asarray(reply['actions'], dtype=np.float64), 'control_hz': 30.0}
    connection.send(reply)
'''


def row(left=0.0, right=0.0, left_gripper=1.0, right_gripper=1.0):
    return [left, 0, 0, 0, 0, 0, left_gripper, right, 0, 0, 0, 0, 0, right_gripper]


def tensor(data):
    array = np.asarray(data, dtype=np.float32)
    return pb.Tensor(shape=array.shape, dtype=pb.FLOAT32, data=array.tobytes())


def observation(step=0, joints=None, grippers=(1.0, 1.0)):
    value = pb.Observation(instruction='Put the cube in the tray', control_step=step)
    value.state['joint_position'].CopyFrom(tensor(np.zeros(12) if joints is None else joints))
    value.state['gripper_position'].CopyFrom(tensor(grippers))
    for name in SENSORS:
        value.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=4, height=2, data=bytes(24))
    return value


def model(name='claude-fable-5-2-show-harness', max_horizon=150, **options):
    return LocalModel.from_mapping(dict(
        name=name, model_type='llm', url='https://api.anthropic.com/v1', revision='rig-v1',
        endpoint='inprocess://inspect-agent', action_space='joint_position', action_dim=14,
        control_hz=30, max_horizon=max_horizon, backend_options={'robot_type': 'yam', **options}))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Point the backend at the stand-in worker; returns (set_script, calls)."""
    package = tmp_path / 'fake' / 'fake_harness_worker.py'
    package.parent.mkdir()
    package.write_text(FAKE_WORKER)
    monkeypatch.setattr(HarnessWorker, 'module', 'fake_harness_worker')
    monkeypatch.setenv('PYTHONPATH', str(package.parent))
    monkeypatch.setenv('FAKE_HARNESS_LOG', str(tmp_path / 'calls.json'))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'host-key-must-not-leak')

    def set_script(act=(), **ops):
        monkeypatch.setenv('FAKE_HARNESS_SCRIPT', json.dumps({'act': list(act) or [{'actions': [row()]}], **ops}))

    def calls():
        path = tmp_path / 'calls.json'
        return json.loads(path.read_text()) if path.exists() else []

    set_script()
    return set_script, calls


def options(tmp_path, **overrides):
    value = {
        'robot_type': 'yam', 'joint_low': JOINT_LOW * 2, 'joint_high': JOINT_HIGH * 2,
        'joint_max_step': [0.15] * 12, 'gripper_open_value': 1, 'sensors': list(SENSORS),
        'robot_notes': 'Dual YAM arms facing the table.', 'log_dir': str(tmp_path / 'logs'),
        'python': {'show_harness': sys.executable, 'uni_agent': sys.executable, 'amp1_basic': sys.executable},
    }
    value.update(overrides)
    return value


def run(coroutine):
    return asyncio.run(coroutine)


async def session(backend, steps, the_model=None, **request):
    """Start a session, infer each observation in ``steps``, end it; return the plans."""
    the_model = the_model or model()
    await backend.start_session(the_model, {'run_id': 'run-1', 'robot_type': 'yam', 'api_key': 'client-key',
                                            **request})
    try:
        return [await backend.infer(the_model, step) for step in steps]
    finally:
        await backend.end_session()


def records(tmp_path):
    return [json.loads(p.read_text()) for p in (tmp_path / 'logs').glob('*.json')]


def test_harness_names_route_to_their_harness():
    assert harness_of(model('claude-fable-5-2-orah')) == 'orah'
    assert harness_of(model()) == 'show_harness'
    assert harness_of(model('gpt-6-astra-uni-agent')) == 'uni_agent'
    assert harness_of(model('claude-fable-5-2-amp1-basic')) == 'amp1_basic'
    assert harness_of(model('claude-fable-5-2')) is None
    assert harness_of(model('claude-fable-5-2-capx')) is None


def test_auto_backend_starts_the_worker_with_the_client_key_only(tmp_path, fake):
    _, calls = fake
    auto = AutoBackend({'llm': {**options(tmp_path), 'effort': 'low', 'max_llm_calls': 12},
                        'harness': {'harness_settings': {'show_harness': {'calibration': {'z_floor_m': 0.01}}}}})
    plans = run(session(auto, [observation()]))
    start, bind, act, close = calls()
    assert [c['op'] for c in calls()] == ['start', 'bind', 'act', 'close']
    assert start['harness'] == 'show_harness' and start['model_id'] == 'claude-fable-5-2'
    # The tool-calling agent's effort does not apply; harness-bench's medium does.
    assert start['effort'] == 'medium' and start['max_llm_calls'] == 12
    assert start['api_key'] == 'client-key' and start['base_url'] is None
    assert start['host_keys'] == []  # the server's own keys never reach the worker
    assert start['settings'] == {'calibration': {'z_floor_m': 0.01}}
    assert start['labels'][6] == 'left_gripper' and start['labels'][13] == 'right_gripper'
    assert bind['instruction'] == 'Put the cube in the tray'
    assert bind['cameras'] == {'top_cam': [2, 4], 'left_cam': [2, 4], 'right_cam': [2, 4]}
    assert act['images'] == {'top_cam': [2, 4, 3], 'left_cam': [2, 4, 3], 'right_cam': [2, 4, 3]}
    np.testing.assert_allclose(plans[0], [row()])
    (record,) = records(tmp_path)
    assert record['policy'] == 'show_harness' and record['transcript'] == {'calls': 1}


def test_a_local_router_can_stand_in_for_the_provider(tmp_path, fake):
    _, calls = fake
    run(session(HarnessBackend(options(tmp_path, api_base_url='http://127.0.0.1:4000/v1/')), [observation()]))
    assert calls()[0]['base_url'] == 'http://127.0.0.1:4000/v1'


def test_actions_are_clamped_and_rate_limited_from_the_previous_command(tmp_path, fake):
    set_script, _ = fake
    # 0.5 rad in one step on left_joint1, past the upper bound on right_joint1, a gripper snap.
    set_script([{'actions': [row(left=0.5, right=9.0, left_gripper=0.0)]}])
    (plan,) = run(session(HarnessBackend(options(tmp_path)), [observation()]))
    assert plan[0, 0] == pytest.approx(0.15) and plan[0, 7] == pytest.approx(0.15)
    assert plan[0, 6] == pytest.approx(0.85)
    assert records(tmp_path)[0]['rate_limited_rows'] == 1


def test_the_harness_sees_measured_grippers_and_long_chunks_are_split(tmp_path, fake):
    set_script, calls = fake
    ramp = [row(left=0.01 * i) for i in range(1, 201)]
    set_script([{'actions': ramp}, {'actions': [row(left=2.0)]}])
    backend = HarnessBackend(options(tmp_path))
    plans = run(session(backend, [observation(0, grippers=(0.4, 1.0)), observation(150), observation(200)],
                        model(max_horizon=150)))
    assert [len(p) for p in plans] == [150, 50, 1]
    acts = [c for c in calls() if c['op'] == 'act']
    assert len(acts) == 2  # the rest of the chunk went out without asking the harness again
    assert acts[0]['joint_pos'][6] == pytest.approx(0.4)
    assert plans[1][-1, 0] == pytest.approx(2.0)
    # A new chunk starts from the measured joints (zeros here), one joint_max_step at a time.
    assert plans[2][0, 0] == pytest.approx(0.15)


def test_stop_holds_measured_joints_with_the_commanded_grippers(tmp_path, fake):
    set_script, calls = fake
    set_script([{'actions': [row(left_gripper=0.85)]},
                {'terminal': {'kind': 'done', 'reason': "final check passed"}}])
    joints = np.full(12, 0.2)
    plans = run(session(HarnessBackend(options(tmp_path)),
                        [observation(0), observation(1, joints, grippers=(0.97, 1.0)), observation(2, joints)]))
    hold = plans[1][0]
    np.testing.assert_allclose(hold[[0, 7]], [0.2, 0.2], rtol=1e-6)
    assert hold[6] == pytest.approx(0.85)  # last commanded, not the measured 0.97
    np.testing.assert_allclose(plans[2], plans[1])
    assert len([c for c in calls() if c['op'] == 'act']) == 2
    record = records(tmp_path)[0]
    assert record['stop_reason'] == 'done' and record['stop_detail'] == 'final check passed'


@pytest.mark.parametrize('kind, message', [('infrastructure', 'model API failed'), ('crash', 'failed during act')])
def test_worker_errors_fail_the_inference(tmp_path, fake, kind, message):
    set_script, _ = fake
    set_script([{'error': 'boom', 'kind': kind}])
    with pytest.raises(RuntimeError, match=message):
        run(session(HarnessBackend(options(tmp_path)), [observation()]))
    assert records(tmp_path)[0]['stop_detail'] == f'act: {kind}: boom'


def test_a_failing_start_fails_the_preparation(tmp_path, fake):
    set_script, _ = fake
    set_script(start={'error': 'bubblewrap is not installed', 'kind': 'crash'})
    with pytest.raises(RuntimeError, match='bubblewrap'):
        run(session(HarnessBackend(options(tmp_path)), []))


def test_end_session_stops_a_harness_still_thinking(tmp_path, fake):
    set_script, _ = fake
    set_script([{'sleep': 60}])
    backend, the_model = HarnessBackend(options(tmp_path)), model()

    async def scenario():
        await backend.start_session(the_model, {'run_id': 'run-1', 'robot_type': 'yam', 'api_key': 'k'})
        pid = backend.worker.process.pid
        task = asyncio.create_task(backend.infer(the_model, observation()))
        await asyncio.sleep(1.0)
        task.cancel()  # the runtime's deadline
        started = time.monotonic()
        await backend.end_session()
        return pid, time.monotonic() - started

    pid, seconds = run(scenario())
    assert seconds < 10
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize('name, overrides, request_extra, message', [
    ('grok-4.7-show-harness', {}, {}, 'Claude'),
    ('claude-fable-5-2-show-harness', {}, {'api_key': ''}, 'API key'),
    ('claude-fable-5-2-show-harness', {}, {'robot_type': 'so101'}, 'robot_type'),
    ('claude-fable-5-2-show-harness', {'harness_settings': {'show_harness': {'plugins': {}}}}, {}, 'accepts'),
    ('claude-fable-5-2-show-harness', {'harness_settings': {'ora': {}}}, {}, 'harness_settings'),
    ('claude-fable-5-2-show-harness', {'effort': 'extreme'}, {}, 'effort'),
    ('claude-fable-5-2-show-harness', {'llm_endpoint': 'router'}, {}, 'official'),
    ('claude-fable-5-2-show-harness', {'api_base_url': 'https://api.yhlxj.ai'}, {}, 'loopback'),
    ('claude-fable-5-2-show-harness', {'sensors': ['head_image']}, {}, 'right_image'),
    ('claude-fable-5-2-uni-agent', {'python': {'uni_agent': '/nonexistent/python'}}, {}, 'setup_uni_env'),
    ('claude-fable-5-2-amp1-basic', {'python': {'amp1_basic': '/nonexistent/python'}}, {}, 'setup_amp_env'),
])
def test_invalid_sessions_are_refused_before_a_worker_starts(tmp_path, fake, name, overrides, request_extra,
                                                             message):
    _, calls = fake
    backend = HarnessBackend(options(tmp_path, **overrides))
    request = {'run_id': 'run-1', 'robot_type': 'yam', 'api_key': 'client-key', **request_extra}
    with pytest.raises(ValueError, match=message):
        run(backend.start_session(model(name), request))
    run(backend.end_session())
    assert calls() == []


SO101_LOW = [-110.0, -100.0, -97.0, -95.0, -157.0]
SO101_HIGH = [110.0, 100.0, 97.0, 95.0, 163.0]


def so101_model(name='claude-fable-5-2-orah'):
    return LocalModel.from_mapping(dict(
        name=name, model_type='llm', url='https://api.anthropic.com/v1', revision='rig-v1',
        endpoint='inprocess://inspect-agent', action_space='joint_position', action_dim=6,
        control_hz=30, max_horizon=150, backend_options={'robot_type': 'so101'}))


def so101_options(tmp_path, **overrides):
    value = {
        'robot_type': 'so101', 'joint_low': SO101_LOW, 'joint_high': SO101_HIGH,
        'joint_max_step': [3.0] * 5, 'gripper_open_value': 1, 'sensors': ['head_image', 'left_image'],
        'log_dir': str(tmp_path / 'logs'), 'python': {'orah': sys.executable},
    }
    value.update(overrides)
    return value


def so101_observation(step=0, joints=(0.0, -30.0, 30.0, 60.0, 0.0), gripper=50.0):
    value = pb.Observation(instruction='Pan left', control_step=step)
    value.state['joint_position'].CopyFrom(tensor(joints))
    value.state['gripper_position'].CopyFrom(tensor([gripper]))
    for name in ('head_image', 'left_image'):
        value.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=4, height=2, data=bytes(24))
    return value


def test_orah_runs_on_the_so101_contract_in_degrees(tmp_path, fake):
    set_script, calls = fake
    # A pan of 10 degrees and the gripper shut at once: the rig's 3 degree and 5 per step limits.
    set_script([{'actions': [[10.0, -30.0, 30.0, 60.0, 0.0, 0.0]]}])
    (plan,) = run(session(HarnessBackend(so101_options(tmp_path)), [so101_observation()],
                          the_model=so101_model(), robot_type='so101'))
    start, bind, act, _ = calls()
    assert start['robot'] == 'so101' and start['harness'] == 'orah'
    assert start['labels'] == ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
    assert start['high'][5] == 100.0 and start['max_step'][5] == 5.0
    # ORAH's camera names for the overview and wrist mounts.
    assert bind['cameras'] == {'overview': [2, 4], 'wrist': [2, 4]}
    assert act['joint_pos'] == [0.0, -30.0, 30.0, 60.0, 0.0, 50.0]
    np.testing.assert_allclose(plan, [[3.0, -30.0, 30.0, 60.0, 0.0, 45.0]])


@pytest.mark.parametrize('the_model, opts, robot, match', [
    # Each harness runs on the robots it supports: ORAH on SO-101 only, the others on YAM and SO-101.
    ('so101', {}, 'yam', 'so101 joint contract'),
    ('yam-show', {}, 'bi_so101', 'yam or so101 joint contract'),
    ('so101', {'sensors': ['head_image', 'left_image', 'right_image']}, 'so101', 'needs the cameras head_image, left_image'),
    ('so101', {'gripper_max_step': 150}, 'so101', r'gripper_max_step must be in \(0, 100\]'),
    ('so101', {'harness_settings': {'orah': {'max_turns': 3}}}, 'so101', 'harness_settings.orah accepts'),
])
def test_orah_sessions_are_checked_before_a_worker_starts(tmp_path, fake, the_model, opts, robot, match):
    _, calls = fake
    if the_model == 'so101':
        backend = HarnessBackend(so101_options(tmp_path, robot_type=robot, **opts))
        chosen = LocalModel.from_mapping(dict(
            name='claude-fable-5-2-orah', model_type='llm', url='https://api.anthropic.com/v1', revision='rig-v1',
            endpoint='inprocess://inspect-agent', action_space='joint_position',
            action_dim=14 if robot == 'yam' else 6, control_hz=30, max_horizon=150,
            backend_options={'robot_type': robot}))
    else:
        backend = HarnessBackend(so101_options(tmp_path, **opts) if robot == 'so101' else options(tmp_path))
        chosen = LocalModel.from_mapping(dict(
            name='claude-fable-5-2-show-harness', model_type='llm', url='https://api.anthropic.com/v1',
            revision='rig-v1', endpoint='inprocess://inspect-agent', action_space='joint_position', action_dim=6,
            control_hz=30, max_horizon=150, backend_options={'robot_type': robot}))
    with pytest.raises(ValueError, match=match):
        run(backend.start_session(chosen, {'run_id': 'run-1', 'robot_type': robot, 'api_key': 'k'}))
    assert calls() == []
