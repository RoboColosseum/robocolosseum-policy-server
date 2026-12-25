"""The harnesses end to end: this server's backend, the worker in each harness's own
environment, the harness-bench adapter and the harness itself, against a scripted
Messages API. The Client is played here: each plan is "executed" by reporting its
last row as the next measured state.

Each test runs only when its environment exists (``harnesses/scripts/setup_*_env.sh``);
uni-robot-agent and AMP1 also need bubblewrap. No API key or network is used.
"""

import asyncio
import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.harness import HarnessBackend

ROOT = Path(__file__).resolve().parents[1]
SENSORS = ('head_image', 'left_image', 'right_image')
# A rig's limits, wide enough for each harness's start pose.
JOINT_LOW = [-2.6, -0.05, -0.05, -1.7, -1.5, -2.0]
JOINT_HIGH = [3.1, 3.6, 3.1, 1.6, 1.5, 2.0]
UNI_TOOL = 'mcp__uni_robot_agent__'


def environment(name):
    python = ROOT / 'harnesses' / f'.venv-{name}' / 'bin' / 'python'
    if not python.is_file():
        pytest.skip(f'harnesses/.venv-{name} not built (harnesses/scripts/setup_{name}_env.sh)')
    return python


def message(body, content, stop_reason):
    return {'id': 'msg', 'type': 'message', 'role': 'assistant', 'model': body.get('model'),
            'content': content, 'stop_reason': stop_reason, 'stop_sequence': None,
            'usage': {'input_tokens': 100, 'output_tokens': 10}}


def events(reply):
    """A complete message as Messages API server-sent events."""
    out = []

    def event(name, data):
        out.append(f'event: {name}\ndata: {json.dumps(data)}\n\n')

    event('message_start', {'type': 'message_start', 'message': dict(reply, content=[], stop_reason=None)})
    for index, block in enumerate(reply['content']):
        if block['type'] == 'tool_use':
            event('content_block_start', {'type': 'content_block_start', 'index': index,
                                          'content_block': dict(block, input={})})
            delta = {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}
        else:
            event('content_block_start', {'type': 'content_block_start', 'index': index,
                                          'content_block': {'type': 'text', 'text': ''}})
            delta = {'type': 'text_delta', 'text': block['text']}
        event('content_block_delta', {'type': 'content_block_delta', 'index': index, 'delta': delta})
        event('content_block_stop', {'type': 'content_block_stop', 'index': index})
    event('message_delta', {'type': 'message_delta', 'usage': {'output_tokens': 10},
                            'delta': {'stop_reason': reply['stop_reason'], 'stop_sequence': None}})
    event('message_stop', {'type': 'message_stop'})
    return ''.join(out).encode()


class ScriptedMessages:
    """A Messages API stand-in; ``respond(body)`` returns the assistant message for a request."""

    def __init__(self, respond):
        self.respond, self.requests = respond, []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get('content-length', 0))) or b'{}')
                owner.requests.append({'path': self.path, 'body': body, 'key': self.headers.get('x-api-key'),
                                       'authorization': self.headers.get('authorization'),
                                       'beta': self.headers.get('anthropic-beta')})
                if self.path.split('?')[0].endswith('/count_tokens'):
                    kind, payload = 'application/json', b'{"input_tokens": 100}'
                else:
                    reply = owner.respond(body)
                    kind, payload = (('text/event-stream', events(reply)) if body.get('stream')
                                     else ('application/json', json.dumps(reply).encode()))
                self.send_response(200)
                self.send_header('content-type', kind)
                self.send_header('content-length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_address[1]}/v1'

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def scripted():
    servers = []

    def make(respond):
        servers.append(ScriptedMessages(respond))
        return servers[-1]

    yield make
    for server in servers:
        server.close()


def tensor(data):
    array = np.asarray(data, dtype=np.float32)
    return pb.Tensor(shape=array.shape, dtype=pb.FLOAT32, data=array.tobytes())


def observation(step, state):
    value = pb.Observation(instruction='Lift the red cube', control_step=step)
    value.state['joint_position'].CopyFrom(tensor(np.concatenate([state[0:6], state[7:13]])))
    value.state['gripper_position'].CopyFrom(tensor(state[[6, 13]]))
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[16:32, 24:40] = (200, 30, 30)
    for name in SENSORS:
        value.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=64, height=48, data=image.tobytes())
    return value


def drive(python, harness, name, server, tmp_path, *, steps=400):
    """Play the Client until the harness stops; return (backend record, every plan)."""
    backend = HarnessBackend({
        'robot_type': 'yam', 'joint_low': JOINT_LOW * 2, 'joint_high': JOINT_HIGH * 2,
        'joint_max_step': [0.15] * 12, 'gripper_open_value': 1, 'sensors': list(SENSORS),
        'log_dir': str(tmp_path / 'logs'), 'max_llm_calls': 12, 'api_base_url': server.url,
        'python': {harness: str(python)},
    })
    model = LocalModel.from_mapping(dict(
        name=name, model_type='llm', url='https://api.anthropic.com/v1', revision='rig-v1',
        endpoint='inprocess://inspect-agent', action_space='joint_position', action_dim=14,
        control_hz=30, max_horizon=150, backend_options={'robot_type': 'yam'}))

    async def run():
        await backend.start_session(model, {'run_id': 'run-1', 'robot_type': 'yam', 'api_key': 'client-key'})
        state, step, plans = np.zeros(14), 0, []
        state[[6, 13]] = 1.0
        try:
            for _ in range(steps):
                plan = await asyncio.wait_for(backend.infer(model, observation(step, state)), 300)
                plans.append(plan)
                if backend.stop_reason is not None:
                    break
                state, step = plan[-1].astype(np.float64), step + len(plan)
        finally:
            await backend.end_session()
        return plans

    plans = asyncio.run(run())
    (record,) = [json.loads(p.read_text()) for p in (tmp_path / 'logs').glob('*.json')]
    return record, plans


def test_show_harness_plans_moves_and_passes_its_final_check(scripted, tmp_path):
    python = environment('show')
    moves = ['LEFT=MV_DOWN RIGHT=STILL', 'LEFT=DONE RIGHT=STILL']
    stage = {'id': 's1', 'target': 'red cube', 'affordance': 'cube top', 'motion': 'approach',
             'description': 'move down to the cube', 'completion': 'gripper around the cube'}
    roles = []

    def respond(body):
        text = json.dumps(body['messages'])
        if 'ROLE: DualArmSubgoalPlanner' in text:
            roles.append('plan')
            reply = json.dumps({'left': [stage], 'right': []})
        elif 'Both robot arms have finished their plans' in text:
            roles.append('verify')
            reply = json.dumps({'complete': True, 'reason': 'lifted'})
        else:
            roles.append('move')
            reply = 'Looking at the views.\nFINAL: ' + (moves.pop(0) if moves else 'LEFT=DONE RIGHT=DONE')
        return message(body, [{'type': 'text', 'text': reply}], 'end_turn')

    server = scripted(respond)
    record, plans = drive(python, 'show_harness', 'claude-fable-5-2-show-harness', server, tmp_path)
    assert record['stop_reason'] == 'done', record
    assert roles == ['plan', 'move', 'move', 'verify']
    assert all(r['key'] == 'client-key' for r in server.requests)
    # Through a local router the model is named as harness-bench's router expects it.
    assert server.requests[0]['body']['model'] == 'anthropic/claude-fable-5-2'
    # Both arms went to Show-Harness's start pose before the first model call.
    np.testing.assert_allclose(plans[0][-1][1:4], [1.7262, 1.8084, -1.6531], atol=1e-3)
    assert record['transcript']['run']['success'] is True and len(record['transcript']['calls']) == 4


@pytest.mark.skipif(shutil.which('bwrap') is None, reason='uni-robot-agent runs under bubblewrap')
def test_uni_agent_moves_through_claude_code_and_finishes(scripted, tmp_path):
    python = environment('uni')
    poses = []

    def left_pose(body):
        found = []
        for text in re.findall(r'"text":\s*"((?:[^"\\]|\\.)*)"', json.dumps(body['messages'])):
            found += re.findall(r'\\"left\\":\{[^{}]*?\\"pose\\":\[([^\]]*)\]', text)
        return [float(v) for v in found[-1].split(',')]

    def respond(body):
        tools = {tool.get('name') for tool in body.get('tools', [])}
        if UNI_TOOL + 'finish' not in tools:  # Claude Code's own helper requests
            return message(body, [{'type': 'text', 'text': 'ok'}], 'end_turn')
        pose = left_pose(body)
        poses.append(pose)
        if len(poses) == 1:
            call = ('move', {'targets': [{'arm': 'left', 'pose': [pose[0], pose[1], pose[2] + 0.04, *pose[3:]]}]})
        else:
            call = ('finish', {'summary': 'raised', 'status': 'success'})
        block = {'type': 'tool_use', 'id': f'toolu_{len(poses)}', 'name': UNI_TOOL + call[0], 'input': call[1]}
        return message(body, [{'type': 'text', 'text': f'Calling {call[0]}.'}, block], 'tool_use')

    server = scripted(respond)
    record, plans = drive(python, 'uni_agent', 'claude-fable-5-2-uni-agent', server, tmp_path)
    assert record['stop_reason'] == 'done', record
    before, after = poses
    assert after[2] - before[2] == pytest.approx(0.04, abs=0.01)
    assert record['transcript']['environment_steps'] >= 1


@pytest.mark.skipif(shutil.which('bwrap') is None, reason="AMP1 runs the model's code under bubblewrap")
def test_amp1_basic_runs_code_that_moves_the_arm_and_finishes(scripted, tmp_path):
    python = environment('amp')
    raise_left = ('python', {'code': (
        "import json\n"
        "before = list(ep.observe()['robot']['tcp_pose'])\n"
        "target = before[:]; target[2] += 0.04\n"
        "r = ep.move_to(target, 2.0)\n"
        "after = list(ep.observe()['robot']['tcp_pose'])\n"
        "print('MOVED', json.dumps({'before': before, 'after': after}))\n")})
    script = [raise_left, ('finish_episode', {'reason': 'the gripper is raised'})]
    turns = []

    def respond(body):
        turns.append(body)
        if len(turns) > len(script):
            return message(body, [{'type': 'text', 'text': 'Done.'}], 'end_turn')
        name, arguments = script[len(turns) - 1]
        block = {'type': 'tool_use', 'id': f'toolu_{len(turns)}', 'name': name, 'input': arguments}
        return message(body, [{'type': 'text', 'text': f'Calling {name}.'}, block], 'tool_use')

    server = scripted(respond)
    record, plans = drive(python, 'amp1_basic', 'claude-fable-5-2-amp1-basic', server, tmp_path, steps=2000)
    assert record['stop_reason'] == 'done', record
    moved = re.findall(r'MOVED (\{.*?\})', json.dumps(turns[1]['messages']).replace('\\"', '"'))
    assert moved, 'the code result did not reach the model'
    tcp = json.loads(moved[-1])
    assert tcp['after'][2] - tcp['before'][2] == pytest.approx(0.04, abs=0.01)


@pytest.mark.skipif(shutil.which('bwrap') is None, reason="AMP1 runs the model's code under bubblewrap")
def test_a_run_stopped_while_amp1_thinks_leaves_no_process_behind(scripted, tmp_path):
    """The Client's deadline passes during a model request: AMP's own processes (started in
    sessions of their own) must stop with the worker."""
    import os
    import subprocess
    import time

    python = environment('amp')
    asked, release = threading.Event(), threading.Event()

    def respond(body):
        asked.set()
        release.wait(120)
        return message(body, [{'type': 'text', 'text': 'Done.'}], 'end_turn')

    server = scripted(respond)
    backend = HarnessBackend({
        'robot_type': 'yam', 'joint_low': JOINT_LOW * 2, 'joint_high': JOINT_HIGH * 2,
        'joint_max_step': [0.15] * 12, 'sensors': list(SENSORS), 'log_dir': str(tmp_path / 'logs'),
        'api_base_url': server.url, 'python': {'amp1_basic': str(python)}})
    model = LocalModel.from_mapping(dict(
        name='claude-fable-5-2-amp1-basic', model_type='llm', url='https://api.anthropic.com/v1',
        revision='rig-v1', endpoint='inprocess://inspect-agent', action_space='joint_position',
        action_dim=14, control_hz=30, max_horizon=150, backend_options={'robot_type': 'yam'}))

    def amp_processes():
        out = subprocess.run(['pgrep', '-f', f'{tmp_path}|colosseum_harnesses.harnesses._amp_launch'],
                             capture_output=True, text=True).stdout.split()
        return [int(pid) for pid in out if int(pid) != os.getpid()]

    async def scenario():
        await backend.start_session(model, {'run_id': 'run-1', 'robot_type': 'yam', 'api_key': 'k'})
        state = np.zeros(14)
        state[[6, 13]] = 1.0
        task = asyncio.create_task(backend.infer(model, observation(0, state)))
        for _ in range(600):
            if asked.is_set():
                break
            await asyncio.sleep(0.1)
        assert asked.is_set(), 'AMP never asked its model'
        running = amp_processes()
        task.cancel()  # the runtime's deadline
        started = time.monotonic()
        await backend.end_session()
        return running, time.monotonic() - started

    try:
        running, seconds = asyncio.run(scenario())
    finally:
        release.set()
    assert running, 'expected AMP processes while it thinks'
    assert seconds < 20
    deadline = time.monotonic() + 15
    while amp_processes() and time.monotonic() < deadline:
        time.sleep(0.2)
    left = amp_processes()
    listing = subprocess.run(['ps', '-o', 'pid,args', '-p', ','.join(map(str, left))], capture_output=True,
                             text=True).stdout if left else ''
    assert left == [], listing


SO101_SENSORS = ('head_image', 'left_image')
SO101_LOW = [-110.0, -100.0, -97.0, -95.0, -157.0]
SO101_HIGH = [110.0, 100.0, 97.0, 95.0, 163.0]
# Inside ORAH's default workspace: the tip about 0.25 m ahead of the base, 9 cm above the table.
SO101_START = [0.0, -30.0, 30.0, 60.0, 0.0, 50.0]


def so101_observation(step, state, instruction='Pan the arm left a little'):
    value = pb.Observation(instruction=instruction, control_step=step)
    value.state['joint_position'].CopyFrom(tensor(state[:5]))
    value.state['gripper_position'].CopyFrom(tensor(state[5:]))
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[16:32, 24:40] = (200, 30, 30)
    for name in SO101_SENSORS:
        value.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=64, height=48, data=image.tobytes())
    return value


def tool_turn(body, name, arguments, call_id):
    return message(body, [{'type': 'tool_use', 'id': call_id, 'name': name, 'input': arguments}], 'tool_use')


def so101_backend(harness, python, server, tmp_path, *, max_llm_calls=12, suffix=None, extra=None):
    """A harness backend and model on the SO-101 contract (5 joints in degrees, gripper 0..100)."""
    backend = HarnessBackend({
        'robot_type': 'so101', 'joint_low': SO101_LOW, 'joint_high': SO101_HIGH,
        'joint_max_step': [3.0] * 5, 'gripper_open_value': 1, 'sensors': list(SO101_SENSORS),
        'log_dir': str(tmp_path / 'logs'), 'max_llm_calls': max_llm_calls, 'api_base_url': server.url,
        'python': {harness: str(python)}, **(extra or {}),
    })
    suffix = suffix or {'orah': 'orah', 'show_harness': 'show-harness', 'uni_agent': 'uni-agent',
                        'amp1_basic': 'amp1-basic'}[harness]
    model = LocalModel.from_mapping(dict(
        name=f'claude-fable-5-2-{suffix}', model_type='llm', url='https://api.anthropic.com/v1', revision='rig-v1',
        endpoint='inprocess://inspect-agent', action_space='joint_position', action_dim=6,
        control_hz=30, max_horizon=150, backend_options={'robot_type': 'so101'}))
    return backend, model


def drive_so101(harness, python, server, tmp_path, *, max_llm_calls=12, steps=400, start=SO101_START,
                instruction='Pan the arm left a little', extra=None):
    """Play an SO-101 Client for a harness until it stops; return (backend record, every plan)."""
    backend, model = so101_backend(harness, python, server, tmp_path, max_llm_calls=max_llm_calls, extra=extra)

    async def run():
        await backend.start_session(model, {'run_id': 'run-1', 'robot_type': 'so101', 'api_key': 'client-key'})
        state, step, plans = np.asarray(start, dtype=np.float64), 0, []
        try:
            for _ in range(steps):
                plan = await asyncio.wait_for(backend.infer(model, so101_observation(step, state, instruction)), 300)
                plans.append(plan)
                if backend.stop_reason is not None:
                    break
                state, step = plan[-1].astype(np.float64), step + len(plan)
        finally:
            await backend.end_session()
        return plans

    plans = asyncio.run(run())
    (record,) = [json.loads(p.read_text()) for p in (tmp_path / 'logs').glob('*.json')]
    return record, plans


def orah_backend(python, server, tmp_path, max_llm_calls=12):
    return so101_backend('orah', python, server, tmp_path, max_llm_calls=max_llm_calls)


def drive_orah(python, server, tmp_path, max_llm_calls=12):
    """Play an SO-101 Client for ORAH until it stops; return (backend record, every plan)."""
    return drive_so101('orah', python, server, tmp_path, max_llm_calls=max_llm_calls)


def scripted_tools(script, fallback=('observe', {})):
    """A respond() playing ``script`` (tool name, arguments) one model turn at a time."""
    turns = []

    def respond(body):
        name, arguments = script[len(turns)] if len(turns) < len(script) else fallback
        turns.append(name)
        return tool_turn(body, name, arguments, f'call_{len(turns)}')

    return respond, turns


@pytest.mark.skipif(shutil.which('bwrap') is None, reason="ORAH's code kernel runs under bubblewrap")
def test_orah_explores_runs_sandboxed_code_and_finishes_its_attempt(scripted, tmp_path):
    python = environment('orah')
    probe = '\n'.join([
        'import os, socket',
        'r = robot.move_delta(dz=0.01)',
        'print("delta", r.status)',
        'print("keys", sorted(k for k in os.environ if "KEY" in k or "TOKEN" in k))',
        'try:',
        '    socket.create_connection(("1.1.1.1", 80), timeout=2); print("net open")',
        'except OSError as exc:',
        '    print("net blocked")',
        # The repository's own files and the server's logs: only ORAH and its environment are mounted.
        f'print("repo", "visible" if os.path.exists({str(ROOT / "src")!r}) else "hidden")',
        f'print("logs", "visible" if os.path.exists({str(tmp_path)!r}) else "hidden")',
        f'print("orah", "visible" if os.path.exists({str(ROOT / "harnesses" / "third_party" / "orah" / "src")!r}) else "hidden")',
    ])
    script = [
        ('observe', {}),
        ('move_joints', {'joints': {'shoulder_pan': 10}}),
        ('run_python', {'code': probe, 'timeout_s': 120}),
        ('request_inference', {'plan': 'Pan to 10 degrees, then finish.'}),
        ('finish', {'summary': 'panned left'}),
    ]
    respond, turns = scripted_tools(script, ('finish', {'summary': 'extra'}))
    server = scripted(respond)
    record, plans = drive_orah(python, server, tmp_path)
    assert record['stop_reason'] == 'done', record
    assert record['stop_detail'] == 'finish: panned left'
    assert turns == [name for name, _ in script]
    # Only the Client's key (ORAH's SDK version sends it as a bearer token).
    assert all('client-key' in (r['key'], r['authorization']) or r['authorization'] == 'Bearer client-key'
               for r in server.requests)
    assert {r['body']['model'] for r in server.requests} == {'claude-fable-5-2'}
    # ORAH drops old images, an edit to earlier turns: Claude drops the stale thinking blocks
    # instead of rejecting the request (Claude Fable 5.2 rejects it otherwise).
    assert all(r['body']['thinking']['block_binding'] == {'prefix_mismatch_behavior': 'drop_block'}
               and r['body']['output_config'] == {'effort': 'medium'}
               and 'thinking-binding-controls-2026-08-01' in (r['beta'] or '') for r in server.requests)
    # ORAH's pan move reached 10 degrees in steps the rig allows, from where the trial began.
    rows = np.concatenate(plans[:-1])
    assert np.all(np.abs(np.diff(rows[:, 0])) <= 3.0 + 1e-6)
    assert any(abs(plan[-1][0] - 10.0) < 0.5 for plan in plans[:-1])
    # The code ran in the sandbox: its move went through, no key, no network, no repository.
    result = json.dumps(server.requests[3]['body']['messages'])
    assert 'delta done' in result and 'keys []' in result, result[-2000:]
    assert 'net blocked' in result and 'repo hidden' in result and 'logs hidden' in result
    assert 'orah visible' in result
    transcript = record['transcript']
    assert transcript['ending'] == ['done', 'finish: panned left']
    assert transcript['llm_calls'] == 5 and transcript['inference_requests'] == 1
    assert (Path(transcript['log_dir']) / 'runs').is_dir()


@pytest.mark.skipif(shutil.which('bwrap') is None, reason="ORAH's code kernel runs under bubblewrap")
@pytest.mark.parametrize('script, calls, detail', [
    # The call budget: ORAH asks a third time and is refused.
    ([('observe', {})] * 5, 2, 'LLM call budget exhausted'),
    # finish while exploring: ORAH's "done or cannot continue", without its inference attempt.
    ([('finish', {'summary': 'cannot see the cube'})], 12,
     'the agent finished during explore without a solved attempt: cannot see the cube'),
    # The stop tool halts the arm; ORAH would wait for an operator to resume it.
    ([('stop', {})], 12, 'the agent called the stop tool'),
])
def test_orah_gives_up_without_a_finished_attempt(scripted, tmp_path, script, calls, detail):
    python = environment('orah')
    respond, turns = scripted_tools(script)
    server = scripted(respond)
    record, _ = drive_orah(python, server, tmp_path, max_llm_calls=calls)
    assert (record['stop_reason'], record['stop_detail']) == ('give_up', detail), record
    assert len(server.requests) == min(calls, len(script))


@pytest.mark.skipif(shutil.which('bwrap') is None, reason="ORAH's code kernel runs under bubblewrap")
def test_orah_model_api_failure_is_an_infrastructure_error(tmp_path):
    python = environment('orah')

    class Failing(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get('content-length', 0)))
            payload = json.dumps({'type': 'error', 'error': {'type': 'invalid_request_error',
                                                             'message': 'bad request'}}).encode()
            self.send_response(400)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Failing)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class Url:
        url = f'http://127.0.0.1:{server.server_address[1]}/v1'

    try:
        with pytest.raises(RuntimeError, match='harness model API failed: .*model error'):
            drive_orah(python, Url, tmp_path)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(shutil.which('bwrap') is None, reason="ORAH's code kernel runs under bubblewrap")
def test_a_run_stopped_while_orah_thinks_leaves_no_process_behind(scripted, tmp_path):
    """The Client's deadline passes while ORAH waits for its model: its sandboxed kernel
    must stop with the worker."""
    import subprocess
    import time

    python = environment('orah')
    asked, release = threading.Event(), threading.Event()

    def respond(body):
        asked.set()
        release.wait(120)
        return tool_turn(body, 'observe', {}, 'call_1')

    server = scripted(respond)
    backend, model = orah_backend(python, server, tmp_path)

    def all_kernels():
        out = subprocess.run(['pgrep', '-f', 'ipykernel_launcher -f /tmp/orah-'], capture_output=True, text=True)
        return set(out.stdout.split())

    before = all_kernels()  # another test's, still exiting

    def kernels():
        return sorted(all_kernels() - before)

    async def scenario():
        await backend.start_session(model, {'run_id': 'run-1', 'robot_type': 'so101', 'api_key': 'k'})
        task = asyncio.create_task(backend.infer(model, so101_observation(0, np.asarray(SO101_START))))
        for _ in range(600):
            if asked.is_set():
                break
            await asyncio.sleep(0.1)
        assert asked.is_set(), 'ORAH never asked its model'
        running = kernels()
        task.cancel()
        started = time.monotonic()
        await backend.end_session()
        return running, time.monotonic() - started

    try:
        running, seconds = asyncio.run(scenario())
    finally:
        release.set()
    assert running, 'expected ORAH\'s kernel while it thinks'
    assert seconds < 20
    deadline = time.monotonic() + 15
    while kernels() and time.monotonic() < deadline:
        time.sleep(0.2)
    left = kernels()
    listing = subprocess.run(['ps', '-o', 'pid,ppid,pgid,etimes,args', '-p', ','.join(left)], capture_output=True,
                             text=True).stdout if left else ''
    assert left == [], (seconds, listing)
