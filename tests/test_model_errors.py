"""Failures between the runtime and a remote model: what the Client is told, and the relay's behaviour."""
import asyncio
import errno
import http.client
import importlib.util
import json
from pathlib import Path
import socket
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends.base import InferenceCall
from colosseum_policy_server.local_runtime import LocalModel, LocalPolicyRuntime, RuntimeConfig
from colosseum_policy_server.model_adapters import act_http
from colosseum_policy_server.model_adapters.yam_vla import YAMVLAAdapter

spec = importlib.util.spec_from_file_location(
    'policy_server_relay', Path(__file__).parents[1] / 'scripts/policy_server_relay.py')
relay_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay_module)


def serve(server):
    threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True).start()
    return server.server_address[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@pytest.fixture
def remote():
    """A model server with a changeable delay and error; records the request IDs it got."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            server.requests.append(self.headers.get('X-Request-Id'))
            time.sleep(server.delay)
            status, reply = (500, {'error': server.error}) if server.error else (
                200, {'actions': np.zeros((2, 14)).tolist()})
            data = json.dumps(reply).encode()
            try:
                self.send_response(status)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    server.delay, server.error, server.requests = 0, None, []
    server.port = serve(server)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def relay():
    servers = []

    def start(remote_port, timeout=30, **options):
        server = relay_module.RelayServer(('127.0.0.1', 0), f'127.0.0.1:{remote_port}',
                                          options.pop('conn_class', http.client.HTTPConnection), timeout, **options)
        servers.append(server)
        return serve(server)
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


async def failure(endpoint_port, tmp_path, deadline_ms=5000):
    """(code, message) that the runtime sends to the Client, or None for an action plan."""
    model = LocalModel.from_mapping(dict(
        name='m', url='https://huggingface.co/a/b', revision='a' * 40, action_space='joint_position',
        action_dim=14, control_hz=30, max_horizon=30, endpoint=f'http://127.0.0.1:{endpoint_port}',
        backend_options={'robot_type': 'yam', 'adapter': 'pi05_yam'}))
    observation = pb.Observation(control_step=7, instruction='pick')
    for name in ('head_image', 'left_image', 'right_image'):
        observation.sensors.add(sensor_id=name, width=64, height=48, encoding=pb.RAW_RGB, data=bytes(64 * 48 * 3))
    for name, size in (('joint_position', 12), ('gripper_position', 2)):
        observation.state[name].CopyFrom(pb.Tensor(shape=[size], dtype=pb.FLOAT32, data=bytes(4 * size)))
    frames = [pb.RelayFrame(type=pb.OBSERVATION, session_id='run', sequence=1, deadline_ms=deadline_ms,
                            payload=observation.SerializeToString()).SerializeToString(),
              pb.RelayFrame(type=pb.SESSION_CLOSE, session_id='run').SerializeToString()]
    sent = []

    class Socket:
        async def recv(self):
            return frames.pop(0)

        async def send(self, message):
            sent.append(pb.RelayFrame.FromString(message))
    config = RuntimeConfig('127.0.0.1', 8000, 'unused', {}, tmp_path, 1, {'m': model})
    await LocalPolicyRuntime(config, YAMVLAAdapter({}))._serve(Socket(), 'run', model)
    if sent[0].type == pb.ACTION_PLAN:
        return None
    error = pb.Error.FromString(sent[0].payload)
    return error.code, error.message


@pytest.mark.parametrize(('error', 'code'), [
    ('RejectedChunk: IK failed in /home/private', 'MODEL_ACTIONS_REJECTED'),
    ('JSONDecodeError: Unterminated string', 'MODEL_REQUEST_INCOMPLETE'),
    ('RuntimeError: token=private', 'MODEL_ERROR'),
])
async def test_model_errors_keep_their_cause_but_not_private_text(remote, relay, tmp_path, capsys, error, code):
    remote.error = error
    result = await failure(relay(remote.port), tmp_path)
    assert result[0] == code
    assert 'private' not in result[1]
    assert error in capsys.readouterr().out  # the full reason stays in the local log


async def test_success_carries_one_request_id_to_the_model(remote, relay, tmp_path):
    assert await failure(relay(remote.port), tmp_path) is None
    assert remote.requests == ['run:7']


async def test_unreachable_endpoint_and_unreachable_server_differ(relay, tmp_path):
    port = free_port()
    code, message = await failure(port, tmp_path)
    assert code == 'MODEL_ENDPOINT_UNREACHABLE' and str(port) in message
    assert (await failure(relay(free_port()), tmp_path))[0] == 'MODEL_SERVER_UNREACHABLE'


async def test_slow_model_is_not_sent_twice_and_does_not_block_the_next(remote, relay, tmp_path):
    port = relay(remote.port)
    remote.delay = 2.5
    assert (await failure(port, tmp_path, 1000))[0] == 'MODEL_RESPONSE_TIMEOUT'
    remote.delay = 0
    started = time.monotonic()
    assert await failure(port, tmp_path, 1000) is None
    assert time.monotonic() - started < .8
    await asyncio.sleep(1)
    assert len(remote.requests) == 2


async def test_relay_stall_timeout_is_not_retried(remote, relay, tmp_path):
    remote.delay = 1.5
    assert (await failure(relay(remote.port, timeout=.5), tmp_path))[0] == 'MODEL_RESPONSE_TIMEOUT'
    await asyncio.sleep(.7)
    assert len(remote.requests) == 1


def post(port, body, timeout=10, **headers):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/act', body=body, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


@pytest.fixture
def stalled():
    """A server that accepts connections and never reads."""
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        yield listener


@pytest.mark.parametrize('size', [
    # Fits in the send buffer: a finished send() must not count as delivered.
    pytest.param(200_000, marks=pytest.mark.skipif(
        sys.platform != 'linux', reason='macOS loopback delivers this much without a reader')),
    20_000_000,
])
def test_stuck_upload_is_reported_as_upload(stalled, relay, size):
    status, reply = post(relay(stalled.getsockname()[1]), bytes(size), **{'X-Timeout-S': '0.6'})
    assert (status, reply['code']) == (504, 'MODEL_UPLOAD_TIMEOUT')
    assert reply['sent'] < reply['total'] == size


def test_relay_hangs_up_when_the_caller_does(stalled, relay):
    port = relay(stalled.getsockname()[1])
    with pytest.raises(TimeoutError):
        post(port, b'x', timeout=.3)
    upstream, _ = stalled.accept()
    with upstream:
        upstream.settimeout(3)
        while upstream.recv(65536):  # ends only when the relay closes the connection
            pass


def test_stale_idle_connection_is_replaced(relay):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'  # promises to keep the connection, then closes it

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            seen.append(self.client_address)
            self.send_response(200)
            self.send_header('Content-Length', '2')
            self.end_headers()
            self.wfile.write(b'{}')
            self.close_connection = True

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    port = relay(serve(server))
    try:
        for _ in range(3):
            assert post(port, b'x') == (200, {})
            time.sleep(.05)
        assert len(seen) == 3
    finally:
        server.shutdown()
        server.server_close()


def dropping(times, error=TimeoutError('timed out')):
    """A connection class whose first `times` attempts fail before anything is sent."""
    class Connection(http.client.HTTPConnection):
        attempts = 0

        def connect(self):
            Connection.attempts += 1
            if Connection.attempts <= times:
                raise error
            super().connect()
    return Connection


@pytest.mark.parametrize('error', [TimeoutError('timed out'), OSError(errno.ENETUNREACH, 'unreachable'),
                                   socket.gaierror(socket.EAI_AGAIN, 'try again')])
async def test_dropped_connection_is_retried_and_the_model_runs_once(remote, relay, tmp_path, monkeypatch,
                                                                   capsys, error):
    monkeypatch.setattr(relay_module, 'CONNECT_PAUSE_S', .02)
    connection = dropping(2, error)
    assert await failure(relay(remote.port, conn_class=connection), tmp_path) is None
    assert connection.attempts == 3
    assert remote.requests == ['run:7']
    assert '3 connection attempts' in capsys.readouterr().err


def test_connection_retries_stop_at_the_connect_timeout(relay, monkeypatch):
    monkeypatch.setattr(relay_module, 'CONNECT_PAUSE_S', .05)
    connection = dropping(10**6)
    started = time.monotonic()
    status, reply = post(relay(1, conn_class=connection, connect_timeout=.4), b'x')
    assert (status, reply['code'], reply['sent']) == (502, 'MODEL_SERVER_UNREACHABLE', 0)
    assert f'({connection.attempts} attempts)' in reply['error'] and connection.attempts > 1
    assert .2 < time.monotonic() - started < 2


async def test_connection_retries_stop_before_the_callers_deadline(relay, tmp_path, monkeypatch):
    monkeypatch.setattr(relay_module, 'CONNECT_PAUSE_S', .05)
    result = await failure(relay(1, conn_class=dropping(10**6)), tmp_path, 1000)
    assert result[0] == 'MODEL_SERVER_UNREACHABLE'  # not INFERENCE_TIMEOUT: the report arrived in time


@pytest.mark.parametrize('error', [ConnectionRefusedError(errno.ECONNREFUSED, 'refused'),
                                   ssl.SSLCertVerificationError('bad certificate')])
def test_an_answer_from_the_remote_host_is_not_retried(relay, error):
    connection = dropping(10**6, error)
    status, reply = post(relay(1, conn_class=connection), b'x')
    assert (status, reply['code'], connection.attempts) == (502, 'MODEL_SERVER_UNREACHABLE', 1)


def test_health_check_is_not_retried(relay):
    connection = dropping(10**6)
    conn = http.client.HTTPConnection('127.0.0.1', relay(1, conn_class=connection), timeout=5)
    conn.request('GET', '/healthz')
    assert conn.getresponse().status == 502
    conn.close()
    assert connection.attempts == 1


def test_connection_retries_stop_when_the_caller_hangs_up(relay, monkeypatch):
    monkeypatch.setattr(relay_module, 'CONNECT_PAUSE_S', .05)
    connection = dropping(10**6)
    with pytest.raises(TimeoutError):
        post(relay(1, conn_class=connection), b'x', timeout=.3)
    time.sleep(.3)
    attempts = connection.attempts
    time.sleep(.3)
    assert connection.attempts == attempts


def test_relay_is_told_the_adapters_own_timeout():
    seen = {}

    def opener(request, timeout):
        seen.update(limit=float(request.get_header('X-timeout-s')), timeout=timeout)
        raise TimeoutError
    token = act_http.INFERENCE_CALL.set(InferenceCall.start('run', 7, 300))
    try:
        with pytest.raises(act_http.ModelServiceError):
            act_http.post_act('http://127.0.0.1:1', {}, 30, opener)
    finally:
        act_http.INFERENCE_CALL.reset(token)
    assert seen['timeout'] == 30 and 28 < seen['limit'] < 30
