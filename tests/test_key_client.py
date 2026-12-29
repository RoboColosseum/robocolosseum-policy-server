"""Key server client: wire format, failures and its place in a trial. All keys are made up."""
import asyncio
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import socket
import threading
import time

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest
import yaml

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server import key_client
from colosseum_policy_server.key_client import (KeyServerConfig, KeyServerError, MessageError, decode_secret,
                                                fetch_key, key_provider, open_sealed, report_failure,
                                                report_usage,
                                                request_aad, response_aad, seal)
from colosseum_policy_server.local_protocol import decode_control, encode_control
from colosseum_policy_server.local_runtime import LocalModel, LocalPolicyRuntime, RuntimeConfig

SECRET = bytes(range(32))
DEVICE = 'station-1'
API_KEY = 'made-up-provider-key-0123456789'
CLIENT_KEY = 'made-up-client-key-9876543210'
USAGE = dict(calls=2, input_tokens=10, output_tokens=20, cache_read_tokens=30, cache_write_tokens=4)


class FakeServer:
    """The server side of the protocol, written against the document and not the client's helpers."""

    def __init__(self):
        self.requests, self.http = [], []
        self.reply = self.answer      # (path, request) -> (status, plaintext)
        self.raw = None               # (path, envelope) -> (status, headers, body), instead of a sealed reply
        self.secret = SECRET
        self.reply_id = None
        self.tamper = lambda envelope: envelope
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                outer.http.append((self.path, dict(self.headers), body))
                status, headers, data = outer.handle(self.path, json.loads(body))
                try:
                    self.send_response(status)
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # the client gave up
                    pass

            def log_message(self, *args):
                pass

        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.thread.start()

    @staticmethod
    def answer(path, request):
        if path in ('/v1/usage', '/v1/failure'):
            return 200, {'ok': True}
        return 200, {'provider': request['provider'], 'model': request['model'], 'api_key': API_KEY}

    def handle(self, path, envelope):
        if self.raw is not None:
            return self.raw(path, envelope)
        try:
            assert envelope['v'] == 1
            nonce = base64.b64decode(envelope['nonce'], validate=True)
            assert len(nonce) == 12
            request = json.loads(AESGCM(self.secret).decrypt(
                nonce, base64.b64decode(envelope['ciphertext'], validate=True),
                f"rck1|request|{path}|{envelope['device_id']}".encode()))
        except Exception:
            return 401, {}, b'{"error": "unauthorized"}'
        self.requests.append((path, request))
        status, plain = self.reply(path, request)
        bound = self.reply_id or request['request_id']
        nonce = os.urandom(12)
        sealed = AESGCM(self.secret).encrypt(
            nonce, json.dumps({'request_id': bound, **plain}).encode(),
            f"rck1|response|{path}|{envelope['device_id']}|{bound}".encode())
        return status, {}, json.dumps(self.tamper({
            'v': 1, 'device_id': envelope['device_id'], 'nonce': base64.b64encode(nonce).decode(),
            'ciphertext': base64.b64encode(sealed).decode()})).encode()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


def settings(url, **changes):
    return KeyServerConfig(**{**dict(url=url, device_id=DEVICE, secret=SECRET, timeout_s=5.0), **changes})


def fetch(config, **changes):
    return fetch_key(config, **{**dict(provider='anthropic', model='claude-test', run_id='run-1'), **changes})


async def failure(config, **changes):
    with pytest.raises(KeyServerError) as caught:
        await fetch(config, **changes)
    assert API_KEY not in str(caught.value)
    return caught.value


# ------------------------------------------------------------------- crypto
def test_seal_and_open_round_trip_with_fresh_nonces():
    aad = request_aad('/v1/key', DEVICE)
    assert aad == b'rck1|request|/v1/key|station-1'
    assert response_aad('/v1/usage', DEVICE, 'ab') == b'rck1|response|/v1/usage|station-1|ab'
    first, second = (seal(SECRET, DEVICE, {'a': 1}, aad) for _ in range(2))
    assert open_sealed(SECRET, DEVICE, first, aad) == {'a': 1}
    assert first['nonce'] != second['nonce'] and first['ciphertext'] != second['ciphertext']
    assert set(first) == {'v', 'device_id', 'nonce', 'ciphertext'}


def flipped(envelope):
    data = bytearray(base64.b64decode(envelope['ciphertext']))
    data[0] ^= 1
    return {**envelope, 'ciphertext': base64.b64encode(data).decode()}


@pytest.mark.parametrize('change', [
    flipped, lambda e: {**e, 'v': 2}, lambda e: {**e, 'device_id': 'other'}, lambda e: {**e, 'nonce': 'AAAA'},
    lambda e: {**e, 'ciphertext': '!'}, lambda e: {}, lambda e: [], lambda e: None])
def test_open_rejects_changed_envelopes(change):
    aad = request_aad('/v1/key', DEVICE)
    with pytest.raises(MessageError):
        open_sealed(SECRET, DEVICE, change(seal(SECRET, DEVICE, {'a': 1}, aad)), aad)


def test_open_rejects_another_key_and_other_aad():
    aad = request_aad('/v1/key', DEVICE)
    envelope = seal(SECRET, DEVICE, {'a': 1}, aad)
    for secret, other in ((bytes(32), aad), (SECRET, request_aad('/v1/usage', DEVICE)),
                          (SECRET, response_aad('/v1/key', DEVICE, 'x'))):
        with pytest.raises(MessageError):
            open_sealed(secret, DEVICE, envelope, other)


# ------------------------------------------------------------------- config
def secret_file(tmp_path, text=None, mode=0o600):
    path = tmp_path / 'key.secret'
    path.write_text(base64.urlsafe_b64encode(SECRET).decode() + '\n' if text is None else text)
    path.chmod(mode)
    return path


def section(tmp_path, **changes):
    value = {'url': 'http://key-device:9180', 'device_id': DEVICE, 'secret_file': str(secret_file(tmp_path)), **changes}
    return {name: item for name, item in value.items() if item is not None}


def test_config_reads_the_secret_and_hides_it(tmp_path):
    config = KeyServerConfig.from_mapping(section(tmp_path, url='http://key-device:9180/'))
    assert (config.url, config.secret, config.timeout_s) == ('http://key-device:9180', SECRET, 10.0)
    assert 'secret' not in repr(config) and repr(SECRET) not in repr(config)
    # URL-safe alphabet, with and without padding and surrounding whitespace.
    raw = b'\xfb\xff' * 16
    encoded = base64.urlsafe_b64encode(raw).decode()
    assert '-' in encoded and '_' in encoded
    assert decode_secret(encoded) == decode_secret(f' {encoded.rstrip("=")}\n') == raw


@pytest.mark.parametrize('changes', [
    {'url': None}, {'url': 'ftp://key-device'}, {'url': 'key-device:9180'}, {'url': 'http://user:pw@key-device'},
    {'url': 'http://key-device/path'}, {'url': 'http://key-device?x=1'}, {'url': 'http://key-device:99999'},
    {'device_id': None}, {'device_id': 'Station 1'}, {'device_id': 'a|b'}, {'device_id': 7},
    {'secret_file': None}, {'secret_file': '/nonexistent/key.secret'}, {'secret_file': '/'},
    {'timeout_s': 0}, {'timeout_s': True}, {'timeout_s': '10'}, {'timeout_s': float('nan')}, {'timeout_s': 61},
    {'secret': 'inline'}])
def test_config_is_strict(tmp_path, changes):
    with pytest.raises(ValueError, match='key_server') as caught:
        KeyServerConfig.from_mapping(section(tmp_path, **changes))
    assert 'inline' not in str(caught.value)


@pytest.mark.parametrize('name', ['yam', 'so101', 'bi-so101'])
def test_an_example_is_refused_until_its_device_id_is_set(tmp_path, name):
    example = Path(__file__).parents[1] / f'configs/local-runtime-{name}.yaml.example'
    raw = yaml.safe_load(example.read_text())
    raw['key_server']['secret_file'] = str(secret_file(tmp_path))
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="device_id must be this laptop's ID"):
        RuntimeConfig.from_yaml(path)
    raw['key_server']['device_id'] = DEVICE
    path.write_text(yaml.safe_dump(raw))
    assert RuntimeConfig.from_yaml(path).key_server.device_id == DEVICE


@pytest.mark.parametrize('value', [None, [], 'http://key-device'])
def test_config_must_be_a_mapping(value):
    with pytest.raises(ValueError, match='key_server must be a mapping'):
        KeyServerConfig.from_mapping(value)


@pytest.mark.parametrize('mode', [0o640, 0o620, 0o604, 0o644, 0o610])
def test_secret_file_must_be_private(tmp_path, mode):
    with pytest.raises(ValueError, match='chmod 600'):
        key_client.read_secret_file(str(secret_file(tmp_path, mode=mode)))


@pytest.mark.parametrize('text', [
    '', 'not base64!', base64.urlsafe_b64encode(bytes(31)).decode(), base64.urlsafe_b64encode(bytes(33)).decode(),
    'AAAA\nAAAA', 'é' * 43, 'A' * 41])
def test_secret_file_must_hold_32_bytes(tmp_path, text):
    with pytest.raises(ValueError) as caught:
        key_client.read_secret_file(str(secret_file(tmp_path, text)))
    assert not text or text not in str(caught.value)


def test_runtime_config_section_is_optional(tmp_path):
    raw = {'models': [llm().__dict__ | {'launcher': []}]}
    path = tmp_path / 'runtime.yaml'
    path.write_text(yaml.safe_dump(raw))
    assert RuntimeConfig.from_yaml(path).key_server is None
    path.write_text(yaml.safe_dump({**raw, 'key_server': section(tmp_path)}))
    config = RuntimeConfig.from_yaml(path)
    assert config.key_server.device_id == DEVICE and repr(SECRET) not in repr(config)
    path.write_text(yaml.safe_dump({**raw, 'key_server': None}))
    with pytest.raises(ValueError, match='key_server'):
        RuntimeConfig.from_yaml(path)


# ------------------------------------------------------------------- exchange
async def test_fetch_round_trip(server, monkeypatch):
    # Proxy variables must not route the request elsewhere.
    monkeypatch.setenv('http_proxy', 'http://127.0.0.1:1')
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    before = int(time.time())
    assert await fetch(settings(server.url), run_id='run\n' + 'x' * 300) == API_KEY
    path, request = server.requests[0]
    assert path == '/v1/key' and server.http[0][1]['Content-Type'] == 'application/json'
    assert set(request) == {'ts', 'request_id', 'provider', 'model', 'run_id', 'hostname'}
    assert type(request['ts']) is int and before <= request['ts'] <= time.time()
    assert re.fullmatch('[0-9a-f]{32}', request['request_id'])
    assert request['run_id'] == 'run' + 'x' * 197 and request['hostname'].isprintable()
    await fetch(settings(server.url))
    assert server.requests[1][1]['request_id'] != request['request_id']
    assert b'claude-test' not in server.http[0][2]


async def test_wrong_secret_is_unauthorized(server):
    assert (await failure(settings(server.url, secret=bytes(32)))).code == 'unauthorized'


async def test_tampered_reply_is_refused(server):
    server.tamper = flipped
    assert (await failure(settings(server.url))).code == 'bad_reply'


async def test_reply_for_another_request_is_refused(server):
    server.reply_id = 'f' * 32
    assert (await failure(settings(server.url))).code == 'bad_reply'


async def test_reply_with_a_different_inner_request_id_is_refused(server):
    server.reply = lambda path, request: (200, {**server.answer(path, request)[1], 'request_id': 'f' * 32})
    assert (await failure(settings(server.url))).code == 'bad_reply'


@pytest.mark.parametrize('change', [{'provider': 'openai'}, {'model': 'other'}, {'api_key': ''}, {'api_key': None},
                                    {'api_key': 'a\r\nb'}])
async def test_reply_contents_are_checked(server, change):
    server.reply = lambda path, request: (200, {**server.answer(path, request)[1], **change})
    assert (await failure(settings(server.url))).code == 'bad_reply'


@pytest.mark.parametrize('status, code', [
    (400, 'bad_request'), (400, 'clock_skew'), (409, 'replay'), (403, 'model_not_allowed'),
    (403, 'provider_not_allowed'), (404, 'no_key'), (429, 'rate_limited')])
async def test_server_error_codes(server, status, code):
    server.reply = lambda path, request: (status, {'error': code, 'message': 'server text ' + API_KEY})
    error = await failure(settings(server.url))
    assert error.code == code and 'server text' not in str(error)


@pytest.mark.parametrize('status, plain', [(403, {'error': 'something ' + API_KEY}), (403, {'error': ['x']}), (403, {}),
                                           (403, {'error': 'unreachable'})])
async def test_unknown_error_codes_are_not_repeated(server, status, plain):
    server.reply = lambda path, request: (status, plain)
    assert (await failure(settings(server.url))).code == 'bad_reply'


@pytest.mark.parametrize('status, headers, body', [
    (403, {}, b'{"error": "model_not_allowed"}'), (200, {}, b'not json'), (200, {}, b'[' * 60000),
    (200, {}, b'x' * 70000), (500, {}, b''), (200, {}, b'{}')])
async def test_unsealed_replies_are_refused(server, status, headers, body):
    server.raw = lambda path, envelope: (status, headers, body)
    assert (await failure(settings(server.url))).code == 'bad_reply'


async def test_redirects_are_not_followed(server):
    server.raw = lambda path, envelope: (307, {'Location': server.url + '/elsewhere'}, b'')
    assert (await failure(settings(server.url))).code == 'bad_reply'
    assert [path for path, _, _ in server.http] == ['/v1/key']


def closed_url():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return f'http://127.0.0.1:{sock.getsockname()[1]}'


async def test_unreachable():
    assert (await failure(settings(closed_url()))).code == 'unreachable'


async def test_timeout_does_not_block_the_event_loop():
    with socket.socket() as sock:  # accepts connections but never answers
        sock.bind(('127.0.0.1', 0))
        sock.listen()
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(.02)
                ticks += 1
        ticker = asyncio.create_task(tick())
        started = time.monotonic()
        error = await failure(settings(f'http://127.0.0.1:{sock.getsockname()[1]}', timeout_s=.3))
        ticker.cancel()
    assert error.code == 'timeout' and time.monotonic() - started < 3 and ticks >= 3


async def test_slow_lookup_is_covered_by_the_timeout(monkeypatch):
    monkeypatch.setattr(key_client, '_post', lambda *args: time.sleep(1))
    started = time.monotonic()
    assert (await failure(settings('http://key-device', timeout_s=.1))).code == 'timeout'
    assert time.monotonic() - started < .9


async def test_usage_report_and_retry_keep_one_event_id(server, monkeypatch):
    monkeypatch.setattr(key_client, 'REPORT_RETRY_DELAYS_S', (0, 0))
    outcomes = iter([(429, {'error': 'rate_limited'}), (200, {'ok': True})])
    server.reply = lambda path, request: next(outcomes)
    await report_usage(settings(server.url), provider='xai', model='grok-test', run_id='run-1', totals=USAGE)
    (path, first), (_, second) = server.requests
    assert path == '/v1/usage' and re.fullmatch('[0-9a-f]{32}', first['event_id'])
    assert first['event_id'] == second['event_id'] and first['request_id'] != second['request_id']
    assert {name: first[name] for name in USAGE} == USAGE
    assert set(first) == {'ts', 'request_id', 'event_id', 'provider', 'model', 'run_id', 'hostname', *USAGE}


async def test_usage_report_gives_up(server, monkeypatch):
    monkeypatch.setattr(key_client, 'REPORT_RETRY_DELAYS_S', (0, 0))
    for code, status, attempts in (('rate_limited', 429, 3), ('bad_request', 400, 1)):
        server.requests.clear()
        server.reply = lambda path, request: (status, {'error': code})
        with pytest.raises(KeyServerError):
            await report_usage(settings(server.url), provider='xai', model='m', run_id='r', totals=USAGE)
        assert len(server.requests) == attempts


def refusal(url, reply, **changes):
    return report_failure(settings(url), **{**dict(provider='openai', model='gpt-test', run_id='run-1',
                                                   key_last4='6789', status=429, reply=reply), **changes})


async def test_failure_report(server):
    reply = {'error': {'code': 'insufficient_quota', 'message': 'é'}}
    await refusal(server.url, reply)
    path, request = server.requests[0]
    assert path == '/v1/failure'
    assert set(request) == {'ts', 'request_id', 'provider', 'model', 'run_id', 'hostname', 'key_last4', 'status', 'reply'}
    assert (request['key_last4'], request['status'], request['reply']) == ('6789', 429, reply)


@pytest.mark.parametrize('size, kept', [(11_000, True), (12_500, False), (200_000, False)])
async def test_failure_report_stays_under_the_message_limit(server, size, kept):
    await refusal(server.url, {'error': 'x' * size})
    assert len(server.http[0][2]) <= 16 * 1024
    assert (server.requests[0][1]['reply'] is not None) is kept


async def test_failure_report_without_a_usable_reply(server):
    nested = []
    for _ in range(100_000):
        nested = [nested]
    for reply in (None, nested):
        await refusal(server.url, reply)
        assert server.requests.pop()[1]['reply'] is None
    while nested:  # taken apart step by step: freeing it at once can overflow old interpreters
        nested = nested.pop()


async def test_failure_report_to_an_older_server_is_sent_once(server):
    server.raw = lambda path, envelope: (404, {}, b'Not Found')
    with pytest.raises(KeyServerError) as caught:
        await refusal(server.url, None)
    assert caught.value.code == 'bad_reply' and len(server.http) == 1


# ------------------------------------------------------------------- provider
def llm(name='claude-test', **options):
    return LocalModel.from_mapping({
        'name': name, 'model_type': 'llm', 'url': 'https://relay.example/v1', 'revision': 'r1',
        'action_space': 'joint_position', 'action_dim': 14, 'control_hz': 30, 'max_horizon': 1,
        'endpoint': 'inprocess://inspect-agent', 'backend_options': options})


@pytest.mark.parametrize('name, options, shared, provider', [
    ('gpt-a', {}, {}, 'openai'), ('grok-a', {}, {}, 'xai'), ('claude-a', {}, {}, 'anthropic'),
    ('gemini-a', {'llm_endpoint': 'antigravity'}, {}, 'google'), ('qwen4', {}, {}, 'alibaba'),
    ('kimi-a', {}, {}, 'moonshot'), ('kimi-a', {'llm_endpoint': 'openrouter'}, {}, 'openrouter'),
    ('deepseek-a', {'llm_endpoint': 'openrouter'}, {}, 'openrouter'),
    ('grok-a-capx', {}, {}, 'xai'), ('claude-a-capx', {}, {}, 'anthropic'),
    # The endpoint may be shared, and a model's own setting wins.
    ('qwen4', {}, {'llm': {'llm_endpoint': 'openrouter'}}, 'openrouter'),
    ('qwen4', {}, {'llm_endpoint': 'openrouter'}, 'openrouter'),
    ('qwen4', {'llm_endpoint': 'official'}, {'llm': {'llm_endpoint': 'openrouter'}}, 'alibaba')])
def test_provider_matches_the_backend(name, options, shared, provider):
    assert key_provider(llm(name, **options), shared) == provider


@pytest.mark.parametrize('name', ['deepseek-a', 'gemini-a-capx'])
def test_provider_without_a_key(name):
    with pytest.raises(KeyServerError) as caught:
        key_provider(llm(name), {})
    assert caught.value.code == 'unknown_provider'


# ------------------------------------------------------------------- runtime
class Backend:
    def __init__(self, calls=1, fail=None):
        self.started, self.calls, self.fail, self.ended = [], calls, fail, False

    async def start_session(self, model, request):
        self.started.append(dict(request))
        self.request = request
        if self.fail:
            raise self.fail

    def attach_usage(self, meter):
        meter.totals.update(USAGE, calls=self.calls)
        return True

    async def infer(self, model, observation):
        raise AssertionError('no inference expected')

    async def end_session(self):
        self.ended = True


class Socket:
    def __init__(self, messages):
        self.messages, self.sent = list(messages), []

    async def recv(self):
        return self.messages.pop(0)

    async def send(self, message):
        self.sent.append(message)


async def trial(tmp_path, backend, key_server, item=None, **extra):
    item = item or llm()
    config = RuntimeConfig('127.0.0.1', 8000, 'unused', {}, tmp_path, 1, {item.name: item}, key_server)
    request = {'type': 'prepare', 'run_id': 'run', 'model': item.public_spec(), 'api_key': CLIENT_KEY, **extra}
    ws = Socket([encode_control(request), pb.RelayFrame(type=pb.SESSION_CLOSE, session_id='run').SerializeToString()])
    runtime = LocalPolicyRuntime(config, backend)
    await runtime.handle(ws)
    return ws, runtime


def error_code(message):
    return pb.Error.FromString(pb.RelayFrame.FromString(message).payload).code


def events(output):
    return [json.loads(line) for line in output.splitlines() if line.startswith('{')]


async def test_trial_uses_the_central_key_and_reports_usage(server, tmp_path, capsys):
    backend = Backend()
    ws, runtime = await trial(tmp_path, backend, settings(server.url))
    assert backend.started[0]['api_key'] == API_KEY
    assert 'api_key' not in backend.request
    assert decode_control(ws.sent[0])['type'] == 'ready'
    await runtime.finish_reports()
    assert [path for path, _ in server.requests] == ['/v1/key', '/v1/usage']
    assert server.requests[1][1]['output_tokens'] == 20 and server.requests[1][1]['run_id'] == 'run'
    assert not runtime._reports
    output = ''.join(capsys.readouterr())
    assert 'usage_reported' in output and API_KEY not in output and CLIENT_KEY not in output
    assert all(API_KEY.encode() not in bytes(message if isinstance(message, bytes) else message.encode())
               for message in ws.sent)


@pytest.mark.parametrize('case', ['no section', 'account login', 'vla', 'verification only'])
async def test_requests_that_do_not_use_the_key_server(server, tmp_path, case):
    backend, key_server, item, extra = Backend(), settings(server.url), None, {}
    if case == 'no section':
        key_server = None
    elif case == 'account login':
        extra = {'message': json.dumps({'client_options': {'auth_method': 'claude-code'}})}
    elif case == 'vla':
        item = LocalModel.from_mapping({
            'name': 'vla', 'url': 'https://huggingface.co/example/model', 'revision': 'a' * 40,
            'action_space': 'joint_position', 'action_dim': 8, 'control_hz': 15, 'max_horizon': 2,
            'endpoint': 'ws://127.0.0.1:9100'})
    else:
        backend.verification_only, extra = True, {'test': True}
    _, runtime = await trial(tmp_path, backend, key_server, item, **extra)
    assert backend.started[0]['api_key'] == CLIENT_KEY and 'api_key' not in backend.request
    assert server.http == [] and not runtime._reports and backend.ended


@pytest.mark.parametrize('code', ['unreachable', 'unauthorized', 'model_not_allowed', 'clock_skew', 'provider_not_allowed'])
async def test_failed_fetch_stops_the_trial_before_the_backend_starts(server, tmp_path, capsys, code):
    config = settings(server.url)
    if code == 'unreachable':
        config = settings(closed_url())
    elif code == 'unauthorized':
        config = settings(server.url, secret=bytes(32))
    else:
        server.reply = lambda path, request: (403, {'error': code, 'message': API_KEY})
    backend = Backend()
    sent = {'api_key': key_client.PLACEHOLDER} if code == 'unreachable' else {}  # the others never use a local key
    ws, _ = await trial(tmp_path, backend, config, **sent)
    assert [error_code(message) for message in ws.sent] == ['MODEL_START_FAILED']
    reason = pb.Error.FromString(pb.RelayFrame.FromString(ws.sent[0]).payload).message
    assert reason.startswith('No LLM key: key server: ')  # the Client shows it to the operator
    assert backend.started == [] and backend.ended
    output = ''.join(capsys.readouterr())
    failed = next(event for event in events(output) if event['event'] == 'key_fetch_failed')
    assert failed['reason'] == code and key_client.REASONS[code] in failed['detail']
    secret_text = base64.urlsafe_b64encode(SECRET).decode().rstrip('=')
    sent = [json.loads(body)['ciphertext'] for _, _, body in server.http]
    assert not any(value in output for value in (API_KEY, CLIENT_KEY, secret_text, repr(SECRET), *sent))


def no_key(path, request):
    return 404, {'error': 'no_key'}


@pytest.mark.parametrize('code', ['unreachable', 'no_key'])
async def test_the_workstations_key_is_used_when_the_key_server_has_none(server, tmp_path, capsys, code):
    server.reply, backend = no_key, Backend()
    ws, runtime = await trial(tmp_path, backend, settings(closed_url() if code == 'unreachable' else server.url))
    assert backend.started[0]['api_key'] == CLIENT_KEY and 'api_key' not in backend.request
    assert decode_control(ws.sent[0])['type'] == 'ready' and not runtime._reports  # nothing to report
    output = capsys.readouterr().out
    assert [e['reason'] for e in events(output) if e['event'] == 'local_key_used'] == [code] and CLIENT_KEY not in output


DREAM = {'name': 'dream-1', 'url': 'https://huggingface.co/example/model', 'revision': 'a' * 40,
         'action_space': 'joint_position', 'action_dim': 14, 'control_hz': 30, 'max_horizon': 60,
         'endpoint': 'ws://127.0.0.1:9100', 'backend_options': {'backend': 'dreamlabs'}}


@pytest.mark.parametrize('reply, local, used', [
    (None, 'local-dream-key', API_KEY), (no_key, 'local-dream-key', 'local-dream-key'), (no_key, None, None),
    (lambda path, request: (403, {'error': 'provider_not_allowed'}), 'local-dream-key', None)])
async def test_dream_uses_the_key_server_then_the_workstation(server, tmp_path, monkeypatch, reply, local, used):
    from colosseum_policy_server.backends import dreamlabs
    monkeypatch.setattr(dreamlabs, 'local_key', lambda: local)
    server.reply, backend = reply or server.answer, Backend(calls=0)
    ws, _ = await trial(tmp_path, backend, settings(server.url), LocalModel.from_mapping(DREAM))
    assert server.requests[0][1]['provider'] == 'dream'
    assert [request['api_key'] for request in backend.started] == ([used] if used else [])
    if used is None:
        assert error_code(ws.sent[0]) == 'MODEL_START_FAILED'


def test_a_key_that_dream_refuses_is_reported():
    errors = pytest.importorskip('dream.errors')
    from types import SimpleNamespace
    from colosseum_policy_server.backends.dreamlabs import DreamLabsBackend
    from colosseum_policy_server.token_usage import UsageMeter

    def refuse(commanded):
        raise errors.DreamAuthError('no', code='DA-1000', reason='no_credits')
    seen, backend = [], DreamLabsBackend({'checkpoint': 'dreamlabs/dream-1-beta'})
    backend.client = SimpleNamespace(get_action=refuse)
    backend._retry_stop.clear()
    backend.attach_usage(UsageMeter(lambda *refusal: seen.append(refusal)))
    with pytest.raises(errors.DreamAuthError):
        backend._get_action(None)
    assert seen == [(401, {'error': {'code': 'DA-1000', 'reason': 'no_credits'}})]


async def test_failed_backend_start_clears_the_key_and_reports_nothing(server, tmp_path):
    backend = Backend(fail=RuntimeError('no'))
    ws, runtime = await trial(tmp_path, backend, settings(server.url))
    assert error_code(ws.sent[0]) == 'MODEL_START_FAILED' and 'api_key' not in backend.request
    assert not runtime._reports


async def test_usage_failure_does_not_affect_the_trial(server, tmp_path, capsys):
    release = threading.Event()

    def reply(path, request):
        if path == '/v1/usage':
            release.wait(5)
            return 400, {'error': 'bad_request'}
        return server.answer(path, request)
    server.reply = reply
    ws, runtime = await trial(tmp_path, Backend(), settings(server.url))
    # The trial has ended while the report is still waiting for its answer.
    assert len(ws.sent) == 1 and len(runtime._reports) == 1
    release.set()
    await runtime.finish_reports()
    failed = events(capsys.readouterr().out)[-1]
    assert failed['event'] == 'usage_report_failed' and failed['reason'] == 'bad_request'


@pytest.mark.parametrize('case', ['raises', 'missing', 'no calls'])
async def test_no_usage_is_reported_without_counts(server, tmp_path, case):
    backend = Backend(calls=0)
    if case == 'raises':
        backend.attach_usage = lambda meter: 1 / 0
    elif case == 'missing':
        backend.attach_usage = None
    ws, runtime = await trial(tmp_path, backend, settings(server.url))
    assert decode_control(ws.sent[0])['type'] == 'ready' and not runtime._reports
    assert [path for path, _ in server.requests] == ['/v1/key']


async def test_server_exit_waits_only_briefly_for_reports(tmp_path):
    runtime = LocalPolicyRuntime(RuntimeConfig('127.0.0.1', 8000, 'unused', {}, tmp_path, 1, {}), Backend())
    await runtime.finish_reports()
    task = asyncio.create_task(asyncio.sleep(60))
    runtime._reports.add(task)
    started = time.monotonic()
    await runtime.finish_reports(.05)
    assert time.monotonic() - started < 2
    task.cancel()


class RefusedBackend(Backend):
    """Each inference makes one refused call from a worker thread, like the real backends."""

    async def start_session(self, model, request):
        await super().start_session(model, request)
        self.seconds = []

    def attach_usage(self, meter):
        self.meter = meter
        return True

    async def infer(self, model, observation):
        import httpx
        reply = {'error': {'code': 'invalid_api_key', 'message': 'reply text ' + API_KEY[-4:]}}

        def call():
            started = time.monotonic()
            for _ in range(3):  # the client's retries
                self.meter._record(httpx.Response(401, json=reply))
            self.seconds.append(time.monotonic() - started)
        await asyncio.to_thread(call)
        raise RuntimeError('refused')


def refused_trial(tmp_path, key_server, monkeypatch):
    frame = pb.RelayFrame(protocol_version=1, type=pb.OBSERVATION, session_id='run', sequence=1, deadline_ms=5000,
                          payload=pb.Observation(control_step=0).SerializeToString()).SerializeToString()
    recv = Socket.recv

    async def first_prepare_then_observation(self):
        message = await recv(self)
        self.messages.insert(0, frame)
        return message
    monkeypatch.setattr(Socket, 'recv', first_prepare_then_observation)
    return trial(tmp_path, RefusedBackend(), key_server)


async def test_refused_call_is_reported_even_when_it_ends_the_trial(server, tmp_path, capsys, monkeypatch):
    pytest.importorskip('httpx')
    release = threading.Event()

    def reply(path, request):
        if path == '/v1/failure':
            release.wait(5)
        return server.answer(path, request)
    server.reply = reply
    ws, runtime = await refused_trial(tmp_path, settings(server.url), monkeypatch)
    # The trial is over and the model calls returned while the key server had not answered.
    assert error_code(ws.sent[-1]) == 'INFERENCE_FAILED' and len(runtime._reports) == 1
    assert runtime.backend.seconds[0] < 1
    release.set()
    await runtime.finish_reports()
    reports = [request for path, request in server.requests if path == '/v1/failure']
    assert len(reports) == 1 and reports[0]['reply']['error']['code'] == 'invalid_api_key'
    assert reports[0]['key_last4'] == API_KEY[-4:] and reports[0]['status'] == 401
    assert (reports[0]['provider'], reports[0]['model'], reports[0]['run_id']) == ('anthropic', 'claude-test', 'run')
    output = ''.join(capsys.readouterr())
    assert [event['status'] for event in events(output) if event['event'] == 'failure_reported'] == [401]
    assert API_KEY[-4:] not in output and 'reply text' not in output


async def test_older_key_server_costs_one_log_line(server, tmp_path, capsys, monkeypatch):
    pytest.importorskip('httpx')
    seal_reply = server.handle

    def handle(path, envelope):
        return (404, {}, b'Not Found') if path == '/v1/failure' else seal_reply(path, envelope)
    server.handle = handle
    ws, runtime = await refused_trial(tmp_path, settings(server.url), monkeypatch)
    await runtime.finish_reports()
    assert error_code(ws.sent[-1]) == 'INFERENCE_FAILED'
    failed = [event for event in events(capsys.readouterr().out) if event['event'].startswith('failure')]
    assert [event.pop('time', None) is not None for event in failed] == [True]
    assert failed == [{'event': 'failure_report_failed', 'run_id': 'run', 'model': 'claude-test',
                       'reason': 'bad_reply', 'status': 401}]


# ------------------------------------------------------------------- which keys are enabled
def status_config(server, *models):
    from types import SimpleNamespace
    models = [LocalModel.from_mapping(m) if isinstance(m, dict) else m for m in models]
    return SimpleNamespace(key_server=settings(server.url), backend_options={}, models={m.name: m for m in models})


async def test_key_status_names_each_llm_without_fetching_a_key(server):
    from types import SimpleNamespace as Model
    from colosseum_policy_server.key_status import key_status
    server.reply = lambda path, request: (200, {'providers': {'anthropic': True, 'google': False, 'new': True}})
    config = status_config(server, *(Model(name=n, model_type=t, backend_options=o) for n, t, o in (
        ('claude-test', 'llm', {}), ('gemini-test', 'llm', {}), ('kimi-test', 'llm', {'llm_endpoint': 'openrouter'}),
        ('unknown', 'llm', {}), ('act', 'vla', {}), ('dream-1', 'vla', {'backend': 'dreamlabs'}))))
    assert await key_status(config) == {'models': {
        'claude-test': {'provider': 'anthropic', 'status': 'enabled'},
        'gemini-test': {'provider': 'google', 'status': 'paused'},
        'kimi-test': {'provider': 'openrouter', 'status': 'no_key'},
        'unknown': {'provider': '', 'status': 'no_key'}},
        'vla_models': {'dream-1': {'provider': 'dream', 'status': 'no_key'}}}
    assert [path for path, _ in server.requests] == ['/v1/providers']


async def test_key_status_reports_an_old_or_refusing_key_server(server):
    from colosseum_policy_server.key_status import key_status
    server.raw = lambda path, envelope: (404, {}, b'Not Found')
    assert 'too old' in (await key_status(status_config(server)))['error']
    server.raw = lambda path, envelope: (401, {}, b'{"error": "unauthorized"}')
    assert 'refused this device' in (await key_status(status_config(server)))['error']
    server.raw, server.reply = None, lambda path, request: (200, {'providers': {'openai': 'yes'}})
    assert 'error' in await key_status(status_config(server))


async def test_key_status_still_names_the_providers_when_unreachable():
    from types import SimpleNamespace as Model
    from colosseum_policy_server.key_status import key_status
    config = status_config(Model(url=closed_url()), Model(name='claude-test', model_type='llm', backend_options={}))
    result = await key_status(config)
    assert 'could not be reached' in result['error']
    assert result['models'] == {'claude-test': {'provider': 'anthropic', 'status': 'unreachable'}}
