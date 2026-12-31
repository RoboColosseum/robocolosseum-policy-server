"""Fetch LLM provider keys from the central key server; report token usage and refused calls to it.

Wire protocol v1: JSON over HTTP, every message sealed with AES-256-GCM under a key that only
this workstation and the key server hold. The additional authenticated data ties a message to
its direction, path and device, and a reply also to the request it answers.

No error raised here carries a provider key, the device secret, ciphertext or text sent by the
server: `KeyServerError` messages are fixed sentences that are safe to log.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
from dataclasses import dataclass, field
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlsplit
from uuid import uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_PATH = '/v1/key'
USAGE_PATH = '/v1/usage'
FAILURE_PATH = '/v1/failure'
PROVIDERS_PATH = '/v1/providers'
PROVIDERS = frozenset({'openai', 'xai', 'anthropic', 'google', 'alibaba', 'moonshot', 'openrouter', 'dream', 'macrocosm-yam'})
PLACEHOLDER = 'from-key-server'  # what the eval GUI sends when it has no key of its own to offer
# Failures after which a key kept on this workstation is used. Not when the key is paused or this device is refused:
# those are how the key server switches a provider or a workstation off.
LOCAL_KEY_CODES = frozenset({'unreachable', 'timeout', 'no_key'})
SECRET_BYTES = 32
NONCE_BYTES = 12
MAX_REPLY_BYTES = 64 * 1024
MAX_REQUEST_BYTES = 16 * 1024  # the server refuses larger messages
REPORT_RETRY_DELAYS_S = (2.0, 10.0)
ENCRYPTED_ERROR_STATUSES = frozenset({400, 403, 404, 409, 429})
_DEVICE_ID = re.compile(r'[a-z0-9][a-z0-9._-]{0,62}')

# What the operator sees. The server's own message text is never logged.
REASONS = {
    'unreachable': 'the key server could not be reached; check key_server.url and the network',
    'timeout': 'the key server did not answer within key_server.timeout_s',
    'unauthorized': 'the key server refused this device: unknown or disabled device_id, or the wrong secret',
    'bad_reply': 'the reply was not a valid key server message for this request and device secret',
    'model_not_allowed': 'this model is not allowed for this device on the key server',
    'provider_not_allowed': "this provider's key is paused on the key server",
    'no_key': 'the key server has no key for this provider',
    'clock_skew': "this machine's clock differs too much from the key server's; check time synchronisation",
    'rate_limited': 'too many requests from this device; wait a minute',
    'replay': 'the key server has already seen this request',
    'bad_request': 'the key server rejected a field of the request',
    'outdated': 'the key server is too old to say which keys are enabled; update it',
    'unknown_provider': 'no key server provider matches this model and its llm_endpoint',
}
# Codes only the server decides; anything else it sends is reported as bad_reply.
SERVER_CODES = frozenset({'model_not_allowed', 'provider_not_allowed', 'no_key', 'clock_skew',
                          'rate_limited', 'replay', 'bad_request'})


class KeyServerError(RuntimeError):
    """A failed exchange. `code` is a key of REASONS; the message is safe to log."""

    def __init__(self, code: str, detail: str = ''):
        self.code = code
        super().__init__(f'key server: {code}: {REASONS[code]}' + (f' ({detail})' if detail else ''))


class MessageError(ValueError):
    """A message could not be authenticated or decoded. Carries no detail on purpose."""


# ------------------------------------------------------------------- crypto
def decode_secret(text: str) -> bytes:
    """Decode the one-line URL-safe base64 device secret (padding optional)."""
    text = text.strip().rstrip('=')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', text):
        raise ValueError('must be one line of URL-safe base64')
    try:
        raw = base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raise ValueError('must be one line of URL-safe base64') from None
    if len(raw) != SECRET_BYTES:
        raise ValueError(f'must decode to exactly {SECRET_BYTES} bytes')
    return raw


def request_aad(path: str, device_id: str) -> bytes:
    return f'rck1|request|{path}|{device_id}'.encode()


def response_aad(path: str, device_id: str, request_id: str) -> bytes:
    return f'rck1|response|{path}|{device_id}|{request_id}'.encode()


def seal(secret: bytes, device_id: str, payload: Mapping[str, Any], aad: bytes) -> dict[str, Any]:
    """Encrypt a payload into a wire envelope with a fresh random nonce."""
    nonce = os.urandom(NONCE_BYTES)
    ciphertext = AESGCM(secret).encrypt(nonce, json.dumps(payload).encode(), aad)
    return {'v': 1, 'device_id': device_id, 'nonce': base64.b64encode(nonce).decode(),
            'ciphertext': base64.b64encode(ciphertext).decode()}


def open_sealed(secret: bytes, device_id: str, envelope: Any, aad: bytes) -> dict[str, Any]:
    """Authenticate and decrypt a wire envelope. Raises MessageError for anything unexpected."""
    try:
        if envelope['v'] != 1 or envelope['device_id'] != device_id:
            raise MessageError
        nonce = base64.b64decode(envelope['nonce'], validate=True)
        if len(nonce) != NONCE_BYTES:
            raise MessageError
        ciphertext = base64.b64decode(envelope['ciphertext'], validate=True)
        payload = json.loads(AESGCM(secret).decrypt(nonce, ciphertext, aad))
    except (KeyError, TypeError, ValueError, InvalidTag, RecursionError):
        raise MessageError('message rejected') from None
    if not isinstance(payload, dict):
        raise MessageError('message rejected')
    return payload


# ------------------------------------------------------------------- config
@dataclass(frozen=True)
class KeyServerConfig:
    url: str
    device_id: str
    secret: bytes = field(repr=False)
    timeout_s: float = 10.0

    @classmethod
    def from_mapping(cls, value: Any) -> 'KeyServerConfig':
        if not isinstance(value, Mapping):
            raise ValueError('key_server must be a mapping with url, device_id and secret_file')
        unknown = set(value) - {'url', 'device_id', 'secret_file', 'timeout_s'}
        if unknown:
            raise ValueError(f'key_server has unknown settings: {", ".join(sorted(map(str, unknown)))}')
        url, device_id, secret_file = (value.get(name) for name in ('url', 'device_id', 'secret_file'))
        if not isinstance(url, str) or not _valid_url(url):
            raise ValueError('key_server.url must be http(s)://host[:port] without a path')
        if not isinstance(device_id, str) or not _DEVICE_ID.fullmatch(device_id):
            raise ValueError('key_server.device_id must use lowercase letters, numbers and . _ -')
        if not isinstance(secret_file, str) or not secret_file:
            raise ValueError('key_server.secret_file must be a path')
        timeout = value.get('timeout_s', 10)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or not 0 < timeout <= 60):
            raise ValueError('key_server.timeout_s must be a number above 0 and at most 60')
        return cls(url.rstrip('/'), device_id, read_secret_file(secret_file), float(timeout))


def _valid_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        parsed.port  # raises ValueError when out of range
    except ValueError:
        return False
    return (parsed.scheme in {'http', 'https'} and bool(parsed.hostname) and parsed.path in {'', '/'}
            and parsed.username is None and parsed.password is None
            and not parsed.query and not parsed.fragment and url.isprintable() and ' ' not in url)


def read_secret_file(path: str) -> bytes:
    """Read the device secret, refusing a file that other users of this machine can access."""
    try:
        # O_NONBLOCK: opening a FIFO by mistake must not hang the server.
        with open(os.open(Path(path).expanduser(), os.O_RDONLY | os.O_NONBLOCK), 'rb') as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('key_server.secret_file must be a regular file')
            if info.st_mode & 0o077:
                raise ValueError('key_server.secret_file is accessible by group or others; run chmod 600 on it')
            data = handle.read(1024)
    except OSError as exc:
        raise ValueError(f'key_server.secret_file cannot be read: {exc.strerror}') from None
    try:
        return decode_secret(data.decode('ascii'))
    except UnicodeDecodeError:
        raise ValueError('key_server.secret_file must be one line of URL-safe base64') from None
    except ValueError as exc:
        raise ValueError(f'key_server.secret_file {exc}') from None


# ------------------------------------------------------------------- provider
def is_dream(model: Any) -> bool:
    """Whether the model runs on Dream Labs' API: not an LLM, but it needs a provider key too."""
    return model.backend_options.get('backend') == 'dreamlabs'


def is_macrocosm(model: Any) -> bool:
    """Whether the model runs on the hosted Macrocosm service, whose model token is a provider key too."""
    return model.backend_options.get('backend') == 'macrocosm'


def key_provider(model: Any, backend_options: Mapping[str, Any]) -> str:
    """Name the provider whose key this session needs, as its backend will choose it."""
    if is_dream(model):
        return 'dream'
    if is_macrocosm(model):
        return 'macrocosm-yam'
    from .backends.inspect_agent import LLM_PROVIDERS
    from .backends.inspect_capx import PROVIDERS as CAPX_PROVIDERS, is_capx

    capx = is_capx(model)
    # Same precedence as the auto backend: shared, llm, (capx,) then the model's own options.
    settings = {**backend_options, **(backend_options.get('llm') or {}),
                **((backend_options.get('capx') or {}) if capx else {}), **model.backend_options}
    if settings.get('llm_endpoint') == 'openrouter':
        return 'openrouter'
    table = CAPX_PROVIDERS if capx else LLM_PROVIDERS
    provider = next((value[0] for prefix, value in table.items() if model.name.startswith(prefix)), None)
    provider = {'x-ai': 'xai'}.get(provider, provider)
    if provider not in PROVIDERS:
        raise KeyServerError('unknown_provider')
    return provider


# ------------------------------------------------------------------- transport
def _post(config: KeyServerConfig, path: str, body: bytes) -> tuple[int, bytes]:
    """One blocking POST. http.client follows no redirects and ignores proxy variables."""
    parsed = urlsplit(config.url)
    factory = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection
    connection = factory(parsed.hostname, parsed.port, timeout=config.timeout_s)
    try:
        connection.request('POST', path, body, {'Content-Type': 'application/json', 'Connection': 'close'})
        response = connection.getresponse()
        return response.status, response.read(MAX_REPLY_BYTES + 1)
    except TimeoutError:
        raise KeyServerError('timeout') from None
    except OSError as exc:
        raise KeyServerError('unreachable', type(exc).__name__) from None
    except http.client.HTTPException as exc:
        raise KeyServerError('bad_reply', type(exc).__name__) from None
    finally:
        connection.close()


async def _in_daemon_thread(function, *args):
    """Like asyncio.to_thread, but a stuck name lookup or socket cannot hold up server exit."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def deliver(result, error):
        if future.done():  # the caller timed out or was cancelled
            return
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)

    def work():
        result = error = None
        try:
            result = function(*args)
        except Exception as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(deliver, result, error)
        except RuntimeError:  # the loop has closed
            pass

    threading.Thread(target=work, name='key-server', daemon=True).start()
    return await future


def _request(config: KeyServerConfig, path: str, fields: Mapping[str, Any]) -> tuple[str, bytes]:
    """Seal one request with a new request_id and ts. Returns the request_id and the HTTP body."""
    request_id = uuid4().hex
    payload = {'ts': int(time.time()), 'request_id': request_id, **fields}
    return request_id, json.dumps(seal(config.secret, config.device_id, payload,
                                       request_aad(path, config.device_id))).encode()


async def _exchange(config: KeyServerConfig, path: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Send one sealed request and return the opened reply."""
    request_id, body = _request(config, path, fields)
    try:
        status, reply = await asyncio.wait_for(_in_daemon_thread(_post, config, path, body), config.timeout_s)
    except (TimeoutError, asyncio.TimeoutError):  # separate types before Python 3.11
        raise KeyServerError('timeout') from None
    if status == 401:
        raise KeyServerError('unauthorized')
    if len(reply) > MAX_REPLY_BYTES or (status != 200 and status not in ENCRYPTED_ERROR_STATUSES):
        raise KeyServerError('bad_reply', f'HTTP {status}')
    try:
        answer = open_sealed(config.secret, config.device_id, json.loads(reply),
                             response_aad(path, config.device_id, request_id))
    except (ValueError, RecursionError):
        raise KeyServerError('bad_reply', f'HTTP {status}') from None
    if answer.get('request_id') != request_id:
        raise KeyServerError('bad_reply', 'different request_id')
    if status != 200 or 'error' in answer:
        code = answer.get('error')
        raise KeyServerError(code if isinstance(code, str) and code in SERVER_CODES else 'bad_reply',
                             f'HTTP {status}')
    return answer


def _printable(value: str, limit: int) -> str:
    return ''.join(char for char in value if char.isprintable())[:limit]


def _identity(provider: str, model: str, run_id: str) -> dict[str, str]:
    return {'provider': provider, 'model': model, 'run_id': _printable(run_id, 200),
            'hostname': _printable(socket.gethostname(), 100)}


async def fetch_key(config: KeyServerConfig, *, provider: str, model: str, run_id: str) -> str:
    """Return the provider's API key for one trial, or raise KeyServerError."""
    answer = await _exchange(config, KEY_PATH, _identity(provider, model, run_id))
    if answer.get('provider') != provider or answer.get('model') != model:
        raise KeyServerError('bad_reply', 'different provider or model')
    api_key = answer.get('api_key')
    if not isinstance(api_key, str) or not api_key.strip() or not api_key.isprintable():
        raise KeyServerError('bad_reply', 'no usable key')
    return api_key


async def fetch_providers(config: KeyServerConfig) -> dict[str, bool]:
    """Every provider that has a key on the key server, and whether that key is active. Fetches no key."""
    try:
        answer = await _exchange(config, PROVIDERS_PATH, {'hostname': _printable(socket.gethostname(), 100)})
    except KeyServerError as exc:
        if exc.code == 'bad_reply' and 'HTTP 404' in str(exc):  # no such path: not an encrypted reply
            raise KeyServerError('outdated') from None
        raise
    providers = answer.get('providers')
    if not isinstance(providers, dict) or not all(type(active) is bool for active in providers.values()):
        raise KeyServerError('bad_reply', 'no provider list')
    return {name: active for name, active in providers.items() if name in PROVIDERS}


async def report_usage(config: KeyServerConfig, *, provider: str, model: str, run_id: str,
                       totals: Mapping[str, int]) -> None:
    """Send one trial's token totals, retrying brief outages. Raises KeyServerError."""
    # The server counts an event_id once, so a retry after a lost reply is not counted twice.
    await _report(config, USAGE_PATH, {'event_id': uuid4().hex, **_identity(provider, model, run_id), **totals})


async def report_failure(config: KeyServerConfig, *, provider: str, model: str, run_id: str,
                         key_last4: str, status: int, reply: Any) -> None:
    """Tell the key server that the provider refused a model call. Raises KeyServerError.

    The server decides whether the key is to blame.
    """
    fields = {**_identity(provider, model, run_id), 'key_last4': key_last4, 'status': status, 'reply': reply}
    try:
        fits = len(_request(config, FAILURE_PATH, fields)[1]) <= MAX_REQUEST_BYTES
    except (TypeError, ValueError, RecursionError):
        fits = False
    await _report(config, FAILURE_PATH, fields if fits else {**fields, 'reply': None})


async def _report(config: KeyServerConfig, path: str, fields: Mapping[str, Any]) -> None:
    for delay in (*REPORT_RETRY_DELAYS_S, None):
        try:
            answer = await _exchange(config, path, fields)
        except KeyServerError as exc:
            if delay is None or exc.code not in {'unreachable', 'timeout', 'rate_limited'}:
                raise
            await asyncio.sleep(delay)
        else:
            if answer.get('ok') is not True:
                raise KeyServerError('bad_reply', 'report not confirmed')
            return
