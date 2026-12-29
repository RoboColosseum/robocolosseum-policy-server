"""HTTP /act calls to a model service, with failures the Client can act on.

The service's own error text can hold private details, so it only goes to the local log. The Client
gets a fixed code and a message written here, filled in with numbers only.
"""
import json
import time
from collections.abc import Mapping
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request

from ..backends.base import INFERENCE_CALL, ModelServiceError

# Prefix of the "error" text of colosseum_server.py (the exception's type) -> code, message.
_SERVICE_ERRORS = {
    'RejectedChunk': ('MODEL_ACTIONS_REJECTED',
                      'The model could not produce a safe action chunk from this position'),
    'JSONDecodeError': ('MODEL_REQUEST_INCOMPLETE',
                        'The model server received an incomplete request: the upload was cut off'),
    'IncompleteRequest': ('MODEL_REQUEST_INCOMPLETE',
                          'The model server received an incomplete request: the upload was cut off'),
}


def _number(value, scale=1):
    valid = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1e12
    return value / scale if valid else 0


def _relay_error(code, body):
    """Message for a code of scripts/policy_server_relay.py, or None if it is not one."""
    timing = body.get('timing') if isinstance(body.get('timing'), Mapping) else {}
    upload, response = _number(timing.get('upload')), _number(timing.get('response'))
    sent, total = _number(body.get('sent'), 1e6), _number(body.get('total'), 1e6)
    return {
        'MODEL_SERVER_UNREACHABLE': 'The relay could not connect to the remote model server',
        'MODEL_UPLOAD_TIMEOUT': f'Sending the observation to the model server was too slow: {sent:.1f} of '
                                f'{total:.1f} MB arrived in {upload:.1f}s',
        'MODEL_RESPONSE_TIMEOUT': f'The model server received the observation (upload {upload:.1f}s) but did not '
                                  f'answer within {response:.1f}s: it was busy with other requests or still running',
        'MODEL_CONNECTION_LOST': f'The connection to the model server dropped after {sent:.1f} of {total:.1f} MB '
                                 'was sent',
    }.get(code)


def _http_error(status, raw):
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    body = body if isinstance(body, Mapping) else {}
    text = str(body.get('error', ''))
    detail = f'HTTP {status}: {text[:500]}'
    code = body.get('code')
    message = _relay_error(code, body) if isinstance(code, str) else None
    if message is None:
        if text.startswith('relay: '):  # a relay from before it reported codes
            code, message = 'MODEL_CONNECTION_LOST', 'The relay got no answer from the remote model server'
        else:
            code, message = _SERVICE_ERRORS.get(text.split(':', 1)[0].rsplit('.', 1)[-1], (
                'MODEL_ERROR', f'The model server failed during inference (HTTP {status})'))
    return ModelServiceError(code, message, detail)


def post_act(endpoint, payload, timeout, opener):
    """POST payload to <endpoint>/act and return the decoded reply."""
    headers = {'Content-Type': 'application/json'}
    call = INFERENCE_CALL.get()
    data = json.dumps(payload, separators=(',', ':')).encode()
    if call is not None:
        # Give up just before the runtime's deadline, or at the adapter's own timeout. The relay
        # stops earlier still, so that its report of what was slow arrives in time.
        left = max(.01, call.deadline - time.monotonic())
        timeout = min(timeout, left * .99)
        left = min(left, timeout)
        headers['X-Timeout-S'] = f'{max(.01, min(left * .97, left - .15)):.3f}'
        headers['X-Request-Id'] = call.request_id
    started = time.monotonic()
    request = Request(endpoint.rstrip('/') + '/act', data=data, headers=headers, method='POST')
    try:
        with opener(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as exc:
        with exc:
            raise _http_error(exc.code, exc.read()) from exc
    except (OSError, HTTPException) as exc:  # URLError, timeouts and dropped connections
        reason = exc.reason if isinstance(exc, URLError) else exc
        detail = f'{type(reason).__name__}: {reason}'
        if isinstance(reason, TimeoutError):
            raise ModelServiceError('INFERENCE_TIMEOUT', 'The model endpoint did not answer within '
                                    f'{time.monotonic() - started:.1f}s', detail) from exc
        if isinstance(reason, ConnectionRefusedError):
            raise ModelServiceError('MODEL_ENDPOINT_UNREACHABLE',
                                    f'Nothing is listening on model endpoint port {urlsplit(endpoint).port}: '
                                    'check that its relay or model worker is running', detail) from exc
        raise ModelServiceError('MODEL_CONNECTION_LOST', 'The connection to the model endpoint failed',
                                detail) from exc
    try:
        result = json.loads(raw.decode('utf-8'))
    except ValueError as exc:
        raise ModelServiceError('MODEL_INVALID_RESPONSE', 'Model service returned an invalid response') from exc
    if isinstance(result, Mapping) and 'error' in result:
        raise _http_error(200, raw)
    if not isinstance(result, Mapping) or 'actions' not in result:
        raise ModelServiceError('MODEL_INVALID_RESPONSE', 'Model service returned no valid actions')
    return result
