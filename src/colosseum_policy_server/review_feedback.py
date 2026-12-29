"""Write an evaluation's review feedback with Claude, using the Anthropic key from the key server.

    python -m colosseum_policy_server.review_feedback --config configs/local-runtime.yaml --run-id <eval> < prompt.txt

Prints one line of JSON: {"text": "<feedback>"}, or {"error": "<reason>", "code": "<code>"}. The code is one of
key_client.REASONS when the key could not be fetched, else "config" or "claude". The eval GUI runs it, so that a
station needs no Anthropic key of its own. The key is never printed, and goes only to api.anthropic.com.
"""
import argparse
import asyncio
import http.client
import json
import sys
import time

from .key_client import KeyServerError, fetch_key, report_failure, report_usage
from .local_runtime import RuntimeConfig

HOST = 'api.anthropic.com'
MODEL = 'claude-haiku-5-5'
MAX_PROMPT_BYTES = 64 * 1024
MAX_REPLY_BYTES = 1024 * 1024
TIMEOUT_S = 60
RETRY_DELAYS_S = (1.0, 3.0)
REPORT_TIMEOUT_S = 5  # a report never holds up the feedback for longer
REPORTED = frozenset({400, 401, 402, 403, 429})  # the refusals that trials report too


def ask_claude(api_key: str, prompt: str) -> tuple[int, dict]:
    """One Messages call: (HTTP status, JSON reply). Follows no redirect, so the key goes nowhere else."""
    body = json.dumps({'model': MODEL, 'max_tokens': 16000, 'output_config': {'effort': 'low'},
                       'messages': [{'role': 'user', 'content': prompt}]}).encode()
    connection = http.client.HTTPSConnection(HOST, timeout=TIMEOUT_S)
    try:
        connection.request('POST', '/v1/messages', body, {
            'Content-Type': 'application/json', 'x-api-key': api_key, 'anthropic-version': '2023-06-01'})
        response = connection.getresponse()
        raw = response.read(MAX_REPLY_BYTES)
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = None
        return response.status, reply if isinstance(reply, dict) else {}
    finally:
        connection.close()


def token_totals(usage: dict) -> dict[str, int]:
    def count(name):
        value = usage.get(name)
        return value if type(value) is int and value >= 0 else 0
    return {'calls': 1, 'input_tokens': count('input_tokens'), 'output_tokens': count('output_tokens'),
            'cache_read_tokens': count('cache_read_input_tokens'),
            'cache_write_tokens': count('cache_creation_input_tokens')}


async def _report(report) -> None:
    try:
        await asyncio.wait_for(report, REPORT_TIMEOUT_S)
    except (KeyServerError, TimeoutError, asyncio.TimeoutError):  # separate types before Python 3.11
        print('review feedback: the key server did not confirm the report', file=sys.stderr)


async def write_feedback(config: RuntimeConfig, prompt: str, run_id: str) -> dict:
    if config.key_server is None:
        return {'error': 'the runtime config has no key_server section', 'code': 'config'}
    who = {'provider': 'anthropic', 'model': MODEL, 'run_id': run_id}
    try:
        api_key = await fetch_key(config.key_server, **who)
    except KeyServerError as exc:
        return {'error': str(exc), 'code': exc.code}
    for delay in (*RETRY_DELAYS_S, None):
        try:
            status, reply = ask_claude(api_key, prompt)
        except (OSError, http.client.HTTPException) as exc:
            return {'error': f'could not reach Anthropic ({type(exc).__name__})', 'code': 'claude'}
        if delay is None or not (status == 429 or status >= 500):
            break
        time.sleep(delay)
    if status != 200:
        if status in REPORTED:
            await _report(report_failure(config.key_server, **who, key_last4=api_key[-4:], status=status,
                                         reply=reply or None))
        reason = ("Anthropic rejected the key server's key; check it on the key server" if status in (401, 403)
                  else "Anthropic refused the request; check the key server's Anthropic key and its credit"
                  if status in (400, 402)
                  else f'Anthropic answered with error {status}; try again')
        return {'error': reason, 'code': 'claude'}
    if isinstance(reply.get('usage'), dict):
        await _report(report_usage(config.key_server, **who, totals=token_totals(reply['usage'])))
    content = reply.get('content') if isinstance(reply.get('content'), list) else []
    text = ''.join(str(block.get('text', '')) for block in content
                   if isinstance(block, dict) and block.get('type') == 'text').strip()
    if reply.get('stop_reason') == 'refusal' or not text:
        return {'error': 'no feedback was written; edit the observations and try again', 'code': 'claude'}
    return {'text': text}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-id', default='review-feedback')
    args = parser.parse_args()
    try:
        prompt = sys.stdin.buffer.read(MAX_PROMPT_BYTES + 1)
        if not prompt.strip() or len(prompt) > MAX_PROMPT_BYTES:
            raise ValueError(f'the prompt must hold 1 to {MAX_PROMPT_BYTES} bytes')
        result = asyncio.run(write_feedback(RuntimeConfig.from_yaml(args.config), prompt.decode(), args.run_id))
    except (OSError, ValueError) as exc:
        result = {'error': str(exc), 'code': 'config'}
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
