"""Review feedback with the key server's Anthropic key. All keys are made up."""
import io
import json
import sys
from types import SimpleNamespace

import pytest

from colosseum_policy_server import review_feedback
from test_key_client import API_KEY, closed_url, server, settings  # noqa: F401 (server is a fixture)

REPLY = {'content': [{'type': 'thinking', 'thinking': 'x'}, {'type': 'text', 'text': ' Policy A: fine. '}],
         'stop_reason': 'end_turn', 'usage': {'input_tokens': 7, 'output_tokens': 3, 'cache_read_input_tokens': None}}


@pytest.fixture
def claude(monkeypatch):
    """Anthropic's answers, in order; the last one repeats."""
    fake = SimpleNamespace(answers=[(200, REPLY)], calls=[])

    def ask(key, prompt):
        fake.calls.append((key, prompt))
        answer = fake.answers.pop(0) if len(fake.answers) > 1 else fake.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(review_feedback, 'ask_claude', ask)
    monkeypatch.setattr(review_feedback, 'RETRY_DELAYS_S', (0, 0))
    return fake


def write(url):
    return review_feedback.write_feedback(SimpleNamespace(key_server=settings(url)), 'the prompt', 'ev-1')


async def test_feedback_uses_the_key_servers_key_and_reports_tokens(server, claude):  # noqa: F811
    assert await write(server.url) == {'text': 'Policy A: fine.'}
    assert claude.calls == [(API_KEY, 'the prompt')]
    (key_path, key), (usage_path, usage) = server.requests
    assert (key_path, key['provider'], key['model'], key['run_id']) == (
        '/v1/key', 'anthropic', review_feedback.MODEL, 'ev-1')
    assert usage_path == '/v1/usage' and (usage['calls'], usage['input_tokens'], usage['output_tokens'],
                                          usage['cache_read_tokens']) == (1, 7, 3, 0)


@pytest.mark.parametrize('code, status', [('no_key', 404), ('provider_not_allowed', 403)])
async def test_the_reason_for_no_key_is_passed_on(server, claude, code, status):  # noqa: F811
    server.reply = lambda path, request: (status, {'error': code})
    assert (await write(server.url))['code'] == code and claude.calls == []


async def test_an_unreachable_key_server_is_named(claude):
    assert (await write(closed_url()))['code'] == 'unreachable' and claude.calls == []


@pytest.mark.parametrize('status, words', [(401, 'rejected'), (400, 'credit')])
async def test_a_refused_key_is_reported_and_not_shown(server, claude, status, words):  # noqa: F811
    claude.answers = [(status, {'error': {'type': 'x', 'message': f'bad {API_KEY}'}})]
    result = await write(server.url)
    assert result['code'] == 'claude' and words in result['error'] and API_KEY not in json.dumps(result)
    assert len(claude.calls) == 1
    path, report = server.requests[-1]
    assert (path, report['status'], report['key_last4']) == ('/v1/failure', status, API_KEY[-4:])


async def test_an_overloaded_provider_is_asked_again(server, claude):  # noqa: F811
    claude.answers = [(529, {}), (200, REPLY)]
    assert 'text' in await write(server.url) and len(claude.calls) == 2


@pytest.mark.parametrize('answer', [(500, {}), OSError('no route'), (200, {'content': []}), (200, {}),
                                    (200, {**REPLY, 'stop_reason': 'refusal'})])
async def test_no_answer_gives_an_error(server, claude, answer):  # noqa: F811
    claude.answers = [answer]
    result = await write(server.url)
    assert result['code'] == 'claude' and result['error']


async def test_a_failed_report_does_not_lose_the_feedback(server, claude):  # noqa: F811
    server.reply = lambda path, request: server.answer(path, request) if path == '/v1/key' else (400, {'error': 'bad_request'})
    assert await write(server.url) == {'text': 'Policy A: fine.'}


@pytest.mark.parametrize('prompt', [b'', b' \n', b'x' * (review_feedback.MAX_PROMPT_BYTES + 1)])
def test_command_refuses_an_unusable_prompt(monkeypatch, capsys, prompt):
    monkeypatch.setattr(sys, 'argv', ['review_feedback', '--config', 'none.yaml'])
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(prompt)))
    review_feedback.main()
    assert json.loads(capsys.readouterr().out)['code'] == 'config'


def test_the_key_goes_only_to_anthropic(monkeypatch):
    sent = {}

    class Connection:
        def __init__(self, host, timeout):
            sent['host'] = host

        def request(self, method, path, body, headers):
            sent.update(method=method, path=path, body=json.loads(body), key=headers['x-api-key'])

        def getresponse(self):
            return SimpleNamespace(status=302, read=lambda limit: b'moved')

        def close(self):
            sent['closed'] = True
    monkeypatch.setattr(review_feedback.http.client, 'HTTPSConnection', Connection)
    assert review_feedback.ask_claude(API_KEY, 'hi') == (302, {})
    assert (sent['host'], sent['path'], sent['key'], sent['closed']) == ('api.anthropic.com', '/v1/messages', API_KEY, True)
    assert sent['body']['messages'] == [{'role': 'user', 'content': 'hi'}]
