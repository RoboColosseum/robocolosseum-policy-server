"""Amazon Ergo through kiro-cli acp: one process, prompt, isolation, parsing, retries and model checks."""
import json
import logging
import os
import threading
import time

import pytest

pytest.importorskip('inspect_robots_agent')
from colosseum_policy_server.backends.kiro_client import AGENT_NAME, IMAGE_NOTE, KiroClient

TOOLS = [{'type': 'function', 'function': {
    'name': 'move_joints', 'description': 'Move joints toward targets.',
    'parameters': {'type': 'object', 'properties': {'targets': {'type': 'object'}}}}}]
MESSAGES = [
    {'role': 'system', 'content': 'You write robot code. Helpers: segment(name).'},
    {'role': 'user', 'content': [
        {'type': 'text', 'text': 'Task: pick the red cube.'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgoAAAA'}}]},
]
MOVE = {'content': 'Reach for the cube', 'tool_calls': [
    {'name': 'move_joints', 'arguments': {'targets': {'joint1': 0.03}}}]}


def running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, 'timed out waiting'
        time.sleep(0.02)


def test_one_process_answers_every_call_in_its_own_session(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': '```python\nFINISH()\n```'})
    client = KiroClient('amazon-ergo')
    for _ in range(3):
        message = client.complete(MESSAGES, [], reasoning_effort='low')
        assert message.content == '```python\nFINISH()\n```' and message.tool_calls == ()
    first, *others = calls()
    assert first['argv'] == ['acp', '--agent-engine', 'v3']
    # Started once; each call still gets a fresh Kiro session with the model, agent and effort set.
    assert {c['pid'] for c in calls()} == {first['pid']} and running(first['pid'])
    assert len({c['session'] for c in calls()}) == 3
    assert first['model'] == 'amazon-ergo' and first['effort'] == 'low' and first['mode'] == AGENT_NAME
    # The prompt holds the system text first; images become a text note.
    prompt = first['prompt']
    assert prompt.startswith('You write robot code. Helpers: segment(name).')
    assert prompt.rstrip().endswith(IMAGE_NOTE) and 'base64' not in prompt
    assert 'Task: pick the red cube.' in prompt
    # A private workspace holding only the agent, which has no tools and may read nothing else.
    assert first['files'] == ['.kiro'] and all(c['cwd'] == first['cwd'] for c in others)
    assert first['agent']['permissions'] == {
        'rules': [{'capability': 'fs_read', 'match': ['./**'], 'effect': 'allow'}]}
    assert first['agent']['name'] == AGENT_NAME
    assert first['agent']['tools'] == [] and first['agent']['mcpServers'] == {}
    client.close()
    wait_until(lambda: not running(first['pid']))
    assert not os.path.exists(first['cwd'])


def test_tool_reply_is_parsed_and_a_malformed_one_retried(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'I will move the arm now.'},
            {'text': 'Here it is:\n```json\n' + json.dumps(MOVE) + '\n```'})
    client = KiroClient('amazon-ergo')
    message = client.complete(MESSAGES, TOOLS)

    assert message.content == 'Reach for the cube'
    [call] = message.tool_calls
    assert call.name == 'move_joints' and json.loads(call.arguments) == {'targets': {'joint1': 0.03}}
    first, second = calls()
    assert first['effort'] is None and first['pid'] == second['pid']
    assert '"move_joints"' in first['prompt'] and 'exactly one entry in "tool_calls"' in first['prompt']
    client.close()


@pytest.mark.parametrize('reply,error', [
    ({'text': json.dumps({**MOVE, 'tool_calls': MOVE['tool_calls'] * 2})}, 'exactly one robot-tool'),
    ({'text': json.dumps({**MOVE, 'tool_calls': [{'name': 'fly', 'arguments': {}}]})}, 'unknown robot tool'),
    ({'status': 'error', 'error': 'not logged in'}, 'not logged in'),
    ({'exit': 3, 'stderr': 'engine crashed\n'}, r'exited \(code 3\) during session/prompt: engine crashed'),
])
def test_bad_runs_are_retried_then_fail(fake_kiro, reply, error):
    _, calls, replies = fake_kiro
    replies(reply)
    client = KiroClient('amazon-ergo', attempts=2)
    with pytest.raises(RuntimeError, match=error):
        client.complete(MESSAGES, TOOLS)
    assert len(calls()) == 2
    client.close()


def test_a_crashed_process_is_replaced(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'exit': 1}, {'text': 'FINISH'})
    client = KiroClient('amazon-ergo')
    assert client.complete(MESSAGES, []).content == 'FINISH'
    first, second = calls()
    assert first['pid'] != second['pid'] and not running(first['pid'])
    client.close()


@pytest.mark.parametrize('reply,prompts', [
    ({'text': 'FINISH', 'model': 'auto'}, 0),                     # Kiro would not set the model
    ({'text': 'FINISH', 'fallback': 'claude-sonnet-5.5'}, 1),     # Kiro switched mid-turn
])
def test_another_model_is_never_credited_to_ergo(fake_kiro, reply, prompts):
    _, calls, replies = fake_kiro
    replies(reply)
    client = KiroClient('amazon-ergo', attempts=3)
    with pytest.raises(RuntimeError, match=r"ran model '(auto|claude-sonnet-5\.5)' instead of 'amazon-ergo'"):
        client.complete(MESSAGES, [])
    assert len(calls()) == prompts  # not retried
    client.close()


def test_unoffered_effort_is_logged_once(fake_kiro, caplog):
    _, calls, replies = fake_kiro
    replies({'text': 'FINISH', 'efforts': []})
    client = KiroClient('amazon-ergo')
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert client.complete(MESSAGES, [], reasoning_effort='low').content == 'FINISH'
    assert [c['effort'] for c in calls()] == [None] * 3
    assert [r.getMessage() for r in caplog.records].count(
        "kiro-cli ran amazon-ergo at its default effort: its Kiro session offers no effort level "
        "'low' (offers: none)") == 1
    client.close()


def test_tool_permission_requests_are_refused(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'FINISH', 'permission': True})
    client = KiroClient('amazon-ergo')
    assert client.complete(MESSAGES, []).content == 'FINISH'
    [call] = calls()
    assert call['permission'] == {'outcome': {'outcome': 'selected', 'optionId': 'deny'}}
    client.close()


def test_a_timed_out_call_is_abandoned_with_its_process(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'late', 'hang': 30}, {'text': 'FINISH'})
    client = KiroClient('amazon-ergo', timeout_s=3)
    started = time.monotonic()
    assert client.complete(MESSAGES, []).content == 'FINISH'
    assert time.monotonic() - started < 15
    first, second = calls()
    assert first['pid'] != second['pid']
    wait_until(lambda: not running(first['pid']))
    client.close()


def test_close_ends_a_call_in_flight(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'late', 'hang': 30})
    client = KiroClient('amazon-ergo', timeout_s=60)
    outcome = {}

    def call():
        try:
            client.complete(MESSAGES, [])
        except RuntimeError as exc:
            outcome['error'] = str(exc)
    worker = threading.Thread(target=call)
    worker.start()
    wait_until(lambda: len(calls()) == 1)
    client.close()
    worker.join(timeout=10)
    assert not worker.is_alive() and outcome['error'] == 'the Kiro client is closed'
    assert len(calls()) == 1
    wait_until(lambda: not running(calls()[0]['pid']))


def test_invalid_settings_and_missing_cli(fake_kiro):
    client = KiroClient('amazon-ergo')
    with pytest.raises(ValueError, match='temperature'):
        client.complete(MESSAGES, [], temperature=0.2)
    with pytest.raises(ValueError, match='effort must be one of'):
        client.complete(MESSAGES, [], reasoning_effort='none')
    with pytest.raises(ValueError, match='kiro_attempts'):
        KiroClient('amazon-ergo', attempts=0)
    with pytest.raises(ValueError, match='cli.kiro.dev/install'):
        KiroClient('amazon-ergo', command='/nonexistent/kiro-cli')


def test_closed_client_makes_no_further_calls(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'unused'})
    client = KiroClient('amazon-ergo')
    client.close()
    with pytest.raises(RuntimeError, match='closed'):
        client.complete(MESSAGES, [])
    assert calls() == []
