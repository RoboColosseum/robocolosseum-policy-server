"""Amazon Ergo through kiro-cli: prompt, isolation, parsing, retries and model checks."""
import json
import logging
import os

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


def flag(argv, name):
    return argv[argv.index(name) + 1]


def test_text_reply_runs_one_isolated_headless_call(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': '```python\nFINISH()\n```'})
    message = KiroClient('amazon-ergo').complete(MESSAGES, [], reasoning_effort='low')

    assert message.content == '```python\nFINISH()\n```' and message.tool_calls == ()
    [call] = calls()
    argv = call['argv']
    assert argv[:2] == ['chat', '--no-interactive'] and '--v3' in argv
    assert flag(argv, '--model') == 'amazon-ergo' and flag(argv, '--effort') == 'low'
    assert flag(argv, '--agent') == AGENT_NAME and '--trust-tools=' in argv
    assert flag(argv, '--output-format') == 'stream-json'
    # The prompt goes on stdin with the system text first; images become a text note.
    prompt = call['prompt']
    assert prompt.startswith('You write robot code. Helpers: segment(name).')
    assert prompt.rstrip().endswith(IMAGE_NOTE) and 'base64' not in prompt
    assert 'Task: pick the red cube.' in prompt
    # A fresh workspace holding only the agent, which may read nothing but that workspace.
    assert call['files'] == ['.kiro'] and not os.path.exists(call['cwd'])
    assert call['agent']['permissions'] == {
        'rules': [{'capability': 'fs_read', 'match': ['./**'], 'effect': 'allow'}]}
    assert call['agent']['name'] == AGENT_NAME
    assert call['agent']['tools'] == [] and call['agent']['mcpServers'] == {}


def test_tool_reply_is_parsed_and_a_malformed_one_retried(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'I will move the arm now.'},
            {'text': 'Here it is:\n```json\n' + json.dumps(MOVE) + '\n```'})
    message = KiroClient('amazon-ergo').complete(MESSAGES, TOOLS)

    assert message.content == 'Reach for the cube'
    [call] = message.tool_calls
    assert call.name == 'move_joints' and json.loads(call.arguments) == {'targets': {'joint1': 0.03}}
    first, second = calls()
    assert '--effort' not in first['argv']
    assert '"move_joints"' in first['prompt'] and 'exactly one entry in "tool_calls"' in first['prompt']


@pytest.mark.parametrize('reply,error', [
    ({'text': json.dumps({**MOVE, 'tool_calls': MOVE['tool_calls'] * 2})}, 'exactly one robot-tool'),
    ({'text': json.dumps({**MOVE, 'tool_calls': [{'name': 'fly', 'arguments': {}}]})}, 'unknown robot tool'),
    ({'status': 'error', 'error': 'not logged in', 'exit': 1}, 'not logged in'),
])
def test_bad_runs_are_retried_then_fail(fake_kiro, reply, error):
    _, calls, replies = fake_kiro
    replies(reply)
    with pytest.raises(RuntimeError, match=error):
        KiroClient('amazon-ergo', attempts=2).complete(MESSAGES, TOOLS)
    assert len(calls()) == 2


def test_another_model_is_never_credited_to_ergo(fake_kiro):
    _, calls, replies = fake_kiro
    replies({'text': 'FINISH', 'model': 'auto', 'stderr': "[warn] failed to set model 'amazon-ergo'\n"})
    with pytest.raises(RuntimeError, match="ran model 'auto' instead of 'amazon-ergo'"):
        KiroClient('amazon-ergo', attempts=3).complete(MESSAGES, [])
    assert len(calls()) == 1  # not retried


def test_ignored_effort_is_logged_once(fake_kiro, caplog):
    _, _, replies = fake_kiro
    replies({'text': 'FINISH', 'stderr': "[warn] failed to set effort 'low': model 'amazon-ergo' "
                                          'offers no effort levels\n'})
    client = KiroClient('amazon-ergo')
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert client.complete(MESSAGES, [], reasoning_effort='low').content == 'FINISH'
    assert [r.getMessage() for r in caplog.records].count(
        "kiro-cli ran amazon-ergo at its default effort: [warn] failed to set effort 'low': "
        "model 'amazon-ergo' offers no effort levels") == 1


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
