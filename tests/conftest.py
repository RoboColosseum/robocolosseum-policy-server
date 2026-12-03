"""Shared test fixtures."""
import json
import sys

import pytest

# A scripted stand-in for the Antigravity CLI. It records each call (arguments, prompt, the
# @-referenced images, its workspace and GEMINI_API_KEY) and prints the next scripted result.
FAKE_AGY = r'''
import json, os, re, sys
argv = sys.argv[1:]
prompt = argv[argv.index('-p') + 1]
images = re.findall(r'@(\S+)', prompt)
seen = [{'path': p, 'png': open(p, 'rb').read(8) == b'\x89PNG\r\n\x1a\n'} for p in images]
log = os.environ['FAKE_AGY_LOG']
calls = json.load(open(log)) if os.path.exists(log) else []
calls.append({'argv': argv, 'prompt': prompt, 'images': seen, 'cwd': os.getcwd(),
              'key': os.environ.get('GEMINI_API_KEY'),
              'schema': json.load(open(argv[argv.index('--json-schema') + 1]))})
json.dump(calls, open(log, 'w'))
replies = json.loads(os.environ['FAKE_AGY_REPLIES'])
print(json.dumps(replies[min(len(calls), len(replies)) - 1]))
'''

AGY_MOVE = {'content': 'Move both arms', 'tool_calls': [{'name': 'move_joints', 'arguments': {
    'targets': {'left_joint1': .03, 'right_joint1': -.03}, 'note': 'Move both arms'}}]}


def agy_envelope(decision=AGY_MOVE, **extra):
    return {'status': 'SUCCESS', 'response': json.dumps(decision), 'structured_output': decision,
            'num_turns': 1, 'usage': {'input_tokens': 9000, 'output_tokens': 50,
                                      'cache_read_tokens': 4000, 'thinking_tokens': 30}, **extra}


@pytest.fixture
def fake_agy(tmp_path, monkeypatch):
    """Put a fake `agy` first on PATH. Returns (script, calls(), replies(*envelopes))."""
    bin_dir = tmp_path / 'fake-bin'
    bin_dir.mkdir()
    script = bin_dir / 'agy'
    script.write_text(f'#!{sys.executable}\n{FAKE_AGY}')
    script.chmod(0o755)
    log = tmp_path / 'agy-calls.json'
    monkeypatch.setenv('PATH', f"{bin_dir}:{__import__('os').environ.get('PATH', '')}")
    monkeypatch.setenv('FAKE_AGY_LOG', str(log))
    monkeypatch.setenv('GEMINI_API_KEY', 'host-key-must-not-be-used')

    def replies(*items):
        monkeypatch.setenv('FAKE_AGY_REPLIES', json.dumps(list(items)))
    replies(agy_envelope())
    return script, (lambda: json.loads(log.read_text()) if log.exists() else []), replies


# A scripted stand-in for the Kiro CLI. It records each call (arguments, the stdin prompt, its
# workspace and agent file) and prints the next scripted run as --output-format stream-json.
# A reply is {"text"} plus optional "model" (default: the requested one), "status", "error",
# "stderr" and "exit".
FAKE_KIRO = r'''
import json, os, sys
argv = sys.argv[1:]
agent = os.path.join('.kiro', 'agents', argv[argv.index('--agent') + 1] + '.json')
log = os.environ['FAKE_KIRO_LOG']
calls = json.load(open(log)) if os.path.exists(log) else []
calls.append({'argv': argv, 'prompt': sys.stdin.read(), 'cwd': os.getcwd(),
              'files': sorted(os.listdir('.')),
              'agent': json.load(open(agent)) if os.path.exists(agent) else None})
json.dump(calls, open(log, 'w'))
replies = json.loads(os.environ['FAKE_KIRO_REPLIES'])
reply = replies[min(len(calls), len(replies)) - 1]
model = reply.get('model', argv[argv.index('--model') + 1])
events = [{'type': 'runStarted', 'data': {'payloadSchema': 'acp', 'engine': 'v3'}},
          {'type': 'sessionUpdate', 'data': {'sessionId': 's', 'update': {
              'sessionUpdate': 'config_option_update',
              'configOptions': [{'id': 'model', 'currentValue': model},
                                {'id': 'effortLevel', 'currentValue': 'medium'}]}}},
          {'type': 'metadata', 'data': {'sessionId': 's', 'meteringUsage': [{'value': 0.2}]}}]
if reply.get('status', 'success') == 'success':
    events.append({'type': 'runFinished', 'data': {'sessionId': 's', 'status': 'success',
                                                   'finalText': reply.get('text', '')}})
else:
    events.append({'type': 'runError', 'data': {'sessionId': 's', 'message': reply.get('error', 'failed')}})
print('\n'.join(json.dumps(e) for e in events))
sys.stderr.write(reply.get('stderr', ''))
sys.exit(reply.get('exit', 0))
'''


@pytest.fixture
def fake_kiro(tmp_path, monkeypatch):
    """Put a fake `kiro-cli` first on PATH. Returns (script, calls(), replies(*runs))."""
    bin_dir = tmp_path / 'fake-kiro-bin'
    bin_dir.mkdir()
    script = bin_dir / 'kiro-cli'
    script.write_text(f'#!{sys.executable}\n{FAKE_KIRO}')
    script.chmod(0o755)
    log = tmp_path / 'kiro-calls.json'
    monkeypatch.setenv('PATH', f"{bin_dir}:{__import__('os').environ.get('PATH', '')}")
    monkeypatch.setenv('FAKE_KIRO_LOG', str(log))

    def replies(*items):
        monkeypatch.setenv('FAKE_KIRO_REPLIES', json.dumps(list(items)))
    replies({'text': 'FINISH'})
    return script, (lambda: json.loads(log.read_text()) if log.exists() else []), replies
