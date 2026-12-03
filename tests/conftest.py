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


# A scripted stand-in for `kiro-cli acp`: a JSON-RPC server on stdio that stays up across calls.
# Each session/prompt is one call, recorded with the process ID, the prompt, the session's
# workspace, agent, model and effort. A reply is {"text"} plus optional "model" (what the session
# reports after the model is set; default the requested one), "efforts" (levels offered; default
# all), "fallback" (a model Kiro switches to mid-turn), "permission" (ask the client to allow a
# tool first), "status": "error" with "error", "exit" (die mid-prompt, after "stderr") and "hang"
# (seconds to wait before answering).
FAKE_KIRO = r'''
import json, os, sys, time
argv = sys.argv[1:]
log = os.environ['FAKE_KIRO_LOG']
EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max']

def calls():
    return json.load(open(log)) if os.path.exists(log) else []

def reply_for(n):
    replies = json.load(open(os.environ['FAKE_KIRO_REPLIES']))
    return replies[min(n, len(replies)) - 1]

def send(message):
    sys.stdout.write(json.dumps({'jsonrpc': '2.0', **message}) + '\n')
    sys.stdout.flush()

def update(sid, body):
    send({'method': 'session/update', 'params': {'sessionId': sid, 'update': body}})

sessions, opened = {}, 0
for line in sys.stdin:
    message = json.loads(line)
    method, mid, params = message.get('method'), message.get('id'), message.get('params') or {}
    if method is None or mid is None:
        continue  # replies and notifications (session/cancel) from the client
    if method == 'initialize':
        send({'id': mid, 'result': {'protocolVersion': 1, 'agentCapabilities': {}}})
    elif method == 'session/new':
        agents_dir = os.path.join(params['cwd'], '.kiro', 'agents')
        agents = sorted(f[:-5] for f in os.listdir(agents_dir)) if os.path.isdir(agents_dir) else []
        opened += 1
        sid = f'sess_{os.getpid()}_{opened}'
        sessions[sid] = {'cwd': params['cwd'], 'mode': 'vibe', 'model': 'auto', 'effort': None}
        send({'id': mid, 'result': {'sessionId': sid, 'modes': {
            'currentModeId': 'vibe', 'availableModes': [{'id': a} for a in ['vibe'] + agents]}}})
    elif method == 'session/set_config_option':
        session = sessions[params['sessionId']]
        if params['configId'] == 'model':
            reply = reply_for(len(calls()) + 1)
            session['model'] = reply.get('model', params['value'])
            session['efforts'] = reply.get('efforts', EFFORTS)
        else:
            session['effort'] = params['value']
        options = [{'id': 'mode', 'currentValue': session['mode']},
                   {'id': 'model', 'currentValue': session['model']}]
        if session.get('efforts'):
            options.append({'id': 'effortLevel', 'currentValue': 'medium',
                            'options': [{'value': v} for v in session['efforts']]})
        send({'id': mid, 'result': {'configOptions': options}})
    elif method == 'session/set_mode':
        sessions[params['sessionId']]['mode'] = params['modeId']
        send({'id': mid, 'result': {}})
    elif method == 'session/prompt':
        sid = params['sessionId']
        session = sessions[sid]
        agent = os.path.join(session['cwd'], '.kiro', 'agents', session['mode'] + '.json')
        record = {'argv': argv, 'pid': os.getpid(), 'session': sid,
                  'prompt': ''.join(p['text'] for p in params['prompt'] if p['type'] == 'text'),
                  'cwd': session['cwd'], 'files': sorted(os.listdir(session['cwd'])),
                  'agent': json.load(open(agent)) if os.path.exists(agent) else None,
                  'mode': session['mode'], 'model': session['model'], 'effort': session['effort']}
        history = calls() + [record]
        json.dump(history, open(log, 'w'))
        reply = reply_for(len(history))
        if reply.get('permission'):
            send({'id': 'perm-1', 'method': 'session/request_permission', 'params': {
                'sessionId': sid, 'toolCall': {'toolCallId': 't1', 'title': 'run a command'},
                'options': [{'optionId': 'allow', 'kind': 'allow_once', 'name': 'Allow'},
                            {'optionId': 'deny', 'kind': 'reject_once', 'name': 'Reject'}]}})
            history[-1]['permission'] = json.loads(sys.stdin.readline()).get('result')
            json.dump(history, open(log, 'w'))
        time.sleep(reply.get('hang', 0))
        if 'exit' in reply:
            sys.stderr.write(reply.get('stderr', ''))
            sys.stderr.flush()
            sys.exit(reply['exit'])
        if reply.get('fallback'):
            update(sid, {'sessionUpdate': 'session_info_update', '_meta': {'kiro': {
                'kind': 'model_fallback', 'from': session['model'], 'to': reply['fallback']}}})
        if reply.get('status', 'success') != 'success':
            send({'id': mid, 'error': {'code': -32603, 'message': reply.get('error', 'failed')}})
            continue
        text = reply.get('text', '')
        update(sid, {'sessionUpdate': 'agent_thought_chunk', 'content': {'type': 'text', 'text': 'Planning.'}})
        for part in (text[:len(text) // 2], text[len(text) // 2:]):
            update(sid, {'sessionUpdate': 'agent_message_chunk', 'content': {'type': 'text', 'text': part}})
        update(sid, {'sessionUpdate': 'session_info_update', '_meta': {'kiro': {
            'kind': 'turn_completion', 'status': 'success',
            'promptTurnSummaries': [{'unit': 'credit', 'usage': 0.2}]}}})
        send({'id': mid, 'result': {'stopReason': 'end_turn'}})
    elif method == 'session/close':
        sessions.pop(params['sessionId'], None)
        send({'id': mid, 'result': {}})
    else:
        send({'id': mid, 'error': {'code': -32601, 'message': f'{method} not found'}})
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
    replies_file = tmp_path / 'kiro-replies.json'
    monkeypatch.setenv('PATH', f"{bin_dir}:{__import__('os').environ.get('PATH', '')}")
    monkeypatch.setenv('FAKE_KIRO_LOG', str(log))
    monkeypatch.setenv('FAKE_KIRO_REPLIES', str(replies_file))

    def replies(*items):
        replies_file.write_text(json.dumps(list(items)))
    replies({'text': 'FINISH'})
    return script, (lambda: json.loads(log.read_text()) if log.exists() else []), replies
