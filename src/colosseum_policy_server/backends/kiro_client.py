"""Amazon Ergo through the official Kiro CLI (``kiro-cli``), on the Policy Server host's Kiro login.

Selected by ``llm_endpoint: kiro``, for ``amazon-ergo`` models. Like ``agy_client.py``, it replaces
the HTTP client of the Inspect agent (robot tools) or of CaP-X (code as policy) and keeps their
``complete()`` contract.

One ``kiro-cli acp`` process (Agent Client Protocol: JSON-RPC over stdio) serves every call of a
client, so Kiro starts and signs in once per session instead of once per call (2-5 s each). Each
call still opens a fresh Kiro session in that process (about 50 ms), so calls share nothing else:

- The conversation (system prompt, history, tool results) becomes one text prompt.
- Amazon Ergo reads text only, so each camera frame is replaced with a short note. Under CaP-X
  the generated code still sees the scene through SAM3.
- With robot tools (Inspect agent) the answer must be one JSON object holding exactly one
  robot-tool proposal. Kiro has no output-schema option, so the reply is parsed and a
  malformed one is retried. Without tools (CaP-X) the reply text is returned as is.
- The process runs in a temporary workspace, made once per client, that holds only a Kiro agent
  with no tools that may read that (empty) workspace. Any permission request is refused, so the
  model can only answer.
- The session must keep the requested model: Kiro can switch to another model when it cannot use
  the requested one, and that answer must not be credited to this model.
- Authentication is the host's ``kiro-cli login``, or ``KIRO_API_KEY`` in the Policy Server's
  environment when no login is stored. A stored login takes precedence over the key, so a key
  sent by the Client could not be honoured; the Client selects this with
  ``llm_account_logins: {kiro: kiro-cli}`` and sends none.
- ``reasoning_effort`` is applied when the Kiro session offers it as an option. Kiro 3.8 offers no
  effort levels for ``amazon-ergo`` (``kiro-cli chat --effort`` reports the same), so Ergo runs at
  its default; that is logged once per client. Only Bedrock can lower Ergo's effort.
- A call that times out is cancelled and the process stopped; the next call starts a new one.
  ``close()`` stops the process, which also ends a call in flight.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from inspect_robots_agent._llm import AssistantMessage, ToolCall

LOG = logging.getLogger(__name__)
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
INSTALL_HINT = 'curl -fsSL https://cli.kiro.dev/install | bash'
AGENT_NAME = 'robocolosseum-robot'
AGENT = {
    'name': AGENT_NAME, 'description': 'Answers Colosseum robot-policy prompts with text only.',
    'prompt': None, 'mcpServers': {}, 'tools': [], 'allowedTools': [], 'resources': [],
    'hooks': [], 'toolsSettings': {}, 'useLegacyMcpJson': False,
    'permissions': {'rules': [{'capability': 'fs_read', 'match': ['./**'], 'effect': 'allow'}]},
}
IMAGE_NOTE = '[camera image omitted: this model reads text only]'
_ENDPOINT = 'kiro-cli://local/acp'
_CLOSE_WAIT_S = 5.0
_RULES = ('Do not use your own tools, run commands, read files or browse: answer with text only. '
          f'Camera images cannot be shown to you; each one is replaced by "{IMAGE_NOTE}".')
_TOOL_INSTRUCTIONS = (
    '\n\nYou control a physical robot through the robot tools listed below. Reply with exactly one '
    'JSON object and nothing else: {"content": "<short note>", "tool_calls": [{"name": '
    '"<robot tool>", "arguments": {...}}]}, with exactly one entry in "tool_calls". These robot '
    'tools are not your own CLI tools: the robot runtime validates and executes your proposal and '
    'returns its result with the next observation. ' + _RULES)
_TEXT_INSTRUCTIONS = ('\n\nYou are the assistant in the conversation below. Reply to its last '
                      'message as the instructions above ask. ' + _RULES)
_JSON_FENCE = re.compile(r'```(?:json)?\s*(\{.*\})\s*```', re.S)


class KiroError(RuntimeError):
    """A failed Kiro call that another attempt may fix."""


class KiroModelError(RuntimeError):
    """Kiro answered with another model. Not retried: it would answer the same way again."""


class KiroClient:
    """``complete()`` adapter that keeps one ``kiro-cli acp`` process for all of its calls."""

    def __init__(self, model: str, *, command: str | None = None, timeout_s: float = 300.0,
                 attempts: int = 2, capture: Any = None) -> None:
        if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                or not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError('kiro_timeout_s must be finite and > 0')
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ValueError('kiro_attempts must be an integer >= 1')
        executable = shutil.which(command or 'kiro-cli')
        if executable is None and command is None:
            fallback = Path.home() / '.local' / 'bin' / 'kiro-cli'  # the installer's default location
            executable = str(fallback) if os.access(fallback, os.X_OK) else None
        if executable is None:
            raise ValueError(f'Kiro CLI (kiro-cli) not found. Install it with: {INSTALL_HINT}, then '
                             'run kiro-cli login (or set kiro_command to its path)')
        self.command = str(Path(executable).resolve())
        self.model = model
        self.timeout_s = float(timeout_s)
        self.attempts = attempts
        self._capture = capture
        self._effort_warned = False
        self._closed = False
        self._lock = threading.Lock()  # one call at a time; close() does not wait for it
        self._acp: _Acp | None = None
        self._workspace: TemporaryDirectory | None = None

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                 temperature: float | None = None,
                 reasoning_effort: str | float | None = None) -> AssistantMessage:
        """Return one robot-tool proposal (with tools) or the reply text (without)."""
        if temperature is not None:
            raise ValueError('temperature is not supported by the Kiro CLI')
        if reasoning_effort is not None and reasoning_effort not in EFFORTS:
            raise ValueError(f'Kiro effort must be one of {", ".join(EFFORTS)}')
        prompt = build_prompt(messages, tools)
        last_error = 'no attempt made'
        for attempt in range(self.attempts):
            if self._closed:
                raise RuntimeError('the Kiro client is closed')
            text, error = self._run(prompt, reasoning_effort, messages, tools, attempt)
            if self._closed:
                raise RuntimeError('the Kiro client is closed')
            if text is None:
                last_error = error or last_error
            elif not tools:
                if text.strip():
                    return AssistantMessage(content=text, tool_calls=())
                last_error = 'kiro-cli returned an empty answer'
            else:
                try:
                    return parse_decision(text, tools)
                except RuntimeError as exc:
                    last_error = str(exc)
        raise RuntimeError(f'Kiro CLI failed after {self.attempts} attempt(s): {last_error}')

    def _run(self, prompt, effort, messages, tools, attempt):
        start = time.time()
        turn = None
        error = None
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError('the Kiro client is closed')
                turn = self._ask(prompt, effort)
            return turn.text, None
        except KiroError as exc:
            error = str(exc)
            return None, error
        except TimeoutError:
            error = f'kiro-cli timed out after {self.timeout_s:g} s'
            return None, error
        except OSError as exc:
            error = f'could not run kiro-cli: {exc}'
            return None, error
        except KiroModelError as exc:
            error = str(exc)
            raise
        finally:
            if self._capture is not None:
                self._capture.record(
                    attempt=attempt, endpoint=_ENDPOINT,
                    request={'model': self.model, 'effort': effort, 'messages': messages, 'tools': tools},
                    status=None if turn is None else 0 if error is None else 1,
                    response_text=json.dumps(turn.summary()) if turn is not None else None,
                    error=error, t_start=start, duration_s=time.time() - start)

    def _ask(self, prompt: str, effort: str | None) -> _Turn:
        """Run one prompt in a fresh Kiro session of the shared process."""
        deadline = time.monotonic() + self.timeout_s
        acp = self._process(deadline)
        session_id = None
        try:
            session = acp.request('session/new', {'cwd': acp.cwd, 'mcpServers': []}, deadline)
            session_id = session.get('sessionId')
            if not isinstance(session_id, str):
                raise KiroError(f'Kiro opened no session: {json.dumps(session)[:300]}')
            modes = [m.get('id') for m in (session.get('modes') or {}).get('availableModes') or []
                     if isinstance(m, dict)]
            if AGENT_NAME not in modes:
                raise KiroError(f'Kiro did not load the {AGENT_NAME} agent from its workspace')
            options = acp.request('session/set_config_option', {
                'sessionId': session_id, 'configId': 'model', 'value': self.model}, deadline)
            options = options.get('configOptions') or []
            current = _option(options, 'model')
            if current is None or current.get('currentValue') != self.model:
                raise KiroModelError(f"kiro-cli ran model {current and current.get('currentValue')!r} "
                                     f'instead of {self.model!r}')
            acp.request('session/set_mode', {'sessionId': session_id, 'modeId': AGENT_NAME}, deadline)
            if effort is not None:
                self._set_effort(acp, session_id, options, effort, deadline)
            turn = _Turn(self.model)
            result = acp.request('session/prompt', {
                'sessionId': session_id, 'prompt': [{'type': 'text', 'text': prompt}]},
                deadline, turn.update)
            turn.stop_reason = result.get('stopReason')
            if turn.switched_to is not None:
                raise KiroModelError(f'kiro-cli ran model {turn.switched_to!r} instead of {self.model!r}')
            if turn.stop_reason != 'end_turn' or turn.status not in (None, 'success'):
                raise KiroError(f'kiro-cli stopped with {turn.stop_reason!r} (status {turn.status!r}): '
                                f'{(turn.error or turn.text or "").strip()[:500]}')
            return turn
        except TimeoutError:
            if session_id is not None:
                with contextlib.suppress(KiroError):
                    acp.notify('session/cancel', {'sessionId': session_id})
            self._stop()  # a late reply must not reach the next call
            raise
        except KiroError:
            if not acp.alive():
                self._stop()
            raise
        finally:
            if self._closed:
                self._stop()
            elif session_id is not None and acp.alive():
                try:
                    acp.request('session/close', {'sessionId': session_id},
                                time.monotonic() + _CLOSE_WAIT_S)
                except TimeoutError:
                    self._stop()
                except KiroError:
                    pass

    def _set_effort(self, acp, session_id, options, effort, deadline):
        offered = next((o for o in options if isinstance(o, dict)
                        and 'effort' in str(o.get('id', '')).lower()), None)
        values = [v.get('value') for v in (offered or {}).get('options') or [] if isinstance(v, dict)]
        if effort in values:
            acp.request('session/set_config_option', {
                'sessionId': session_id, 'configId': offered['id'], 'value': effort}, deadline)
        elif not self._effort_warned:
            self._effort_warned = True
            LOG.warning("kiro-cli ran %s at its default effort: its Kiro session offers no effort level "
                        '%r (offers: %s)', self.model, effort, ', '.join(map(str, values)) or 'none')

    def _process(self, deadline: float) -> _Acp:
        if self._acp is not None and self._acp.alive():
            return self._acp
        self._stop()
        if self._workspace is None:
            self._workspace = TemporaryDirectory(prefix='colosseum-kiro-')
            agents = Path(self._workspace.name) / '.kiro' / 'agents'
            agents.mkdir(parents=True)
            (agents / f'{AGENT_NAME}.json').write_text(json.dumps(AGENT))
        acp = _Acp(self.command, self._workspace.name)
        self._acp = acp
        try:
            acp.request('initialize', {'protocolVersion': 1, 'clientCapabilities': {
                'fs': {'readTextFile': False, 'writeTextFile': False}, 'terminal': False}}, deadline)
        except BaseException:
            self._stop()  # never reuse a process that did not finish starting
            raise
        if self._closed:  # close() ran while this process was starting
            self._stop()
            raise RuntimeError('the Kiro client is closed')
        return acp

    def _stop(self) -> None:
        acp, self._acp = self._acp, None
        if acp is not None:
            acp.stop()

    def close(self) -> None:
        """Refuse further calls and stop the Kiro process, ending a call in flight."""
        self._closed = True
        self._stop()
        workspace, self._workspace = self._workspace, None
        if workspace is not None:
            with contextlib.suppress(OSError):
                workspace.cleanup()


class _Turn:
    """The answer, status and model of one ``session/prompt``, read from its updates."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.parts: list[str] = []
        self.status = self.error = self.stop_reason = self.switched_to = None
        self.credits = None

    @property
    def text(self) -> str:
        return ''.join(self.parts)

    def update(self, params: dict[str, Any]) -> None:
        update = params.get('update') if isinstance(params.get('update'), dict) else {}
        kind = update.get('sessionUpdate')
        if kind == 'agent_message_chunk':
            content = update.get('content') or {}
            if content.get('type') == 'text':
                self.parts.append(str(content.get('text', '')))
        elif kind == 'tool_call':
            self.parts = []  # the answer is the text after Kiro's last (refused) tool call
        elif kind == 'config_option_update':
            current = _option(update.get('configOptions') or [], 'model')
            if current is not None and current.get('currentValue') not in (None, self.model):
                self.switched_to = current.get('currentValue')
        elif kind == 'session_info_update':
            meta = ((update.get('_meta') or {}).get('kiro') or {})
            if meta.get('kind') == 'model_fallback' and meta.get('to') not in (None, self.model):
                self.switched_to = meta.get('to')
            elif meta.get('kind') == 'turn_completion':
                self.status = meta.get('status')
                usage = [u.get('usage') for u in meta.get('promptTurnSummaries') or [] if isinstance(u, dict)]
                self.credits = sum(u for u in usage if isinstance(u, (int, float)))
            elif meta.get('kind') in ('display_error', 'error'):
                self.error = str(meta.get('message') or meta.get('errorMessage') or meta)

    def summary(self) -> dict[str, Any]:
        return {'stopReason': self.stop_reason, 'status': self.status, 'credits': self.credits,
                'model': self.switched_to or self.model, 'text': self.text, 'error': self.error}


class _Acp:
    """One ``kiro-cli acp`` process. Requests are sent and their replies read by the calling thread."""

    def __init__(self, command: str, cwd: str) -> None:
        self.cwd = cwd
        self.proc = subprocess.Popen(
            [command, 'acp', '--agent-engine', 'v3'], cwd=cwd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
            start_new_session=True)  # its own process group, so stop() also ends Kiro's engine
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=40)
        self._next_id = 0
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in self.proc.stdout:
                self._lines.put(line)
        self._lines.put(None)

    def _read_stderr(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in self.proc.stderr:
                self._stderr.append(line)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def request(self, method: str, params: dict[str, Any], deadline: float,
                on_update=None) -> dict[str, Any]:
        """Send one request and return its result; updates go to ``on_update`` meanwhile."""
        self._next_id += 1
        request_id = self._next_id
        self._send({'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params})
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(method)
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(method) from None
            if line is None:
                self._lines.put(None)  # stays closed for later requests
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.proc.wait(timeout=1)
                raise KiroError(f'kiro-cli acp exited (code {self.proc.poll()}) during {method}: '
                                f'{self.stderr_tail() or "no output"}')
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if 'method' not in message:
                if message.get('id') != request_id:
                    continue  # a reply to an earlier request that was given up on
                if 'error' in message:
                    raise KiroError(f'kiro-cli {method} failed: {_error_text(message["error"])}')
                result = message.get('result')
                return result if isinstance(result, dict) else {}
            if 'id' in message:
                self._refuse(message)
            elif message['method'] == 'session/update' and on_update is not None:
                on_update(message.get('params') or {})

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({'jsonrpc': '2.0', 'method': method, 'params': params})

    def _refuse(self, message: dict[str, Any]) -> None:
        """Answer Kiro's requests to the client: no tool may run and no file or terminal is served."""
        if message['method'] == 'session/request_permission':
            options = (message.get('params') or {}).get('options') or []
            reject = next((o.get('optionId') for o in options if isinstance(o, dict)
                           and str(o.get('kind', '')).startswith('reject')), None)
            outcome = {'outcome': 'selected', 'optionId': reject} if reject else {'outcome': 'cancelled'}
            self._send({'jsonrpc': '2.0', 'id': message['id'], 'result': {'outcome': outcome}})
        else:
            self._send({'jsonrpc': '2.0', 'id': message['id'], 'error': {
                'code': -32601, 'message': f"{message['method']} is not offered by this client"}})

    def _send(self, message: dict[str, Any]) -> None:
        try:
            self.proc.stdin.write(json.dumps(message) + '\n')
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise KiroError(f'kiro-cli acp is not running ({exc}): {self.stderr_tail()}') from None

    def stderr_tail(self) -> str:
        return ''.join(self._stderr).strip()[-500:]

    def stop(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self.proc.stdin.close()  # Kiro's engine shuts down when its input closes
        if self.proc.poll() is None:
            # Signal the whole group (the CLI and its Node engine) only while the CLI, its
            # leader, is still running, so a reused process-group ID is never signalled.
            self._signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=_CLOSE_WAIT_S)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                self.proc.wait()

    def _signal(self, sig: int) -> None:
        with contextlib.suppress(OSError):
            if hasattr(os, 'killpg'):
                os.killpg(self.proc.pid, sig)
            elif sig == signal.SIGTERM:
                self.proc.terminate()
            else:
                self.proc.kill()


def _option(options: list[Any], option_id: str) -> dict[str, Any] | None:
    return next((o for o in options if isinstance(o, dict) and o.get('id') == option_id), None)


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        data = error.get('data')
        detail = f" ({json.dumps(data)[:300]})" if data else ''
        return f"{error.get('message', 'error')}{detail}"
    return str(error)


def build_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """One text prompt: system text, the reply rules (and robot tools), then the history."""
    system = [_text(m.get('content')) for m in messages if m.get('role') == 'system']
    head = '\n\n'.join(system) + (_TOOL_INSTRUCTIONS if tools else _TEXT_INSTRUCTIONS)
    if tools:
        tool_list = [{'name': t['function']['name'], 'description': t['function'].get('description', ''),
                      'parameters': t['function'].get('parameters', {})} for t in tools]
        head += '\n\nRobot tools:\n' + json.dumps(tool_list, indent=1)
    turns = []
    for message in messages:
        if message.get('role') == 'system':
            continue
        lines = [f"\n[{message.get('role')}]"]
        if message.get('tool_call_id'):
            lines.append(f"Tool result for {message['tool_call_id']}:")
        lines.append(_text(message.get('content')))
        if message.get('tool_calls'):
            calls = [{'name': c['function']['name'], 'arguments': c['function']['arguments']}
                     for c in message['tool_calls']]
            lines.append('Tool call: ' + json.dumps(calls))
        turns.append('\n'.join(line for line in lines if line))
    return head + '\n\nConversation history in order; the last message is the current state:' + ''.join(turns)


def _text(content: Any) -> str:
    parts = [{'type': 'text', 'text': content}] if isinstance(content, str) else (content or [])
    out = []
    for part in parts:
        if part.get('type') == 'text':
            out.append(str(part.get('text', '')))
        elif part.get('type') == 'image_url':
            out.append(IMAGE_NOTE)
        else:
            raise RuntimeError(f"Unsupported content part for Kiro: {part.get('type')}")
    return '\n'.join(out)


def parse_decision(text: str, tools: list[dict[str, Any]]) -> AssistantMessage:
    """Read the one robot-tool proposal from a JSON reply, bare or in a fenced block."""
    decision = None
    candidates = [text.strip()]
    fenced = _JSON_FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1))
    if '{' in text and '}' in text:
        candidates.append(text[text.index('{'):text.rindex('}') + 1])
    for candidate in candidates:
        try:
            decision = json.loads(candidate)
            break
        except ValueError:
            continue
    if not isinstance(decision, dict):
        raise RuntimeError(f'kiro-cli returned no JSON robot-tool proposal: {text.strip()[:300]}')
    content, calls = decision.get('content'), decision.get('tool_calls')
    if not isinstance(content, str) or not isinstance(calls, list) or len(calls) != 1:
        raise RuntimeError('kiro-cli must return text and exactly one robot-tool proposal')
    call = calls[0]
    if not isinstance(call, dict) or call.get('name') not in {t['function']['name'] for t in tools}:
        raise RuntimeError('kiro-cli returned an unknown robot tool')
    arguments = call.get('arguments')
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = None
    if not isinstance(arguments, dict):
        raise RuntimeError('kiro-cli robot-tool arguments must be a JSON object')
    return AssistantMessage(content=content or None,
                            tool_calls=(ToolCall(id=f'kiro_{uuid.uuid4().hex}', name=call['name'],
                                                 arguments=json.dumps(arguments)),),
                            usage=None)
