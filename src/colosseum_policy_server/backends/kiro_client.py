"""Amazon Ergo through the official Kiro CLI (``kiro-cli``), on the Policy Server host's Kiro login.

Selected by ``llm_endpoint: kiro``, for ``amazon-ergo`` models. Like ``agy_client.py``, it replaces
the HTTP client of the Inspect agent (robot tools) or of CaP-X (code as policy) and keeps their
``complete()`` contract.

Each call runs ``kiro-cli chat --no-interactive`` once, in a fresh temporary workspace:

- The conversation (system prompt, history, tool results) becomes one text prompt on stdin.
- Amazon Ergo reads text only, so each camera frame is replaced with a short note. Under CaP-X
  the generated code still sees the scene through SAM3.
- With robot tools (Inspect agent) the answer must be one JSON object holding exactly one
  robot-tool proposal. kiro-cli has no output-schema option, so the reply is parsed and a
  malformed one is retried. Without tools (CaP-X) the reply text is returned as is.
- The workspace holds only a Kiro agent that may read that (empty) workspace. No tool is trusted
  (``--trust-tools=``), so headless Kiro denies everything else and the model can only answer.
- The run must report the requested model: kiro-cli carries on with another model when it cannot
  set the requested one, and that answer must not be credited to this model.
- Authentication is the host's ``kiro-cli login``, or ``KIRO_API_KEY`` in the Policy Server's
  environment when no login is stored. A stored login takes precedence over the key, so a key
  sent by the Client could not be honoured; the Client selects this with
  ``llm_account_logins: {kiro: kiro-cli}`` and sends none.
- ``reasoning_effort`` is passed as ``--effort``. kiro-cli 3.8 offers no effort levels for
  ``amazon-ergo`` and runs its default instead; that warning is logged once per client.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
import uuid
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
_ENDPOINT = 'kiro-cli://local/chat'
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


class KiroClient:
    """Blocking ``kiro-cli chat --no-interactive`` adapter with the Inspect ``complete()`` interface."""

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
        result = None
        error = None
        try:
            with TemporaryDirectory(prefix='colosseum-kiro-') as directory:
                workspace = Path(directory)
                agents = workspace / '.kiro' / 'agents'
                agents.mkdir(parents=True)
                (agents / f'{AGENT_NAME}.json').write_text(json.dumps(AGENT))
                command = [self.command, 'chat', '--no-interactive', '--v3', '--trust-workspace',
                           '--agent', AGENT_NAME, '--trust-tools=', '--model', self.model,
                           '--output-format', 'stream-json']
                if effort is not None:
                    command += ['--effort', effort]
                result = subprocess.run(command, cwd=workspace, input=prompt, capture_output=True,
                                        text=True, timeout=self.timeout_s, check=False)
            run = read_events(result.stdout)
            warning = next((line for line in result.stderr.splitlines()
                            if 'failed to set effort' in line), None)
            if warning and not self._effort_warned:
                self._effort_warned = True
                LOG.warning('kiro-cli ran %s at its default effort: %s', self.model, warning.strip())
            if result.returncode != 0 or run['status'] != 'success':
                error = (f"kiro-cli status {run['status']!r} (exit {result.returncode}): "
                         f"{(run['error'] or result.stderr or result.stdout).strip()[:1000]}")
                return None, error
            if run['model'] != self.model:
                # Not retried: the same request would be answered by the same other model.
                error = (f"kiro-cli ran model {run['model']!r} instead of {self.model!r}: "
                         f'{result.stderr.strip()[:500]}')
                raise RuntimeError(error)
            return run['text'] or '', None
        except subprocess.TimeoutExpired:
            error = f'kiro-cli timed out after {self.timeout_s:g} s'
            return None, error
        except OSError as exc:
            error = f'could not run kiro-cli: {exc}'
            return None, error
        finally:
            if self._capture is not None:
                self._capture.record(
                    attempt=attempt, endpoint=_ENDPOINT,
                    request={'model': self.model, 'effort': effort, 'messages': messages, 'tools': tools},
                    status=result.returncode if result is not None else None,
                    response_text=result.stdout if result is not None else None,
                    error=error, t_start=start, duration_s=time.time() - start)

    def close(self) -> None:
        """Refuse further calls, so a session ended mid-plan stops at its next one."""
        self._closed = True


def read_events(stdout: str) -> dict[str, Any]:
    """The model, final status, answer, error and credits of one ``--output-format stream-json`` run."""
    run = {'model': None, 'status': None, 'text': None, 'error': None, 'credits': None}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or not isinstance(event.get('data'), dict):
            continue
        data, kind = event['data'], event.get('type')
        update = data.get('update') if isinstance(data.get('update'), dict) else {}
        if update.get('sessionUpdate') == 'config_option_update':
            for option in update.get('configOptions') or []:
                if isinstance(option, dict) and option.get('id') == 'model':
                    run['model'] = option.get('currentValue')
        elif kind == 'runFinished':
            run['status'], run['text'] = data.get('status'), data.get('finalText')
        elif kind == 'runError':
            run['status'], run['error'] = 'error', str(data.get('message') or data)
        elif kind == 'metadata':
            usage = [u.get('value') for u in data.get('meteringUsage') or [] if isinstance(u, dict)]
            run['credits'] = sum(v for v in usage if isinstance(v, (int, float)))
    return run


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
