"""Loopback Local Protocol runtime backed by installed policy plugins."""
from __future__ import annotations

import asyncio
import ctypes
from dataclasses import dataclass, replace
from importlib import metadata
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
from typing import Any, Mapping
from urllib.parse import urlsplit

import numpy as np
import yaml

from . import colosseum_pb2 as pb
from .local_protocol import decode_control, encode_control
from .backends import LocalModel, PolicyBackend
from .backends.base import INFERENCE_CALL, InferenceCall, ModelServiceError, PolicyStopped
from .key_client import LOCAL_KEY_CODES, PLACEHOLDER, KeyServerConfig, KeyServerError, fetch_key, is_macrocosm, is_dream, key_provider, report_failure, report_usage
from .token_usage import UsageMeter


def load_backend(name: str, options: Mapping[str, Any]) -> PolicyBackend:
    entries = metadata.entry_points()
    entries = entries.select(group="colosseum_policy_server.backends") if hasattr(entries, "select") else entries.get("colosseum_policy_server.backends", [])
    matches = [entry for entry in entries if entry.name == name]
    if len(matches) != 1:
        raise ValueError(f"backend {name!r} is not installed")
    backend = matches[0].load()(dict(options))
    if not callable(getattr(backend, "infer", None)):
        raise ValueError("backend must define async infer")
    return backend


@dataclass(frozen=True)
class RuntimeConfig:
    host: str; port: int; backend_name: str; backend_options: Mapping[str, Any]; log_dir: Path; start_timeout_seconds: int; models: Mapping[str, LocalModel]
    key_server: KeyServerConfig | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuntimeConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        backend = raw.get("backend", {}) if isinstance(raw, Mapping) else None
        if not isinstance(backend, Mapping) or not isinstance(backend.get("name", "auto"), str) or not isinstance(backend.get("options", {}), Mapping):
            raise ValueError("runtime backend must contain a string name and mapping options")
        host, port = str(raw.get("host", "127.0.0.1")), raw.get("port", 8000)
        try: is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError: is_loopback = host == "localhost"
        if not is_loopback or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("runtime host must be loopback and port must be valid")
        rows = raw.get("models", [])
        if not isinstance(rows, list) or not rows:
            raise ValueError("models must be nonempty")
        models = [LocalModel.from_mapping(row) for row in rows if isinstance(row, Mapping)]
        if len(models) != len(rows) or len({model.name for model in models}) != len(models):
            raise ValueError("models must be complete and uniquely named")
        timeout = raw.get("start_timeout_seconds", 180)
        if type(timeout) is not int or timeout < 1:
            raise ValueError("start_timeout_seconds must be positive")
        key_server = KeyServerConfig.from_mapping(raw["key_server"]) if "key_server" in raw else None
        return cls(host, port, backend.get("name", "auto"), dict(backend.get("options", {})), Path(str(raw.get("log_dir", "local-policy-logs"))), timeout, {model.name: model for model in models}, key_server)


_PR_SET_PDEATHSIG = 1
# Resolved before any fork: the child may only make the prctl call itself.
_libc = ctypes.CDLL(None, use_errno=True) if sys.platform == "linux" else None


def _die_with_parent(parent: int):
    """Return a preexec hook that kills the model service if this server dies.

    The service runs in its own session, so neither Ctrl+C nor a closed terminal
    reaches it, and a hard exit skips stop(). Without this an orphaned service
    keeps its GPU memory and the next model fails to start.
    """
    def hook() -> None:
        _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != parent:  # the server died before prctl took effect
            os._exit(1)
    return hook


def _signal_group(process, sig: int) -> None:
    # start_new_session made the launcher a group leader; this reaches its workers too.
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


class LocalServiceSupervisor:
    stop_grace_seconds = 10.0

    def __init__(self, config: RuntimeConfig): self.config, self.process, self.active, self.log = config, None, None, None
    @staticmethod
    async def _listening(endpoint: str) -> bool:
        parsed = urlsplit(endpoint)
        if parsed.hostname is None or parsed.port is None:
            return False
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(parsed.hostname, parsed.port), timeout=1)
        except (OSError, asyncio.TimeoutError, socket.gaierror):
            return False
        writer.close()
        await writer.wait_closed()
        return True
    async def activate(self, model: LocalModel) -> None:
        if not model.launcher: return
        await self.stop(); self.config.log_dir.mkdir(parents=True, exist_ok=True)
        self.log = (self.config.log_dir / f"{model.name}-{time.strftime('%Y%m%d-%H%M%S')}.log").open("xb")
        preexec = _die_with_parent(os.getpid()) if _libc is not None else None
        self.process = await asyncio.create_subprocess_exec(*model.launcher, stdout=self.log, stderr=asyncio.subprocess.STDOUT, start_new_session=True, preexec_fn=preexec); self.active = model
        deadline = time.monotonic() + self.config.start_timeout_seconds
        while time.monotonic() < deadline:
            if self.process.returncode is not None:
                raise RuntimeError(f"launcher exited with status {self.process.returncode}")
            if await self._listening(model.endpoint):
                return
            await asyncio.sleep(.25)
        raise RuntimeError("launcher did not make its loopback endpoint available before timeout")
    async def stop(self) -> None:
        process, self.process, self.active = self.process, None, None
        if process is not None and process.returncode is None:
            _signal_group(process, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), self.stop_grace_seconds)
            except asyncio.TimeoutError:
                _signal_group(process, signal.SIGKILL)
                await process.wait()
            # Only right after reaping it: a long-dead group id may have been reused.
            _signal_group(process, signal.SIGKILL)  # workers that outlived the launcher
        if self.log is not None: self.log.close(); self.log = None


class LocalPolicyRuntime:
    progress_interval = 10.0
    observation_timeout_seconds = 90

    @staticmethod
    def _progress(event, run_id, model, **details):
        print(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), event=event, run_id=run_id, model=model.name,
                              **details)), flush=True)

    async def _infer_with_progress(self, run_id, model, observation, deadline_ms):
        started = time.monotonic()
        call = InferenceCall.start(run_id, observation.control_step, deadline_ms / 1000)
        details = dict(step=observation.control_step, deadline_ms=deadline_ms, request_id=call.request_id)
        self._progress('inference_start', run_id, model, **details)

        async def heartbeat():
            while True:
                await asyncio.sleep(self.progress_interval)
                self._progress('inference_waiting', run_id, model, **details,
                               elapsed_s=round(time.monotonic() - started, 2))

        reporter = asyncio.create_task(heartbeat())
        token = INFERENCE_CALL.set(call)
        try:
            result = await asyncio.wait_for(self.backend.infer(model, observation), deadline_ms / 1000)
        except BaseException as exc:
            self._progress('inference_failed', run_id, model, **details,
                           elapsed_s=round(time.monotonic() - started, 2),
                           error_type=type(exc).__name__,
                           **(dict(code=exc.code, reason=str(exc)) if isinstance(exc, ModelServiceError) else {}))
            raise
        else:
            self._progress('inference_returned', run_id, model, **details,
                           elapsed_s=round(time.monotonic() - started, 2))
            return result
        finally:
            INFERENCE_CALL.reset(token)
            reporter.cancel()
            try:
                await reporter
            except asyncio.CancelledError:
                pass

    def __init__(self, config: RuntimeConfig, backend: PolicyBackend | None = None, supervisor: LocalServiceSupervisor | None = None):
        self.config, self.backend, self.supervisor, self.lock = config, backend or load_backend(config.backend_name, config.backend_options), supervisor or LocalServiceSupervisor(config), asyncio.Lock()
        self._reports: set[asyncio.Task] = set()
    async def _error(self, ws, run_id: str, code: str, message: str) -> None:
        payload = pb.Error(code=code, message=message, retryable=False).SerializeToString()
        await ws.send(pb.RelayFrame(protocol_version=1, type=pb.ERROR, session_id=run_id, payload=payload).SerializeToString())
    async def _use_key_server(self, model: LocalModel, request: dict[str, Any]) -> str | None:
        """Put the key server's key in the request; return its provider, or None when not used.

        When the key server has no key or cannot be reached, the workstation's own key is used, if there is one.
        """
        if (self.config.key_server is None or not (model.model_type == "llm" or is_dream(model) or is_macrocosm(model))
                or getattr(self.backend, "verification_only", False)
                or request.get("auth_method", "api-key") != "api-key"):
            return None
        local_key = request.pop("api_key", None)
        try:
            provider = key_provider(model, self.config.backend_options)
            request["api_key"] = await fetch_key(
                self.config.key_server, provider=provider, model=model.name, run_id=request["run_id"])
        except KeyServerError as exc:
            self._progress('key_fetch_failed', request["run_id"], model, reason=exc.code, detail=str(exc))
            if exc.code not in LOCAL_KEY_CODES:
                raise
            if is_dream(model):  # the Client never sends this one
                from .backends.dreamlabs import local_key as dream_key
                local_key = dream_key()
            elif is_macrocosm(model):  # nor this one
                from .backends.macrocosm import local_key as macrocosm_key
                local_key = macrocosm_key()
            if not isinstance(local_key, str) or not local_key.strip() or local_key == PLACEHOLDER:
                raise
            request["api_key"] = local_key
            self._progress('local_key_used', request["run_id"], model, reason=exc.code)
            return None  # not the key server's key, so nothing is reported to it
        self._progress('key_fetched', request["run_id"], model, provider=provider)
        return provider

    def _attach_usage(self, run_id: str, model: LocalModel, provider: str, key_last4: str) -> UsageMeter | None:
        """Watch the session's model calls: refused ones are reported at once, tokens at the end."""
        loop = asyncio.get_running_loop()
        identity = dict(provider=provider, model=model.name, run_id=run_id)

        def on_refused(status: int, reply: Any) -> None:  # called from the model call's thread
            loop.call_soon_threadsafe(lambda: self._report(
                'failure', run_id, model, dict(status=status),
                report_failure(self.config.key_server, **identity, key_last4=key_last4, status=status, reply=reply)))

        try:
            meter = UsageMeter(on_refused)
            attach = getattr(self.backend, "attach_usage", None)
            if attach is not None and attach(meter):
                return meter
            self._progress('usage_unavailable', run_id, model)
        except Exception as exc:
            self._progress('usage_unavailable', run_id, model, error_type=type(exc).__name__)
        return None

    def _report(self, kind: str, run_id: str, model: LocalModel, details: Mapping[str, int], sending) -> None:
        """Await a key server report in the background, so that no model call or trial waits for it."""
        async def send():
            try:
                await sending
            except Exception as exc:
                reason = exc.code if isinstance(exc, KeyServerError) else type(exc).__name__
                self._progress(f'{kind}_report_failed', run_id, model, reason=reason, **details)
            else:
                self._progress(f'{kind}_reported', run_id, model, **details)

        task = asyncio.create_task(send())
        self._reports.add(task)
        task.add_done_callback(self._reports.discard)

    async def finish_reports(self, timeout_s: float = 3.0) -> None:
        """Give reports still being sent a moment before the server exits."""
        if self._reports:
            await asyncio.wait(set(self._reports), timeout=timeout_s)

    async def handle(self, ws) -> None:
        run_id = ""
        try:
            request = decode_control(await asyncio.wait_for(ws.recv(), 30))
            if request.get("type") == "capabilities":
                await ws.send(encode_control({"type":"capabilities", "protocol_version":1, "verification_only":bool(getattr(self.backend, "verification_only", False))})); return
            if request.get("type") != "prepare" or not isinstance(request.get("run_id"), str) or not isinstance(request.get("model"), Mapping): raise ValueError("invalid preparation")
            try:
                local_options = json.loads(request.get('message') or '{}').get('client_options', {})
            except (ValueError, TypeError, AttributeError):
                local_options = {}
            if not isinstance(local_options, dict):
                raise ValueError('invalid local Client options')
            request = {**request, **{key: local_options[key]
                                   for key in ('auth_method', 'use_local_action_contract')
                                   if key in local_options}}
            run_id = request["run_id"]
            # Legacy profiles are opaque metadata; subfolder selection is deferred.
            requested_model = {key: value for key, value in request["model"].items() if key not in {"subfolder", "runtime_profile"}}
            if requested_model.get("model_type", "vla") == "vla":
                requested_model.pop("model_type", None)
                requested_model.pop("name", None)
            if requested_model.get("model_type") == "llm":
                # The Router owns the LLM rate. Keep every other public field
                # exact, then carry its assigned rate into the agent session.
                assigned_hz = requested_model.get("control_hz")
                if type(assigned_hz) is not int or assigned_hz <= 0:
                    raise ValueError("invalid assigned LLM control_hz")
                identity = {key: value for key, value in requested_model.items() if key != "control_hz"}
                matches = [model for model in self.config.models.values()
                           if model.model_type == "llm" and
                           {key: value for key, value in model.public_spec().items() if key != "control_hz"} == identity]
            else:
                matches = [model for model in self.config.models.values() if model.public_spec() == requested_model]
            if len(matches) != 1:
                print("requested:", requested_model, "\nlocal:", [m.public_spec() for m in self.config.models.values()], flush=True)
                raise ValueError("unregistered model")
            model = replace(matches[0], control_hz=assigned_hz) if requested_model.get("model_type") == "llm" else matches[0]
            local_eef = model.model_type == 'llm' and model.backend_options.get('control_mode') == 'eef_abs_pose'
            if local_eef and request.get('use_local_action_contract') is not True:
                raise ValueError('EEF local action override requires Client use_local_action_contract: true')
            verification_only = bool(getattr(self.backend, "verification_only", False))
            if verification_only and request.get("test") is not True:
                raise ValueError("Loopback backend requires test: true")
            async with self.lock:
                self._progress('model_start', run_id, model)
                provider = meter = None
                try:
                    try:
                        await self.supervisor.activate(model)
                        start = getattr(self.backend, "start_session", None)
                        if start is not None:
                            try:
                                provider = await self._use_key_server(model, request)
                                key_last4 = request["api_key"][-4:] if provider is not None else ""
                                await start(model, request)
                            finally:
                                request.pop("api_key", None)
                            if provider is not None:
                                meter = self._attach_usage(run_id, model, provider, key_last4)
                    except KeyServerError as exc:  # its text is fixed, and never holds a key or the secret
                        print(traceback.format_exc(), flush=True)
                        await self._error(ws, run_id, "MODEL_START_FAILED", f"No {'Dream' if is_dream(model) else 'Macrocosm' if is_macrocosm(model) else 'LLM'} key: {exc}")
                        return
                    except Exception:
                        print(traceback.format_exc(), flush=True)
                        await self._error(ws, run_id, "MODEL_START_FAILED", "Model startup failed")
                        return
                    ready = {"type":"ready", "run_id":run_id, "preparation_id":request.get("preparation_id", ""),
                             "model":dict(request["model"]), "loaded":not verification_only,
                             "verification_only":verification_only,
                             "control_mode": getattr(self.backend, "control_mode", "joint_pos"),
                             "internal_action_dim": getattr(self.backend, "internal_action_dim", None) or model.action_dim}
                    if local_eef:
                        ready['message'] = json.dumps({'effective_model': {
                            **dict(request['model']), 'action_space': 'eef_abs_pose'}})
                    recording_features = json.loads(ready.get('message') or '{}')
                    recording_features['roboeval_evidence_v1'] = True
                    if 'history' in (getattr(self.backend, 'observation_extras', None) or ()):
                        recording_features['observation_extras'] = ['history']
                    ready['message'] = json.dumps(recording_features)
                    await ws.send(encode_control(ready))
                    self._progress('model_ready', run_id, model)
                    await self._serve(ws, run_id, model)
                finally:
                    end = getattr(self.backend, "end_session", None)
                    try:
                        if end is not None:
                            await end()
                        await self.supervisor.stop()
                    finally:
                        # After end(): it waits for a model call that is still running.
                        if meter is not None and meter.totals["calls"]:
                            totals = dict(meter.totals)
                            self._report('usage', run_id, model, totals, report_usage(
                                self.config.key_server, provider=provider, model=model.name, run_id=run_id, totals=totals))
        except Exception: print(traceback.format_exc(), flush=True); await self._error(ws, run_id, "INVALID_REQUEST", "Invalid local policy request")
    async def _serve(self, ws, run_id: str, model: LocalModel) -> None:
        sequence = 1
        while True:
            started = time.monotonic()
            stage = 'receive'
            reason = 'Could not receive local observation'
            details = {'expected_sequence': sequence}
            try:
                # Readiness precedes operator approval and hardware construction.
                # Do not expire a prepared connection while the Client is still
                # setting up. recv() still ends on disconnect/cancellation.
                if sequence == 1:
                    raw = await ws.recv()
                else:
                    raw = await asyncio.wait_for(ws.recv(), self.observation_timeout_seconds)
                stage = 'decode_frame'
                reason = 'Malformed local observation frame'
                frame = pb.RelayFrame.FromString(raw)
                if frame.type == pb.SESSION_CLOSE and frame.session_id == run_id: return
                if (frame.type == pb.LOCAL_CONTROL and frame.session_id == run_id
                        and frame.payload == b'roboeval_drain_v1'):
                    try:
                        drain = getattr(self.backend, 'drain_recording', None)
                        evidence = await drain() if drain is not None else None
                        payload = json.dumps({'recording_drain': evidence}, allow_nan=False).encode()
                        if len(payload) > 8 * 1024 * 1024:
                            raise ValueError('Terminal action evidence too large')
                    except Exception as error:
                        payload = json.dumps({'recording_drain_error': type(error).__name__}).encode()
                    await ws.send(pb.RelayFrame(protocol_version=1, type=pb.LOCAL_CONTROL,
                        session_id=run_id, payload=payload).SerializeToString())
                    continue
                stage = 'validate_frame'
                details.update(received_type=frame.type, received_sequence=frame.sequence,
                               deadline_ms=frame.deadline_ms, session_matches=frame.session_id == run_id)
                violations = []
                if frame.type != pb.OBSERVATION: violations.append('expected OBSERVATION frame')
                if frame.session_id != run_id: violations.append('session mismatch')
                if frame.sequence != sequence:
                    violations.append(f'sequence mismatch: expected {sequence}, received {frame.sequence}')
                if frame.deadline_ms < 1: violations.append('deadline_ms must be positive')
                reason = 'Invalid local observation: ' + '; '.join(violations)
                if violations: raise ValueError(reason)
                stage = 'decode_observation'
                reason = 'Malformed local observation payload'
                observation = pb.Observation.FromString(frame.payload)
            except asyncio.TimeoutError:
                self._progress('observation_timeout', run_id, model, **details,
                               timeout_s=self.observation_timeout_seconds,
                               elapsed_s=round(time.monotonic() - started, 2))
                await self._error(ws, run_id, 'OBSERVATION_TIMEOUT',
                                  f'No observation received within {self.observation_timeout_seconds:g}s; '
                                  f'waiting for sequence {sequence}. This is not a model inference timeout.')
                return
            except Exception as exc:
                # Log protocol metadata, never images, observation bytes or credentials.
                self._progress('observation_rejected', run_id, model, **details,
                               stage=stage, error_type=type(exc).__name__, reason=reason,
                               elapsed_s=round(time.monotonic() - started, 2))
                await self._error(ws, run_id, 'INVALID_REQUEST', reason)
                return
            try:
                output = await self._infer_with_progress(run_id, model, observation, frame.deadline_ms)
                actions = np.asarray(output["actions"] if isinstance(output, Mapping) else output, dtype=np.float32)
            except asyncio.TimeoutError:
                await self._error(ws, run_id, "INFERENCE_TIMEOUT", f"No actions within the {frame.deadline_ms / 1000:g}s deadline")
                return
            except ModelServiceError as exc:
                print(traceback.format_exc(), flush=True)
                await self._error(ws, run_id, exc.code, exc.message)
                return
            except PolicyStopped as exc:
                await self._error(ws, run_id, "POLICY_STOPPED", f"Agent requested {exc.reason}; operator scoring is required")
                return
            except Exception as exc:
                print(traceback.format_exc(), flush=True)
                if type(exc).__name__ == 'DreamSessionExpired':
                    await self._error(ws, run_id, 'INFERENCE_SESSION_EXPIRED',
                                      'Dream model session expired server-side; recovery retry failed. Restart the trial.')
                else:
                    await self._error(ws, run_id, 'INFERENCE_FAILED',
                                      f'The policy server hit an unexpected {type(exc).__name__}; see its log')
                return
            internal_dim = getattr(self.backend, "internal_action_dim", None) or model.action_dim
            if actions.ndim != 2 or not 1 <= actions.shape[0] <= model.max_horizon or actions.shape[1] != internal_dim or not np.isfinite(actions).all(): await self._error(ws, run_id, "INVALID_REQUEST", "Backend returned an invalid action array"); return
            plan = pb.ActionPlan(request_sequence=sequence, plan_id=sequence, start_step=observation.control_step, valid_until_step=observation.control_step + len(actions) - 1, control_hz=model.control_hz, actions=pb.Tensor(shape=actions.shape, dtype=pb.FLOAT32, data=actions.tobytes()))
            if isinstance(output, Mapping) and 'raw_actions' in output:
                from .action_plan import make_action_plan
                try:
                    evidence = make_action_plan(output, model, sequence=sequence, start_step=observation.control_step)
                    plan.raw_actions.CopyFrom(evidence.raw_actions)
                    plan.raw_action_space = evidence.raw_action_space
                    plan.raw_action_source = evidence.raw_action_source
                except (ValueError, TypeError, KeyError):
                    # Optional recording evidence cannot invalidate executable actions.
                    plan.raw_action_source = 'unavailable:invalid_recording_evidence'
            evidence = getattr(self.backend, 'recording_evidence', None)
            if evidence is not None:
                try:
                    encoded = json.dumps(evidence, allow_nan=False, separators=(',', ':')).encode()
                    if len(encoded) > 8 * 1024 * 1024:
                        raise ValueError('Action evidence too large')
                    plan.action_evidence_json = encoded
                except (ValueError, TypeError, OverflowError):
                    plan.raw_action_source = 'unavailable:invalid_recording_evidence'
            await ws.send(pb.RelayFrame(protocol_version=1, type=pb.ACTION_PLAN, session_id=run_id, sequence=sequence, payload=plan.SerializeToString()).SerializeToString()); sequence += 1
