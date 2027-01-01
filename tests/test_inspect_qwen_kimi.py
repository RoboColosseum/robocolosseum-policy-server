"""Qwen (Alibaba's Qwen Cloud) and Kimi (Moonshot AI) through the real Inspect agent, offline."""
import json

import numpy as np
import pytest

pytest.importorskip("inspect_robots_agent")
import httpx
from inspect_robots_agent import LLMAgentPolicy

from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.inspect_agent import InspectAgentBackend, official_llm_urls
from test_inspect_agent import observation, options

QWEN = ("qwen4-35b-a3b", "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1", "/compatible-mode/v1/chat/completions")
KIMI = ("kimi-k3.1-pro", "https://api.moonshot.ai/v1", "/v1/chat/completions")


def model(name, url):
    return LocalModel.from_mapping(dict(name=name, model_type="llm", url=url, revision="rig-v1",
        endpoint="inprocess://inspect-agent", action_space="joint_position", action_dim=8,
        control_hz=15, max_horizon=2))


def reply(step):
    args = {"targets": {"joint1": .03 * (step + 1)}, "note": "Move toward target."}
    return dict(choices=[dict(message=dict(
        role="assistant", content="", reasoning_content=f"thinking {step}",
        tool_calls=[dict(id=f"call{step}", type="function",
                         function=dict(name="move_joints", arguments=json.dumps(args)))]))],
        usage=dict(prompt_tokens=100 + step, completion_tokens=20, prompt_tokens_details=dict(cached_tokens=64)))


def scripted(requests, hosts):
    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        hosts.append((request.url.host, request.url.path, request.headers.get("authorization")))
        return httpx.Response(200, json=reply(len(requests) - 1))
    def build(**kwargs):
        return LLMAgentPolicy(**kwargs, transport=httpx.MockTransport(handler))
    return build


def assistant_turns(body):
    return [m for m in body["messages"] if m.get("role") == "assistant"]


@pytest.mark.parametrize("name,url,path", [QWEN, KIMI])
async def test_reasoning_stays_on_every_assistant_turn(tmp_path, name, url, path):
    requests, hosts = [], []
    backend = InspectAgentBackend(options(tmp_path), agent_factory=scripted(requests, hosts))
    item = model(name, url)
    await backend.start_session(item, {"api_key": "client-key", "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    await backend.end_session()
    assert len(requests) >= 2
    first, later = requests[0], requests[-1]
    assert first["model"] == name and first["reasoning_effort"] == "low"
    assert "temperature" not in first  # Kimi fixes it; Qwen keeps its thinking default.
    assert {h[:2] for h in hosts} == {(httpx.URL(url).host, path)}
    assert {h[2] for h in hosts} == {"Bearer client-key"}
    turns = assistant_turns(later)
    assert turns and all(t.get("reasoning_content", "").startswith("thinking ") for t in turns)
    assert turns[0]["tool_calls"][0]["id"] == "call0"


async def test_keep_reasoning_can_be_turned_off(tmp_path):
    requests, hosts = [], []
    backend = InspectAgentBackend({**options(tmp_path), "keep_reasoning": False},
                                  agent_factory=scripted(requests, hosts))
    item = model(*KIMI[:2])
    await backend.start_session(item, {"api_key": "k", "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    await backend.end_session()
    assert all("reasoning_content" not in t for t in assistant_turns(requests[-1]))


async def test_grok_history_is_unchanged(tmp_path):
    requests, hosts = [], []
    backend = InspectAgentBackend(options(tmp_path), agent_factory=scripted(requests, hosts))
    item = model("grok-4.7", "https://api.x.ai/v1")
    await backend.start_session(item, {"api_key": "k", "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    await backend.end_session()
    assert all("reasoning_content" not in t for t in assistant_turns(requests[-1]))


@pytest.mark.parametrize("name,url,china", [
    (QWEN[0], QWEN[1], "https://cn-beijing.maas.qwencloudapi.com/compatible-mode/v1"),
    (QWEN[0], QWEN[1], "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
    (KIMI[0], KIMI[1], "https://api.moonshot.cn/v1"),
])
async def test_regional_endpoint_with_api_base_url(tmp_path, name, url, china):
    assert china in official_llm_urls({QWEN[0]: "alibaba", KIMI[0]: "moonshot"}[name])
    requests, hosts = [], []
    backend = InspectAgentBackend(options(tmp_path), agent_factory=scripted(requests, hosts))
    item = model(name, url)
    item = LocalModel.from_mapping(dict(name=name, model_type="llm", url=url, revision="rig-v1",
        endpoint="inprocess://inspect-agent", action_space="joint_position", action_dim=8,
        control_hz=15, max_horizon=2, backend_options={"api_base_url": china}))
    await backend.start_session(item, {"api_key": "k", "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.end_session()
    assert {h[0] for h in hosts} == {httpx.URL(china).host}


@pytest.mark.parametrize("name,url,override", [
    (KIMI[0], KIMI[1], "https://api.yhlxj.ai/v1"), (KIMI[0], KIMI[1], "https://api.moonshot.ai/v2"),
    (QWEN[0], QWEN[1], "https://maas.qwencloudapi.com.example.com/compatible-mode/v1"),
    (QWEN[0], QWEN[1], KIMI[1]),
])
async def test_other_base_url_overrides_are_refused(tmp_path, name, url, override):
    backend = InspectAgentBackend(options(tmp_path), agent_factory=scripted([], []))
    item = LocalModel.from_mapping(dict(name=name, model_type="llm", url=url, revision="rig-v1",
        endpoint="inprocess://inspect-agent", action_space="joint_position", action_dim=8,
        control_hz=15, max_horizon=2, backend_options={"api_base_url": override}))
    with pytest.raises(ValueError, match="official API URL"):
        await backend.start_session(item, {"api_key": "k", "run_id": "r1"})


async def test_qwen_needs_the_clients_key(tmp_path):
    backend = InspectAgentBackend(options(tmp_path), agent_factory=scripted([], []))
    item = model(*QWEN[:2])
    with pytest.raises(ValueError, match="API key"):
        await backend.start_session(item, {"run_id": "r1"})


def test_usage_is_read_from_the_reply():
    from colosseum_policy_server.backends.chat_reasoning import _usage
    assert _usage(reply(0)) == {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 64}
    assert _usage({}) is None


@pytest.mark.parametrize("capture", [True, False])
async def test_wire_capture_saves_raw_calls_with_reasoning(tmp_path, capture):
    requests, hosts = [], []
    backend = InspectAgentBackend({**options(tmp_path), "wire_capture": capture},
                                  agent_factory=scripted(requests, hosts))
    item = model(*KIMI[:2])
    await backend.start_session(item, {"api_key": "client-key", "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    log_id = backend.log_id
    await backend.end_session()
    calls = list(tmp_path.rglob("calls.jsonl"))
    if not capture:
        assert calls == []
        return
    assert [p.relative_to(tmp_path).parts[-4:] for p in calls] == [("wire", log_id, "trial-e0", "calls.jsonl")]
    rows = [json.loads(line) for line in calls[0].read_text().splitlines()]
    assert len(rows) == len(requests) >= 2
    assert rows[0]["response"]["choices"][0]["message"]["reasoning_content"] == "thinking 0"
    assert "client-key" not in calls[0].read_text()
    summary = json.loads(next(tmp_path.rglob(f"{log_id}.json")).read_text())
    assert summary["metadata"]["wire_capture"].endswith("calls.jsonl")


async def test_wire_capture_must_be_a_boolean(tmp_path):
    backend = InspectAgentBackend({**options(tmp_path), "wire_capture": "yes"},
                                  agent_factory=scripted([], []))
    with pytest.raises(ValueError, match="wire_capture"):
        await backend.start_session(model(*KIMI[:2]), {"api_key": "k", "run_id": "r1"})
