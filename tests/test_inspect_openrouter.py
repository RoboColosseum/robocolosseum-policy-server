"""Qwen and Kimi through OpenRouter (llm_endpoint: openrouter), offline."""
import asyncio
import json

import pytest

pytest.importorskip("inspect_robots_agent")
import httpx
from inspect_robots_agent import LLMAgentPolicy

from colosseum_policy_server.backends.inspect_agent import InspectAgentBackend
from colosseum_policy_server.backends.llm_transport import OpenRouterTransport
from test_inspect_agent import observation, options
from test_inspect_qwen_kimi import KIMI, QWEN, assistant_turns, model
import test_inspect_so101_eef as eef

KEY = "sk-or-v1-test"
PIN = {"allow_fallbacks": False, "require_parameters": True}


def reply(step):
    args = {"targets": {"joint1": .03 * (step + 1)}, "note": "Move toward target."}
    return dict(choices=[dict(message=dict(
        role="assistant", content="", reasoning_details=[{"type": "reasoning.text", "text": f"thinking {step}"}],
        tool_calls=[dict(id=f"call{step}", type="function",
                         function=dict(name="move_joints", arguments=json.dumps(args)))]))],
        usage=dict(prompt_tokens=100, completion_tokens=20))


def never_called(**kwargs):
    raise AssertionError("no agent may be built for a refused session")


def test_transport_adds_provider_and_keeps_the_rest_of_the_body():
    seen = []
    def handler(request):
        seen.append((request.method, request.headers, request.content))
        return httpx.Response(200, json={})
    body = {"model": "qwen/qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"}
    with httpx.Client(transport=OpenRouterTransport("alibaba", inner=httpx.MockTransport(handler))) as client:
        client.post("https://openrouter.ai/api/v1/chat/completions", json=body, headers={"Authorization": "Bearer k"})
        client.get("https://openrouter.ai/api/v1/models")
    (method, headers, content), (get_method, _, get_content) = seen
    assert json.loads(content) == {**body, "provider": {"only": ["alibaba"], **PIN}}
    assert headers["authorization"] == "Bearer k" and headers["content-length"] == str(len(content))
    assert (get_method, get_content) == ("GET", b"")


@pytest.mark.parametrize("name,url,vendor,only", [(*QWEN[:2], "qwen/", "alibaba"), (*KIMI[:2], "moonshotai/", "moonshotai")])
async def test_openrouter_sets_url_model_and_transport(tmp_path, name, url, vendor, only):
    requests, hosts = [], []
    def handler(request):
        requests.append(json.loads(request.content))
        hosts.append((request.url.host, request.url.path, request.headers.get("authorization")))
        return httpx.Response(200, json=reply(len(requests) - 1))
    def factory(**kwargs):
        assert isinstance(kwargs["transport"], OpenRouterTransport)
        kwargs["transport"]._inner = httpx.MockTransport(handler)
        return LLMAgentPolicy(**kwargs)
    backend = InspectAgentBackend({**options(tmp_path), "llm_endpoint": "openrouter"}, agent_factory=factory)
    item = model(name, url)
    await backend.start_session(item, {"api_key": KEY, "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    await backend.end_session()
    assert set(hosts) == {("openrouter.ai", "/api/v1/chat/completions", f"Bearer {KEY}")}
    assert len(requests) >= 2
    assert all(body["model"] == vendor + name and body["provider"] == {"only": [only], **PIN} for body in requests)
    assert all(turn["reasoning_details"] for turn in assistant_turns(requests[-1]))
    records = [json.loads(path.read_text()) for path in tmp_path.glob("*.json")]
    assert [record["api_base_url"] for record in records if "run_id" in record] == ["https://openrouter.ai/api/v1"]


@pytest.mark.parametrize("name,url", [("gpt-6-astra", "https://api.openai.com/v1"),
                                      ("claude-opus-5-5", "https://api.anthropic.com/v1"),
                                      ("gemini-4-hydrogen", "https://generativelanguage.googleapis.com/v1beta")])
async def test_openrouter_is_refused_for_other_llms(tmp_path, name, url):
    backend = InspectAgentBackend({**options(tmp_path), "llm_endpoint": "openrouter"}, agent_factory=never_called)
    with pytest.raises(ValueError, match="only valid for qwen"):
        await backend.start_session(model(name, url), {"api_key": KEY, "run_id": "r1"})


@pytest.mark.parametrize("endpoint,key,message", [
    ("openrouter", "dashscope-key", "needs the Client's OpenRouter key"),
    ("router", KEY, "sent an OpenRouter key"),
    ("official", KEY, "sent an OpenRouter key"),
])
@pytest.mark.parametrize("name,url", [QWEN[:2], KIMI[:2]])
async def test_a_mismatched_key_is_refused_before_any_call(tmp_path, name, url, endpoint, key, message):
    backend = InspectAgentBackend({**options(tmp_path), "llm_endpoint": endpoint}, agent_factory=never_called)
    with pytest.raises(ValueError, match=message):
        await backend.start_session(model(name, url), {"api_key": key, "run_id": "r1"})


async def test_openrouter_refuses_api_base_url(tmp_path):
    backend = InspectAgentBackend({**options(tmp_path), "llm_endpoint": "openrouter",
                                   "api_base_url": QWEN[1]}, agent_factory=never_called)
    with pytest.raises(ValueError, match="cannot be combined"):
        await backend.start_session(model(*QWEN[:2]), {"api_key": KEY, "run_id": "r1"})


def test_openrouter_refuses_so101_eef(tmp_path):
    backend = InspectAgentBackend({"llm_endpoint": "openrouter", "log_dir": str(tmp_path)}, agent_factory=never_called)
    with pytest.raises(ValueError, match="cannot be combined"):
        asyncio.run(backend.start_session(eef.model(*QWEN[:2]), {"api_key": KEY, "run_id": "r1", "robot_type": "so101"}))


DEEPSEEK = ("deepseek-v4.1-flash-1017", "https://api.deepseek.com")


async def test_deepseek_through_openrouter_keeps_reasoning_and_wire_capture(tmp_path):
    requests = []
    def handler(request):
        requests.append(json.loads(request.content))
        assert (request.url.host, request.headers.get("authorization")) == ("openrouter.ai", f"Bearer {KEY}")
        return httpx.Response(200, json=reply(len(requests) - 1))
    def factory(**kwargs):
        assert kwargs["wire_capture"] is True
        kwargs["transport"]._inner = httpx.MockTransport(handler)
        return LLMAgentPolicy(**kwargs)
    backend = InspectAgentBackend({**options(tmp_path), "llm_endpoint": "openrouter", "wire_capture": True},
                                  agent_factory=factory)
    item = model(*DEEPSEEK)
    await backend.start_session(item, {"api_key": KEY, "run_id": "r1"})
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    log_id = backend.log_id
    await backend.end_session()
    assert all(body["model"] == "deepseek/" + DEEPSEEK[0]
               and body["provider"] == {"only": ["deepseek"], **PIN} for body in requests)
    assert all(turn["reasoning_details"] for turn in assistant_turns(requests[-1]))
    calls = list(tmp_path.rglob("calls.jsonl"))
    assert [p.relative_to(tmp_path).parts[-4:] for p in calls] == [("wire", log_id, "trial-e0", "calls.jsonl")]
    rows = [json.loads(line) for line in calls[0].read_text().splitlines()]
    assert len(rows) == len(requests) >= 2
    assert rows[0]["response"]["choices"][0]["message"]["reasoning_details"][0]["text"] == "thinking 0"
    assert KEY not in calls[0].read_text()


async def test_deepseek_needs_openrouter(tmp_path):
    backend = InspectAgentBackend(options(tmp_path), agent_factory=never_called)
    with pytest.raises(ValueError, match="deepseek-\\* models need llm_endpoint: openrouter"):
        await backend.start_session(model(*DEEPSEEK), {"api_key": KEY, "run_id": "r1"})
