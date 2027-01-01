"""Readable GPT reasoning summaries (reasoning_summary) through the real Inspect agent, offline."""
import json

import pytest

pytest.importorskip("inspect_robots_agent")
import httpx

from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.inspect_agent import InspectAgentBackend
from colosseum_policy_server.backends.llm_transport import ReasoningSummaryTransport
from colosseum_policy_server.token_usage import UsageMeter
from test_inspect_agent import factory, model, observation, options, response

URL = "https://api.openai.com/v1/responses"
GPT = ("openai", "gpt-6-astra")
REFUSAL = {"error": {"message": "Your organization must be verified to generate reasoning summaries.",
                     "type": "invalid_request_error", "param": "reasoning.summary", "code": "unsupported_value"}}


class Inner(httpx.BaseTransport):
    """Gives the scripted replies in turn and keeps every request."""

    def __init__(self, *replies):
        self.replies, self.requests, self.closed = list(replies), [], 0

    def handle_request(self, request):
        self.requests.append(request)
        status, body = self.replies.pop(0)
        # A stream, as from the network: it can be read only once.
        return httpx.Response(status, stream=httpx.ByteStream(json.dumps(body).encode()))

    def close(self):
        self.closed += 1

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests if request.content]


def test_summary_is_added_and_the_rest_of_the_request_is_kept():
    inner = Inner((200, {"ok": 1}), (200, {}), (200, {}), (200, {}))
    body = {"model": "gpt-6-astra", "input": [], "reasoning": {"effort": "low"}}
    with httpx.Client(transport=ReasoningSummaryTransport("detailed", inner=inner), timeout=7) as client:
        assert client.post(URL, json=body, headers={"Authorization": "Bearer k"}).json() == {"ok": 1}
        client.post(URL, json={"model": "gpt-6-astra"})
        client.post("https://api.openai.com/v1/chat/completions", json=body)
        client.get(URL)
    assert inner.bodies == [{**body, "reasoning": {"effort": "low", "summary": "detailed"}},
                                {"model": "gpt-6-astra", "reasoning": {"summary": "detailed"}}, body]
    first = inner.requests[0]
    assert first.headers["authorization"] == "Bearer k" and first.extensions["timeout"]["read"] == 7
    assert first.headers["content-length"] == str(len(first.content))
    assert (inner.requests[3].method, inner.requests[3].content) == ("GET", b"")


def test_a_refusal_is_retried_once_and_summaries_are_not_asked_for_again(capsys):
    inner = Inner((400, REFUSAL), (200, {"ok": 1}), (200, {"ok": 2}), (400, REFUSAL))
    body = {"model": "gpt-6-astra", "reasoning": {"effort": "low"}}
    with httpx.Client(transport=ReasoningSummaryTransport(inner=inner)) as client:
        assert client.post(URL, json=body).json() == {"ok": 1}
        assert client.post(URL, json=body).json() == {"ok": 2}
        assert client.post(URL, json=body).json() == REFUSAL  # nothing left to leave out: no loop
    assert inner.bodies == [{**body, "reasoning": {"effort": "low", "summary": "auto"}}, body, body, body]
    assert capsys.readouterr().err.count("refused reasoning summaries") == 1


@pytest.mark.parametrize("status, message", [
    (400, "Invalid image data"), (400, "Missing required parameter: 'input[3].summary'."),
    (401, "Incorrect API key"), (429, "Rate limit for reasoning summaries"), (500, "reasoning.summary")])
def test_other_errors_are_returned_without_a_retry(status, message):
    error = {"error": {"message": message}}
    inner = Inner((status, error), (200, {}))
    with httpx.Client(transport=ReasoningSummaryTransport(inner=inner)) as client:
        reply = client.post(URL, json={})
        assert (reply.status_code, reply.json(), len(inner.requests)) == (status, error, 1)
        client.post(URL, json={})
    assert inner.bodies[1] == {"reasoning": {"summary": "auto"}}  # still asked for


def test_closing_the_client_closes_the_inner_transport():
    inner = Inner()
    httpx.Client(transport=ReasoningSummaryTransport(inner=inner)).close()
    assert inner.closed == 1


def gpt_reply(step):
    reasoning = {"type": "reasoning", "id": f"rs{step}", "encrypted_content": "xx",
                 "summary": [{"type": "summary_text", "text": f"thinking {step}"}]}
    body = response("responses")
    return {**body, "output": [reasoning, *body["output"]], "usage": dict(
        input_tokens=100, output_tokens=20, input_tokens_details=dict(cached_tokens=64))}


@pytest.mark.parametrize("refused", [False, True])
async def test_gpt_summaries_reach_the_capture_and_usage_is_still_counted(tmp_path, refused):
    """A refused summary is not a refused key: the meter must not report it to the key server."""
    requests, seen = [], []

    def handler(request):
        assert request.headers["authorization"] == "Bearer client-key"
        requests.append(json.loads(request.content))
        if refused and "summary" in requests[-1]["reasoning"]:
            return httpx.Response(400, json=REFUSAL)
        return httpx.Response(200, json=gpt_reply(len(requests) - 1))
    backend = InspectAgentBackend({**options(tmp_path), "wire_capture": True}, agent_factory=factory(handler))
    item = model(*GPT)
    meter = UsageMeter(lambda *refusal: seen.append(refusal))
    await backend.start_session(item, {"api_key": "client-key", "run_id": "r1"})
    assert backend.attach_usage(meter)
    await backend.infer(item, observation(0))
    await backend.infer(item, observation(2))
    await backend.end_session()
    asked = [body["reasoning"].get("summary") for body in requests]
    assert asked == (["auto", None, None] if refused else ["auto", "auto"])
    assert seen == [] and meter.totals == dict(
        calls=2, input_tokens=72, output_tokens=40, cache_read_tokens=128, cache_write_tokens=0)
    text = next(tmp_path.rglob("calls.jsonl")).read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert [row["status"] for row in rows] == [200, 200] and "client-key" not in text
    assert rows[0]["response"]["output"][0]["summary"][0]["text"] == f"thinking {int(refused)}"


async def test_a_refused_key_is_still_reported(tmp_path):
    denied, seen = {"error": {"type": "invalid_request_error", "code": "invalid_api_key", "message": "no"}}, []
    backend = InspectAgentBackend({**options(tmp_path), "reasoning_summary": "auto"},
                                  agent_factory=factory(lambda request: httpx.Response(401, json=denied)))
    item = model(*GPT)
    await backend.start_session(item, {"api_key": "client-key", "run_id": "r1"})
    backend.attach_usage(UsageMeter(lambda *refusal: seen.append(refusal)))
    with pytest.raises(RuntimeError, match="invalid_api_key"):
        await backend.infer(item, observation(0))
    await backend.end_session()
    assert seen == [(401, denied)]


async def built_transport(tmp_path, item, **extra):
    """The transport the backend gives the agent, or None."""
    built = []

    def build(**kwargs):
        built.append(kwargs.get("transport"))
        return factory(lambda request: pytest.fail("no call expected"))(**kwargs)
    backend = InspectAgentBackend({**options(tmp_path), **extra}, agent_factory=build)
    await backend.start_session(item, {"api_key": "k", "run_id": "r1"})
    await backend.end_session()
    return built[0]


@pytest.mark.parametrize("extra, summary", [
    ({}, None), ({"wire_capture": True}, "auto"), ({"wire_capture": True, "reasoning_summary": False}, None),
    ({"reasoning_summary": "concise"}, "concise"),
    ({"reasoning_summary": "auto", "api_format": "chat"}, None)])
async def test_when_gpt_is_asked_for_a_summary(tmp_path, extra, summary):
    transport = await built_transport(tmp_path, model(*GPT), **extra)
    assert getattr(transport, "_summary", None) == summary


async def test_other_providers_and_relays_are_not_asked(tmp_path):
    relay = LocalModel.from_mapping({**model(*GPT).__dict__, "launcher": [], "url": "https://relay.example/v1"})
    others = [model(), model("anthropic", "claude-opus-5-5"), model("google", "gemini-4-hydrogen"), relay]
    for item in others:
        assert await built_transport(tmp_path, item, reasoning_summary="auto") is None
    official = await built_transport(tmp_path, relay, reasoning_summary="auto", llm_endpoint="official")
    assert isinstance(official, ReasoningSummaryTransport)


@pytest.mark.parametrize("value", [True, None, "", "full", ["auto"]])
async def test_reasoning_summary_must_be_a_known_value(tmp_path, value):
    with pytest.raises(ValueError, match="reasoning_summary must be"):
        await built_transport(tmp_path, model(*GPT), reasoning_summary=value)


async def test_the_transport_is_closed_when_the_agent_cannot_be_built(tmp_path):
    inner = Inner()

    def build(**kwargs):
        kwargs["transport"]._inner = inner
        raise RuntimeError("no agent")
    backend = InspectAgentBackend({**options(tmp_path), "reasoning_summary": "auto"}, agent_factory=build)
    with pytest.raises(RuntimeError, match="no agent"):
        await backend.start_session(model(*GPT), {"api_key": "k", "run_id": "r1"})
    assert inner.closed == 1
