"""Token usage read from provider replies, in the key server's units."""
from types import SimpleNamespace

import pytest

from colosseum_policy_server.token_usage import UsageMeter, normalize


def counts(fresh, output, read=0, write=0):
    return dict(input_tokens=fresh, output_tokens=output, cache_read_tokens=read, cache_write_tokens=write)


@pytest.mark.parametrize('path, usage, expected', [
    ('/v1/messages', dict(input_tokens=10, output_tokens=5, cache_read_input_tokens=70,
                          cache_creation_input_tokens=20), counts(10, 5, 70, 20)),
    ('/v1/responses', dict(input_tokens=100, output_tokens=50, total_tokens=150,
                           input_tokens_details=dict(cached_tokens=60, cache_write_tokens=30),
                           output_tokens_details=dict(reasoning_tokens=40)), counts(10, 50, 60, 30)),
    ('/v1/chat/completions', dict(prompt_tokens=100, completion_tokens=50, total_tokens=150,
                                  prompt_tokens_details=dict(cached_tokens=64)), counts(36, 50, 64)),
    # xAI and Gemini count reasoning only in the total.
    ('/v1/chat/completions', dict(prompt_tokens=32, completion_tokens=9, total_tokens=135), counts(32, 103)),
    # Moonshot reports cached tokens at the top level.
    ('/v1/chat/completions', dict(prompt_tokens=100, completion_tokens=5, cached_tokens=40), counts(60, 5, 40)),
    ('/v1/chat/completions', dict(prompt_tokens=100, completion_tokens=5, prompt_tokens_details=None), counts(100, 5)),
])
def test_normalize(path, usage, expected):
    assert normalize(path, usage) == expected


@pytest.mark.parametrize('path, usage', [
    ('/v1/messages', {}), ('/v1/messages', None), ('/v1/responses', None), ('/v1/chat/completions', []),
    ('/v1/chat/completions', dict(prompt_tokens=1)), ('/v1/chat/completions', dict(prompt_tokens=True, completion_tokens=1)),
    ('/v1/chat/completions', dict(prompt_tokens=-1, completion_tokens=1)), ('/v1/models', dict(input_tokens=1, output_tokens=1))])
def test_missing_counts_are_not_invented(path, usage):
    assert normalize(path, usage) is None


def test_agy_input_includes_cache_reads():
    client, meter = SimpleNamespace(on_usage=None), UsageMeter()
    assert meter.attach(client)
    client.on_usage(dict(input_tokens=9000, output_tokens=50, cache_read_tokens=4000, thinking_tokens=30))
    client.on_usage(None)
    client.on_usage('text')
    assert meter.totals == dict(calls=1, **counts(5000, 50, 4000))


def test_clients_without_usage_are_left_alone():
    for client in (None, object(), SimpleNamespace(_http=object())):
        assert UsageMeter().attach(client) is False


CHAT = {'choices': [{'message': {'content': 'hi', 'tool_calls': None}}],
        'usage': dict(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=dict(cached_tokens=64))}
RESPONSES = {'status': 'completed', 'output': [], 'usage': dict(
    input_tokens=100, output_tokens=20, input_tokens_details=dict(cached_tokens=64))}
MESSAGES = {'stop_reason': 'end_turn', 'content': [{'type': 'text', 'text': 'hi'}], 'usage': dict(
    input_tokens=36, output_tokens=20, cache_read_input_tokens=64)}


@pytest.mark.parametrize('kind, reply', [('chat', CHAT), ('reasoning', CHAT), ('responses', RESPONSES), ('messages', MESSAGES)])
def test_pinned_inspect_clients(kind, reply):
    """The hook sees every reply of the real clients, and a retried error is not counted."""
    httpx = pytest.importorskip('httpx')
    llm = pytest.importorskip('inspect_robots_agent._llm')
    from inspect_robots_agent._anthropic import AnthropicClient
    from inspect_robots_agent._responses import ResponsesClient
    replies = [httpx.Response(500, json={'usage': reply['usage']}), httpx.Response(200, json=reply),
               httpx.Response(200, json=reply), httpx.Response(200, json={**reply, 'usage': None})]
    factory = {'responses': ResponsesClient, 'messages': AnthropicClient}.get(kind, llm.ChatClient)
    provider = llm.Provider(base_url='https://relay.example/v1', api_key='made-up', model='test')
    client = factory(provider, backoff_s=0, transport=httpx.MockTransport(lambda request: replies.pop(0)))
    if kind == 'reasoning':
        from colosseum_policy_server.backends.chat_reasoning import ReasoningChatClient
        client = ReasoningChatClient(client)
    meter = UsageMeter()
    assert meter.attach(client)
    for _ in range(3):
        client.complete([{'role': 'user', 'content': 'hello'}], [])
    client.close()
    assert replies == [] and meter.totals == dict(calls=2, **counts(72, 40, 128))


def test_a_broken_connection_is_still_retried():
    httpx = pytest.importorskip('httpx')
    llm = pytest.importorskip('inspect_robots_agent._llm')

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadError('connection lost')
            yield
    replies = [httpx.Response(200, stream=Broken()), httpx.Response(200, json=CHAT)]
    client = llm.ChatClient(llm.Provider(base_url='https://relay.example/v1', api_key='made-up', model='test'),
                            backoff_s=0, transport=httpx.MockTransport(lambda request: replies.pop(0)))
    meter = UsageMeter()
    meter.attach(client)
    assert client.complete([], []).content == 'hi'
    assert meter.totals['calls'] == 1


async def test_agent_backend_through_auto(tmp_path):
    pytest.importorskip('inspect_robots_agent')
    from colosseum_policy_server.backends.auto import AutoBackend
    from colosseum_policy_server.backends.inspect_agent import InspectAgentBackend
    from test_inspect_agent import observation, options
    from test_inspect_qwen_kimi import KIMI, model, scripted
    backend, item, meter = AutoBackend({}), model(*KIMI[:2]), UsageMeter()
    assert backend.attach_usage(meter) is False
    backend.active = InspectAgentBackend(options(tmp_path), agent_factory=scripted([], []))
    await backend.active.start_session(item, {'api_key': 'made-up', 'run_id': 'r1'})
    assert backend.attach_usage(meter)
    await backend.infer(item, observation(0))
    await backend.end_session()
    assert meter.totals == dict(calls=1, **counts(36, 20, 64))


def test_agy_client_reports_every_answer(fake_agy):
    """A rejected answer was billed too, so it counts."""
    pytest.importorskip('inspect_robots_agent')
    from colosseum_policy_server.backends.agy_client import AgyClient
    from conftest import agy_envelope
    _, _, replies = fake_agy
    replies(agy_envelope(structured_output=None), agy_envelope())
    client, meter = AgyClient('gemini-test', api_key='made-up'), UsageMeter()
    assert meter.attach(client)
    client.complete([{'role': 'user', 'content': 'go'}], [{'type': 'function', 'function': {
        'name': 'move_joints', 'description': '', 'parameters': {'type': 'object'}}}])
    assert meter.totals == dict(calls=2, **counts(10000, 100, 8000))


def test_capx_policy_client_is_watched():
    httpx = pytest.importorskip('httpx')
    capx = pytest.importorskip('inspect_robots_capx')
    from colosseum_policy_server.backends.inspect_capx import InspectCapxBackend
    backend, meter = InspectCapxBackend({}), UsageMeter()
    assert backend.attach_usage(meter) is False
    backend.policy = capx.CapxPolicy(
        model='grok-test', wire='chat', base_url='https://relay.example/v1', api_key_env='XAI_API_KEY',
        env={'XAI_API_KEY': 'made-up'}, transport=httpx.MockTransport(lambda request: httpx.Response(200, json=CHAT)))
    assert backend.attach_usage(meter)
    backend.policy._client.complete([{'role': 'user', 'content': 'hello'}], [])
    backend.policy.close()
    assert meter.totals == dict(calls=1, **counts(36, 20, 64))
