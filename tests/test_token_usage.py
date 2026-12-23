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
    seen, status = [], 200
    backend, meter = InspectCapxBackend({}), UsageMeter(lambda code, reply: seen.append(code))
    assert backend.attach_usage(meter) is False
    backend.policy = capx.CapxPolicy(
        model='grok-test', wire='chat', base_url='https://relay.example/v1', api_key_env='XAI_API_KEY',
        env={'XAI_API_KEY': 'made-up'}, transport=httpx.MockTransport(lambda request: httpx.Response(status, json=CHAT)))
    assert backend.attach_usage(meter)
    backend.policy._client.complete([{'role': 'user', 'content': 'hello'}], [])
    status = 402
    with pytest.raises(RuntimeError):
        backend.policy._client.complete([{'role': 'user', 'content': 'hello'}], [])
    backend.policy.close()
    assert meter.totals == dict(calls=1, **counts(36, 20, 64)) and seen == [402]


def refusing(replies, kind='chat', **options):
    """A real pinned client whose provider gives these replies, and what the meter reported."""
    httpx = pytest.importorskip('httpx')
    llm = pytest.importorskip('inspect_robots_agent._llm')
    from inspect_robots_agent._anthropic import AnthropicClient
    from inspect_robots_agent._responses import ResponsesClient
    factory = {'responses': ResponsesClient, 'messages': AnthropicClient}.get(kind, llm.ChatClient)
    client = factory(llm.Provider(base_url='https://relay.example/v1', api_key='made-up', model='test'),
                     backoff_s=0, transport=httpx.MockTransport(lambda request: replies.pop(0)), **options)
    seen = []
    meter = UsageMeter(lambda status, reply: seen.append((status, reply)))
    assert meter.attach(client)
    return httpx, client, meter, seen


@pytest.mark.parametrize('kind, answer', [('chat', CHAT), ('responses', RESPONSES), ('messages', MESSAGES)])
def test_refusals_are_reported_once_and_retries_go_on(kind, answer):
    replies = []
    httpx, client, meter, seen = refusing(replies, kind)
    limited = {'error': {'type': 'rate_limit_error', 'code': 'slow_down', 'message': 'a'}}
    replies += [httpx.Response(429, json=limited), httpx.Response(429, json=limited), httpx.Response(200, json=answer)]
    client.complete([{'role': 'user', 'content': 'hello'}], [])
    assert replies == [] and seen == [(429, limited)] and meter.totals['calls'] == 1
    denied = {'error': {'type': 'authentication_error', 'message': 'expired'}}
    replies.append(httpx.Response(401, json=denied))
    with pytest.raises(RuntimeError, match='expired'):  # the client still reads the body
        client.complete([{'role': 'user', 'content': 'hello'}], [])
    assert seen[1:] == [(401, denied)]


def test_which_refusals_are_reported():
    httpx = pytest.importorskip('httpx')
    seen = []
    meter = UsageMeter(lambda status, reply: seen.append((status, reply)))

    def send(status, **body):
        meter._record(httpx.Response(status, **body))
    for status in (400, 401, 402, 403, 404, 429, 500, 529):
        send(status, text='<html>')
    assert seen == [(status, None) for status in (400, 401, 402, 403, 429)]
    seen.clear()
    quota, rate = ({'error': {'code': code}} for code in ('insufficient_quota', 'rate_limit_exceeded'))
    gemini = [{'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED'}}]
    xai = {'code': 'no-credit', 'error': 'text'}
    for body in (quota, rate, quota, gemini, gemini, xai):
        send(429, json=body)
    assert [reply for _, reply in seen] == [quota, rate, gemini, xai]
    for number in range(50):
        send(429, json={'error': {'code': f'unique-{number}'}})
    assert len(seen) < 10


def test_a_failing_report_does_not_reach_the_model_call():
    httpx = pytest.importorskip('httpx')
    UsageMeter(lambda status, reply: 1 / 0)._record(httpx.Response(401, json={}))
    UsageMeter()._record(httpx.Response(401, json={}))


def test_streamed_replies_stay_readable():
    httpx = pytest.importorskip('httpx')
    pulled = []

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            for part in (b'data: 1\n', b'data: 2\n'):
                pulled.append(part)
                yield part
    replies = [httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=Stream()),
               httpx.Response(429, stream=Stream())]
    seen = []
    with httpx.Client(transport=httpx.MockTransport(lambda request: replies.pop(0))) as http:
        assert UsageMeter(lambda *args: seen.append(args)).attach(SimpleNamespace(_http=http))
        with http.stream('POST', 'https://relay.example/v1/chat/completions') as response:
            assert pulled == []  # not held back by the hook
            assert list(response.iter_lines()) == ['data: 1', 'data: 2']
        with http.stream('POST', 'https://relay.example/v1/chat/completions') as response:
            assert list(response.iter_lines()) == ['data: 1', 'data: 2']
    assert seen == [(429, None)]


def reported(*answers):
    httpx = pytest.importorskip('httpx')
    seen = []
    meter = UsageMeter(lambda status, reply: seen.append(reply))
    for status, body in answers:
        meter._record(httpx.Response(status, json=body))
    return seen


def google(message):
    return 429, [{'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED', 'message': message}}]


def anthropic(message):
    return 400, {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': message}}


def xai(message):
    return 429, {'code': 'exhausted', 'error': message}


@pytest.mark.parametrize('provider, harmless, empty', [
    (google, 'Quota exceeded, retry later', 'Your prepayment credits are depleted.'),
    (anthropic, 'messages: text content blocks must be non-empty', 'Your credit balance is too low to access the API.'),
    (xai, 'Too many requests', 'Your team has used all available credits')])
def test_an_empty_account_is_reported_after_a_harmless_error_with_the_same_code(provider, harmless, empty):
    answers = [provider(harmless), provider(harmless), provider(empty), provider(empty)]
    assert reported(*answers) == [answers[0][1], answers[2][1]]


@pytest.mark.parametrize('provider', [google, anthropic, xai])
def test_numbers_and_request_ids_do_not_make_a_refusal_new(provider):
    answers = [provider(f'Rate limit reached: used {n}00, retry in {n}.5s (request req_{n}abc{n}).')
               for n in range(1, 30)]
    answers.append(provider('rate LIMIT  reached: used 7, retry in 1s (request req_0).'))
    assert reported(*answers) == [answers[0][1]]


def test_only_the_start_of_a_message_is_compared_and_odd_messages_are_accepted():
    same = 'word ' * 60
    assert len(reported(xai(same + 'one'), xai(same + 'two'))) == 1
    odd = [{'error': {'code': 'a', 'message': value}} for value in (None, 7, ['x'], {})]
    assert reported(*((429, body) for body in odd)) == odd[:1]
    assert len(reported((429, {'message': 'one'}), (429, {'message': 'two'}))) == 2
    assert len(reported(*(xai('unique ' + chr(97 + n) * 5) for n in range(20)))) == 10
