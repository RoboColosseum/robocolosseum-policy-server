"""Per-session Bearer authentication for Anthropic-compatible gateways, OpenRouter routing, and
OpenAI reasoning summaries."""
import json
import re
import sys

import httpx


class BearerTransport(httpx.BaseTransport):
    def __init__(self, api_key, inner=None):
        self._api_key = api_key
        self._inner = inner if inner is not None else httpx.HTTPTransport()

    def handle_request(self, request):
        request.headers.pop('x-api-key', None)
        request.headers['Authorization'] = 'Bearer ' + self._api_key
        return self._inner.handle_request(request)

    def close(self):
        self._api_key = ''
        self._inner.close()


class OpenRouterTransport(httpx.BaseTransport):
    """Sends every OpenRouter request to one provider's own servers, with no fallback to another."""

    def __init__(self, provider, inner=None):
        self._route = {'only': [provider], 'allow_fallbacks': False, 'require_parameters': True} if provider else {'require_parameters': True}
        self._inner = inner if inner is not None else httpx.HTTPTransport()

    def handle_request(self, request):
        if request.method == 'POST':
            headers = request.headers.copy()
            headers.pop('content-length', None)
            request = httpx.Request('POST', request.url, headers=headers, extensions=request.extensions,
                                    content=json.dumps({**json.loads(request.read()), 'provider': self._route}))
        return self._inner.handle_request(request)

    def close(self):
        self._inner.close()


class ReasoningSummaryTransport(httpx.BaseTransport):
    """Asks OpenAI's Responses API for a readable reasoning summary on every call.

    Inspect's Responses client requests only the encrypted reasoning, which nobody can read. This
    adds reasoning.summary to each request body, so the reply's reasoning items carry the summary
    text and the wire capture records it (its request rows show the body as Inspect built it,
    without the summary field). OpenAI refuses summaries for an organization it has not verified:
    on that refusal the call is sent again as Inspect built it, and no later call of the session
    asks for one. The refusal stays in here, so it is not reported as a problem with the API key.
    """

    def __init__(self, summary='auto', inner=None):
        self._summary = summary
        self._inner = inner if inner is not None else httpx.HTTPTransport()

    def handle_request(self, request):
        if self._summary is None or request.method != 'POST' or not request.url.path.endswith('/responses'):
            return self._inner.handle_request(request)
        body = json.loads(request.read())
        body['reasoning'] = {**(body.get('reasoning') or {}), 'summary': self._summary}
        headers = request.headers.copy()
        headers.pop('content-length', None)
        response = self._inner.handle_request(httpx.Request(
            'POST', request.url, headers=headers, extensions=request.extensions, content=json.dumps(body)))
        if response.status_code == 400:
            response.read()  # kept by httpx, so the client can still read it
            # Not any "summary": an error about a replayed reasoning item names input[n].summary.
            if re.search(r'reasoning[. ]summar', response.text, re.IGNORECASE):
                response.close()
                self._summary = None
                print(f'[agent] OpenAI refused reasoning summaries ({response.text[:200]}); '
                      'this session continues without them', file=sys.stderr, flush=True)
                return self._inner.handle_request(request)
        return response

    def close(self):
        self._inner.close()
