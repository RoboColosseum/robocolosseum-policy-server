"""Per-session Bearer or x-api-key authentication for gateways, and OpenRouter routing."""
import json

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


class ApiKeyTransport(BearerTransport):
    """x-api-key instead of Bearer, for gateways that refuse Bearer (A*STAR AICP)."""

    def handle_request(self, request):
        request.headers.pop('Authorization', None)
        request.headers['x-api-key'] = self._api_key
        return self._inner.handle_request(request)


class OpenRouterTransport(httpx.BaseTransport):
    """Sends every OpenRouter request to one provider's own servers, with no fallback to another."""

    def __init__(self, provider, inner=None):
        self._route = {'only': [provider], 'allow_fallbacks': False, 'require_parameters': True}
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
