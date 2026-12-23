"""Persistent loopback WebSocket lifecycle for Franka G05 inference services."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from urllib.parse import urlsplit

from .franka_vla import FrankaVLAAdapter
from ..numpy_wire import _msgpack_default, _msgpack_object


class FrankaG05Adapter(FrankaVLAAdapter):
    def __init__(self, options: Mapping[str, object]) -> None:
        merged = {
            'external_sensor': 'left_image',
            'wrist_sensor': 'head_image',
            **dict(options),
        }
        super().__init__(merged)
        self.socket = None
        self.model = None
        self.greeting: dict[str, object] = {}

    def validate(self, model) -> None:
        if (model.backend_options.get('adapter') not in {'g05_site', 'g05'} or
                (model.action_space, model.action_dim, model.control_hz, model.max_horizon) !=
                ('joint_position', 8, 15, 1)):
            raise ValueError('G05 Franka contract mismatch')
        endpoint = urlsplit(model.endpoint)
        if (endpoint.scheme != 'ws'
                or endpoint.hostname not in ('127.0.0.1', 'localhost', '::1')
                or endpoint.port is None):
            raise ValueError('G05 Franka endpoint must be a loopback WebSocket')

    async def start_session(self, model, request) -> None:
        await super().start_session(model, request)
        if self.model is not None:
            raise RuntimeError('Previous G05 session has not closed')
        self.model = model

    async def infer(self, model, observation):
        if model != self.model or self.model is None:
            raise RuntimeError('G05 session is not prepared')
        native = replace(model, backend_options={**model.backend_options, 'adapter': 'g05'})
        try:
            return await super().infer(native, observation)
        except BaseException:
            await self.end_session()
            raise

    async def _websocket(self, endpoint: str, payload: Mapping[str, object], *, validate_metadata=None):
        try:
            import msgpack
            from websockets.asyncio.client import connect
        except ImportError as exc:
            raise RuntimeError('install colosseum-policy-server[droid] for WebSocket adapters') from exc

        def unpack(raw):
            return msgpack.unpackb(raw, object_hook=_msgpack_object, raw=False, strict_map_key=False)

        if self.socket is None:
            self.socket = await connect(
                endpoint, proxy=None, compression=None,
                max_size=None, open_timeout=30, close_timeout=5,
            )
            greeting = unpack(await asyncio.wait_for(self.socket.recv(), 30))
            if not isinstance(greeting, Mapping):
                raise ValueError('G05 greeting must be a mapping')
            if validate_metadata is not None:
                validate_metadata(greeting)
            self.greeting = dict(greeting)
        await self.socket.send(msgpack.packb(dict(payload), default=_msgpack_default))
        raw = unpack(await asyncio.wait_for(self.socket.recv(), 240))
        if not isinstance(raw, Mapping):
            raise ValueError('G05 response must be a mapping')
        return self.greeting, dict(raw)

    async def end_session(self) -> None:
        socket, self.socket, self.model = self.socket, None, None
        self.greeting = {}
        if socket is not None:
            await socket.close()
