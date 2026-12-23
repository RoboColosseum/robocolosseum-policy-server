"""Franka LingBot VLA v2 loopback WebSocket adapter."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from urllib.parse import urlsplit

import numpy as np

from .franka_vla import _nonempty, build_franka_evidence
from .observation import _rgb, _state
from ..numpy_wire import _msgpack_default, _msgpack_object

EXPECTED_METADATA = {
    'action_space': 'joint_position',
    'action_dim': 8,
    'control_hz': 15,
    'max_horizon': 25,
    'native_control_hz': 30,
    'native_horizon': 50,
    'temporal_stride': 2,
    'gripper_postprocess': 'clip_0_1',
    'mapping_indices': [0, 1, 2, 3, 4, 5, 6, 28],
}


class FrankaLingBotAdapter:
    supported_robot_types = ('franka',)

    def __init__(self, options: Mapping[str, object]) -> None:
        options = dict(options)
        self.external_sensor = _nonempty(options.get('external_sensor', 'left_image'), 'external_sensor')
        self.wrist_sensor = _nonempty(options.get('wrist_sensor', 'head_image'), 'wrist_sensor')
        if self.external_sensor == self.wrist_sensor:
            raise ValueError('external_sensor and wrist_sensor must differ')
        self.recording_evidence = None

    def validate(self, model) -> None:
        if (model.backend_options.get('adapter') != 'lingbot_vla_v2' or
                (model.action_space, model.action_dim, model.control_hz, model.max_horizon) !=
                ('joint_position', 8, 15, 25)):
            raise ValueError('LingBot Franka action contract mismatch')
        endpoint = urlsplit(model.endpoint)
        if (endpoint.scheme != 'ws' or endpoint.hostname not in ('127.0.0.1', 'localhost', '::1')
                or endpoint.port is None or endpoint.username or endpoint.password):
            raise ValueError('LingBot endpoint must be a loopback WebSocket')

    async def infer(self, model, observation):
        self.recording_evidence = None
        self.validate(model)
        if not observation.instruction.strip():
            raise ValueError('observation instruction is empty')
        images = {image.sensor_id: image for image in observation.sensors}
        payload = {
            'external_image': _rgb(images.get(self.external_sensor), self.external_sensor),
            'wrist_image': _rgb(images.get(self.wrist_sensor), self.wrist_sensor),
            'state': np.concatenate((
                _state(observation, 'joint_position', (7,)),
                _state(observation, 'gripper_position', (1,)),
            )).astype(np.float32),
            'prompt': observation.instruction,
        }
        greeting, response = await self._websocket(model.endpoint, payload)
        expected = dict(EXPECTED_METADATA)
        if model.revision:
            expected['revision'] = model.revision
        runtime_profile = model.backend_options.get('runtime_profile')
        if runtime_profile:
            expected['runtime_profile'] = runtime_profile
        if not isinstance(greeting, Mapping) or any(greeting.get(k) != v for k, v in expected.items()):
            raise ValueError('LingBot service metadata mismatch')
        if not isinstance(response, Mapping) or 'error' in response or 'actions' not in response:
            raise ValueError('LingBot service did not return actions')
        actions = np.asarray(response['actions'], dtype=np.float32)
        if actions.ndim != 2 or not 1 <= len(actions) <= 25 or actions.shape[1] != 8 or not np.isfinite(actions).all():
            raise ValueError('LingBot actions must be finite (1..25,8)')
        if np.any((actions[:, 7] < 0) | (actions[:, 7] > 1)):
            raise ValueError('LingBot gripper actions must be in [0,1]')
        self.recording_evidence = build_franka_evidence(
            'lingbot_vla_v2', observation.control_step, actions, raw=response, greeting=greeting)
        return actions

    async def _websocket(self, endpoint: str, payload: Mapping[str, object]):
        try:
            import msgpack
            from websockets.asyncio.client import connect
        except ImportError as exc:
            raise RuntimeError('install colosseum-policy-server[droid] for WebSocket adapters') from exc
        async with connect(endpoint, proxy=None, compression=None, max_size=32 * 1024 * 1024,
                           open_timeout=30, close_timeout=5) as socket:
            greeting = self._unpack(await asyncio.wait_for(socket.recv(), 30), msgpack)
            await socket.send(msgpack.packb(payload, default=_msgpack_default))
            response = self._unpack(await asyncio.wait_for(socket.recv(), 180), msgpack)
        return greeting, response

    @staticmethod
    def _unpack(value, msgpack_mod):
        if not isinstance(value, bytes):
            raise ValueError('LingBot requires binary MessagePack')
        return msgpack_mod.unpackb(value, object_hook=_msgpack_object, raw=False, strict_map_key=False)
