"""FLUX's official RoboLab protocol using three DROID camera views."""
from __future__ import annotations

import numpy as np
from PIL import Image

from .franka_vla import FrankaVLAAdapter, _finite_matrix, build_franka_evidence
from .observation import _rgb, _state


class FluxActionAdapter(FrankaVLAAdapter):
    def validate(self, model):
        if (model.backend_options.get('adapter') != 'flux_3_action'
                or model.action_space != 'joint_position' or model.action_dim != 8
                or model.control_hz != 15 or model.max_horizon != 32):
            raise ValueError('FLUX DROID requires joint_position, 8 dimensions, 15 Hz and 32 actions')

    def payload(self, model, observation):
        if not observation.instruction.strip():
            raise ValueError('observation instruction is empty')
        options = model.backend_options
        sensors = [options.get('wrist_sensor', 'head_image'),
                   options.get('left_sensor', 'left_image'),
                   options.get('right_sensor', 'right_image')]
        if any(not isinstance(s, str) or not s for s in sensors) or len(set(sensors)) != 3:
            raise ValueError('FLUX requires three distinct camera sensors')
        images = {image.sensor_id: image for image in observation.sensors}
        views = []
        for sensor in sensors:
            rgb = _rgb(images.get(sensor), sensor)
            if rgb.shape != (360, 640, 3):
                rgb = np.asarray(Image.fromarray(rgb).resize((640, 360), Image.Resampling.BILINEAR))
            views.append(np.ascontiguousarray(rgb))
        return {
            'observation/wrist_image_left': views[0],
            'observation/exterior_image_1_left': views[1],
            'observation/exterior_image_2_left': views[2],
            'observation/joint_position': _state(observation, 'joint_position', (7,)),
            'observation/gripper_position': _state(observation, 'gripper_position', (1,)),
            'prompt': observation.instruction,
        }

    async def infer(self, model, observation):
        self.recording_evidence = None
        self.validate(model)
        greeting, response = await self._websocket(model.endpoint, self.payload(model, observation))
        if 'error' in response:
            raise ValueError('FLUX service reported an inference error')
        actions = _finite_matrix(response.get('action'), 8)
        if actions.shape != (32, 8):
            raise ValueError('FLUX service must return a 32 x 8 action chunk')
        if not response.get('native_recording_error'):
            extra = {}
            if 'native_recording' in response:
                extra['native_recording'] = response['native_recording']
            self.recording_evidence = build_franka_evidence(
                'flux_3_action',
                observation.control_step,
                actions,
                raw=response,
                greeting=greeting,
                extra_metadata=extra,
            )
        return actions
