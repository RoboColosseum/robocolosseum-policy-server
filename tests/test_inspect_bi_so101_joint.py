"""Bimanual SO-ARM101 LLM joint control: two SO101 contracts side by side, left arm first."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('inspect_robots')
from inspect_robots.types import Action, ActionChunk

from colosseum_policy_server import colosseum_pb2 as pb
from colosseum_policy_server.backends.base import LocalModel
from colosseum_policy_server.backends.inspect_agent import InspectAgentBackend
from colosseum_policy_server.local_runtime import RuntimeConfig
from colosseum_policy_server.model_adapters.robots import llm_robot_contract

CONFIG = Path(__file__).parents[1] / 'configs/local-runtime-bi-so101.yaml.example'
LOW = [-120, -104, -98, -102, -180] * 2
HIGH = [120, 104, 98, 102, 180] * 2
STEP = [1, 1, 1, 1, 2] * 2


class Agent:
    def __init__(self):
        self.info = None
        self.actions = [[0.5, 0, 0, 0, 0, 43, 0, 0, 0, 0, -1, 60]]

    def bind(self, info):
        self.info = info

    def reset(self, scene):
        self.scene = scene

    def act(self, observation):
        self.observation = observation
        return ActionChunk(actions=tuple(Action(np.asarray(action)) for action in self.actions), control_hz=30)


def observation(step=0, joints=(0,) * 10, grippers=(40, 60)):
    value = pb.Observation(instruction='Hand the cup to the other arm', control_step=step)
    for key, data in {'joint_position': joints, 'gripper_position': grippers}.items():
        array = np.asarray(data, dtype=np.float32)
        value.state[key].CopyFrom(pb.Tensor(shape=array.shape, dtype=pb.FLOAT32, data=array.tobytes()))
    for name in ('head_image', 'left_image', 'right_image'):
        value.sensors.add(sensor_id=name, encoding=pb.RAW_RGB, width=2, height=2, data=bytes(12))
    return value


def model(**changes):
    fields = dict(name='gpt-6-2-astra', model_type='llm', url='https://api.yhlxj.ai/v1', revision='rig-v1',
                  endpoint='inprocess://inspect-agent', action_space='joint_position', action_dim=12,
                  control_hz=30, max_horizon=4, backend_options={'robot_type': 'bi_so101'})
    return LocalModel.from_mapping({**fields, **changes})


def options(tmp_path, **changes):
    return {'robot_type': 'bi_so101', 'joint_low': LOW, 'joint_high': HIGH, 'joint_max_step': STEP,
            'gripper_open_value': 1, 'robot_notes': 'Two calibrated SO-101 arms facing the table.',
            'log_dir': str(tmp_path), **changes}


def start(tmp_path, agent=None, item=None, **changes):
    backend = InspectAgentBackend(options(tmp_path, **changes), agent_factory=lambda **kwargs: agent or Agent())
    asyncio.run(backend.start_session(item or model(), {
        'run_id': 'run', 'robot_type': 'bi_so101', 'api_key': 'test-key'}))
    return backend


def test_contract_is_two_so101_arms_left_first():
    robot = llm_robot_contract('bi_so101')
    assert robot.action_dim == 12
    assert robot.gripper_indices == (5, 11)
    assert robot.joint_indices == (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
    assert robot.labels == (
        'left_shoulder_pan', 'left_shoulder_lift', 'left_elbow_flex', 'left_wrist_flex', 'left_wrist_roll',
        'left_gripper', 'right_shoulder_pan', 'right_shoulder_lift', 'right_elbow_flex', 'right_wrist_flex',
        'right_wrist_roll', 'right_gripper')
    assert (robot.binary_gripper, robot.gripper_high, robot.gripper_max_step) == (False, 100.0, 5.0)
    assert robot.state_unit == 'degrees+gripper_0_100'
    np.testing.assert_array_equal(robot.pack(np.arange(10), [40, 60]),
                                  [0, 1, 2, 3, 4, 40, 5, 6, 7, 8, 9, 60])


def test_joint_agent_uses_degree_and_gripper_contract(tmp_path):
    agent = Agent()
    backend = start(tmp_path, agent)

    np.testing.assert_allclose(backend._infer(observation()), agent.actions)
    space = agent.info.action_space
    assert agent.info.name == 'bi_so101'
    assert space.semantics.control_mode == 'joint_pos'
    assert space.semantics.gripper == 'continuous'
    assert space.semantics.dim_labels == llm_robot_contract('bi_so101').labels
    assert space.high[5] == space.high[11] == 100 and space.low[5] == space.low[11] == 0
    np.testing.assert_array_equal(space.high[[0, 6]], [120, 120])
    np.testing.assert_array_equal(space.semantics.max_step, [1, 1, 1, 1, 2, 5] * 2)
    assert agent.info.observation_space.state.fields[0].unit == 'degrees+gripper_0_100'
    assert [camera.name for camera in agent.info.observation_space.cameras] == [
        'head_image', 'left_image', 'right_image']
    assert 'Grippers: 0 closed, 100 open.' in agent.info.docs
    np.testing.assert_allclose(agent.observation.state['joint_pos'], [0] * 5 + [40] + [0] * 5 + [60])


def test_per_step_limit_covers_both_grippers(tmp_path):
    agent = Agent()
    backend = start(tmp_path, agent)
    agent.actions = [[0, 0, 0, 0, 0, 40, 0, 0, 0, 0, 0, 70]]
    with pytest.raises(ValueError, match='right_gripper.*limit=5'):
        backend._infer(observation())


def test_per_step_limit_covers_right_arm_joints(tmp_path):
    agent = Agent()
    backend = start(tmp_path, agent)
    agent.actions = [[0, 0, 0, 0, 0, 40, 0, 0, 3, 0, 0, 60]]
    with pytest.raises(ValueError, match='agent actions exceed per-step action limits.*right_elbow_flex'):
        backend._infer(observation())


def test_observed_state_outside_rig_bounds_is_rejected(tmp_path):
    backend = start(tmp_path)
    with pytest.raises(ValueError, match='right_shoulder_pan'):
        backend._infer(observation(joints=[0] * 5 + [130] + [0] * 4))


@pytest.mark.parametrize('changes,error', [
    ({'sensors': ['head_image', 'left_image']}, 'Bimanual SO101 requires head_image, left_image and right_image'),
    ({'gripper_open_value': 0}, 'bi_so101 requires gripper_open_value: 1'),
    ({'joint_low': [-1] * 5}, 'joint_low must contain 10 finite numbers'),
])
def test_rig_options_are_checked(tmp_path, changes, error):
    with pytest.raises(ValueError, match=error):
        start(tmp_path, **changes)


@pytest.mark.parametrize('changes,error', [
    ({'action_dim': 6}, '12-D joint_position'),
    ({'control_hz': 15}, 'control_hz: 30'),
])
def test_model_contract_is_checked(tmp_path, changes, error):
    with pytest.raises(ValueError, match=error):
        start(tmp_path, item=model(**changes))


def test_example_descriptors_match_router_registrations():
    config = RuntimeConfig.from_yaml(CONFIG)
    descriptors = {item.name: (item.model_type, item.url, item.revision, item.action_space, item.action_dim,
                               item.control_hz, item.max_horizon, item.backend_options['robot_type'])
                   for item in config.models.values()}
    assert descriptors == {
        'claude-fable-5-2': ('llm', 'https://api.yhlxj.ai', 'rig-v1', 'joint_position', 12, 30, 150, 'bi_so101'),
        'gpt-6-2-astra': ('llm', 'https://api.yhlxj.ai/v1', 'rig-v1', 'joint_position', 12, 30, 150, 'bi_so101'),
        'gpt-6-3-astra': ('llm', 'https://api.yhlxj.ai/v1', 'rig-v1', 'joint_position', 12, 30, 150, 'bi_so101'),
        'qwen4-35b-a3b': ('llm', 'https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1', 'rig-v1',
                          'joint_position', 12, 30, 150, 'bi_so101'),
        'kimi-k3.1-pro': ('llm', 'https://api.moonshot.ai/v1', 'rig-v1', 'joint_position', 12, 30, 150, 'bi_so101'),
        'deepseek-v4.1-flash-1017': ('llm', 'https://openrouter.ai/api/v1', 'rig-v1', 'joint_position', 12, 30, 150,
                                     'bi_so101'),
        'gemini-4-neon': ('llm', 'https://generativelanguage.googleapis.com/v1beta', '0', 'joint_position', 12,
                          30, 180, 'bi_so101'),
        'gemini-helium': ('llm', 'https://generativelanguage.googleapis.com/v1beta', '0', 'joint_position', 12,
                          30, 180, 'bi_so101'),
        'dream-1': ('vla', 'https://huggingface.co/dreamlabs/dream-1', '0' * 40, 'joint_position', 12, 30, 48,
                    'bi_so101'),
    }
    llm = config.backend_options['llm']
    assert llm['robot_type'] == 'bi_so101'
    assert llm['sensors'] == ['head_image', 'left_image', 'right_image']
    # The rig's limits and notes are the operator's to fill in.
    assert llm['joint_low'] is llm['joint_high'] is llm['joint_max_step'] is None
    assert llm['robot_notes'] == ''


async def test_example_routes_every_llm(tmp_path, fake_agy):
    pytest.importorskip('inspect_robots_agent')
    from colosseum_policy_server.backends.auto import AutoBackend
    config = RuntimeConfig.from_yaml(CONFIG)
    backend = AutoBackend({'llm': options(tmp_path)})
    llms = [item for item in config.models.values() if item.model_type == 'llm']
    assert {item.name for item in llms} == {'claude-fable-5-2', 'gpt-6-2-astra', 'gpt-6-3-astra', 'gemini-4-neon',
                                            'gemini-helium', 'qwen4-35b-a3b',
                                            'kimi-k3.1-pro', 'deepseek-v4.1-flash-1017'}
    for item in llms:
        # Qwen, Kimi and DeepSeek go through OpenRouter, which takes only an OpenRouter key.
        key = 'sk-or-test' if item.backend_options.get('llm_endpoint') == 'openrouter' else 'test'
        await backend.start_session(item, {'run_id': 'config', 'api_key': key, 'robot_type': 'bi_so101'})
        assert isinstance(backend.active, InspectAgentBackend)
        assert backend.active.robot.action_dim == 12
        assert backend.active.gripper_indices == [5, 11]
        await backend.end_session()


async def test_real_agent_moves_both_arms(tmp_path):
    pytest.importorskip('inspect_robots_agent')
    import httpx
    from inspect_robots_agent import LLMAgentPolicy

    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        arguments = {'targets': {'left_shoulder_pan': 3, 'right_gripper': 50}, 'note': 'Turn and open.'}
        return httpx.Response(200, json=dict(choices=[dict(message=dict(role='assistant', content=None, tool_calls=[
            dict(id='call1', type='function', function=dict(name='move_joints', arguments=json.dumps(arguments)))
        ]))]))

    def factory(**kwargs):
        return LLMAgentPolicy(**kwargs, transport=httpx.MockTransport(handler))

    item = replace(model(name='grok-4.7', url='https://api.x.ai/v1', revision='4.7'), max_horizon=10)
    backend = InspectAgentBackend(options(tmp_path), agent_factory=factory)
    await backend.start_session(item, {'run_id': 'run', 'robot_type': 'bi_so101', 'api_key': 'test'})
    actions = await backend.infer(item, observation())
    assert actions.shape[1] == 12 and len(actions) <= 10
    # Only the named values move, within their per-step limits, toward their targets.
    assert np.all(np.diff(np.r_[0, actions[:, 0]]) <= 1 + 1e-6) and actions[-1, 0] == pytest.approx(3)
    assert np.all(np.diff(np.r_[60, actions[:, 11]]) >= -5 - 1e-6) and actions[-1, 11] == pytest.approx(50)
    np.testing.assert_allclose(actions[:, [1, 2, 3, 4, 6, 7, 8, 9, 10]], 0)
    np.testing.assert_allclose(actions[:, 5], 40)
    tool = next(tool for tool in requests[0]['tools'] if tool['function']['name'] == 'move_joints')
    assert 'right_wrist_roll' in json.dumps(tool)
    await backend.end_session()


def test_capx_refuses_bi_so101():
    from colosseum_policy_server.backends.inspect_capx import InspectCapxBackend
    item = model(name='claude-fable-5-2-capx')
    with pytest.raises(ValueError, match='SO-101 and bimanual YAM joint contracts only'):
        asyncio.run(InspectCapxBackend({}).start_session(item, {'run_id': 'run', 'robot_type': 'bi_so101'}))
