"""uni-robot-agent on the SO-101 contract, end to end through Claude Code (scripted model).

The YAM runs are in test_harness_end_to_end.py; these drive one SO-101 arm (five joints in
LeRobot degrees, gripper 0..100) through the same backend, worker and sandboxed session.
"""
import json
import re
import shutil
import sys

import numpy as np
import pytest

from test_harness_end_to_end import (  # noqa: F401 - scripted is a fixture
    ROOT, SO101_HIGH, SO101_LOW, SO101_START, UNI_TOOL, drive_so101, environment, message, scripted,
)

pytestmark = pytest.mark.skipif(shutil.which('bwrap') is None, reason='uni-robot-agent runs under bubblewrap')


def kinematics():
    sys.path.insert(0, str(ROOT / 'harnesses'))
    from colosseum_harnesses.harnesses.so101_kinematics import So101ArmKinematics
    return So101ArmKinematics(np.radians(SO101_LOW), np.radians(SO101_HIGH))


def texts(body):
    return re.findall(r'"text":\s*"((?:[^"\\]|\\.)*)"', json.dumps(body['messages']))


def arm_pose(body):
    """The SO-101 arm's last measured pose [x, y, z, roll, pitch, yaw] the model was shown."""
    found = []
    for text in texts(body):
        found += re.findall(r'\\"arm\\":\{[^{}]*?\\"pose\\":\[([^\]]*)\]', text)
    return [float(v) for v in found[-1].split(',')]


def scripted_moves(calls):
    """A respond() that calls ``calls(pose, turn)`` -> (tool, arguments) on each robot-tool turn."""
    bodies = []

    def respond(body):
        tools = {tool.get('name') for tool in body.get('tools', [])}
        if UNI_TOOL + 'finish' not in tools:  # Claude Code's own helper requests
            return message(body, [{'type': 'text', 'text': 'ok'}], 'end_turn')
        bodies.append(body)
        name, arguments = calls(arm_pose(body), len(bodies))
        block = {'type': 'tool_use', 'id': f'toolu_{len(bodies)}', 'name': UNI_TOOL + name, 'input': arguments}
        return message(body, [{'type': 'text', 'text': f'Calling {name}.'}, block], 'tool_use')

    return respond, bodies


def check_rows(plans):
    """Every emitted row is on the SO-101 contract and within the rig's per-step limits."""
    rows = np.concatenate([np.asarray(SO101_START)[None], *[p for p in plans if len(p)]])
    assert rows.shape[1] == 6
    assert np.all(rows[:, :5] >= np.asarray(SO101_LOW) - 1e-6) and np.all(rows[:, :5] <= np.asarray(SO101_HIGH) + 1e-6)
    assert np.all(rows[:, 5] >= 0) and np.all(rows[:, 5] <= 100)
    steps = np.abs(np.diff(rows, axis=0))
    assert steps[:, :5].max() <= 3.0 + 1e-6 and steps[:, 5].max() <= 5.0 + 1e-6
    return rows


def test_uni_agent_moves_one_so101_arm_and_finishes(scripted, tmp_path):
    python = environment('uni')
    poses = []

    def calls(pose, turn):
        poses.append(pose)
        if turn == 1:
            # Up 4 cm with the same orientation, and close the gripper halfway.
            return 'move', {'targets': [{'arm': 'arm', 'pose': [pose[0], pose[1], pose[2] + 0.04, *pose[3:]],
                                         'gripper': 0.25}]}
        return 'finish', {'summary': 'raised', 'status': 'success'}

    respond, bodies = scripted_moves(calls)
    server = scripted(respond)
    record, plans = drive_so101('uni_agent', python, server, tmp_path)
    assert record['stop_reason'] == 'done', record
    rows = check_rows(plans)
    # The model sees one arm named "arm" in metres in the SO-101's base frame.
    before, after = poses
    assert before[:3] == pytest.approx(list(kinematics().tool_pose(np.radians(SO101_START[:5]))[0]), abs=2e-3)
    assert after[2] - before[2] == pytest.approx(0.04, abs=0.01)
    # The degrees sent to the Client put the tool there (forward kinematics of the last row).
    reached, _ = kinematics().tool_pose(np.radians(rows[-1, :5]))
    assert reached[2] - before[2] == pytest.approx(0.04, abs=0.01)
    assert reached[:2] == pytest.approx(before[:2], abs=0.01)
    # Opening 0.25 is 25 on the SO-101's 0..100 gripper, reached at no more than 5 per step.
    assert rows[-1, 5] == pytest.approx(25.0, abs=1.0)
    # The session was told what this arm is.
    system = json.dumps(bodies[0].get('system', ''))
    assert 'five-joint SO-101' in system and 'vertical plane' in system
    assert record['transcript']['environment_steps'] >= 1


def test_uni_agent_reports_unreachable_poses_and_orientation_misses_on_so101(scripted, tmp_path):
    python = environment('uni')

    def calls(pose, turn):
        if turn == 1:  # 0.8 m out: beyond the SO-101's reach
            return 'move', {'targets': [{'arm': 'arm', 'pose': [0.8, 0.0, pose[2], *pose[3:]]}]}
        if turn == 2:  # 8 cm to the left with the same orientation: the gripper must turn with the base
            return 'move', {'targets': [{'arm': 'arm', 'pose': [pose[0], pose[1] + 0.08, pose[2], *pose[3:]]}]}
        return 'finish', {'summary': 'cannot reach it', 'status': 'give_up'}

    respond, bodies = scripted_moves(calls)
    server = scripted(respond)
    record, plans = drive_so101('uni_agent', python, server, tmp_path)
    assert record['stop_reason'] == 'give_up', record
    after_unreachable, after_sideways = ' '.join(texts(bodies[1])), ' '.join(texts(bodies[2]))
    # uni-robot-agent walks toward the target in 4 cm steps; at the edge of the arm's reach the
    # next step is refused (no solution, or one that would flip the arm), and the model is told.
    assert 'planning_rejected' in after_unreachable and '\\"pose_reached\\":false' in after_unreachable
    assert 'ik_failed' in after_unreachable or 'joint_jump_rejected' in after_unreachable
    assert 'orientation_note' in after_sideways
    rows = check_rows(plans)
    # The sideways move turned the base left (negative pan) and carried the tool 8 cm left.
    assert rows[-1, 0] < SO101_START[0] - 5.0
    reached, _ = kinematics().tool_pose(np.radians(rows[-1, :5]))
    assert reached[1] == pytest.approx(0.08, abs=0.03)
    assert reached[0] < 0.8
