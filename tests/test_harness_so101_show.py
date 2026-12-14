"""Show-Harness on the SO-101 contract end to end (single-arm mode), against a scripted
Messages API: the backend, the worker in ``.venv-show``, the adapter and Show-Harness.

Runs only when the Show-Harness environment exists (``harnesses/scripts/setup_show_env.sh``).
"""

import json
import sys
from pathlib import Path

import numpy as np

from test_harness_end_to_end import (  # noqa: F401 - scripted is a fixture
    SO101_HIGH,
    SO101_LOW,
    drive_so101,
    environment,
    message,
    scripted,
)

HARNESSES = Path(__file__).resolve().parents[1] / 'harnesses'
STAGE = {'id': 'reach_cube', 'target': 'red cube', 'affordance': 'cube top', 'motion': 'approach',
         'description': 'move over the cube', 'completion': 'gripper above the cube'}


def tool_positions(rows):
    """Tool-point positions (m, base frame) of 6-value SO-101 rows in degrees."""
    sys.path.insert(0, str(HARNESSES))
    try:
        from colosseum_harnesses.harnesses.so101_kinematics import So101ArmKinematics
    finally:
        sys.path.remove(str(HARNESSES))
    arm = So101ArmKinematics(np.radians(SO101_LOW), np.radians(SO101_HIGH))
    return np.array([arm.tool_pose(np.radians(row[:5]))[0] for row in rows])


def single_arm_model(moves, roles):
    def respond(body):
        text = json.dumps(body['messages'])
        if 'ROLE: SubgoalPlanner' in text:
            roles.append('plan')
            reply = json.dumps({'subgoals': [STAGE]})
        else:
            roles.append('move')
            reply = 'Looking at the views.\nFINAL: ' + (moves.pop(0) if moves else 'DONE')
        return message(body, [{'type': 'text', 'text': reply}], 'end_turn')

    return respond


def test_show_harness_moves_the_so101_by_its_motion_words_and_finishes(scripted, tmp_path):
    python = environment('show')
    moves = ['MV_LEFT', 'MV_FWD', 'MV_DOWN', 'GRASP', 'RELEASE', 'DONE']
    roles = []
    server = scripted(single_arm_model(moves, roles))
    record, plans = drive_so101('show_harness', python, server, tmp_path, instruction='Touch the red cube')
    assert record['stop_reason'] == 'done', record
    assert record['stop_detail'] == 'plan complete: the model marked the last stage done'
    assert roles[0] == 'plan' and roles.count('move') == 6
    assert all(r['key'] == 'client-key' for r in server.requests)
    assert server.requests[0]['body']['model'] == 'anthropic/claude-fable-5-2'

    rows = np.concatenate(plans[:-1])
    # Every row within the rig's bounds and step limits: the adapter needed no limiting.
    assert np.all(rows[:, :5] >= np.asarray(SO101_LOW) - 1e-6) and np.all(rows[:, :5] <= np.asarray(SO101_HIGH) + 1e-6)
    assert np.all((rows[:, 5] >= 0) & (rows[:, 5] <= 100))
    steps = np.abs(np.diff(rows, axis=0))
    assert steps[:, :5].max() <= 3.0 + 1e-6 and steps[:, 5].max() <= 5.0 + 1e-6
    assert record['rate_limited_rows'] == 0

    # The start pose first (Show-Harness's begin move), the gripper opening on the way.
    np.testing.assert_allclose(plans[0][-1], [0.0, -25.0, 15.0, 85.0, 0.0, 100.0], atol=1e-3)
    # Each motion word moved the tool 2 cm along its base-frame direction (overview camera
    # facing the robot: MV_LEFT is the robot's right, -y; MV_FWD away from the base, +x).
    rests = tool_positions([plan[-1] for plan in plans[:-1]])
    moved = [b - a for a, b in zip(rests, rests[1:]) if np.linalg.norm(b - a) > 0.005]
    assert len(moved) == 3, moved
    for delta, axis in zip(moved, ([0, -1, 0], [1, 0, 0], [0, 0, -1])):
        assert np.dot(delta, axis) > 0.015 and np.linalg.norm(delta - np.dot(delta, axis) * np.asarray(axis)) < 0.005
    # GRASP closed the gripper and RELEASE opened it again, each at the allowed rate.
    grip = rows[:, 5]
    assert grip.min() == 0.0 and grip[-1] == 100.0
    assert record['transcript']['run']['success'] is True


def test_show_harness_on_so101_gives_up_when_the_call_budget_runs_out(scripted, tmp_path):
    python = environment('show')
    roles = []
    server = scripted(single_arm_model(['MV_UP'] * 20, roles))
    record, _ = drive_so101('show_harness', python, server, tmp_path, max_llm_calls=3)
    assert record['stop_reason'] == 'give_up'
    assert record['stop_detail'] == 'LLM call budget exhausted'
    assert roles == ['plan', 'move', 'move']
