"""AMP1 basic on the SO-101 contract, end to end: this server's backend, the worker in AMP's
environment, the adapter's SO-101 declaration and AMP itself, against a scripted Messages API.

Runs only when AMP's environment exists (``harnesses/scripts/setup_amp_env.sh``) and bubblewrap
is installed. No API key or network is used.
"""

import json
import re
import shutil
import sys

import numpy as np
import pytest
from test_harness_end_to_end import (  # noqa: F401 - scripted is a fixture
    ROOT,
    SO101_HIGH,
    SO101_LOW,
    SO101_START,
    drive_so101,
    environment,
    message,
    scripted,
)

pytestmark = pytest.mark.skipif(shutil.which('bwrap') is None, reason="AMP1 runs the model's code under bubblewrap")


def so101_kinematics():
    sys.path.insert(0, str(ROOT / 'harnesses'))
    try:
        from colosseum_harnesses.harnesses.so101_kinematics import So101ArmKinematics
    finally:
        sys.path.pop(0)
    return So101ArmKinematics(np.radians(SO101_LOW), np.radians(SO101_HIGH))


def code_turns(script):
    """A respond() that plays ``script`` (tool name, arguments), then ends its turn."""
    turns = []

    def respond(body):
        turns.append(body)
        if len(turns) > len(script):
            return message(body, [{'type': 'text', 'text': 'Done.'}], 'end_turn')
        name, arguments = script[len(turns) - 1]
        block = {'type': 'tool_use', 'id': f'toolu_{len(turns)}', 'name': name, 'input': arguments}
        return message(body, [{'type': 'text', 'text': f'Calling {name}.'}, block], 'tool_use')

    return respond, turns


def results(turns, marker):
    text = json.dumps([t['messages'] for t in turns]).replace('\\"', '"')
    return [json.loads(m) for m in re.findall(marker + r' (\{.*?\})', text)]


def test_amp1_basic_on_so101_moves_the_tool_works_the_gripper_and_finishes(scripted, tmp_path):
    python = environment('amp')
    move = ('python', {'code': (
        "import json\n"
        "obs = ep.observe()\n"
        "before = list(obs['robot']['tcp_pose'])\n"
        "target = before[:]; target[0] += 0.03; target[2] += 0.03\n"  # forward and up, in the arm's plane
        "ep.move_to(target, 2.0)\n"
        "ep.gripper(True, 1.0)\n"
        "ep.gripper(False, 1.0)\n"
        "after = list(ep.observe()['robot']['tcp_pose'])\n"
        "emb = obs['embodiment']\n"
        "print('MOVED', json.dumps({'before': before, 'after': after, 'name': emb['name'],\n"
        "                           'joints': emb['arms'][0]['joints'],\n"
        "                           'cameras': [c['name'] for c in emb['cameras']]}))\n")})
    respond, turns = code_turns([move, ('finish_episode', {'reason': 'the gripper moved forward and up'})])
    server = scripted(respond)
    record, plans = drive_so101('amp1_basic', python, server, tmp_path, steps=2000,
                                instruction='Move the gripper forward and up a little')
    assert record['stop_reason'] == 'done', record
    assert record['stop_detail'] == 'AMP1 called finish_episode: the gripper moved forward and up'
    # The model was told about the arm's five joints.
    assert 'one SO-101 arm' in json.dumps(turns[0])
    (moved,) = results(turns, 'MOVED')
    assert moved['name'] == 'so101_follower'
    assert moved['joints'] == ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
    assert moved['cameras'] == ['overview', 'wrist']
    delta = np.subtract(moved['after'][:3], moved['before'][:3])
    np.testing.assert_allclose(delta, [0.03, 0.0, 0.03], atol=0.01)

    # The rows the Client received: 6 values, degrees and gripper 0..100, inside the rig's limits
    # and steps; the gripper closed, then opened again.
    rows = np.concatenate([np.asarray(p) for p in plans if len(p)])
    assert rows.shape[1] == 6
    assert (rows[:, :5] >= np.asarray(SO101_LOW) - 1e-6).all() and (rows[:, :5] <= np.asarray(SO101_HIGH) + 1e-6).all()
    previous = np.vstack([SO101_START, rows[:-1]])
    steps = np.abs(rows - previous)
    assert steps[:, :5].max() <= 3.0 + 1e-6 and steps[:, 5].max() <= 5.0 + 1e-6
    gripper = rows[:, 5]
    closed_at = int(np.argmin(gripper))
    assert gripper[closed_at] < 5.0 and gripper[closed_at:].max() > 95.0
    # The tool really went 3 cm forward and 3 cm up, by the arm's own kinematics.
    kinematics = so101_kinematics()
    start, _ = kinematics.tool_pose(np.radians(SO101_START[:5]))
    end, _ = kinematics.tool_pose(np.radians(rows[-1, :5]))
    np.testing.assert_allclose(end - start, [0.03, 0.0, 0.03], atol=0.01)


def test_amp1_basic_on_so101_refuses_poses_out_of_reach_and_says_why(scripted, tmp_path):
    python = environment('amp')
    reach = ('python', {'code': (
        "import json\n"
        "tcp = list(ep.observe()['robot']['tcp_pose'])\n"
        "far = tcp[:]; far[0] = 0.80\n"
        "side = tcp[:]; side[1] += 0.05\n"  # sideways, keeping the start pose's forward tilt
        "for name, target in (('far', far), ('side', side)):\n"
        "    try:\n"
        "        ep.move_to(target, 3.0)\n"
        "        print('REACHED', json.dumps({'name': name}))\n"
        "    except rh.HarnessError as e:\n"
        "        print('REFUSED', json.dumps({'name': name, 'message': e.message}))\n")})
    respond, turns = code_turns([reach, ('finish_episode', {'reason': 'the target is out of reach'})])
    server = scripted(respond)
    record, plans = drive_so101('amp1_basic', python, server, tmp_path, steps=2000)
    assert record['stop_reason'] == 'done', record
    assert not results(turns, 'REACHED')
    refused = {r['name']: r['message'] for r in results(turns, 'REFUSED')}
    # Out of reach, and an orientation five joints cannot keep: both refused, with the reason.
    assert 'unreachable' in refused['far'], refused
    assert re.search(r'unreachable at steps .*deg', refused['side']), refused
    # Nothing moved toward the target: every row stays near the start.
    rows = np.concatenate([np.asarray(p) for p in plans if len(p)])
    assert np.abs(rows[:, :5] - np.asarray(SO101_START[:5])).max() < 1.0
