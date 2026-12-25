"""The harnesses' SO-101 solver against LeRobot's (placo) kinematics of the same URDF."""
import subprocess
from pathlib import Path

import pytest

HARNESSES = Path(__file__).resolve().parents[1] / 'harnesses'
PYTHON = HARNESSES / '.venv-orah' / 'bin' / 'python'

CHECK = '''
import numpy as np
from lerobot.model.kinematics import RobotKinematics
from colosseum_harnesses.harnesses.so101_kinematics import ARM_JOINTS, SO101_URDF, So101ArmKinematics

low, high = np.radians([-110, -100, -97, -95, -157]), np.radians([110, 100, 97, 95, 163])
mine = So101ArmKinematics(low, high)
reference = RobotKinematics(str(SO101_URDF), 'gripper_frame_link', list(ARM_JOINTS))
rng = np.random.default_rng(0)
worst = max(float(np.abs(reference.forward_kinematics(q) - mine.matrix(np.radians(q))).max())
            for q in rng.uniform(np.degrees(low), np.degrees(high), (200, 5)))
assert worst < 1e-9, worst
misses = []
for q in rng.uniform(np.degrees(low) * 0.7, np.degrees(high) * 0.7, (100, 5)):
    position, orientation = mine.tool_pose(np.radians(q))
    solved = mine.solve(position, orientation, np.radians(q) + rng.normal(0, 0.3, 5))
    assert np.linalg.norm(mine.tool_pose(solved)[0] - position) < 0.005
    assert np.all(solved >= low) and np.all(solved <= high)
    misses.append(mine.orientation_error_deg)
assert np.percentile(misses, 95) < 1.0, np.percentile(misses, 95)
# Straight ahead with the wrist bent down: the tool points down (+z out of the gripper).
tool = mine.matrix(np.radians([0, -30, 30, 90, 0]))
assert tool[2, 2] < -0.99
try:
    mine.solve([1.0, 0.0, 0.1], None, np.zeros(5))
except ValueError as exc:
    assert 'cannot reach' in str(exc)
else:
    raise AssertionError('an unreachable position was solved')
print('ok')
'''


@pytest.mark.skipif(not PYTHON.exists(), reason='needs harnesses/.venv-orah (LeRobot) as the reference')
def test_so101_solver_matches_lerobot_and_inverts_its_poses():
    result = subprocess.run([str(PYTHON), '-c', CHECK], cwd=HARNESSES, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 and result.stdout.strip().endswith('ok'), result.stderr[-2000:]
