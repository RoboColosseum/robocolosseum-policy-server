"""The RoboColosseum YAM and SO-101 contracts, as Inspect Robots embodiment descriptions.

SO-101 (``robot: so101``, for ORAH): 6 values, the five LeRobot calibrated
joints in degrees then the gripper 0 closed .. 100 open, labelled
``shoulder_pan`` .. ``gripper``; the Client's ``head_image`` and ``left_image``
as ``overview`` and ``wrist``. What follows describes YAM.

The adapters were written against harness-bench's YAM embodiment (the Inspect
Robots YAM plugin cut down to the benchmark's contract). This module gives
them the same view of a RoboColosseum YAM Client:

* actions and ``state["joint_pos"]``: 14 values, left joints 1-6 (radians),
  left gripper, right joints 1-6, right gripper; grippers 0 closed .. 1 open,
  absolute joint positions at 30 Hz. RoboColosseum's YAM contract has the same
  order, units and labels (``left_joint1`` .. ``left_gripper``, ``right_...``).
  The grippers in ``joint_pos`` are the measured openings, as harness-bench's
  embodiment reports them.
* images: RoboColosseum's ``head_image``, ``left_image`` and ``right_image`` under
  harness-bench's names ``top_cam``, ``left_cam`` and ``right_cam``.
* no depth, intrinsics or camera poses (harness-bench's "contract" tier minus
  the head depth, which none of the three ported harnesses reads).

It imports Inspect Robots, so it runs in a harness environment, not in the
Policy Server's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: RoboColosseum sensor id -> the camera name the YAM adapters read.
CAMERA_NAMES: dict[str, str] = {"head_image": "top_cam", "left_image": "left_cam", "right_image": "right_cam"}
CONTROL_MODE = "joint_pos"
#: Robot -> (embodiment name, joint_pos unit).
ROBOTS: dict[str, tuple[str, str]] = {
    "yam": ("yam_colosseum", "rad+normalized"),
    "so101": ("so101_colosseum", "degrees+gripper_0_100"),
}


def embodiment_info(
    *,
    labels: Sequence[str],
    low: Sequence[float],
    high: Sequence[float],
    max_step: Sequence[float],
    control_hz: float,
    cameras: Mapping[str, tuple[int, int]],
    docs: str | None = None,
    robot: str = "yam",
) -> Any:
    """``EmbodimentInfo`` for the rig's bounds, per-step limits and camera sizes (by adapter name)."""
    from inspect_robots.embodiment import EmbodimentInfo
    from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace, StateField, StateSpec

    if robot not in ROBOTS:
        raise ValueError(f"no embodiment for robot {robot!r}")
    name, unit = ROBOTS[robot]
    size = len(labels)
    low_a, high_a = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    if low_a.shape != (size,) or high_a.shape != (size,) or len(max_step) != size:
        raise ValueError("labels, low, high and max_step must have the same length")
    return EmbodimentInfo(
        name=name,
        control_hz=float(control_hz),
        action_space=Box(
            shape=(size,),
            low=low_a,
            high=high_a,
            semantics=ActionSemantics(
                control_mode=CONTROL_MODE,
                gripper="continuous",
                dim_labels=tuple(labels),
                max_step=tuple(float(v) for v in max_step),
            ),
        ),
        observation_space=ObservationSpace(
            cameras=tuple(CameraSpec(name, int(h), int(w)) for name, (h, w) in cameras.items()),
            state=StateSpec((StateField("joint_pos", (size,), unit),)),
        ),
        docs=docs or None,
    )


def observation(
    *, joint_pos: Any, images: Mapping[str, Any], instruction: str, step: int
) -> Any:
    """One ``Observation``: the measured 14-value state and the three images by adapter name."""
    from inspect_robots.types import Observation

    return Observation(
        images={name: np.asarray(image, dtype=np.uint8) for name, image in images.items()},
        state={"joint_pos": np.asarray(joint_pos, dtype=np.float64)},
        instruction=instruction,
        extra={"env_step": int(step)},
    )
