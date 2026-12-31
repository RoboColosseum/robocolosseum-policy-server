# Macrocosm on a bimanual YAM

`macrocosm-yam` is a world-model policy served by a hosted model service. It needs no GPU or worker on
the station: the `macrocosm` backend runs inside this Policy Server, like Dream-1.

## Setup

1. Install the extra: `uv sync --locked --inexact --extra macrocosm` (plus the station's other extras).
2. Copy the `backend.options.macrocosm` block and the `macrocosm-yam` model entry from
   `configs/local-runtime-yam.yaml.example` into the station's `configs/local-runtime-yam.yaml`, and fill
   in the service's `endpoint` and model `identity` there. Neither is kept in this repository.
3. The model token comes from the key server as provider `macrocosm-yam`. Without a key server, or
   when it has no key, the Policy Server uses `MACROCOSM_TOKEN` from its environment.

## What one call does

1. Forward kinematics on `backends/macrocosm_yam_station.xml` (a kinematics-only copy of I2RT's
   `yam_station_linear_4310_d405`) gives each tool and wrist-camera pose.
2. Poses are expressed in the rig frame of the bimanual YAM setup: origin at the extrusion centre at
   table height, x right, y forward, z up. The arm bases sit at x = -0.25 and +0.25 m (y = -0.03), and
   the head camera uses the setup's measured extrinsic, with its axes remapped to the ROS optical frame
   (x right, y down, z forward). A station with a different layout can set `arm_base_xyz`
   (`{left: [x, y, z], right: [...]}`) and `head_camera_pose` (4x4, optical frame) in
   `backend.options.macrocosm`.
3. The three 480x640 RGB images go uncompressed, with the original instruction as the caption and the
   model's native per-query seed (episode stream = run ID, draw = query index).
4. The service returns each arm's relative wrist-camera trajectory and gripper width for 32 steps at
   15 Hz. These become tool targets in each arm's base frame, then damped least-squares IK turns them
   into joints.
5. The 15 Hz targets are interpolated to 64 rows at 30 Hz. Gripper targets follow the model's command
   curve (full opening 0.095 m, deadzone 0.2, knee 0.9), with the Client's 1 = open.

A chunk stops early where IK fails or a joint would move more than `max_joint_step` (0.3 rad) in one
15 Hz step. A target just past a joint limit gets the nearest pose within the limits when that is within
1.5 cm and 0.1 rad. A 409 from the service means it restarted: the trial errors, and the next query
describes the service again.

## Router identity

| Field | Value |
|---|---|
| url | `https://huggingface.co/NUSMAGIC/macrocosm-yam` |
| revision | `0000000000000000000000000000000000000000` |
| action_space / action_dim | `joint_position` / 14 |
| control_hz / max_horizon | 30 / 64 |
