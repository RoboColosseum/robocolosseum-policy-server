# Dream-1 on a Franka (DROID) in Colosseum

The `dreamlabs` backend runs Dream-1 on a Franka through Dream's cloud API, the same way it
runs a bimanual SO-ARM101: the model answers hand poses and the dream client solves them to
the Franka's joints with Dream's own IK. This follows Dream Labs' fix of 19 Dec 2026
(`franka_droid_dreamlabs_fix.py`, Option A). The Client is unchanged.

## Install and configure (on the Franka station's Policy Server host)

Python 3.11 or newer, in the Policy Server environment:

```bash
python -m pip install -e '.[dreamlabs]'
uv pip install -U 'dreamlabs>=1.0.67' dreamlabs-client
python -c "from dream_ik.specs import ASSETS; print((ASSETS / 'franka_right.urdf').is_file())"  # True
```

Credentials: `DREAM_API_KEY` or `~/.dreamlabs/credentials`, never in Git.
Copy `configs/local-runtime-franka-dreamlabs.yaml.example` to a local config, or copy its
`backend.options.dreamlabs` block and Dream model entry into the station's existing `auto` config.
Confirm the model identity matches the Router registration.

```bash
colosseum-policy-local --config configs/local-runtime-franka-dreamlabs.yaml
```

## Franka contract

- Client: 8-D absolute `joint_position` (7 radians, then the grip) at 15 Hz;
  `gripper_position` from 0 open to 1 closed; DROID closes when the grip is above 0.5.
- Dream: the Franka is Dream's right arm; the left arm is parked at DROID's rest pose and its
  wrist camera is black. `head_image` is Dream's overhead view and `left_image` its wrist view
  (backend options `external_sensor` / `wrist_sensor`, the same defaults as the Franka VLA adapter).
- IK: Dream's bundled `franka_right.urdf`, `fr3_link0` to `fr3_hand` (the -45 deg coupler is
  in the URDF), TCP 0.165 m along the flange's +Z at the closed Robotiq 2F-85 fingertips
  (`tcp_offset_m`; check with `dreamcli tcp`).
- Grip: Dream's 0-1 open grip becomes DROID's 0/1 command with hysteresis, closing below 0.36
  and opening above 0.52, so Dream's ~0.43 pre-grasp no longer snaps shut in mid-air.
- Playback: plan rows at 20 Hz, 30 rows per chunk, sync above 900 ms, no planner hold
  (`hold_asks: 0`); the session waits up to 60 s for the client's IK before the first call.

## Check on the robot

1. `test: true` in the Client config: a dummy session must start and return 8-D chunks.
2. Real Franka, 2-3 trials: the gripper must not close before contact, chunks must not stall
   for seconds, and the end effector must not be turned 90 deg about Z.
3. Send the dream session ids (`dreamlabs: closing session ...` in the log) to Dream Labs;
   they inspect the logs on their side.

## Offline verification

```bash
python -m pip install -e '.[dev,dreamlabs]'
python -m pytest tests/test_dreamlabs.py tests/test_dreamlabs_recovery.py \
  tests/test_dreamlabs_bi_so101.py tests/test_dreamlabs_franka.py -q
```
